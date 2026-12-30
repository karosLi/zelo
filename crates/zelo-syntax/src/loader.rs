use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::ast::*;
use crate::diag::{Diagnostic, Span};
use crate::parser::parse_program;

/// Loads a `.zl` entry file and recursively resolves all local multi-file imports
/// (`use ./utils`, `use ./math/vec as v`, `use "../shared/ops"`, or `use helpers` when `helpers.zl` exists).
///
/// Imported functions are cleanly namespaced (`mod_<name>__<fn>`) and spliced into the root `Program`
/// alongside their structs, enums, tables, and constants, so multi-file projects work identically
/// across Direct ARM64 `--dev`, `MAP_JIT`, `--supercompile`, LLVM 22 `--release`, Octagon `proofs`, and `zelo test`.
pub fn load_program_from_file(entry_path: &Path) -> Result<Program, Vec<Diagnostic>> {
    let (prog, _) = load_program_with_files(entry_path)?;
    Ok(prog)
}

#[derive(Debug, Clone)]
pub struct ParsedDep {
    pub name: String,
    pub path: String,
    pub allow_caps: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct ParsedManifest {
    pub name: String,
    pub version: String,
    pub edition: String,
    pub entry: String,
    pub capabilities: Option<Vec<String>>,
    pub deps: Vec<ParsedDep>,
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_str = false;
    let mut esc = false;
    for (idx, ch) in line.char_indices() {
        if in_str {
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                in_str = false;
            }
        } else if ch == '"' {
            in_str = true;
        } else if ch == '#' {
            return &line[..idx];
        }
    }
    line
}

fn decode_toml_key(raw: &str) -> Result<String, String> {
    let t = raw.trim();
    if t.is_empty() {
        return Err("empty TOML key".into());
    }
    if t.starts_with('"') {
        decode_toml_string(t)
    } else if t.starts_with('\'') && t.ends_with('\'') && t.len() >= 2 {
        Ok(t[1..t.len() - 1].to_string())
    } else {
        Ok(t.to_string())
    }
}

fn decode_toml_string(raw: &str) -> Result<String, String> {
    let t = raw.trim();
    if t.len() >= 2 && t.starts_with('"') && t.ends_with('"') {
        let mut out = String::new();
        let mut chars = t[1..t.len() - 1].chars();
        while let Some(c) = chars.next() {
            if c == '\\' {
                match chars.next() {
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    Some(other) => out.push(other),
                    None => return Err("unterminated escape in TOML string".into()),
                }
            } else {
                out.push(c);
            }
        }
        Ok(out)
    } else if t.len() >= 2 && t.starts_with('\'') && t.ends_with('\'') {
        Ok(t[1..t.len() - 1].to_string())
    } else {
        Err(format!("expected quoted TOML string, got `{}`", t))
    }
}

fn split_toml_top_level(s: &str, delim: char) -> Vec<String> {
    let mut parts = Vec::new();
    let mut cur = String::new();
    let mut in_str = false;
    let mut esc = false;
    let mut bracket_depth = 0usize;
    let mut brace_depth = 0usize;
    for ch in s.chars() {
        if in_str {
            cur.push(ch);
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => {
                in_str = true;
                cur.push(ch);
            }
            '[' => {
                bracket_depth += 1;
                cur.push(ch);
            }
            ']' => {
                bracket_depth = bracket_depth.saturating_sub(1);
                cur.push(ch);
            }
            '{' => {
                brace_depth += 1;
                cur.push(ch);
            }
            '}' => {
                brace_depth = brace_depth.saturating_sub(1);
                cur.push(ch);
            }
            c if c == delim && bracket_depth == 0 && brace_depth == 0 => {
                parts.push(std::mem::take(&mut cur));
            }
            _ => cur.push(ch),
        }
    }
    if !cur.trim().is_empty() || !parts.is_empty() {
        parts.push(cur);
    }
    parts
}

fn split_toml_kv(s: &str) -> Option<(&str, &str)> {
    let mut in_str = false;
    let mut esc = false;
    for (idx, ch) in s.char_indices() {
        if in_str {
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        if ch == '"' {
            in_str = true;
        } else if ch == '=' {
            return Some((&s[..idx], &s[idx + 1..]));
        }
    }
    None
}

fn parse_toml_str_array(raw: &str) -> Result<Vec<String>, String> {
    let t = raw.trim();
    if !t.starts_with('[') || !t.ends_with(']') {
        return Err(format!("expected TOML array `[...]`, got `{}`", t));
    }
    let inner = t[1..t.len() - 1].trim();
    if inner.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for item in split_toml_top_level(inner, ',') {
        let it = item.trim();
        if it.is_empty() {
            continue;
        }
        out.push(decode_toml_string(it)?);
    }
    Ok(out)
}

fn parse_dep_value(raw: &str) -> Result<(String, Vec<String>), String> {
    let t = raw.trim();
    if t.starts_with('{') && t.ends_with('}') {
        let inner = t[1..t.len() - 1].trim();
        let mut path_val: Option<String> = None;
        let mut allow_caps: Vec<String> = Vec::new();
        let mut seen_fields: HashSet<String> = HashSet::new();
        for item in split_toml_top_level(inner, ',') {
            let it = item.trim();
            if it.is_empty() {
                continue;
            }
            let Some((fk_raw, fv_raw)) = split_toml_kv(it) else {
                return Err(format!("malformed inline table entry `{}`", it));
            };
            let fk = decode_toml_key(fk_raw)?;
            if !seen_fields.insert(fk.clone()) {
                return Err(format!("duplicate key `{}` in dependency table", fk));
            }
            match fk.as_str() {
                "path" => path_val = Some(decode_toml_string(fv_raw)?),
                "allow" => allow_caps = parse_toml_str_array(fv_raw)?,
                _ => {}
            }
        }
        let p = path_val.ok_or_else(|| "dependency inline table missing `path`".to_string())?;
        Ok((p, allow_caps))
    } else {
        Ok((decode_toml_string(t)?, Vec::new()))
    }
}

/// Shared strict `zelo.toml` parser used by BOTH `zelo-syntax::loader` and `zelo-cli::pkg`.
pub fn parse_zelo_manifest_str(text: &str, display_path: &str) -> Result<ParsedManifest, String> {
    let mut name = String::new();
    let mut version = "0.1.0".to_string();
    let mut edition = "2026".to_string();
    let mut entry = "src/main.zl".to_string();
    let mut capabilities: Option<Vec<String>> = None;
    let mut deps: Vec<ParsedDep> = Vec::new();
    let mut seen_pkg_keys: HashSet<String> = HashSet::new();
    let mut seen_cap_keys: HashSet<String> = HashSet::new();
    let mut seen_deps: HashSet<String> = HashSet::new();
    let mut section = String::new();

    for raw_line in text.lines() {
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            let raw_sec = line[1..line.len() - 1].trim();
            section = decode_toml_key(raw_sec).map_err(|e| {
                format!("invalid section header `[{}]` in `{}`: {}", raw_sec, display_path, e)
            })?;
            continue;
        }
        let Some((k_raw, v_raw)) = split_toml_kv(line) else {
            return Err(format!("malformed TOML line `{}` in `{}`", line, display_path));
        };
        let k = decode_toml_key(k_raw)?;
        let v = v_raw.trim();
        match section.as_str() {
            "package" => {
                if !seen_pkg_keys.insert(k.clone()) {
                    return Err(format!(
                        "duplicate key `{}` in `[package]` of `{}`",
                        k, display_path
                    ));
                }
                match k.as_str() {
                    "name" => name = decode_toml_string(v)?,
                    "version" => version = decode_toml_string(v)?,
                    "edition" => edition = decode_toml_string(v)?,
                    "entry" => entry = decode_toml_string(v)?,
                    _ => {}
                }
            }
            "capabilities" => {
                if !seen_cap_keys.insert(k.clone()) {
                    return Err(format!(
                        "duplicate key `{}` in `[capabilities]` of `{}`",
                        k, display_path
                    ));
                }
                if k == "allow" {
                    capabilities = Some(parse_toml_str_array(v)?);
                }
            }
            "dependencies" => {
                if !seen_deps.insert(k.clone()) {
                    return Err(format!("duplicate dependency `{}` in `{}`", k, display_path));
                }
                let (path_val, allow_caps) = parse_dep_value(v)?;
                deps.push(ParsedDep {
                    name: k,
                    path: path_val,
                    allow_caps,
                });
            }
            _ => {}
        }
    }
    if !name.is_empty() && seen_deps.contains(&name) {
        return Err(format!(
            "dependency `{}` collides with root package name in `{}`",
            name, display_path
        ));
    }
    Ok(ParsedManifest {
        name,
        version,
        edition,
        entry,
        capabilities,
        deps,
    })
}

#[derive(Debug, Clone)]
struct DepSandbox {
    name: String,
    raw_dir: PathBuf,
    canon_dir: Option<PathBuf>,
    allow_caps: Vec<String>,
}

#[derive(Debug, Clone)]
struct ProjectSandbox {
    manifest_path: PathBuf,
    pkg_name: String,
    root_caps: Option<Vec<String>>,
    deps: Vec<DepSandbox>,
}

impl ProjectSandbox {
    fn dep_for_file(&self, canon_file: &Path) -> Option<&DepSandbox> {
        self.deps.iter().find(|dep| {
            dep.canon_dir
                .as_ref()
                .is_some_and(|cd| canon_file == cd || canon_file.starts_with(cd))
        })
    }

    fn tag_for_file(&self, canon_file: &Path) -> (Option<String>, Option<Vec<String>>) {
        if let Some(dep) = self.dep_for_file(canon_file) {
            return (Some(dep.name.clone()), Some(dep.allow_caps.clone()));
        }
        (Some(self.pkg_name.clone()), self.root_caps.clone())
    }

    fn find_dep(&self, dep_name: &str) -> Option<&DepSandbox> {
        self.deps.iter().find(|d| d.name == dep_name)
    }

    fn dep_entry_candidates(dep_name: &str) -> [String; 5] {
        [
            "src/lib.zl".to_string(),
            "src/main.zl".to_string(),
            "lib.zl".to_string(),
            "mod.zl".to_string(),
            format!("{}.zl", dep_name),
        ]
    }

    fn resolve_dep_entry(&self, dep_name: &str) -> Option<PathBuf> {
        let dep = self.find_dep(dep_name)?;
        let base = dep.canon_dir.as_ref().unwrap_or(&dep.raw_dir);
        if base.is_file() {
            return Some(base.clone());
        }
        for rel in Self::dep_entry_candidates(dep_name) {
            let cand = base.join(&rel);
            if cand.is_file() {
                return Some(cand);
            }
        }
        None
    }
}

fn discover_project_sandbox(entry_path: &Path) -> Result<Option<ProjectSandbox>, Vec<Diagnostic>> {
    let start = fs::canonicalize(entry_path).unwrap_or_else(|_| entry_path.to_path_buf());
    let mut cur = start.parent();
    while let Some(dir) = cur {
        let manifest_path = dir.join("zelo.toml");
        if manifest_path.is_file() {
            let text = match fs::read_to_string(&manifest_path) {
                Ok(t) => t,
                Err(e) => {
                    return Err(vec![Diagnostic::error(
                        "E0223",
                        format!("failed to read `{}`: {}", manifest_path.display(), e),
                        Span::default(),
                    )]);
                }
            };
            let parsed = parse_zelo_manifest_str(&text, &manifest_path.display().to_string())
                .map_err(|msg| vec![Diagnostic::error("E0223", msg, Span::default())])?;
            let pkg_name = if parsed.name.is_empty() {
                dir.file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("root")
                    .to_string()
            } else {
                parsed.name
            };
            let mut deps: Vec<DepSandbox> = Vec::new();
            for d in parsed.deps {
                let raw_dir = dir.join(&d.path);
                let canon_dir = fs::canonicalize(&raw_dir).ok();
                deps.push(DepSandbox {
                    name: d.name,
                    raw_dir,
                    canon_dir,
                    allow_caps: d.allow_caps,
                });
            }
            // Reject any dependency whose canonical root contains the project manifest directory
            // or the root entry file (prevents `dep = { path = "src", allow = ["io"] }` from hijacking root sandbox!).
            let manifest_dir_canon = fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
            for dep in &deps {
                if let Some(cd) = &dep.canon_dir {
                    if manifest_dir_canon == *cd
                        || manifest_dir_canon.starts_with(cd)
                        || start == *cd
                        || start.starts_with(cd)
                    {
                        return Err(vec![Diagnostic::error(
                            "E0223",
                            format!(
                                "dependency `{}` root `{}` overlaps project root or entry `{}` in `{}`",
                                dep.name,
                                cd.display(),
                                start.display(),
                                manifest_path.display()
                            ),
                            Span::default(),
                        )]);
                    }
                }
            }
            // Reject overlapping canonical dependency roots (prevents wider-allowlist parent shadowing narrower child!).
            for i in 0..deps.len() {
                for j in (i + 1)..deps.len() {
                    if let (Some(c1), Some(c2)) = (&deps[i].canon_dir, &deps[j].canon_dir) {
                        if c1 == c2 || c1.starts_with(c2) || c2.starts_with(c1) {
                            return Err(vec![Diagnostic::error(
                                "E0223",
                                format!(
                                    "overlapping dependency roots `{}` (`{}`) and `{}` (`{}`) in `{}`",
                                    deps[i].name,
                                    c1.display(),
                                    deps[j].name,
                                    c2.display(),
                                    manifest_path.display()
                                ),
                                Span::default(),
                            )]);
                        }
                    }
                }
            }
            return Ok(Some(ProjectSandbox {
                manifest_path,
                pkg_name,
                root_caps: parsed.capabilities,
                deps,
            }));
        }
        cur = dir.parent();
    }
    Ok(None)
}

fn tag_program_sandbox(prog: &mut Program, origin: Option<String>, allowed_caps: Option<Vec<String>>) {
    for f in &mut prog.functions {
        if f.package_origin.is_none() {
            f.package_origin = origin.clone();
            f.allowed_caps = allowed_caps.clone();
        }
    }
    for im in &mut prog.impls {
        for m in &mut im.methods {
            if m.package_origin.is_none() {
                m.package_origin = origin.clone();
                m.allowed_caps = allowed_caps.clone();
            }
        }
    }
    for tr in &mut prog.traits {
        if tr.package_origin.is_none() {
            tr.package_origin = origin.clone();
            tr.allowed_caps = allowed_caps.clone();
        }
    }
    for ef in &mut prog.extern_fns {
        if ef.package_origin.is_none() {
            ef.package_origin = origin.clone();
            ef.allowed_caps = allowed_caps.clone();
        }
    }
}

/// Loads a `.zl` entry file and also returns the canonical list of all transitively loaded
/// source files (entry + imported modules + `zelo.toml` if present) for persistent build-cache content hashing.
pub fn load_program_with_files(entry_path: &Path) -> Result<(Program, Vec<PathBuf>), Vec<Diagnostic>> {
    let src = fs::read_to_string(entry_path).map_err(|e| {
        vec![Diagnostic::error(
            "E0000",
            format!("failed to read `{}`: {}", entry_path.display(), e),
            Span::default(),
        )]
    })?;
    let mut root = parse_program(&src)?;
    let mut visited = HashSet::new();
    let mut loaded_files = Vec::new();
    let entry_canon = fs::canonicalize(entry_path).unwrap_or_else(|_| entry_path.to_path_buf());
    visited.insert(entry_canon.clone());
    loaded_files.push(entry_canon.clone());
    let sandbox = discover_project_sandbox(entry_path)?;
    let entry_dep = sandbox
        .as_ref()
        .and_then(|sb| sb.dep_for_file(&entry_canon))
        .cloned();
    if let Some(ref sb) = sandbox {
        loaded_files.push(sb.manifest_path.clone());
        let (orig, caps) = sb.tag_for_file(&entry_canon);
        tag_program_sandbox(&mut root, orig, caps);
    }
    let base_dir = entry_path.parent().unwrap_or_else(|| Path::new("."));
    resolve_local_imports(
        &mut root,
        base_dir,
        sandbox.as_ref(),
        entry_dep.as_ref(),
        &mut visited,
        &mut loaded_files,
    )?;
    Ok((root, loaded_files))
}

fn resolve_local_imports(
    prog: &mut Program,
    base_dir: &Path,
    sandbox: Option<&ProjectSandbox>,
    active_dep: Option<&DepSandbox>,
    visited: &mut HashSet<PathBuf>,
    loaded_files: &mut Vec<PathBuf>,
) -> Result<(), Vec<Diagnostic>> {
    let imports = prog.imports.clone();
    let mut errors = Vec::new();

    for imp in imports {
        // Leave `use std.*` for embedded stdlib resolution in `hir.rs`
        if imp.local_path.is_none() && imp.path.first().map(|s| s.as_str()) == Some("std") {
            continue;
        }

        let (rel_str, default_alias) = if let Some(ref lp) = imp.local_path {
            let stem = Path::new(lp)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("mod")
                .to_string();
            (lp.clone(), stem)
        } else if !imp.path.is_empty() {
            let joined = imp.path.join("/");
            let alias = imp.path.last().cloned().unwrap_or_else(|| "mod".into());
            (joined, alias)
        } else {
            continue;
        };

        let named_dep: Option<(&DepSandbox, Option<PathBuf>)> =
            if imp.local_path.is_none() && imp.path.len() == 1 {
                sandbox
                    .and_then(|sb| sb.find_dep(&imp.path[0]))
                    .map(|dep| (dep, sandbox.and_then(|sb| sb.resolve_dep_entry(&dep.name))))
            } else {
                None
            };

        let (target_file, expected_dep) = if let Some((dep, resolved_opt)) = named_dep {
            // Declared dependencies resolve EXCLUSIVELY inside their manifest path (never fall back to local files!)
            let Some(tf) = resolved_opt else {
                let cands = ProjectSandbox::dep_entry_candidates(&dep.name)
                    .iter()
                    .map(|c| format!("`{}`", c))
                    .collect::<Vec<_>>()
                    .join(", ");
                errors.push(Diagnostic::error(
                    "E0221",
                    format!("declared dependency `{}` has no entry file ({})", dep.name, cands),
                    imp.span,
                ));
                continue;
            };
            // Carry selected dependency through named lookup so symlinks cannot escape its root!
            (tf, active_dep.or(Some(dep)))
        } else {
            let Some(tf) = find_module_file(base_dir, &rel_str) else {
                errors.push(Diagnostic::error(
                    "E0221",
                    format!(
                        "cannot resolve local module `{}` relative to `{}`",
                        rel_str,
                        base_dir.display()
                    ),
                    imp.span,
                ));
                continue;
            };
            (tf, active_dep)
        };

        let canon = match fs::canonicalize(&target_file) {
            Ok(c) => c,
            Err(e) => {
                errors.push(Diagnostic::error(
                    "E0221",
                    format!("cannot canonicalize module `{}`: {}", target_file.display(), e),
                    imp.span,
                ));
                continue;
            }
        };

        // Enforce package boundary: neither a named dependency entry (e.g. symlink) nor a dependency's
        // relative imports (`../`) may escape its canonical package directory!
        if let Some(dep) = expected_dep {
            let inside_self = dep
                .canon_dir
                .as_ref()
                .is_some_and(|cd| canon == *cd || canon.starts_with(cd));
            if !inside_self {
                errors.push(
                    Diagnostic::error(
                        "E0403",
                        format!(
                            "sandbox boundary violation: dependency `{}` resolved `{}` outside its package directory",
                            dep.name,
                            rel_str
                        ),
                        imp.span,
                    )
                    .with_hint("dependencies may only resolve modules within their own directory or `std.*`"),
                );
                continue;
            }
        }

        let alias = imp.alias.clone().unwrap_or(default_alias);
        let prefix = sanitize_mod_prefix(&canon);
        prog.resolved_modules.push((alias.clone(), prefix.clone()));

        if !visited.insert(canon.clone()) {
            continue;
        }
        loaded_files.push(canon.clone());

        let mod_src = match fs::read_to_string(&canon) {
            Ok(s) => s,
            Err(e) => {
                errors.push(Diagnostic::error(
                    "E0222",
                    format!("failed to read module `{}`: {}", canon.display(), e),
                    imp.span,
                ));
                continue;
            }
        };
        let mut sub = match parse_program(&mod_src) {
            Ok(p) => p,
            Err(mut d) => {
                errors.append(&mut d);
                continue;
            }
        };

        let next_dep = expected_dep
            .cloned()
            .or_else(|| sandbox.and_then(|sb| sb.dep_for_file(&canon)).cloned());
        if let Some(ref dep) = next_dep {
            tag_program_sandbox(&mut sub, Some(dep.name.clone()), Some(dep.allow_caps.clone()));
        } else if let Some(sb) = sandbox {
            let (orig, caps) = sb.tag_for_file(&canon);
            tag_program_sandbox(&mut sub, orig, caps);
        }

        let sub_dir = canon.parent().unwrap_or(base_dir);
        if let Err(mut d) = resolve_local_imports(
            &mut sub,
            sub_dir,
            sandbox,
            next_dep.as_ref(),
            visited,
            loaded_files,
        ) {
            errors.append(&mut d);
            continue;
        }

        // Propagate `std.*` imports from submodules so submodule functions can use `std.math` etc.
        for simp in &sub.imports {
            if simp.local_path.is_none() && simp.path.first().map(|s| s.as_str()) == Some("std") {
                prog.imports.push(simp.clone());
            }
        }
        prog.resolved_modules.extend(sub.resolved_modules.drain(..));

        // Build internal function rename map for this module so intra-module calls work!
        let mut local_fn_renames: HashMap<String, String> = HashMap::new();
        for f in &sub.functions {
            if !f.name.starts_with("mod_") {
                local_fn_renames.insert(f.name.clone(), format!("{}__{}", prefix, f.name));
            }
        }
        for ef in &sub.extern_fns {
            if !ef.name.starts_with("mod_") {
                local_fn_renames.insert(ef.name.clone(), format!("{}__{}", prefix, ef.name));
            }
        }

        for mut ef in sub.extern_fns {
            if let Some(new_name) = local_fn_renames.get(&ef.name).cloned() {
                if ef.link_name.is_none() {
                    ef.link_name = Some(ef.name.clone());
                }
                ef.name = new_name;
            }
            prog.extern_fns.push(ef);
        }

        for mut f in sub.functions {
            f.effect_insert_pos = None;
            if let Some(new_name) = local_fn_renames.get(&f.name).cloned() {
                f.name = new_name;
                f.is_test = false; // imported library helpers are not auto-run as tests of the importer
                f.is_bench = false;
                let mut bound: HashSet<String> = f.params.iter().map(|p| p.name.clone()).collect();
                rewrite_block_fn_calls(&mut f.body, &local_fn_renames, &mut bound);
            }
            prog.functions.push(f);
        }

        // Splice structs, enums, tables, consts (deduplicated by name)
        for s in sub.structs {
            if !prog.structs.iter().any(|x| x.name == s.name) {
                prog.structs.push(s);
            }
        }
        for e in sub.enums {
            if !prog.enums.iter().any(|x| x.name == e.name) {
                prog.enums.push(e);
            }
        }
        for mut tr in sub.traits {
            for m in &mut tr.methods {
                if let Some(ref mut body) = m.default_body {
                    let mut bound: HashSet<String> = m.params.iter().map(|p| p.name.clone()).collect();
                    rewrite_block_fn_calls(body, &local_fn_renames, &mut bound);
                }
            }
            if !prog.traits.iter().any(|x| x.name == tr.name) {
                prog.traits.push(tr);
            }
        }
        for t in sub.tables {
            if !prog.tables.iter().any(|x| x.name == t.name) {
                prog.tables.push(t);
            }
        }
        for eff in sub.effects {
            if !prog.effects.iter().any(|x| x.name == eff.name) {
                prog.effects.push(eff);
            }
        }
        for mut im in sub.impls {
            for m in &mut im.methods {
                m.is_test = false;
                m.is_bench = false;
                let mut bound: HashSet<String> = m.params.iter().map(|p| p.name.clone()).collect();
                rewrite_block_fn_calls(&mut m.body, &local_fn_renames, &mut bound);
            }
            prog.impls.push(im);
        }
        for c in sub.consts {
            if !prog.consts.iter().any(|x| x.name == c.name) {
                prog.consts.push(c);
            }
        }
    }

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

fn find_module_file(base_dir: &Path, rel: &str) -> Option<PathBuf> {
    let direct = base_dir.join(rel);
    if direct.is_file() {
        return Some(direct);
    }
    let with_ext = base_dir.join(format!("{}.zl", rel));
    if with_ext.is_file() {
        return Some(with_ext);
    }
    let mod_file = base_dir.join(rel).join("mod.zl");
    if mod_file.is_file() {
        return Some(mod_file);
    }
    None
}

fn sanitize_mod_prefix(path: &Path) -> String {
    let canon = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let stem = canon
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("mod");
    let hash = crate::cache::fnv1a_64(canon.to_string_lossy().as_bytes()) & 0xffff;
    let clean: String = stem
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    format!("mod_{}_{:04x}", clean, hash)
}

fn rewrite_block_fn_calls(
    blk: &mut Block,
    renames: &HashMap<String, String>,
    bound: &mut HashSet<String>,
) {
    let mut added = Vec::new();
    for stmt in &mut blk.stmts {
        match stmt {
            Stmt::Let { name, value, .. } => {
                rewrite_expr_fn_calls(value, renames, bound);
                if bound.insert(name.clone()) {
                    added.push(name.clone());
                }
            }
            Stmt::Expr(value) | Stmt::Assert { cond: value, .. } => {
                rewrite_expr_fn_calls(value, renames, bound);
            }
            Stmt::Assign { value, .. } => rewrite_expr_fn_calls(value, renames, bound),
            Stmt::If { cond, then_block, else_block, .. } => {
                rewrite_expr_fn_calls(cond, renames, bound);
                rewrite_block_fn_calls(then_block, renames, bound);
                if let Some(eb) = else_block {
                    rewrite_block_fn_calls(eb, renames, bound);
                }
            }
            Stmt::While { cond, body, .. } => {
                rewrite_expr_fn_calls(cond, renames, bound);
                rewrite_block_fn_calls(body, renames, bound);
            }
            Stmt::ForRange { var, start, end, body, .. } => {
                rewrite_expr_fn_calls(start, renames, bound);
                rewrite_expr_fn_calls(end, renames, bound);
                let ins = bound.insert(var.clone());
                rewrite_block_fn_calls(body, renames, bound);
                if ins {
                    bound.remove(var);
                }
            }
            Stmt::ForEach { var, iter, body, .. } => {
                rewrite_expr_fn_calls(iter, renames, bound);
                let ins = bound.insert(var.clone());
                rewrite_block_fn_calls(body, renames, bound);
                if ins {
                    bound.remove(var);
                }
            }
            Stmt::ForEachKV { key_var, val_var, iter, body, .. } => {
                rewrite_expr_fn_calls(iter, renames, bound);
                let ins_k = bound.insert(key_var.clone());
                let ins_v = bound.insert(val_var.clone());
                rewrite_block_fn_calls(body, renames, bound);
                if ins_k {
                    bound.remove(key_var);
                }
                if ins_v {
                    bound.remove(val_var);
                }
            }
            Stmt::GpuFor2D { row_var, col_var, r_start, r_end, c_start, c_end, body, .. } => {
                rewrite_expr_fn_calls(r_start, renames, bound);
                rewrite_expr_fn_calls(r_end, renames, bound);
                rewrite_expr_fn_calls(c_start, renames, bound);
                rewrite_expr_fn_calls(c_end, renames, bound);
                let ins_r = bound.insert(row_var.clone());
                let ins_c = bound.insert(col_var.clone());
                rewrite_block_fn_calls(body, renames, bound);
                if ins_r {
                    bound.remove(row_var);
                }
                if ins_c {
                    bound.remove(col_var);
                }
            }
            Stmt::Return { value: Some(v), .. } => rewrite_expr_fn_calls(v, renames, bound),
            Stmt::Become { callee, args, .. } => {
                if !bound.contains(callee) {
                    if let Some(nn) = renames.get(callee) {
                        *callee = nn.clone();
                    }
                }
                for a in args {
                    rewrite_expr_fn_calls(&mut a.expr, renames, bound);
                }
            }
            _ => {}
        }
    }
    if let Some(t) = &mut blk.tail_expr {
        rewrite_expr_fn_calls(t, renames, bound);
    }
    for n in added {
        bound.remove(&n);
    }
}

fn rewrite_expr_fn_calls(
    expr: &mut Expr,
    renames: &HashMap<String, String>,
    bound: &mut HashSet<String>,
) {
    match &mut expr.kind {
        ExprKind::Var(name) => {
            if !bound.contains(name) {
                if let Some(nn) = renames.get(name) {
                    *name = nn.clone();
                }
            }
        }
        ExprKind::Call { callee, args, .. } => {
            if !bound.contains(callee) {
                if let Some(nn) = renames.get(callee) {
                    *callee = nn.clone();
                }
            }
            for a in args {
                rewrite_expr_fn_calls(&mut a.expr, renames, bound);
            }
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            rewrite_expr_fn_calls(lhs, renames, bound);
            rewrite_expr_fn_calls(rhs, renames, bound);
        }
        ExprKind::Unary { operand, .. } | ExprKind::Cast { expr: operand, .. } => {
            rewrite_expr_fn_calls(operand, renames, bound);
        }
        ExprKind::MethodCall { receiver, args, .. } => {
            rewrite_expr_fn_calls(receiver, renames, bound);
            for a in args {
                rewrite_expr_fn_calls(&mut a.expr, renames, bound);
            }
        }
        ExprKind::StaticCall { args, .. } => {
            for a in args {
                rewrite_expr_fn_calls(&mut a.expr, renames, bound);
            }
        }
        ExprKind::Field { base, .. } => rewrite_expr_fn_calls(base, renames, bound),
        ExprKind::Index { base, index } => {
            rewrite_expr_fn_calls(base, renames, bound);
            rewrite_expr_fn_calls(index, renames, bound);
        }
        ExprKind::Index2D { base, row, col } => {
            rewrite_expr_fn_calls(base, renames, bound);
            rewrite_expr_fn_calls(row, renames, bound);
            rewrite_expr_fn_calls(col, renames, bound);
        }
        ExprKind::Slice { base, start, end } => {
            rewrite_expr_fn_calls(base, renames, bound);
            rewrite_expr_fn_calls(start, renames, bound);
            rewrite_expr_fn_calls(end, renames, bound);
        }
        ExprKind::Try(inner) => rewrite_expr_fn_calls(inner, renames, bound),
        ExprKind::StrInterp { parts } => {
            for p in parts {
                if let InterpPart::Expr(e) = p {
                    rewrite_expr_fn_calls(e, renames, bound);
                }
            }
        }
        ExprKind::StructLit { fields, .. } => {
            for (_, e) in fields {
                rewrite_expr_fn_calls(e, renames, bound);
            }
        }
        ExprKind::IfExpr { cond, then_block, else_block } => {
            rewrite_expr_fn_calls(cond, renames, bound);
            rewrite_block_fn_calls(then_block, renames, bound);
            rewrite_block_fn_calls(else_block, renames, bound);
        }
        ExprKind::Match { scrutinee, arms } => {
            rewrite_expr_fn_calls(scrutinee, renames, bound);
            for arm in arms {
                let mut arm_added = Vec::new();
                if let Pattern::Variant { bindings, .. } = &arm.pattern {
                    for b in bindings {
                        if bound.insert(b.clone()) {
                            arm_added.push(b.clone());
                        }
                    }
                }
                rewrite_block_fn_calls(&mut arm.body, renames, bound);
                for b in arm_added {
                    bound.remove(&b);
                }
            }
        }
        ExprKind::ParReduce { init, var, start, end, body, .. } => {
            rewrite_expr_fn_calls(init, renames, bound);
            rewrite_expr_fn_calls(start, renames, bound);
            rewrite_expr_fn_calls(end, renames, bound);
            let ins = bound.insert(var.clone());
            rewrite_block_fn_calls(body, renames, bound);
            if ins {
                bound.remove(var);
            }
        }
        ExprKind::Range { start, end, .. } => {
            rewrite_expr_fn_calls(start, renames, bound);
            rewrite_expr_fn_calls(end, renames, bound);
        }
        ExprKind::Perform { args, .. } => {
            for a in args {
                rewrite_expr_fn_calls(&mut a.expr, renames, bound);
            }
        }
        ExprKind::Handle { body, clauses, .. } => {
            rewrite_block_fn_calls(body, renames, bound);
            for cl in clauses {
                let mut added = Vec::new();
                for p in &cl.params {
                    if bound.insert(p.clone()) {
                        added.push(p.clone());
                    }
                }
                rewrite_block_fn_calls(&mut cl.body, renames, bound);
                for p in added {
                    bound.remove(&p);
                }
            }
        }
        ExprKind::Closure { params, body, .. } => {
            let mut c_added = Vec::new();
            for p in params {
                if bound.insert(p.name.clone()) {
                    c_added.push(p.name.clone());
                }
            }
            rewrite_block_fn_calls(body, renames, bound);
            for p in c_added {
                bound.remove(&p);
            }
        }
        _ => {}
    }
}
