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
struct DepSandbox {
    name: String,
    canon_dir: PathBuf,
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
    fn tag_for_file(&self, canon_file: &Path) -> (Option<String>, Option<Vec<String>>) {
        for dep in &self.deps {
            if canon_file == dep.canon_dir || canon_file.starts_with(&dep.canon_dir) {
                return (Some(dep.name.clone()), Some(dep.allow_caps.clone()));
            }
        }
        (Some(self.pkg_name.clone()), self.root_caps.clone())
    }

    fn resolve_dep_entry(&self, dep_name: &str) -> Option<PathBuf> {
        let dep = self.deps.iter().find(|d| d.name == dep_name)?;
        if dep.canon_dir.is_file() {
            return Some(dep.canon_dir.clone());
        }
        for rel in [
            "src/lib.zl",
            "src/main.zl",
            "lib.zl",
            "mod.zl",
            &format!("{}.zl", dep_name),
        ] {
            let cand = dep.canon_dir.join(rel);
            if cand.is_file() {
                return Some(cand);
            }
        }
        None
    }
}

fn discover_project_sandbox(entry_path: &Path) -> Option<ProjectSandbox> {
    let start = fs::canonicalize(entry_path).unwrap_or_else(|_| entry_path.to_path_buf());
    let mut cur = start.parent();
    while let Some(dir) = cur {
        let manifest_path = dir.join("zelo.toml");
        if manifest_path.is_file() {
            let text = fs::read_to_string(&manifest_path).ok()?;
            let mut pkg_name = dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("root")
                .to_string();
            let mut root_caps: Option<Vec<String>> = None;
            let mut deps = Vec::new();
            let mut section = String::new();
            for raw in text.lines() {
                let line = raw.trim();
                if line.is_empty() || line.starts_with('#') {
                    continue;
                }
                if line.starts_with('[') && line.ends_with(']') {
                    section = line[1..line.len() - 1].trim().to_string();
                    continue;
                }
                let Some((k, v)) = line.split_once('=') else { continue };
                let k = k.trim();
                let v = v.trim();
                match section.as_str() {
                    "package" if k == "name" => {
                        pkg_name = v.trim_matches('"').to_string();
                    }
                    "capabilities" if k == "allow" => {
                        root_caps = Some(parse_toml_str_list(v));
                    }
                    "dependencies" => {
                        let path_val = extract_toml_field(v, "path")
                            .unwrap_or_else(|| v.trim_matches('"').to_string());
                        let allow_caps = extract_toml_list(v, "allow");
                        let raw_dep_path = dir.join(&path_val);
                        let canon_dir = fs::canonicalize(&raw_dep_path).unwrap_or(raw_dep_path);
                        deps.push(DepSandbox {
                            name: k.to_string(),
                            canon_dir,
                            allow_caps,
                        });
                    }
                    _ => {}
                }
            }
            return Some(ProjectSandbox {
                manifest_path,
                pkg_name,
                root_caps,
                deps,
            });
        }
        cur = dir.parent();
    }
    None
}

fn parse_toml_str_list(s: &str) -> Vec<String> {
    let inner = s.trim().trim_start_matches('[').trim_end_matches(']');
    inner
        .split(',')
        .map(|x| x.trim().trim_matches('"').to_string())
        .filter(|x| !x.is_empty())
        .collect()
}

fn extract_toml_field(s: &str, key: &str) -> Option<String> {
    let pos = s.find(&format!("{} =", key)).or_else(|| s.find(&format!("{}=", key)))?;
    let rest = &s[pos + key.len()..];
    let eq = rest.find('=')?;
    let after = rest[eq + 1..].trim_start();
    let stripped = after.strip_prefix('"')?;
    let end = stripped.find('"')?;
    Some(stripped[..end].to_string())
}

fn extract_toml_list(s: &str, key: &str) -> Vec<String> {
    let Some(pos) = s.find(key) else { return Vec::new() };
    let rest = &s[pos + key.len()..];
    let Some(lb) = rest.find('[') else { return Vec::new() };
    let Some(rb) = rest[lb..].find(']') else { return Vec::new() };
    parse_toml_str_list(&rest[lb..lb + rb + 1])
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
    let sandbox = discover_project_sandbox(entry_path);
    if let Some(ref sb) = sandbox {
        loaded_files.push(sb.manifest_path.clone());
        let (orig, caps) = sb.tag_for_file(&entry_canon);
        tag_program_sandbox(&mut root, orig, caps);
    }
    let base_dir = entry_path.parent().unwrap_or_else(|| Path::new("."));
    resolve_local_imports(&mut root, base_dir, sandbox.as_ref(), &mut visited, &mut loaded_files)?;
    Ok((root, loaded_files))
}

fn resolve_local_imports(
    prog: &mut Program,
    base_dir: &Path,
    sandbox: Option<&ProjectSandbox>,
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

        let dep_resolved = if imp.local_path.is_none() && imp.path.len() == 1 {
            sandbox.and_then(|sb| sb.resolve_dep_entry(&imp.path[0]))
        } else {
            None
        };

        let Some(target_file) = dep_resolved.or_else(|| find_module_file(base_dir, &rel_str)) else {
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

        let alias = imp.alias.clone().unwrap_or(default_alias);
        let prefix = sanitize_mod_prefix(&target_file);
        prog.resolved_modules.push((alias.clone(), prefix.clone()));

        let canon = fs::canonicalize(&target_file).unwrap_or_else(|_| target_file.clone());
        if !visited.insert(canon.clone()) {
            continue;
        }
        loaded_files.push(canon.clone());

        let mod_src = match fs::read_to_string(&target_file) {
            Ok(s) => s,
            Err(e) => {
                errors.push(Diagnostic::error(
                    "E0222",
                    format!("failed to read module `{}`: {}", target_file.display(), e),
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

        if let Some(sb) = sandbox {
            let (orig, caps) = sb.tag_for_file(&canon);
            tag_program_sandbox(&mut sub, orig, caps);
        }

        let sub_dir = target_file.parent().unwrap_or(base_dir);
        if let Err(mut d) = resolve_local_imports(&mut sub, sub_dir, sandbox, visited, loaded_files) {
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

        for mut f in sub.functions {
            if let Some(new_name) = local_fn_renames.get(&f.name).cloned() {
                f.name = new_name;
                f.is_test = false; // imported library helpers are not auto-run as tests of the importer
                f.is_bench = false;
                rewrite_block_fn_calls(&mut f.body, &local_fn_renames);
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
        for t in sub.tables {
            if !prog.tables.iter().any(|x| x.name == t.name) {
                prog.tables.push(t);
            }
        }
        for mut im in sub.impls {
            for m in &mut im.methods {
                m.is_test = false;
                m.is_bench = false;
                rewrite_block_fn_calls(&mut m.body, &local_fn_renames);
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

fn rewrite_block_fn_calls(blk: &mut Block, renames: &HashMap<String, String>) {
    for stmt in &mut blk.stmts {
        match stmt {
            Stmt::Let { value, .. } | Stmt::Expr(value) | Stmt::Assert { cond: value, .. } => {
                rewrite_expr_fn_calls(value, renames);
            }
            Stmt::Assign { value, .. } => rewrite_expr_fn_calls(value, renames),
            Stmt::If { cond, then_block, else_block, .. } => {
                rewrite_expr_fn_calls(cond, renames);
                rewrite_block_fn_calls(then_block, renames);
                if let Some(eb) = else_block {
                    rewrite_block_fn_calls(eb, renames);
                }
            }
            Stmt::While { cond, body, .. } => {
                rewrite_expr_fn_calls(cond, renames);
                rewrite_block_fn_calls(body, renames);
            }
            Stmt::ForRange { start, end, body, .. } => {
                rewrite_expr_fn_calls(start, renames);
                rewrite_expr_fn_calls(end, renames);
                rewrite_block_fn_calls(body, renames);
            }
            Stmt::GpuFor2D { r_start, r_end, c_start, c_end, body, .. } => {
                rewrite_expr_fn_calls(r_start, renames);
                rewrite_expr_fn_calls(r_end, renames);
                rewrite_expr_fn_calls(c_start, renames);
                rewrite_expr_fn_calls(c_end, renames);
                rewrite_block_fn_calls(body, renames);
            }
            Stmt::Return { value: Some(v), .. } => rewrite_expr_fn_calls(v, renames),
            Stmt::Become { callee, args, .. } => {
                if let Some(nn) = renames.get(callee) {
                    *callee = nn.clone();
                }
                for a in args {
                    rewrite_expr_fn_calls(&mut a.expr, renames);
                }
            }
            _ => {}
        }
    }
    if let Some(t) = &mut blk.tail_expr {
        rewrite_expr_fn_calls(t, renames);
    }
}

fn rewrite_expr_fn_calls(expr: &mut Expr, renames: &HashMap<String, String>) {
    match &mut expr.kind {
        ExprKind::Call { callee, args, .. } => {
            if let Some(nn) = renames.get(callee) {
                *callee = nn.clone();
            }
            for a in args {
                rewrite_expr_fn_calls(&mut a.expr, renames);
            }
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            rewrite_expr_fn_calls(lhs, renames);
            rewrite_expr_fn_calls(rhs, renames);
        }
        ExprKind::Unary { operand, .. } | ExprKind::Cast { expr: operand, .. } => {
            rewrite_expr_fn_calls(operand, renames);
        }
        ExprKind::MethodCall { receiver, args, .. } => {
            rewrite_expr_fn_calls(receiver, renames);
            for a in args {
                rewrite_expr_fn_calls(&mut a.expr, renames);
            }
        }
        ExprKind::StaticCall { args, .. } => {
            for a in args {
                rewrite_expr_fn_calls(&mut a.expr, renames);
            }
        }
        ExprKind::Field { base, .. } => rewrite_expr_fn_calls(base, renames),
        ExprKind::Index { base, index } => {
            rewrite_expr_fn_calls(base, renames);
            rewrite_expr_fn_calls(index, renames);
        }
        ExprKind::Index2D { base, row, col } => {
            rewrite_expr_fn_calls(base, renames);
            rewrite_expr_fn_calls(row, renames);
            rewrite_expr_fn_calls(col, renames);
        }
        ExprKind::Slice { base, start, end } => {
            rewrite_expr_fn_calls(base, renames);
            rewrite_expr_fn_calls(start, renames);
            rewrite_expr_fn_calls(end, renames);
        }
        ExprKind::Try(inner) => rewrite_expr_fn_calls(inner, renames),
        ExprKind::StrInterp { parts } => {
            for p in parts {
                if let InterpPart::Expr(e) = p {
                    rewrite_expr_fn_calls(e, renames);
                }
            }
        }
        ExprKind::StructLit { fields, .. } => {
            for (_, e) in fields {
                rewrite_expr_fn_calls(e, renames);
            }
        }
        ExprKind::IfExpr { cond, then_block, else_block } => {
            rewrite_expr_fn_calls(cond, renames);
            rewrite_block_fn_calls(then_block, renames);
            rewrite_block_fn_calls(else_block, renames);
        }
        ExprKind::Match { scrutinee, arms } => {
            rewrite_expr_fn_calls(scrutinee, renames);
            for arm in arms {
                rewrite_block_fn_calls(&mut arm.body, renames);
            }
        }
        ExprKind::ParReduce { init, start, end, body, .. } => {
            rewrite_expr_fn_calls(init, renames);
            rewrite_expr_fn_calls(start, renames);
            rewrite_expr_fn_calls(end, renames);
            rewrite_block_fn_calls(body, renames);
        }
        _ => {}
    }
}
