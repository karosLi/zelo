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

/// Loads a `.zl` entry file and also returns the canonical list of all transitively loaded
/// source files (entry + imported modules) for persistent build-cache content hashing.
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
    loaded_files.push(entry_canon);
    let base_dir = entry_path.parent().unwrap_or_else(|| Path::new("."));
    resolve_local_imports(&mut root, base_dir, &mut visited, &mut loaded_files)?;
    Ok((root, loaded_files))
}

fn resolve_local_imports(
    prog: &mut Program,
    base_dir: &Path,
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

        let Some(target_file) = find_module_file(base_dir, &rel_str) else {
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
        loaded_files.push(canon);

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

        let sub_dir = target_file.parent().unwrap_or(base_dir);
        if let Err(mut d) = resolve_local_imports(&mut sub, sub_dir, visited, loaded_files) {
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
