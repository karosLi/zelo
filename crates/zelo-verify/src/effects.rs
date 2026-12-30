use std::collections::{HashMap, HashSet};

use zelo_syntax::diag::{Diagnostic, FixEdit};
use zelo_syntax::hir::*;

#[derive(Clone, Copy)]
struct FnFixCtx {
    insert_pos: Option<usize>,
    has_with: bool,
}

fn make_cap_fix(fix_ctx: Option<FnFixCtx>, fn_name: &str, eff: &str) -> Option<FixEdit> {
    let ctx = fix_ctx?;
    let pos = ctx.insert_pos?;
    let replacement = if ctx.has_with {
        format!(", {}", eff)
    } else {
        format!(" with {}", eff)
    };
    Some(FixEdit {
        start: pos,
        end: pos,
        replacement,
        title: format!("add `{}` capability to `{}`", eff, fn_name),
    })
}

fn push_e0401_with_fix(
    errors: &mut Vec<Diagnostic>,
    msg: String,
    hint: String,
    span: zelo_syntax::diag::Span,
    fix_ctx: Option<FnFixCtx>,
    fn_name: &str,
    eff: &str,
    user_effects: &HashSet<String>,
) {
    let mut diag = Diagnostic::error("E0401", msg, span).with_hint(hint);
    if !user_effects.contains(eff) {
        if let Some(fx) = make_cap_fix(fix_ctx, fn_name, eff) {
            diag = diag.with_fix(fx);
        }
    }
    errors.push(diag);
}

/// Maps built-in effectful functions to their required capability.
pub fn builtin_effect(name: &str) -> Option<&'static str> {
    match name {
        "print" | "println" | "print_i64" | "println_i64" | "print_f64" | "println_f64"
        | "print_str" | "println_str" => Some("io"),
        "clock_ns" => Some("clock"),
        "arg_count" | "arg_i64" | "arg_str" => Some("env"),
        "fs_exists" | "fs_file_size" | "fs_read_str" | "fs_read_str_range" | "fs_read_u64_le"
        | "fs_read_bytes" | "fs_read_u8_slice" | "fs_read_u8_into" | "fs_read_f16_slice"
        | "fs_read_f32_slice" | "fs_read_f16_into" | "fs_read_f32_into"
        | "__rt_regex_grep_file_count" | "gguf_open" => Some("fs.Read"),
        "fs_write_str" | "fs_write_bytes" | "fs_write_f16_vec" | "fs_write_f32_vec" => Some("fs.Write"),
        "http_listen" | "http_local_port" | "http_accept" | "http_req_method" | "http_req_path"
        | "http_req_body" | "http_respond" | "http_sse_begin" | "http_sse_send"
        | "http_sse_end" | "http_close" => Some("net.Listen"),
        "http_post_local" => Some("net.Connect"),
        "__ptr_from_addr" | "__ptr_read" | "__ptr_write" => Some("ffi"),
        _ => None,
    }
}

/// Checks zero-ambient-authority algebraic capability propagation across all functions.
pub fn check_effects(prog: &HirProgram) -> Vec<Diagnostic> {
    let mut errors = Vec::new();
    let mut fn_effects: HashMap<String, HashSet<String>> = HashMap::new();

    for f in &prog.functions {
        let mut set: HashSet<String> = HashSet::new();
        for e in &f.effects {
            expand_effect(e, &mut set);
        }
        fn_effects.insert(f.name.clone(), set);
    }
    for ef in &prog.extern_fns {
        let mut set: HashSet<String> = HashSet::new();
        set.insert("ffi".to_string());
        fn_effects.insert(ef.name.clone(), set);

        // Enforce package-level capability sandbox ceiling (`E0402`) on `extern "C"` declarations too!
        if let Some(ref ceiling_raw) = ef.allowed_caps {
            let mut ceiling: HashSet<String> = HashSet::new();
            for c in ceiling_raw {
                expand_effect(c, &mut ceiling);
            }
            if !ceiling.contains("ffi") {
                let pkg_label = ef.package_origin.as_deref().unwrap_or("package");
                let allow_desc = if ceiling_raw.is_empty() {
                    "pure / none".to_string()
                } else {
                    ceiling_raw.join(", ")
                };
                errors.push(
                    Diagnostic::error(
                        "E0402",
                        format!(
                            "sandbox violation: `{}` declares `extern \"C\" fn {}` requiring capability `ffi`, denied by zelo.toml allowlist [{}]",
                            pkg_label, ef.name, allow_desc
                        ),
                        ef.span,
                    )
                    .with_hint(format!(
                        "grant `\"ffi\"` in zelo.toml `allow = [...]` for `{}` or remove `extern \"C\" fn {}`",
                        pkg_label, ef.name
                    )),
                );
            }
        }
    }

    // Top-level `const` initializers MUST be strictly pure (zero FFI, I/O, FS, net, env, or clock effects)!
    let pure_const_allowed: HashSet<String> = HashSet::new();
    for c in &prog.consts {
        check_expr_effects(
            &c.value,
            &format!("const {}", c.name),
            &pure_const_allowed,
            &fn_effects,
            None,
            &prog.user_effects,
            &mut errors,
        );
    }

    for f in &prog.functions {
        let allowed = fn_effects.get(&f.name).cloned().unwrap_or_default();
        let fix_ctx = Some(FnFixCtx {
            insert_pos: f.effect_insert_pos,
            has_with: !f.effects.is_empty(),
        });
        if f.name == "main" {
            for eff in &allowed {
                if prog.user_effects.contains(eff) {
                    errors.push(
                        Diagnostic::error(
                            "E0401",
                            format!(
                                "unhandled algebraic effect `{}` escapes `main`; wrap in `handle {{ ... }} with {} {{ ... }}`",
                                eff, eff
                            ),
                            f.span,
                        )
                        .with_hint(format!("handle `{}` inside `main` with `handle {{ ... }} with {} {{ ... }}`", eff, eff)),
                    );
                }
            }
        }
        // Enforce package-level capability sandbox ceiling from `zelo.toml` (`E0402`)!
        if let Some(ref ceiling_raw) = f.allowed_caps {
            let mut ceiling: HashSet<String> = HashSet::new();
            for c in ceiling_raw {
                expand_effect(c, &mut ceiling);
            }
            let pkg_label = f.package_origin.as_deref().unwrap_or("package");
            for eff in &allowed {
                if !ceiling.contains(eff) {
                    let allow_desc = if ceiling_raw.is_empty() {
                        "pure / none".to_string()
                    } else {
                        ceiling_raw.join(", ")
                    };
                    errors.push(
                        Diagnostic::error(
                            "E0402",
                            format!(
                                "sandbox violation: `{}` function `{}` requires capability `{}`, denied by zelo.toml allowlist [{}]",
                                pkg_label, f.name, eff, allow_desc
                            ),
                            f.span,
                        )
                        .with_hint(format!(
                            "grant `{}` in zelo.toml or remove `with {}` from `{}`",
                            eff, eff, f.name
                        )),
                    );
                }
            }
        }
        // Contracts (`requires` / `ensures`) MUST be strictly pure (zero I/O, FS, net, or clock side effects)
        // so dependencies can never bypass E0401/E0402 capability ceilings via contract expressions!
        let pure_empty: HashSet<String> = HashSet::new();
        for req in &f.requires {
            check_expr_effects(req, &f.name, &pure_empty, &fn_effects, None, &prog.user_effects, &mut errors);
        }
        for ens in &f.ensures {
            check_expr_effects(ens, &f.name, &pure_empty, &fn_effects, None, &prog.user_effects, &mut errors);
        }
        check_block_effects(&f.body, &f.name, &allowed, &fn_effects, fix_ctx, &prog.user_effects, &mut errors);
    }

    errors
}

fn expand_effect(e: &str, out: &mut HashSet<String>) {
    match e {
        "io.Stdout" | "io.Write" | "io" => {
            out.insert("io".to_string());
        }
        "time.Clock" | "clock" => {
            out.insert("clock".to_string());
        }
        "sys.Env" | "sys.Args" | "env" => {
            out.insert("env".to_string());
        }
        "fs" => {
            out.insert("fs.Read".to_string());
            out.insert("fs.Write".to_string());
        }
        "fs.Read" => {
            out.insert("fs.Read".to_string());
        }
        "fs.Write" => {
            out.insert("fs.Write".to_string());
        }
        "net" => {
            out.insert("net.Listen".to_string());
            out.insert("net.Connect".to_string());
        }
        "net.Listen" => {
            out.insert("net.Listen".to_string());
        }
        "net.Connect" => {
            out.insert("net.Connect".to_string());
        }
        "ffi" | "ffi.C" => {
            out.insert("ffi".to_string());
        }
        other => {
            out.insert(other.to_string());
        }
    }
}

fn check_block_effects(
    blk: &HirBlock,
    fn_name: &str,
    allowed: &HashSet<String>,
    fn_effects: &HashMap<String, HashSet<String>>,
    fix_ctx: Option<FnFixCtx>,
    user_effects: &HashSet<String>,
    errors: &mut Vec<Diagnostic>,
) {
    for stmt in &blk.stmts {
        match stmt {
            HirStmt::Let { value, .. } | HirStmt::Expr(value) | HirStmt::Assert { cond: value, .. } => {
                check_expr_effects(value, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
            }
            HirStmt::Assign { target, value, .. } => {
                check_lvalue_effects(target, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
                check_expr_effects(value, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
            }
            HirStmt::If { cond, then_block, else_block, .. } => {
                check_expr_effects(cond, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
                check_block_effects(then_block, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
                if let Some(eb) = else_block {
                    check_block_effects(eb, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
                }
            }
            HirStmt::While { cond, body, .. } => {
                check_expr_effects(cond, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
                check_block_effects(body, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
            }
            HirStmt::ForRange { start, end, exec, body, .. } => {
                check_expr_effects(start, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
                check_expr_effects(end, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
                if matches!(exec, zelo_syntax::ast::ExecSpace::Gpu) {
                    // GPU kernels must be pure (zero host IO/FS/clock effects!)
                    let empty = HashSet::new();
                    check_block_effects(body, fn_name, &empty, fn_effects, None, user_effects, errors);
                } else {
                    check_block_effects(body, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
                }
            }
            HirStmt::GpuFor2D { r_start, r_end, c_start, c_end, body, .. } => {
                check_expr_effects(r_start, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
                check_expr_effects(r_end, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
                check_expr_effects(c_start, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
                check_expr_effects(c_end, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
                let empty = HashSet::new();
                check_block_effects(body, fn_name, &empty, fn_effects, None, user_effects, errors);
            }
            HirStmt::Return { value, .. } => {
                if let Some(v) = value {
                    check_expr_effects(v, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
                }
            }
            HirStmt::Become { callee, args, span } => {
                for (_, a) in args {
                    check_expr_effects(a, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
                }
                if let Some(eff_name) = callee.strip_prefix("__eff_perform__").and_then(|s| s.split("__").next()) {
                    if !allowed.contains(eff_name) {
                        push_e0401_with_fix(
                            errors,
                            format!(
                                "function `{}` performs `{}` without declaring `with {}` or enclosing `handle ... with {}`",
                                fn_name, eff_name, eff_name, eff_name
                            ),
                            format!("add `with {}` to `{}` or handle it with `handle {{ ... }} with {} {{ ... }}`", eff_name, fn_name, eff_name),
                            *span,
                            fix_ctx,
                            fn_name,
                            eff_name,
                            user_effects,
                        );
                    }
                }
                if let Some(req_eff) = builtin_effect(callee) {
                    if !allowed.contains(req_eff) {
                        push_e0401_with_fix(
                            errors,
                            format!(
                                "function `{}` tail-calls `{}` which requires capability `{}`, not declared in `with` clause",
                                fn_name, callee, req_eff
                            ),
                            format!("add `with {}` to `{}`", req_eff, fn_name),
                            *span,
                            fix_ctx,
                            fn_name,
                            req_eff,
                            user_effects,
                        );
                    }
                }
                if let Some(callee_effs) = fn_effects.get(callee) {
                    for eff in callee_effs {
                        if !allowed.contains(eff) {
                            push_e0401_with_fix(
                                errors,
                                format!(
                                    "function `{}` tail-calls `{}` which requires capability `{}`, not declared in `with` clause",
                                    fn_name, callee, eff
                                ),
                                format!("add `with {}` to `{}`", eff, fn_name),
                                *span,
                                fix_ctx,
                                fn_name,
                                eff,
                                user_effects,
                            );
                        }
                    }
                }
            }
            HirStmt::SharedTile { .. } | HirStmt::Break(_) | HirStmt::Continue(_) => {}
        }
    }
    if let Some(t) = &blk.tail_expr {
        check_expr_effects(t, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
    }
}

fn check_lvalue_effects(
    lv: &HirLValue,
    fn_name: &str,
    allowed: &HashSet<String>,
    fn_effects: &HashMap<String, HashSet<String>>,
    fix_ctx: Option<FnFixCtx>,
    user_effects: &HashSet<String>,
    errors: &mut Vec<Diagnostic>,
) {
    match lv {
        HirLValue::Var { .. } => {}
        HirLValue::Field { base, .. } => check_lvalue_effects(base, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors),
        HirLValue::TableColIndex { index, .. } => check_expr_effects(index, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors),
        HirLValue::VecIndex { base, index, .. } => {
            check_lvalue_effects(base, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
            check_expr_effects(index, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
        }
        HirLValue::SharedIndex { row, col, .. } => {
            check_expr_effects(row, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
            if let Some(c) = col {
                check_expr_effects(c, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
            }
        }
    }
}

fn check_expr_effects(
    expr: &HirExpr,
    fn_name: &str,
    allowed: &HashSet<String>,
    fn_effects: &HashMap<String, HashSet<String>>,
    fix_ctx: Option<FnFixCtx>,
    user_effects: &HashSet<String>,
    errors: &mut Vec<Diagnostic>,
) {
    match &expr.kind {
        HirExprKind::IntLit(_)
        | HirExprKind::FloatLit(_)
        | HirExprKind::BoolLit(_)
        | HirExprKind::StrLit(_)
        | HirExprKind::Var(_) => {}
        HirExprKind::Binary { lhs, rhs, .. } => {
            check_expr_effects(lhs, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
            check_expr_effects(rhs, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
        }
        HirExprKind::Unary { operand, .. } | HirExprKind::Cast { expr: operand, .. } => {
            check_expr_effects(operand, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
        }
        HirExprKind::Call { callee, args } => {
            for (_, a) in args {
                check_expr_effects(a, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
            }
            if let Some(eff_name) = callee.strip_prefix("__eff_perform__").and_then(|s| s.split("__").next()) {
                if !allowed.contains(eff_name) {
                    push_e0401_with_fix(
                        errors,
                        format!(
                            "function `{}` performs `{}` without declaring `with {}` or enclosing `handle ... with {}`",
                            fn_name, eff_name, eff_name, eff_name
                        ),
                        format!("add `with {}` to `{}` or handle it with `handle {{ ... }} with {} {{ ... }}`", eff_name, fn_name, eff_name),
                        expr.span,
                        fix_ctx,
                        fn_name,
                        eff_name,
                        user_effects,
                    );
                }
            } else if let Some(req) = builtin_effect(callee) {
                if !allowed.contains(req) {
                    push_e0401_with_fix(
                        errors,
                        format!(
                            "pure function `{}` calls `{}` which requires capability `{}`",
                            fn_name, callee, req
                        ),
                        format!("declare `fn {}(...) with {}`", fn_name, req),
                        expr.span,
                        fix_ctx,
                        fn_name,
                        req,
                        user_effects,
                    );
                }
            } else if let Some(callee_effs) = fn_effects.get(callee) {
                for eff in callee_effs {
                    if !allowed.contains(eff) {
                        push_e0401_with_fix(
                            errors,
                            format!(
                                "function `{}` calls `{}` which requires capability `{}`",
                                fn_name, callee, eff
                            ),
                            format!("propagate `with {}` on `{}`", eff, fn_name),
                            expr.span,
                            fix_ctx,
                            fn_name,
                            eff,
                            user_effects,
                        );
                    }
                }
            }
        }
        HirExprKind::StructLit { fields, .. } => {
            for (_, e) in fields {
                check_expr_effects(e, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
            }
        }
        HirExprKind::Field { base, .. } | HirExprKind::VecLen { vec: base } | HirExprKind::TableLen { table: base, .. } => {
            check_expr_effects(base, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
        }
        HirExprKind::VecNew { capacity, .. } => {
            if let Some(c) = capacity {
                check_expr_effects(c, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
            }
        }
        HirExprKind::TableNew { capacity, .. } => {
            check_expr_effects(capacity, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
        }
        HirExprKind::VecPush { vec, value } | HirExprKind::VecIndex { vec, index: value } => {
            check_expr_effects(vec, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
            check_expr_effects(value, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
        }
        HirExprKind::TablePush { table, values, .. } => {
            check_expr_effects(table, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
            for v in values {
                check_expr_effects(v, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
            }
        }
        HirExprKind::TableColIndex { table, index, .. } => {
            check_expr_effects(table, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
            check_expr_effects(index, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
        }
        HirExprKind::SharedIndex { row, col, .. } => {
            check_expr_effects(row, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
            if let Some(c) = col {
                check_expr_effects(c, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
            }
        }
        HirExprKind::EnumLit { payload, .. } => {
            for p in payload {
                check_expr_effects(p, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
            }
        }
        HirExprKind::Match { scrutinee, arms } => {
            check_expr_effects(scrutinee, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
            for arm in arms {
                check_block_effects(&arm.body, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
            }
        }
        HirExprKind::StrLen { str_expr } => {
            check_expr_effects(str_expr, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
        }
        HirExprKind::StrSlice { base, start, end }
        | HirExprKind::VecSlice { base, start, end } => {
            check_expr_effects(base, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
            check_expr_effects(start, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
            check_expr_effects(end, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
        }
        HirExprKind::StrInterp { parts } => {
            for p in parts {
                if let HirInterpPart::Expr(e) = p {
                    check_expr_effects(e, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
                }
            }
        }
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            check_expr_effects(cond, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
            check_block_effects(then_block, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
            check_block_effects(else_block, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
        }
        HirExprKind::ParReduce { init, start, end, body, .. } => {
            check_expr_effects(init, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
            check_expr_effects(start, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
            check_expr_effects(end, fn_name, allowed, fn_effects, fix_ctx, user_effects, errors);
            // Parallel reduce bodies must be pure (data-race free!)
            let empty = HashSet::new();
            check_block_effects(body, fn_name, &empty, fn_effects, None, user_effects, errors);
        }
    }
}
