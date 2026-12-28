use std::collections::{HashMap, HashSet};

use zelo_syntax::ast::ParamMode;
use zelo_syntax::diag::{Diagnostic, Span};
use zelo_syntax::hir::*;

#[derive(Debug, Clone)]
struct BindingState {
    mutable: bool,
    moved: bool,
    moved_at: Option<Span>,
}

/// Checks immutability (`let` vs `var`), affine ownership (`take` / use-after-move),
/// and disjoint split-borrow aliasing (`swap(mut a, mut a)` rejected; `swap(mut p.x, mut p.y)` allowed).
pub fn check_ownership(prog: &HirProgram) -> Vec<Diagnostic> {
    let mut errors = Vec::new();
    let const_names: HashSet<String> = prog.consts.iter().map(|c| c.name.clone()).collect();

    for f in &prog.functions {
        let mut env: HashMap<String, BindingState> = HashMap::new();
        for c in &const_names {
            env.insert(
                c.clone(),
                BindingState {
                    mutable: false,
                    moved: false,
                    moved_at: None,
                },
            );
        }
        for p in &f.params {
            env.insert(
                p.name.clone(),
                BindingState {
                    mutable: matches!(p.mode, ParamMode::Mut | ParamMode::Take),
                    moved: false,
                    moved_at: None,
                },
            );
        }
        check_block(&f.body, &mut env, &mut errors);
    }

    errors
}

fn check_block(blk: &HirBlock, env: &mut HashMap<String, BindingState>, errors: &mut Vec<Diagnostic>) {
    let mut local_added = Vec::new();
    for stmt in &blk.stmts {
        match stmt {
            HirStmt::Let { name, mutable, value, .. } => {
                check_expr(value, env, errors);
                if !env.contains_key(name) {
                    local_added.push(name.clone());
                }
                env.insert(
                    name.clone(),
                    BindingState {
                        mutable: *mutable,
                        moved: false,
                        moved_at: None,
                    },
                );
            }
            HirStmt::Assign { target, value, span, .. } => {
                check_expr(value, env, errors);
                check_lvalue_mut(target, *span, env, errors);
            }
            HirStmt::If { cond, then_block, else_block, .. } => {
                check_expr(cond, env, errors);
                let mut then_env = env.clone();
                check_block(then_block, &mut then_env, errors);
                if let Some(eb) = else_block {
                    let mut else_env = env.clone();
                    check_block(eb, &mut else_env, errors);
                    // Variable is moved if moved on either branch (conservative affine safety)
                    for (k, st) in env.iter_mut() {
                        if then_env.get(k).is_some_and(|s| s.moved) || else_env.get(k).is_some_and(|s| s.moved) {
                            st.moved = true;
                        }
                    }
                } else {
                    for (k, st) in env.iter_mut() {
                        if then_env.get(k).is_some_and(|s| s.moved) {
                            st.moved = true;
                        }
                    }
                }
            }
            HirStmt::While { cond, body, .. } => {
                check_expr(cond, env, errors);
                let mut body_env = env.clone();
                check_block(body, &mut body_env, errors);
            }
            HirStmt::ForRange { var, start, end, body, .. } => {
                check_expr(start, env, errors);
                check_expr(end, env, errors);
                let mut body_env = env.clone();
                body_env.insert(
                    var.clone(),
                    BindingState {
                        mutable: false,
                        moved: false,
                        moved_at: None,
                    },
                );
                check_block(body, &mut body_env, errors);
            }
            HirStmt::GpuFor2D { row_var, col_var, r_start, r_end, c_start, c_end, body, .. } => {
                check_expr(r_start, env, errors);
                check_expr(r_end, env, errors);
                check_expr(c_start, env, errors);
                check_expr(c_end, env, errors);
                let mut body_env = env.clone();
                body_env.insert(row_var.clone(), BindingState { mutable: false, moved: false, moved_at: None });
                body_env.insert(col_var.clone(), BindingState { mutable: false, moved: false, moved_at: None });
                check_block(body, &mut body_env, errors);
            }
            HirStmt::Return { value, .. } => {
                if let Some(v) = value {
                    check_expr(v, env, errors);
                }
            }
            HirStmt::Become { args, .. } => {
                check_call_args(args, env, errors);
            }
            HirStmt::Assert { cond, .. } | HirStmt::Expr(cond) => {
                check_expr(cond, env, errors);
            }
            HirStmt::SharedTile { name, .. } => {
                if !env.contains_key(name) {
                    local_added.push(name.clone());
                }
                env.insert(
                    name.clone(),
                    BindingState {
                        mutable: true,
                        moved: false,
                        moved_at: None,
                    },
                );
            }
            HirStmt::Break(_) | HirStmt::Continue(_) => {}
        }
    }
    if let Some(t) = &blk.tail_expr {
        check_expr(t, env, errors);
    }
    for name in local_added {
        env.remove(&name);
    }
}

fn check_lvalue_mut(
    lv: &HirLValue,
    span: Span,
    env: &mut HashMap<String, BindingState>,
    errors: &mut Vec<Diagnostic>,
) {
    match lv {
        HirLValue::Var { name, .. } => {
            if let Some(st) = env.get(name) {
                if st.moved {
                    errors.push(Diagnostic::error(
                        "E0301",
                        format!("use of moved variable `{}`", name),
                        span,
                    ));
                } else if !st.mutable {
                    errors.push(
                        Diagnostic::error(
                            "E0302",
                            format!("cannot mutate immutable binding `{}`", name),
                            span,
                        )
                        .with_hint(format!("declare with `var {} = ...` or `mut {}`", name, name)),
                    );
                }
            }
        }
        HirLValue::Field { base, .. } => check_lvalue_mut(base, span, env, errors),
        HirLValue::TableColIndex { table_var, index, .. } => {
            check_expr(index, env, errors);
            if let Some(st) = env.get(table_var) {
                if !st.mutable {
                    errors.push(Diagnostic::error(
                        "E0302",
                        format!("cannot mutate table `{}` through immutable binding", table_var),
                        span,
                    ));
                }
            }
        }
        HirLValue::VecIndex { base, index, .. } => {
            check_expr(index, env, errors);
            check_lvalue_mut(base, span, env, errors);
        }
        HirLValue::SharedIndex { row, col, .. } => {
            check_expr(row, env, errors);
            if let Some(c) = col {
                check_expr(c, env, errors);
            }
        }
    }
}

fn check_expr(expr: &HirExpr, env: &mut HashMap<String, BindingState>, errors: &mut Vec<Diagnostic>) {
    match &expr.kind {
        HirExprKind::IntLit(_) | HirExprKind::FloatLit(_) | HirExprKind::BoolLit(_) | HirExprKind::StrLit(_) => {}
        HirExprKind::Var(name) => {
            if let Some(st) = env.get(name) {
                if st.moved {
                    errors.push(Diagnostic::error(
                        "E0301",
                        format!("use of moved value `{}`", name),
                        expr.span,
                    ));
                }
            }
        }
        HirExprKind::Binary { lhs, rhs, .. } => {
            check_expr(lhs, env, errors);
            check_expr(rhs, env, errors);
        }
        HirExprKind::Unary { operand, .. } | HirExprKind::Cast { expr: operand, .. } => {
            check_expr(operand, env, errors);
        }
        HirExprKind::Call { args, .. } => {
            check_call_args(args, env, errors);
        }
        HirExprKind::StructLit { fields, .. } => {
            for (_, f) in fields {
                check_expr(f, env, errors);
            }
        }
        HirExprKind::Field { base, .. }
        | HirExprKind::VecLen { vec: base }
        | HirExprKind::TableLen { table: base, .. } => {
            check_expr(base, env, errors);
        }
        HirExprKind::VecNew { capacity, .. } => {
            if let Some(c) = capacity {
                check_expr(c, env, errors);
            }
        }
        HirExprKind::TableNew { capacity, .. } => check_expr(capacity, env, errors),
        HirExprKind::VecPush { vec, value } => {
            if let HirExprKind::Var(name) = &vec.kind {
                if let Some(st) = env.get(name) {
                    if !st.mutable {
                        errors.push(Diagnostic::error(
                            "E0302",
                            format!("cannot call `.push` on immutable Vec `{}`", name),
                            expr.span,
                        ));
                    }
                }
            }
            check_expr(vec, env, errors);
            check_expr(value, env, errors);
        }
        HirExprKind::VecIndex { vec, index } => {
            check_expr(vec, env, errors);
            check_expr(index, env, errors);
        }
        HirExprKind::TablePush { table, values, .. } => {
            if let HirExprKind::Var(name) = &table.kind {
                if let Some(st) = env.get(name) {
                    if !st.mutable {
                        errors.push(Diagnostic::error(
                            "E0302",
                            format!("cannot call `.push` on immutable table `{}`", name),
                            expr.span,
                        ));
                    }
                }
            }
            check_expr(table, env, errors);
            for v in values {
                check_expr(v, env, errors);
            }
        }
        HirExprKind::TableColIndex { table, index, .. } => {
            check_expr(table, env, errors);
            check_expr(index, env, errors);
        }
        HirExprKind::SharedIndex { row, col, .. } => {
            check_expr(row, env, errors);
            if let Some(c) = col {
                check_expr(c, env, errors);
            }
        }
        HirExprKind::EnumLit { payload, .. } => {
            for p in payload {
                check_expr(p, env, errors);
            }
        }
        HirExprKind::Match { scrutinee, arms } => {
            check_expr(scrutinee, env, errors);
            for arm in arms {
                let mut ae = env.clone();
                if let HirPattern::Variant { bindings, .. } = &arm.pattern {
                    for (bname, _) in bindings {
                        if bname != "_" {
                            ae.insert(
                                bname.clone(),
                                BindingState {
                                    mutable: false,
                                    moved: false,
                                    moved_at: None,
                                },
                            );
                        }
                    }
                }
                check_block(&arm.body, &mut ae, errors);
            }
        }
        HirExprKind::StrLen { str_expr } => {
            check_expr(str_expr, env, errors);
        }
        HirExprKind::StrSlice { base, start, end } => {
            check_expr(base, env, errors);
            check_expr(start, env, errors);
            check_expr(end, env, errors);
        }
        HirExprKind::StrInterp { parts } => {
            for p in parts {
                if let HirInterpPart::Expr(e) = p {
                    check_expr(e, env, errors);
                }
            }
        }
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            check_expr(cond, env, errors);
            let mut te = env.clone();
            let mut ee = env.clone();
            check_block(then_block, &mut te, errors);
            check_block(else_block, &mut ee, errors);
        }
        HirExprKind::ParReduce { init, start, end, var, body, .. } => {
            check_expr(init, env, errors);
            check_expr(start, env, errors);
            check_expr(end, env, errors);
            let mut be = env.clone();
            be.insert(
                var.clone(),
                BindingState {
                    mutable: false,
                    moved: false,
                    moved_at: None,
                },
            );
            check_block(body, &mut be, errors);
        }
    }
}

fn place_path(expr: &HirExpr) -> Option<String> {
    match &expr.kind {
        HirExprKind::Var(n) => Some(n.clone()),
        HirExprKind::Field { base, field, .. } => Some(format!("{}.{}", place_path(base)?, field)),
        _ => None,
    }
}

fn places_overlap(a: &str, b: &str) -> bool {
    a == b || a.starts_with(&format!("{}.", b)) || b.starts_with(&format!("{}.", a))
}

fn check_call_args(args: &[(ParamMode, HirExpr)], env: &mut HashMap<String, BindingState>, errors: &mut Vec<Diagnostic>) {
    let mut active_mut_places: Vec<(String, Span)> = Vec::new();
    let mut active_read_places: Vec<(String, Span)> = Vec::new();

    for (mode, arg) in args {
        check_expr(arg, env, errors);
        if let Some(path) = place_path(arg) {
            match mode {
                ParamMode::Mut => {
                    let root = path.split('.').next().unwrap_or(&path);
                    if let Some(st) = env.get(root) {
                        if !st.mutable {
                            errors.push(Diagnostic::error(
                                "E0302",
                                format!("cannot mutably borrow immutable binding `{}`", root),
                                arg.span,
                            ));
                        }
                    }
                    for (prev, _) in &active_mut_places {
                        if places_overlap(prev, &path) {
                            errors.push(Diagnostic::error(
                                "E0303",
                                format!(
                                    "conflicting exclusive mutable borrow of `{}` (overlaps `{}`)",
                                    path, prev
                                ),
                                arg.span,
                            ));
                        }
                    }
                    for (prev, _) in &active_read_places {
                        if places_overlap(prev, &path) {
                            errors.push(Diagnostic::error(
                                "E0303",
                                format!(
                                    "cannot mutably borrow `{}` while `{}` is borrowed for reading",
                                    path, prev
                                ),
                                arg.span,
                            ));
                        }
                    }
                    active_mut_places.push((path, arg.span));
                }
                ParamMode::Read | ParamMode::Ref => {
                    for (prev, _) in &active_mut_places {
                        if places_overlap(prev, &path) {
                            errors.push(Diagnostic::error(
                                "E0303",
                                format!(
                                    "cannot borrow `{}` while `{}` is mutably borrowed",
                                    path, prev
                                ),
                                arg.span,
                            ));
                        }
                    }
                    active_read_places.push((path, arg.span));
                }
                ParamMode::Take => {
                    if let HirExprKind::Var(name) = &arg.kind {
                        if let Some(st) = env.get_mut(name) {
                            st.moved = true;
                            st.moved_at = Some(arg.span);
                        }
                    }
                }
            }
        }
    }
}
