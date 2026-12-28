use std::collections::{HashMap, HashSet};

use zelo_syntax::ast::{BinOp, ExecSpace, ParamMode};
use zelo_syntax::diag::{Diagnostic, Span};
use zelo_syntax::hir::*;

#[derive(Debug, Clone)]
struct BindingState {
    mutable: bool,
    moved: bool,
    moved_at: Option<Span>,
}

/// Active parallel loop context for static data-race prevention (`E0304`).
#[derive(Debug, Clone)]
struct ParContext {
    par_var: String,
    par_locals: HashSet<String>,
    /// Tracks `container_key -> canonical index expression` for writes to outer containers.
    outer_writes: HashMap<String, String>,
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
        check_block(&f.body, &mut env, None, &mut errors);
    }

    errors
}

fn check_block(
    blk: &HirBlock,
    env: &mut HashMap<String, BindingState>,
    mut par_ctx: Option<&mut ParContext>,
    errors: &mut Vec<Diagnostic>,
) {
    let mut local_added = Vec::new();
    let mut par_local_added = Vec::new();
    for stmt in &blk.stmts {
        match stmt {
            HirStmt::Let { name, mutable, value, .. } => {
                check_expr(value, env, par_ctx.as_deref_mut(), errors);
                if !env.contains_key(name) {
                    local_added.push(name.clone());
                }
                if let Some(ref mut pc) = par_ctx {
                    if pc.par_locals.insert(name.clone()) {
                        par_local_added.push(name.clone());
                    }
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
                check_expr(value, env, par_ctx.as_deref_mut(), errors);
                check_lvalue_mut(target, *span, env, par_ctx.as_deref_mut(), errors);
            }
            HirStmt::If { cond, then_block, else_block, .. } => {
                check_expr(cond, env, par_ctx.as_deref_mut(), errors);
                let mut then_env = env.clone();
                check_block(then_block, &mut then_env, par_ctx.as_deref_mut(), errors);
                if let Some(eb) = else_block {
                    let mut else_env = env.clone();
                    check_block(eb, &mut else_env, par_ctx.as_deref_mut(), errors);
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
            HirStmt::While { cond, body, span } => {
                check_expr(cond, env, par_ctx.as_deref_mut(), errors);
                let mut body_env = env.clone();
                check_block(body, &mut body_env, par_ctx.as_deref_mut(), errors);
                // Moving an outer binding inside a loop body causes use-after-move on next iteration!
                for (k, orig) in env.iter() {
                    if !orig.moved {
                        if let Some(after) = body_env.get(k) {
                            if after.moved {
                                errors.push(Diagnostic::error(
                                    "E0301",
                                    format!("value `{}` moved inside loop body (use-after-move on subsequent iteration)", k),
                                    after.moved_at.unwrap_or(*span),
                                ));
                            }
                        }
                    }
                }
            }
            HirStmt::ForRange { var, start, end, exec, body, span, .. } => {
                check_expr(start, env, par_ctx.as_deref_mut(), errors);
                check_expr(end, env, par_ctx.as_deref_mut(), errors);
                let mut body_env = env.clone();
                body_env.insert(
                    var.clone(),
                    BindingState {
                        mutable: false,
                        moved: false,
                        moved_at: None,
                    },
                );
                if matches!(exec, ExecSpace::Par) {
                    let mut inner_pc = ParContext {
                        par_var: var.clone(),
                        par_locals: HashSet::from([var.clone()]),
                        outer_writes: HashMap::new(),
                    };
                    check_block(body, &mut body_env, Some(&mut inner_pc), errors);
                } else {
                    if let Some(ref mut pc) = par_ctx {
                        let inserted = pc.par_locals.insert(var.clone());
                        check_block(body, &mut body_env, Some(pc), errors);
                        if inserted {
                            pc.par_locals.remove(var);
                        }
                    } else {
                        check_block(body, &mut body_env, None, errors);
                    }
                }
                for (k, orig) in env.iter() {
                    if !orig.moved {
                        if let Some(after) = body_env.get(k) {
                            if after.moved {
                                errors.push(Diagnostic::error(
                                    "E0301",
                                    format!("value `{}` moved inside loop body (use-after-move on subsequent iteration)", k),
                                    after.moved_at.unwrap_or(*span),
                                ));
                            }
                        }
                    }
                }
            }
            HirStmt::GpuFor2D { row_var, col_var, r_start, r_end, c_start, c_end, body, .. } => {
                check_expr(r_start, env, par_ctx.as_deref_mut(), errors);
                check_expr(r_end, env, par_ctx.as_deref_mut(), errors);
                check_expr(c_start, env, par_ctx.as_deref_mut(), errors);
                check_expr(c_end, env, par_ctx.as_deref_mut(), errors);
                let mut body_env = env.clone();
                body_env.insert(row_var.clone(), BindingState { mutable: false, moved: false, moved_at: None });
                body_env.insert(col_var.clone(), BindingState { mutable: false, moved: false, moved_at: None });
                check_block(body, &mut body_env, par_ctx.as_deref_mut(), errors);
            }
            HirStmt::Return { value, .. } => {
                if let Some(v) = value {
                    check_expr(v, env, par_ctx.as_deref_mut(), errors);
                }
            }
            HirStmt::Become { args, .. } => {
                check_call_args(args, env, par_ctx.as_deref_mut(), errors);
            }
            HirStmt::Assert { cond, .. } | HirStmt::Expr(cond) => {
                check_expr(cond, env, par_ctx.as_deref_mut(), errors);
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
        check_expr(t, env, par_ctx.as_deref_mut(), errors);
    }
    if let Some(ref mut pc) = par_ctx {
        for name in par_local_added {
            pc.par_locals.remove(&name);
        }
    }
    for name in local_added {
        env.remove(&name);
    }
}

fn check_lvalue_mut(
    lv: &HirLValue,
    span: Span,
    env: &mut HashMap<String, BindingState>,
    mut par_ctx: Option<&mut ParContext>,
    errors: &mut Vec<Diagnostic>,
) {
    match lv {
        HirLValue::Var { name, .. } => {
            if let Some(ref pc) = par_ctx {
                if !pc.par_locals.contains(name) {
                    errors.push(
                        Diagnostic::error(
                            "E0304",
                            format!(
                                "data race in `par` loop: cannot mutate outer variable `{}` across parallel iterations",
                                name
                            ),
                            span,
                        )
                        .with_hint("use `par reduce(...)` for parallel reductions or declare a loop-local `var`"),
                    );
                }
            }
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
        HirLValue::Field { base, .. } => check_lvalue_mut(base, span, env, par_ctx, errors),
        HirLValue::TableColIndex { table_var, col_idx, index, .. } => {
            check_expr(index, env, par_ctx.as_deref_mut(), errors);
            if let Some(ref mut pc) = par_ctx {
                if !pc.par_locals.contains(table_var) {
                    check_par_container_write(
                        &format!("table:{}:{}", table_var, col_idx),
                        table_var,
                        index,
                        span,
                        pc,
                        errors,
                    );
                }
            }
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
            check_expr(index, env, par_ctx.as_deref_mut(), errors);
            if let HirLValue::Var { name, .. } = base.as_ref() {
                if let Some(ref mut pc) = par_ctx {
                    if !pc.par_locals.contains(name) {
                        check_par_container_write(
                            &format!("vec:{}", name),
                            name,
                            index,
                            span,
                            pc,
                            errors,
                        );
                        // Still verify mutability/moved without triggering outer-scalar E0304!
                        if let Some(st) = env.get(name) {
                            if st.moved {
                                errors.push(Diagnostic::error("E0301", format!("use of moved variable `{}`", name), span));
                            } else if !st.mutable {
                                errors.push(Diagnostic::error("E0302", format!("cannot mutate immutable binding `{}`", name), span));
                            }
                        }
                        return;
                    }
                }
            }
            check_lvalue_mut(base, span, env, par_ctx, errors);
        }
        HirLValue::SharedIndex { row, col, .. } => {
            check_expr(row, env, par_ctx.as_deref_mut(), errors);
            if let Some(c) = col {
                check_expr(c, env, par_ctx.as_deref_mut(), errors);
            }
        }
    }
}

fn check_par_container_write(
    container_key: &str,
    container_name: &str,
    index: &HirExpr,
    span: Span,
    pc: &mut ParContext,
    errors: &mut Vec<Diagnostic>,
) {
    if !expr_depends_on_var(index, &pc.par_var) {
        errors.push(
            Diagnostic::error(
                "E0304",
                format!(
                    "data race in `par` loop: write to outer container `{}` does not index by parallel loop variable `{}`",
                    container_name, pc.par_var
                ),
                span,
            )
            .with_hint(format!("index disjoint elements per iteration using `{}` (e.g. `{}[{}] = ...`)", pc.par_var, container_name, pc.par_var)),
        );
        return;
    }
    let canon = canonical_index_expr(index);
    if let Some(prev) = pc.outer_writes.get(container_key) {
        if prev != &canon {
            errors.push(
                Diagnostic::error(
                    "E0304",
                    format!(
                        "data race in `par` loop: conflicting parallel write indices `{}` and `{}` on outer container `{}`",
                        prev, canon, container_name
                    ),
                    span,
                )
                .with_hint("each parallel iteration may only write a single disjoint index per outer container/column"),
            );
        }
    } else {
        pc.outer_writes.insert(container_key.to_string(), canon);
    }
}

fn expr_depends_on_var(expr: &HirExpr, var: &str) -> bool {
    match &expr.kind {
        HirExprKind::Var(n) => n == var,
        HirExprKind::Binary { op, lhs, rhs } => match op {
            BinOp::Add | BinOp::Sub | BinOp::Mul => {
                expr_depends_on_var(lhs, var) || expr_depends_on_var(rhs, var)
            }
            _ => false,
        },
        HirExprKind::Cast { expr: inner, .. } => expr_depends_on_var(inner, var),
        _ => false,
    }
}

fn canonical_index_expr(expr: &HirExpr) -> String {
    match &expr.kind {
        HirExprKind::IntLit(v) => v.to_string(),
        HirExprKind::Var(n) => n.clone(),
        HirExprKind::Binary { op, lhs, rhs } => {
            format!("({}{:?}{})", canonical_index_expr(lhs), op, canonical_index_expr(rhs))
        }
        HirExprKind::Cast { expr: inner, .. } => canonical_index_expr(inner),
        _ => format!("{:?}", expr.span.start),
    }
}

fn check_expr(
    expr: &HirExpr,
    env: &mut HashMap<String, BindingState>,
    mut par_ctx: Option<&mut ParContext>,
    errors: &mut Vec<Diagnostic>,
) {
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
            check_expr(lhs, env, par_ctx.as_deref_mut(), errors);
            check_expr(rhs, env, par_ctx.as_deref_mut(), errors);
        }
        HirExprKind::Unary { operand, .. } | HirExprKind::Cast { expr: operand, .. } => {
            check_expr(operand, env, par_ctx.as_deref_mut(), errors);
        }
        HirExprKind::Call { callee, args } => {
            if matches!(callee.as_str(), "__map_insert" | "__map_remove") {
                if let Some((_, first)) = args.first() {
                    if let HirExprKind::Var(mname) = &first.kind {
                        if let Some(ref pc) = par_ctx {
                            if !pc.par_locals.contains(mname) {
                                errors.push(Diagnostic::error(
                                    "E0304",
                                    format!("data race in `par` loop: cannot mutate outer Map `{}` concurrently", mname),
                                    expr.span,
                                ));
                            }
                        }
                    }
                }
            }
            check_call_args(args, env, par_ctx.as_deref_mut(), errors);
        }
        HirExprKind::StructLit { fields, .. } => {
            for (_, f) in fields {
                check_expr(f, env, par_ctx.as_deref_mut(), errors);
            }
        }
        HirExprKind::Field { base, .. }
        | HirExprKind::VecLen { vec: base }
        | HirExprKind::TableLen { table: base, .. } => {
            check_expr(base, env, par_ctx.as_deref_mut(), errors);
        }
        HirExprKind::VecNew { capacity, .. } => {
            if let Some(c) = capacity {
                check_expr(c, env, par_ctx.as_deref_mut(), errors);
            }
        }
        HirExprKind::TableNew { capacity, .. } => check_expr(capacity, env, par_ctx.as_deref_mut(), errors),
        HirExprKind::VecPush { vec, value } => {
            if let HirExprKind::Var(name) = &vec.kind {
                if let Some(ref pc) = par_ctx {
                    if !pc.par_locals.contains(name) {
                        errors.push(Diagnostic::error(
                            "E0304",
                            format!("data race in `par` loop: cannot call `.push` on outer Vec `{}`", name),
                            expr.span,
                        ));
                    }
                }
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
            check_expr(vec, env, par_ctx.as_deref_mut(), errors);
            check_expr(value, env, par_ctx.as_deref_mut(), errors);
        }
        HirExprKind::VecIndex { vec, index } => {
            check_expr(vec, env, par_ctx.as_deref_mut(), errors);
            check_expr(index, env, par_ctx.as_deref_mut(), errors);
        }
        HirExprKind::TablePush { table, values, .. } => {
            if let HirExprKind::Var(name) = &table.kind {
                if let Some(ref pc) = par_ctx {
                    if !pc.par_locals.contains(name) {
                        errors.push(Diagnostic::error(
                            "E0304",
                            format!("data race in `par` loop: cannot call `.push` on outer table `{}`", name),
                            expr.span,
                        ));
                    }
                }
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
            check_expr(table, env, par_ctx.as_deref_mut(), errors);
            for v in values {
                check_expr(v, env, par_ctx.as_deref_mut(), errors);
            }
        }
        HirExprKind::TableColIndex { table, index, .. } => {
            check_expr(table, env, par_ctx.as_deref_mut(), errors);
            check_expr(index, env, par_ctx.as_deref_mut(), errors);
        }
        HirExprKind::SharedIndex { row, col, .. } => {
            check_expr(row, env, par_ctx.as_deref_mut(), errors);
            if let Some(c) = col {
                check_expr(c, env, par_ctx.as_deref_mut(), errors);
            }
        }
        HirExprKind::EnumLit { payload, .. } => {
            for p in payload {
                check_expr(p, env, par_ctx.as_deref_mut(), errors);
            }
        }
        HirExprKind::Match { scrutinee, arms } => {
            check_expr(scrutinee, env, par_ctx.as_deref_mut(), errors);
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
                check_block(&arm.body, &mut ae, par_ctx.as_deref_mut(), errors);
            }
        }
        HirExprKind::StrLen { str_expr } => {
            check_expr(str_expr, env, par_ctx.as_deref_mut(), errors);
        }
        HirExprKind::StrSlice { base, start, end } => {
            check_expr(base, env, par_ctx.as_deref_mut(), errors);
            check_expr(start, env, par_ctx.as_deref_mut(), errors);
            check_expr(end, env, par_ctx.as_deref_mut(), errors);
        }
        HirExprKind::StrInterp { parts } => {
            for p in parts {
                if let HirInterpPart::Expr(e) = p {
                    check_expr(e, env, par_ctx.as_deref_mut(), errors);
                }
            }
        }
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            check_expr(cond, env, par_ctx.as_deref_mut(), errors);
            let mut te = env.clone();
            let mut ee = env.clone();
            check_block(then_block, &mut te, par_ctx.as_deref_mut(), errors);
            check_block(else_block, &mut ee, par_ctx.as_deref_mut(), errors);
        }
        HirExprKind::ParReduce { init, start, end, var, body, .. } => {
            check_expr(init, env, par_ctx.as_deref_mut(), errors);
            check_expr(start, env, par_ctx.as_deref_mut(), errors);
            check_expr(end, env, par_ctx.as_deref_mut(), errors);
            let mut be = env.clone();
            be.insert(
                var.clone(),
                BindingState {
                    mutable: false,
                    moved: false,
                    moved_at: None,
                },
            );
            let mut inner_pc = ParContext {
                par_var: var.clone(),
                par_locals: HashSet::from([var.clone()]),
                outer_writes: HashMap::new(),
            };
            check_block(body, &mut be, Some(&mut inner_pc), errors);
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

fn check_call_args(
    args: &[(ParamMode, HirExpr)],
    env: &mut HashMap<String, BindingState>,
    mut par_ctx: Option<&mut ParContext>,
    errors: &mut Vec<Diagnostic>,
) {
    let mut active_mut_places: Vec<(String, Span)> = Vec::new();
    let mut active_read_places: Vec<(String, Span)> = Vec::new();

    for (mode, arg) in args {
        check_expr(arg, env, par_ctx.as_deref_mut(), errors);
        if let Some(path) = place_path(arg) {
            match mode {
                ParamMode::Mut => {
                    let root = path.split('.').next().unwrap_or(&path);
                    if let Some(ref pc) = par_ctx {
                        if !pc.par_locals.contains(root) {
                            errors.push(Diagnostic::error(
                                "E0304",
                                format!(
                                    "data race in `par` loop: cannot mutably borrow outer binding `{}` in parallel iteration",
                                    root
                                ),
                                arg.span,
                            ));
                        }
                    }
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
                        if let Some(ref pc) = par_ctx {
                            if !pc.par_locals.contains(name) {
                                errors.push(Diagnostic::error(
                                    "E0304",
                                    format!(
                                        "data race in `par` loop: cannot move (`take`) outer binding `{}` inside parallel iteration",
                                        name
                                    ),
                                    arg.span,
                                ));
                            }
                        }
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
