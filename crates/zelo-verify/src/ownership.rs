use std::collections::{HashMap, HashSet};

use zelo_syntax::ast::{BinOp, ExecSpace, ParamMode};
use zelo_syntax::diag::{Diagnostic, Span};
use zelo_syntax::hir::*;

#[derive(Debug, Clone)]
struct BindingState {
    mutable: bool,
    moved: bool,
    moved_at: Option<Span>,
    is_local_vec: bool,
    is_slice: bool,
    scope_depth: usize,
    borrowed_vecs: Vec<String>,
    borrow_mutable: bool,
}

impl BindingState {
    fn plain(mutable: bool, scope_depth: usize) -> Self {
        Self {
            mutable,
            moved: false,
            moved_at: None,
            is_local_vec: false,
            is_slice: false,
            scope_depth,
            borrowed_vecs: Vec::new(),
            borrow_mutable: mutable,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct AffineIdx {
    coeff: i64,
    offset: i64,
    sym_terms: Vec<(String, i64)>,
}

/// Active parallel loop context for static data-race prevention (`E0304`).
#[derive(Debug, Clone)]
struct ParContext {
    par_var: String,
    par_locals: HashSet<String>,
    /// Tracks `container_key -> list of (access_binding, injective affine write index, span)` on outer containers.
    outer_writes: HashMap<String, Vec<(String, AffineIdx, Span)>>,
    /// Tracks `container_key -> list of (access_binding, read index or None, span)` on outer containers.
    outer_reads: HashMap<String, Vec<(String, Option<AffineIdx>, Span)>>,
}

/// Checks immutability (`let` vs `var`), affine ownership (`take` / use-after-move),
/// and disjoint split-borrow aliasing (`swap(mut a, mut a)` rejected; `swap(mut p.x, mut p.y)` allowed).
pub fn check_ownership(prog: &HirProgram) -> Vec<Diagnostic> {
    let mut errors = Vec::new();
    let const_names: HashSet<String> = prog.consts.iter().map(|c| c.name.clone()).collect();

    for f in &prog.functions {
        let mut env: HashMap<String, BindingState> = HashMap::new();
        for c in &const_names {
            env.insert(c.clone(), BindingState::plain(false, 0));
        }
        for p in &f.params {
            let mut st = BindingState::plain(matches!(p.mode, ParamMode::Mut | ParamMode::Take), 0);
            st.is_slice = matches!(p.ty, Ty::Slice(_));
            env.insert(p.name.clone(), st);
        }
        let _ = check_block(&f.body, &mut env, None, None, true, 1, &mut errors);
    }

    errors
}

fn ty_may_contain_slice(ty: &Ty) -> bool {
    matches!(ty, Ty::Slice(_) | Ty::Struct(_) | Ty::Enum(_))
}

fn push_unique(dst: &mut Vec<String>, item: String) {
    if !dst.contains(&item) {
        dst.push(item);
    }
}

fn collect_slice_origins(
    expr: &HirExpr,
    env: &HashMap<String, BindingState>,
    include_plain_vec: bool,
    origins: &mut Vec<String>,
    all_mutable: &mut bool,
) {
    match &expr.kind {
        HirExprKind::VecSlice { base, .. } => {
            collect_slice_origins(base, env, true, origins, all_mutable);
        }
        HirExprKind::Var(n) => {
            if let Some(st) = env.get(n) {
                if !st.borrowed_vecs.is_empty() {
                    for b in &st.borrowed_vecs {
                        push_unique(origins, b.clone());
                    }
                    if !st.borrow_mutable {
                        *all_mutable = false;
                    }
                } else if st.is_slice || (include_plain_vec && matches!(expr.ty, Ty::Vec(_))) {
                    push_unique(origins, n.clone());
                    if !st.mutable {
                        *all_mutable = false;
                    }
                }
            } else if include_plain_vec {
                push_unique(origins, n.clone());
                *all_mutable = false;
            }
        }
        HirExprKind::Field { base, .. } => {
            collect_slice_origins(base, env, include_plain_vec, origins, all_mutable);
        }
        HirExprKind::StructLit { fields, .. } => {
            for (_, fe) in fields {
                collect_slice_origins(fe, env, false, origins, all_mutable);
            }
        }
        HirExprKind::EnumLit { payload, .. } => {
            for pe in payload {
                collect_slice_origins(pe, env, false, origins, all_mutable);
            }
        }
        HirExprKind::IfExpr { then_block, else_block, .. } => {
            if let Some(te) = &then_block.tail_expr {
                collect_slice_origins(te, env, include_plain_vec, origins, all_mutable);
            }
            if let Some(ee) = &else_block.tail_expr {
                collect_slice_origins(ee, env, include_plain_vec, origins, all_mutable);
            }
        }
        HirExprKind::Match { arms, .. } => {
            for arm in arms {
                if let Some(te) = &arm.body.tail_expr {
                    collect_slice_origins(te, env, include_plain_vec, origins, all_mutable);
                }
            }
        }
        HirExprKind::Call { callee, args } => {
            if callee == "std_json__parse_bytes" {
                if let Some((_, arg0)) = args.first() {
                    collect_slice_origins(arg0, env, true, origins, all_mutable);
                }
            } else if callee == "std_json__parse_owned" || callee == "std_json__parse" {
                // Self-contained owning JsonDoc: no borrowed slice origins escape.
            } else if include_plain_vec || ty_may_contain_slice(&expr.ty) {
                for (_, arg) in args {
                    collect_slice_origins(arg, env, true, origins, all_mutable);
                }
            }
        }
        _ => {}
    }
}

fn slice_origins_and_mutability(
    expr: &HirExpr,
    env: &HashMap<String, BindingState>,
) -> (Vec<String>, bool) {
    let mut origins = Vec::new();
    let mut all_mut = true;
    collect_slice_origins(expr, env, false, &mut origins, &mut all_mut);
    (origins, all_mut)
}

fn check_no_dangling_slice_return(
    expr: &HirExpr,
    env: &HashMap<String, BindingState>,
    span: Span,
    errors: &mut Vec<Diagnostic>,
) {
    if let HirExprKind::Call { callee, args } = &expr.kind {
        if matches!(callee.as_str(), "__as_ptr" | "__as_mut_ptr") {
            if let Some((_, rec)) = args.first() {
                let mut ptr_origins = Vec::new();
                let mut dummy_mut = true;
                collect_slice_origins(rec, env, true, &mut ptr_origins, &mut dummy_mut);
                for origin in ptr_origins {
                    if env.get(&origin).is_some_and(|st| st.is_local_vec) {
                        errors.push(
                            Diagnostic::error(
                                "E0305",
                                format!(
                                    "dangling pointer escape: cannot return raw C pointer borrowing local Vec `{}`",
                                    origin
                                ),
                                span,
                            )
                            .with_hint("only pointers derived from caller-owned parameters may be returned"),
                        );
                        return;
                    }
                }
            }
        }
    }
    let (origins, _) = slice_origins_and_mutability(expr, env);
    for origin in origins {
        if env.get(&origin).is_some_and(|st| st.is_local_vec) {
            errors.push(
                Diagnostic::error(
                    "E0305",
                    format!(
                        "dangling slice escape: cannot return a zero-copy slice borrowing local Vec `{}`",
                        origin
                    ),
                    span,
                )
                .with_hint("only slices derived from function parameters may be returned, or return an owned `Vec<T>`"),
            );
            return;
        }
    }
}

fn check_no_active_slice_borrow(
    vec_name: &str,
    env: &HashMap<String, BindingState>,
    span: Span,
    action: &str,
    errors: &mut Vec<Diagnostic>,
) {
    for (slice_var, st) in env {
        if st.borrowed_vecs.iter().any(|b| b == vec_name) {
            errors.push(
                Diagnostic::error(
                    "E0305",
                    format!(
                        "cannot {} `{}` while active zero-copy slice `{}` borrows its storage",
                        action, vec_name, slice_var
                    ),
                    span,
                )
                .with_hint("reallocate or move the Vec outside the scope of any active `Slice<T>` view"),
            );
            return;
        }
    }
}

fn check_block(
    blk: &HirBlock,
    env: &mut HashMap<String, BindingState>,
    mut par_ctx: Option<&mut ParContext>,
    mut loop_continues: Option<&mut HashMap<String, Span>>,
    is_ret_pos: bool,
    scope_depth: usize,
    errors: &mut Vec<Diagnostic>,
) -> bool {
    let mut local_added = Vec::new();
    let mut par_local_added = Vec::new();
    let mut fallthrough = true;
    for stmt in &blk.stmts {
        if !fallthrough {
            break;
        }
        match stmt {
            HirStmt::Let { name, mutable, ty, value, .. } => {
                let expr_ft = check_expr(
                    value,
                    env,
                    par_ctx.as_deref_mut(),
                    loop_continues.as_deref_mut(),
                    scope_depth,
                    errors,
                );
                if !expr_ft {
                    fallthrough = false;
                    continue;
                }
                let (borrowed_vecs, borrow_mut) = slice_origins_and_mutability(value, env);
                let is_local_vec = matches!(ty, Ty::Vec(_));
                let is_slice = matches!(ty, Ty::Slice(_));
                let eff_borrow_mut = if is_slice || !borrowed_vecs.is_empty() {
                    borrow_mut
                } else {
                    *mutable
                };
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
                        is_local_vec,
                        is_slice,
                        scope_depth,
                        borrowed_vecs,
                        borrow_mutable: eff_borrow_mut,
                    },
                );
            }
            HirStmt::Assign { target, value, span, .. } => {
                if !check_expr(
                    value,
                    env,
                    par_ctx.as_deref_mut(),
                    loop_continues.as_deref_mut(),
                    scope_depth,
                    errors,
                ) {
                    fallthrough = false;
                    continue;
                }
                check_lvalue_mut(
                    target,
                    *span,
                    env,
                    par_ctx.as_deref_mut(),
                    loop_continues.as_deref_mut(),
                    scope_depth,
                    errors,
                );
                if let HirLValue::Var { name, .. } = target {
                    let (rhs_origins, rhs_mut) = slice_origins_and_mutability(value, env);
                    if let Some(target_depth) = env.get(name).map(|s| s.scope_depth) {
                        for orig in &rhs_origins {
                            if env
                                .get(orig)
                                .is_some_and(|st| st.is_local_vec && st.scope_depth > target_depth)
                            {
                                errors.push(
                                    Diagnostic::error(
                                        "E0305",
                                        format!(
                                            "dangling slice escape: `{}` does not live long enough to be assigned into outer binding `{}`",
                                            orig, name
                                        ),
                                        *span,
                                    )
                                    .with_hint("declare the backing `Vec<T>` in an outer scope that outlives the slice binding"),
                                );
                                break;
                            }
                        }
                    }
                    if let Some(st) = env.get_mut(name) {
                        if st.is_slice || !rhs_origins.is_empty() {
                            st.borrowed_vecs = rhs_origins;
                            st.borrow_mutable = rhs_mut;
                        }
                    }
                }
            }
            HirStmt::If { cond, then_block, else_block, .. } => {
                if !check_expr(
                    cond,
                    env,
                    par_ctx.as_deref_mut(),
                    loop_continues.as_deref_mut(),
                    scope_depth,
                    errors,
                ) {
                    fallthrough = false;
                    continue;
                }
                let mut then_env = env.clone();
                let then_ft = check_block(
                    then_block,
                    &mut then_env,
                    par_ctx.as_deref_mut(),
                    loop_continues.as_deref_mut(),
                    false,
                    scope_depth + 1,
                    errors,
                );
                if let Some(eb) = else_block {
                    let mut else_env = env.clone();
                    let else_ft = check_block(
                        eb,
                        &mut else_env,
                        par_ctx.as_deref_mut(),
                        loop_continues.as_deref_mut(),
                        false,
                        scope_depth + 1,
                        errors,
                    );
                    match (then_ft, else_ft) {
                        (false, false) => fallthrough = false,
                        (true, false) => merge_moved(env, &then_env),
                        (false, true) => merge_moved(env, &else_env),
                        (true, true) => {
                            merge_moved(env, &then_env);
                            merge_moved(env, &else_env);
                        }
                    }
                } else if then_ft {
                    merge_moved(env, &then_env);
                }
            }
            HirStmt::While { cond, body, span } => {
                if !check_expr(
                    cond,
                    env,
                    par_ctx.as_deref_mut(),
                    loop_continues.as_deref_mut(),
                    scope_depth,
                    errors,
                ) {
                    fallthrough = false;
                    continue;
                }
                let mut body_env = env.clone();
                let mut cont_moves: HashMap<String, Span> = HashMap::new();
                let body_ft = check_block(
                    body,
                    &mut body_env,
                    par_ctx.as_deref_mut(),
                    Some(&mut cont_moves),
                    false,
                    scope_depth + 1,
                    errors,
                );
                let mut backedge_env = env.clone();
                let mut has_backedge = body_ft || !cont_moves.is_empty();
                for (k, orig) in env.iter_mut() {
                    if !orig.moved {
                        let moved_on_ft = body_ft && body_env.get(k).is_some_and(|s| s.moved);
                        let moved_on_cont = cont_moves.get(k).copied();
                        let moved_any = body_env.get(k).is_some_and(|s| s.moved) || moved_on_cont.is_some();
                        if moved_on_ft || moved_on_cont.is_some() {
                            let mspan = moved_on_cont
                                .or_else(|| body_env.get(k).and_then(|s| s.moved_at))
                                .unwrap_or(*span);
                            errors.push(Diagnostic::error(
                                "E0301",
                                format!("value `{}` moved inside loop body (use-after-move on subsequent iteration)", k),
                                mspan,
                            ));
                            if let Some(bs) = backedge_env.get_mut(k) {
                                bs.moved = true;
                                bs.moved_at = Some(mspan);
                            }
                        }
                        if moved_any {
                            orig.moved = true;
                            orig.moved_at = moved_on_cont.or_else(|| body_env.get(k).and_then(|s| s.moved_at));
                        }
                    }
                }
                if has_backedge {
                    let _ = check_expr(cond, &mut backedge_env, par_ctx.as_deref_mut(), None, scope_depth, errors);
                }
                merge_moved(env, &body_env);
                let _ = &mut has_backedge;
            }
            HirStmt::ForRange { var, start, end, exec, body, span, .. } => {
                check_expr(start, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors);
                check_expr(end, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors);
                let mut body_env = env.clone();
                body_env.insert(var.clone(), BindingState::plain(false, scope_depth + 1));
                let mut cont_moves: HashMap<String, Span> = HashMap::new();
                let body_ft = if matches!(exec, ExecSpace::Par) {
                    let mut inner_pc = ParContext {
                        par_var: var.clone(),
                        par_locals: HashSet::from([var.clone()]),
                        outer_writes: HashMap::new(),
                        outer_reads: HashMap::new(),
                    };
                    let ft = check_block(
                        body,
                        &mut body_env,
                        Some(&mut inner_pc),
                        Some(&mut cont_moves),
                        false,
                        scope_depth + 1,
                        errors,
                    );
                    finalize_par_read_write_races(&inner_pc, errors);
                    ft
                } else if let Some(ref mut pc) = par_ctx {
                    let inserted = pc.par_locals.insert(var.clone());
                    let ft = check_block(
                        body,
                        &mut body_env,
                        Some(pc),
                        Some(&mut cont_moves),
                        false,
                        scope_depth + 1,
                        errors,
                    );
                    if inserted {
                        pc.par_locals.remove(var);
                    }
                    ft
                } else {
                    check_block(
                        body,
                        &mut body_env,
                        None,
                        Some(&mut cont_moves),
                        false,
                        scope_depth + 1,
                        errors,
                    )
                };
                for (k, orig) in env.iter_mut() {
                    if !orig.moved {
                        let moved_on_ft = body_ft && body_env.get(k).is_some_and(|s| s.moved);
                        let moved_on_cont = cont_moves.get(k).copied();
                        let moved_any = body_env.get(k).is_some_and(|s| s.moved) || moved_on_cont.is_some();
                        if moved_on_ft || moved_on_cont.is_some() || (matches!(exec, ExecSpace::Par) && moved_any) {
                            let mspan = moved_on_cont
                                .or_else(|| body_env.get(k).and_then(|s| s.moved_at))
                                .unwrap_or(*span);
                            errors.push(Diagnostic::error(
                                "E0301",
                                format!("value `{}` moved inside loop body (use-after-move on subsequent iteration)", k),
                                mspan,
                            ));
                        }
                        if moved_any {
                            orig.moved = true;
                            orig.moved_at = moved_on_cont.or_else(|| body_env.get(k).and_then(|s| s.moved_at));
                        }
                    }
                }
                merge_moved(env, &body_env);
            }
            HirStmt::GpuFor2D { row_var, col_var, r_start, r_end, c_start, c_end, body, .. } => {
                check_expr(r_start, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors);
                check_expr(r_end, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors);
                check_expr(c_start, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors);
                check_expr(c_end, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors);
                let mut body_env = env.clone();
                body_env.insert(row_var.clone(), BindingState::plain(false, scope_depth + 1));
                body_env.insert(col_var.clone(), BindingState::plain(false, scope_depth + 1));
                let mut cont_moves = HashMap::new();
                let _ = check_block(
                    body,
                    &mut body_env,
                    par_ctx.as_deref_mut(),
                    Some(&mut cont_moves),
                    false,
                    scope_depth + 1,
                    errors,
                );
            }
            HirStmt::Return { value, span } => {
                if let Some(v) = value {
                    check_expr(v, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors);
                    check_no_dangling_slice_return(v, env, *span, errors);
                }
                fallthrough = false;
            }
            HirStmt::Become { args, .. } => {
                check_call_args(args, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors);
                fallthrough = false;
            }
            HirStmt::Assert { cond, .. } | HirStmt::Expr(cond) => {
                if !check_expr(cond, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors) {
                    fallthrough = false;
                }
            }
            HirStmt::SharedTile { name, .. } => {
                if !env.contains_key(name) {
                    local_added.push(name.clone());
                }
                env.insert(name.clone(), BindingState::plain(true, scope_depth));
            }
            HirStmt::Break(_) => {
                fallthrough = false;
            }
            HirStmt::Continue(span) => {
                if let Some(cm) = loop_continues.as_deref_mut() {
                    for (k, st) in env.iter() {
                        if st.moved {
                            cm.entry(k.clone()).or_insert_with(|| st.moved_at.unwrap_or(*span));
                        }
                    }
                }
                fallthrough = false;
            }
        }
    }
    if fallthrough {
        if let Some(t) = &blk.tail_expr {
            if !check_expr(t, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors) {
                fallthrough = false;
            } else if is_ret_pos {
                check_no_dangling_slice_return(t, env, t.span, errors);
            } else if blk.ty != Ty::Void {
                // Value-producing inner block (`if`/`match`): reject slices borrowing block-local Vecs!
                let (origins, _) = slice_origins_and_mutability(t, env);
                for orig in origins {
                    if local_added.contains(&orig) && env.get(&orig).is_some_and(|st| st.is_local_vec) {
                        errors.push(
                            Diagnostic::error(
                                "E0305",
                                format!(
                                    "dangling slice escape: cannot return slice borrowing block-local Vec `{}` out of block",
                                    orig
                                ),
                                t.span,
                            )
                            .with_hint("declare the backing `Vec<T>` outside the `if`/`match` block"),
                        );
                        break;
                    }
                }
            }
        }
    }
    if let Some(ref mut pc) = par_ctx {
        for name in par_local_added {
            pc.par_locals.remove(&name);
        }
    }
    for name in local_added {
        env.remove(&name);
    }
    fallthrough
}

fn merge_moved(dst: &mut HashMap<String, BindingState>, src: &HashMap<String, BindingState>) {
    for (k, st) in dst.iter_mut() {
        if let Some(s) = src.get(k) {
            if s.moved {
                st.moved = true;
                if st.moved_at.is_none() {
                    st.moved_at = s.moved_at;
                }
            }
            for b in &s.borrowed_vecs {
                push_unique(&mut st.borrowed_vecs, b.clone());
            }
            if !s.borrow_mutable {
                st.borrow_mutable = false;
            }
        }
    }
}

fn check_lvalue_mut(
    lv: &HirLValue,
    span: Span,
    env: &mut HashMap<String, BindingState>,
    mut par_ctx: Option<&mut ParContext>,
    mut loop_continues: Option<&mut HashMap<String, Span>>,
    scope_depth: usize,
    errors: &mut Vec<Diagnostic>,
) {
    match lv {
        HirLValue::Var { name, .. } => {
            check_no_active_slice_borrow(name, env, span, "reassign", errors);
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
        HirLValue::Field { base, .. } => check_lvalue_mut(base, span, env, par_ctx, loop_continues, scope_depth, errors),
        HirLValue::TableColIndex { table_var, col_idx, index, .. } => {
            check_expr(index, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors);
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
            check_expr(index, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors);
            if let HirLValue::Var { name, .. } = base.as_ref() {
                if let Some(ref mut pc) = par_ctx {
                    if !pc.par_locals.contains(name) {
                        let roots: Vec<String> = env
                            .get(name)
                            .filter(|s| !s.borrowed_vecs.is_empty())
                            .map(|s| s.borrowed_vecs.clone())
                            .unwrap_or_else(|| vec![name.clone()]);
                        for root_name in roots {
                            check_par_container_write(
                                &format!("vec:{}", root_name),
                                name,
                                index,
                                span,
                                pc,
                                errors,
                            );
                        }
                        if let Some(st) = env.get(name) {
                            if st.moved {
                                errors.push(Diagnostic::error("E0301", format!("use of moved variable `{}`", name), span));
                            } else if !st.mutable {
                                errors.push(Diagnostic::error("E0302", format!("cannot mutate immutable binding `{}`", name), span));
                            } else if st.is_slice && !st.borrow_mutable {
                                errors.push(Diagnostic::error(
                                    "E0302",
                                    format!("cannot mutate elements through slice `{}` derived from immutable binding", name),
                                    span,
                                ));
                            }
                        }
                        return;
                    }
                }
                // Check borrowed-origin immutability on sequential slice writes too (`var s = immut_v[0..1]; s[0] = 999`)!
                if let Some(st) = env.get(name) {
                    if st.is_slice && st.mutable && !st.borrow_mutable {
                        errors.push(Diagnostic::error(
                            "E0302",
                            format!("cannot mutate elements through slice `{}` derived from immutable binding", name),
                            span,
                        ));
                        return;
                    }
                }
            }
            check_lvalue_mut(base, span, env, par_ctx, loop_continues, scope_depth, errors);
        }
        HirLValue::SharedIndex { row, col, .. } => {
            check_expr(row, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors);
            if let Some(c) = col {
                check_expr(c, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors);
            }
        }
    }
}

fn par_accesses_disjoint(bind_a: &str, a: &AffineIdx, bind_b: &str, b: &AffineIdx) -> bool {
    if bind_a != bind_b {
        // Two different slice/vec bindings aliasing the same backing storage can have distinct
        // start offsets (`s1 = v[0..8]`, `s2 = v[1..9]`), so raw indices `i` vs `i` can overlap!
        return false;
    }
    affine_indices_disjoint_across_iters(a, b)
}

fn affine_indices_disjoint_across_iters(a: &AffineIdx, b: &AffineIdx) -> bool {
    if a == b {
        return true; // exact same lane within same iteration
    }
    if a.sym_terms == b.sym_terms && a.coeff == b.coeff {
        if let Some(stride) = a.coeff.checked_abs() {
            if stride > 1 {
                return a.offset.rem_euclid(stride) != b.offset.rem_euclid(stride);
            }
        }
    }
    false
}

fn check_par_container_write(
    container_key: &str,
    container_name: &str,
    index: &HirExpr,
    span: Span,
    pc: &mut ParContext,
    errors: &mut Vec<Diagnostic>,
) {
    let Some(aff) = extract_affine_idx(index, &pc.par_var, &pc.par_locals) else {
        errors.push(
            Diagnostic::error(
                "E0304",
                format!(
                    "data race in `par` loop: write index on outer container `{}` is not an injective affine function of `{}`",
                    container_name, pc.par_var
                ),
                span,
            )
            .with_hint(format!(
                "index disjoint elements per iteration using `a * {} + b` with `a != 0` (e.g. `{}[{}] = ...`)",
                pc.par_var, container_name, pc.par_var
            )),
        );
        return;
    };
    if aff.coeff == 0 || aff.coeff == i64::MIN {
        errors.push(
            Diagnostic::error(
                "E0304",
                format!(
                    "data race in `par` loop: write index on outer container `{}` has invalid or invariant stride with respect to `{}`",
                    container_name, pc.par_var
                ),
                span,
            )
            .with_hint(format!(
                "index disjoint elements per iteration using `{}` (e.g. `{}[{}] = ...`)",
                pc.par_var, container_name, pc.par_var
            )),
        );
        return;
    }
    let writes = pc.outer_writes.entry(container_key.to_string()).or_default();
    for (prev_bind, prev, _) in writes.iter() {
        if !par_accesses_disjoint(prev_bind, prev, container_name, &aff) {
            errors.push(
                Diagnostic::error(
                    "E0304",
                    format!(
                        "data race in `par` loop: potentially overlapping parallel write indices on outer container `{}`",
                        container_name
                    ),
                    span,
                )
                .with_hint("each parallel iteration must write provably disjoint indices (e.g. `v[i]` or `v[2*i]` & `v[2*i+1]`)"),
            );
            return;
        }
    }
    writes.push((container_name.to_string(), aff, span));
}

fn finalize_par_read_write_races(pc: &ParContext, errors: &mut Vec<Diagnostic>) {
    for (ckey, writes) in &pc.outer_writes {
        if let Some(reads) = pc.outer_reads.get(ckey) {
            for (r_bind, r_aff_opt, r_span) in reads {
                let safe = match r_aff_opt {
                    Some(r_aff) => writes
                        .iter()
                        .all(|(w_bind, w_aff, _)| par_accesses_disjoint(w_bind, w_aff, r_bind, r_aff)),
                    None => false,
                };
                if !safe {
                    let cname = ckey.split(':').nth(1).unwrap_or(ckey);
                    errors.push(
                        Diagnostic::error(
                            "E0304",
                            format!(
                                "data race in `par` loop: concurrent read of `{}` may alias another iteration's write",
                                cname
                            ),
                            *r_span,
                        )
                        .with_hint("read and write only the iteration's own disjoint lane or use separate input/output buffers"),
                    );
                }
            }
        }
    }
}

fn extract_affine_idx(expr: &HirExpr, par_var: &str, par_locals: &HashSet<String>) -> Option<AffineIdx> {
    match &expr.kind {
        HirExprKind::IntLit(v) => Some(AffineIdx {
            coeff: 0,
            offset: *v,
            sym_terms: Vec::new(),
        }),
        HirExprKind::Var(n) => {
            if n == par_var {
                Some(AffineIdx {
                    coeff: 1,
                    offset: 0,
                    sym_terms: Vec::new(),
                })
            } else if !par_locals.contains(n) {
                Some(AffineIdx {
                    coeff: 0,
                    offset: 0,
                    sym_terms: vec![(n.clone(), 1)],
                })
            } else {
                None
            }
        }
        HirExprKind::Cast { expr: inner, to } => {
            // Only allow non-narrowing integer casts; narrowing casts (e.g. `as u8`) wrap modulo 2^k and break injectivity!
            if matches!(to, zelo_syntax::hir::Ty::I64)
                && matches!(
                    inner.ty,
                    zelo_syntax::hir::Ty::I64
                        | zelo_syntax::hir::Ty::I32
                        | zelo_syntax::hir::Ty::U32
                        | zelo_syntax::hir::Ty::U8
                )
            {
                extract_affine_idx(inner, par_var, par_locals)
            } else {
                None
            }
        }
        HirExprKind::Unary { op: zelo_syntax::ast::UnaryOp::Neg, operand } => {
            let mut a = extract_affine_idx(operand, par_var, par_locals)?;
            a.coeff = a.coeff.checked_neg()?;
            a.offset = a.offset.checked_neg()?;
            for (_, c) in &mut a.sym_terms {
                *c = c.checked_neg()?;
            }
            Some(a)
        }
        HirExprKind::Binary { op, lhs, rhs } => {
            let l = extract_affine_idx(lhs, par_var, par_locals)?;
            let r = extract_affine_idx(rhs, par_var, par_locals)?;
            match op {
                BinOp::Add => combine_affine(l, r, 1),
                BinOp::Sub => combine_affine(l, r, -1),
                BinOp::Mul => {
                    if l.coeff == 0 && l.sym_terms.is_empty() {
                        scale_affine(r, l.offset)
                    } else if r.coeff == 0 && r.sym_terms.is_empty() {
                        scale_affine(l, r.offset)
                    } else {
                        None
                    }
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn combine_affine(a: AffineIdx, b: AffineIdx, sign: i64) -> Option<AffineIdx> {
    let coeff = a.coeff.checked_add(b.coeff.checked_mul(sign)?)?;
    let offset = a.offset.checked_add(b.offset.checked_mul(sign)?)?;
    let mut map: std::collections::BTreeMap<String, i64> = std::collections::BTreeMap::new();
    for (k, v) in a.sym_terms {
        *map.entry(k).or_insert(0) += v;
    }
    for (k, v) in b.sym_terms {
        let entry = map.entry(k).or_insert(0);
        *entry = entry.checked_add(v.checked_mul(sign)?)?;
    }
    let sym_terms: Vec<(String, i64)> = map.into_iter().filter(|(_, v)| *v != 0).collect();
    Some(AffineIdx { coeff, offset, sym_terms })
}

fn scale_affine(mut a: AffineIdx, k: i64) -> Option<AffineIdx> {
    a.coeff = a.coeff.checked_mul(k)?;
    a.offset = a.offset.checked_mul(k)?;
    if k == 0 {
        a.sym_terms.clear();
    } else {
        for (_, v) in &mut a.sym_terms {
            *v = v.checked_mul(k)?;
        }
    }
    Some(a)
}

fn check_expr(
    expr: &HirExpr,
    env: &mut HashMap<String, BindingState>,
    mut par_ctx: Option<&mut ParContext>,
    mut loop_continues: Option<&mut HashMap<String, Span>>,
    scope_depth: usize,
    errors: &mut Vec<Diagnostic>,
) -> bool {
    match &expr.kind {
        HirExprKind::IntLit(_) | HirExprKind::FloatLit(_) | HirExprKind::BoolLit(_) | HirExprKind::StrLit(_) => true,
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
            true
        }
        HirExprKind::Binary { lhs, rhs, .. } => {
            let lft = check_expr(lhs, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors);
            if !lft {
                return false;
            }
            check_expr(rhs, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors)
        }
        HirExprKind::Unary { operand, .. } | HirExprKind::Cast { expr: operand, .. } => {
            check_expr(operand, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors)
        }
        HirExprKind::Call { callee, args } => {
            if matches!(
                callee.as_str(),
                "__map_insert" | "__map_remove" | "__map_clear"
            ) || callee.starts_with("__map_insert_generic__")
                || callee.starts_with("__map_remove_generic__")
            {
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
            check_call_args(args, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors)
        }
        HirExprKind::StructLit { fields, .. } => {
            for (_, f) in fields {
                if !check_expr(f, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors) {
                    return false;
                }
            }
            true
        }
        HirExprKind::Field { base, .. }
        | HirExprKind::VecLen { vec: base }
        | HirExprKind::TableLen { table: base, .. } => {
            check_expr(base, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors)
        }
        HirExprKind::VecNew { capacity, .. } => {
            if let Some(c) = capacity {
                check_expr(c, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors)
            } else {
                true
            }
        }
        HirExprKind::TableNew { capacity, .. } => {
            check_expr(capacity, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors)
        }
        HirExprKind::VecPush { vec, value } => {
            if let HirExprKind::Var(name) = &vec.kind {
                check_no_active_slice_borrow(name, env, expr.span, "reallocate via `.push()`", errors);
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
            let a = check_expr(vec, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors);
            if !a { return false; }
            check_expr(value, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors)
        }
        HirExprKind::VecIndex { vec, index } => {
            if let HirExprKind::Var(vname) = &vec.kind {
                if let Some(ref mut pc) = par_ctx {
                    if !pc.par_locals.contains(vname) {
                        let roots: Vec<String> = env
                            .get(vname)
                            .filter(|s| !s.borrowed_vecs.is_empty())
                            .map(|s| s.borrowed_vecs.clone())
                            .unwrap_or_else(|| vec![vname.clone()]);
                        let aff = extract_affine_idx(index, &pc.par_var, &pc.par_locals);
                        for root_name in roots {
                            pc.outer_reads
                                .entry(format!("vec:{}", root_name))
                                .or_default()
                                .push((vname.clone(), aff.clone(), expr.span));
                        }
                    }
                }
            }
            let a = check_expr(vec, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors);
            if !a { return false; }
            check_expr(index, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors)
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
            if !check_expr(table, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors) {
                return false;
            }
            for v in values {
                if !check_expr(v, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors) {
                    return false;
                }
            }
            true
        }
        HirExprKind::TableColIndex { table, col_idx, index, .. } => {
            if let HirExprKind::Var(tname) = &table.kind {
                if let Some(ref mut pc) = par_ctx {
                    if !pc.par_locals.contains(tname) {
                        let aff = extract_affine_idx(index, &pc.par_var, &pc.par_locals);
                        pc.outer_reads
                            .entry(format!("table:{}:{}", tname, col_idx))
                            .or_default()
                            .push((tname.clone(), aff, expr.span));
                    }
                }
            }
            if !check_expr(table, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors) {
                return false;
            }
            check_expr(index, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors)
        }
        HirExprKind::SharedIndex { row, col, .. } => {
            if !check_expr(row, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors) {
                return false;
            }
            if let Some(c) = col {
                check_expr(c, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors)
            } else {
                true
            }
        }
        HirExprKind::EnumLit { payload, .. } => {
            for p in payload {
                if !check_expr(p, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors) {
                    return false;
                }
            }
            true
        }
        HirExprKind::Match { scrutinee, arms } => {
            if !check_expr(scrutinee, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors) {
                return false;
            }
            let mut ft_envs = Vec::new();
            for arm in arms {
                let mut ae = env.clone();
                if let HirPattern::Variant { bindings, .. } = &arm.pattern {
                    for (bname, _) in bindings {
                        if bname != "_" {
                            ae.insert(bname.clone(), BindingState::plain(false, scope_depth + 1));
                        }
                    }
                }
                if check_block(
                    &arm.body,
                    &mut ae,
                    par_ctx.as_deref_mut(),
                    loop_continues.as_deref_mut(),
                    false,
                    scope_depth + 1,
                    errors,
                ) {
                    ft_envs.push(ae);
                }
            }
            if ft_envs.is_empty() && !arms.is_empty() {
                return false;
            }
            for ae in &ft_envs {
                merge_moved(env, ae);
            }
            true
        }
        HirExprKind::StrLen { str_expr } => {
            check_expr(str_expr, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors)
        }
        HirExprKind::StrSlice { base, start, end }
        | HirExprKind::VecSlice { base, start, end } => {
            if !check_expr(base, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors) {
                return false;
            }
            if !check_expr(start, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors) {
                return false;
            }
            check_expr(end, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors)
        }
        HirExprKind::StrInterp { parts } => {
            for p in parts {
                if let HirInterpPart::Expr(e) = p {
                    if !check_expr(e, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors) {
                        return false;
                    }
                }
            }
            true
        }
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            if !check_expr(cond, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors) {
                return false;
            }
            let mut te = env.clone();
            let mut ee = env.clone();
            let tft = check_block(then_block, &mut te, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), false, scope_depth + 1, errors);
            let eft = check_block(else_block, &mut ee, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), false, scope_depth + 1, errors);
            match (tft, eft) {
                (false, false) => false,
                (true, false) => {
                    merge_moved(env, &te);
                    true
                }
                (false, true) => {
                    merge_moved(env, &ee);
                    true
                }
                (true, true) => {
                    merge_moved(env, &te);
                    merge_moved(env, &ee);
                    true
                }
            }
        }
        HirExprKind::ParReduce { init, start, end, var, body, .. } => {
            check_expr(init, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors);
            check_expr(start, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors);
            check_expr(end, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors);
            let mut be = env.clone();
            be.insert(var.clone(), BindingState::plain(false, scope_depth + 1));
            let mut inner_pc = ParContext {
                par_var: var.clone(),
                par_locals: HashSet::from([var.clone()]),
                outer_writes: HashMap::new(),
                outer_reads: HashMap::new(),
            };
            let mut cont_moves = HashMap::new();
            let _ = check_block(body, &mut be, Some(&mut inner_pc), Some(&mut cont_moves), false, scope_depth + 1, errors);
            finalize_par_read_write_races(&inner_pc, errors);
            true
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
    mut loop_continues: Option<&mut HashMap<String, Span>>,
    scope_depth: usize,
    errors: &mut Vec<Diagnostic>,
) -> bool {
    let mut active_mut_places: Vec<(String, Span)> = Vec::new();
    let mut active_read_places: Vec<(String, Span)> = Vec::new();

    for (mode, arg) in args {
        if !check_expr(arg, env, par_ctx.as_deref_mut(), loop_continues.as_deref_mut(), scope_depth, errors) {
            return false;
        }
        if let Some(path) = place_path(arg) {
            match mode {
                ParamMode::Mut => {
                    let root = path.split('.').next().unwrap_or(&path);
                    check_no_active_slice_borrow(root, env, arg.span, "mutably borrow (`mut`)", errors);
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
                        } else if (st.is_slice || !st.borrowed_vecs.is_empty()) && !st.borrow_mutable {
                            errors.push(Diagnostic::error(
                                "E0302",
                                format!("cannot mutably borrow slice/view `{}` derived from immutable binding", root),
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
                        check_no_active_slice_borrow(name, env, arg.span, "move (`take`)", errors);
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
        } else if matches!(mode, ParamMode::Mut) {
            let (origins, all_mut) = slice_origins_and_mutability(arg, env);
            if origins.is_empty() || !all_mut {
                errors.push(Diagnostic::error(
                    "E0302",
                    "cannot mutably borrow or extract `.as_mut_ptr()` from immutable slice or temporary value",
                    arg.span,
                ));
            } else {
                for orig in origins {
                    if let Some(ref pc) = par_ctx {
                        if !pc.par_locals.contains(&orig) {
                            errors.push(Diagnostic::error(
                                "E0304",
                                format!(
                                    "data race in `par` loop: cannot mutably borrow outer container `{}` in parallel iteration",
                                    orig
                                ),
                                arg.span,
                            ));
                        }
                    }
                    for (prev, _) in &active_mut_places {
                        if places_overlap(prev, &orig) {
                            errors.push(Diagnostic::error(
                                "E0303",
                                format!("conflicting exclusive mutable borrow of `{}` (overlaps `{}`)", orig, prev),
                                arg.span,
                            ));
                        }
                    }
                    for (prev, _) in &active_read_places {
                        if places_overlap(prev, &orig) {
                            errors.push(Diagnostic::error(
                                "E0303",
                                format!("cannot mutably borrow `{}` while `{}` is borrowed for reading", orig, prev),
                                arg.span,
                            ));
                        }
                    }
                    active_mut_places.push((orig, arg.span));
                }
            }
        }
    }
    true
}
