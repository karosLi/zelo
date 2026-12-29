use std::collections::HashSet;

use zelo_syntax::ast::{ExecSpace, BinOp, UnaryOp};
use zelo_syntax::hir::*;

use crate::OptStats;

/// General Non-Escaping `Vec<T>` Producer-Consumer Loop Fusion pass.
///
/// Transforms:
/// ```text
/// var v = Vec<T>::with_capacity(...)   // or Vec<T>::new()
/// for p_var in s..e { v.push(prod_expr) }
/// ... (statements not referencing `v` or mutating free vars of `s`, `e`, `prod_expr`) ...
/// for c_var in 0..v.len() { ... v[c_var] ... }
/// ... (statements not referencing `v`) ...
/// ```
/// into a zero-allocation fused loop:
/// ```text
/// let __vf_s = s
/// let __vf_e = e
/// ...
/// for p_var in __vf_s..__vf_e {
///     let c_var = p_var - __vf_s
///     let __vf_val = prod_expr
///     ... __vf_val ...
/// }
/// ```
pub fn run_vec_fusion(prog: &mut HirProgram, stats: &mut OptStats) {
    let mut seq = 0usize;
    for func in &mut prog.functions {
        fuse_block(&mut func.body, &mut seq, stats);
    }
}

fn fuse_block(blk: &mut HirBlock, seq: &mut usize, stats: &mut OptStats) {
    for stmt in &mut blk.stmts {
        match stmt {
            HirStmt::If { then_block, else_block, .. } => {
                fuse_block(then_block, seq, stats);
                if let Some(eb) = else_block {
                    fuse_block(eb, seq, stats);
                }
            }
            HirStmt::While { body, .. } | HirStmt::ForRange { body, .. } | HirStmt::GpuFor2D { body, .. } => {
                fuse_block(body, seq, stats);
            }
            _ => {}
        }
    }

    let mut i = 0usize;
    while i + 2 < blk.stmts.len() {
        let matched = match (&blk.stmts[i], &blk.stmts[i + 1]) {
            (
                HirStmt::Let {
                    name: vname,
                    ty: Ty::Vec(elem_ty),
                    value: HirExpr {
                        kind: HirExprKind::VecNew { zeroed: false, capacity, .. },
                        ..
                    },
                    span,
                    ..
                },
                HirStmt::ForRange {
                    var: p_var,
                    start: p_start,
                    end: p_end,
                    inclusive: p_inc,
                    exec: ExecSpace::Seq,
                    body: p_body,
                    ..
                },
            ) if is_scalar_elem(elem_ty)
                && capacity.as_deref().is_none_or(is_pure_trap_free)
                && is_pure_trap_free(p_start)
                && is_pure_trap_free(p_end) =>
            {
                if let Some(prod_expr) = extract_producer_push(p_body, p_var, vname) {
                    let prod_trap_free = is_pure_trap_free(&prod_expr);
                    let prod_ok = prod_trap_free || is_pure_may_div_trap(&prod_expr);
                    if prod_ok
                        && !expr_refs_var(p_start, vname)
                        && !expr_refs_var(p_end, vname)
                        && !expr_refs_var(&prod_expr, vname)
                    {
                        let mut prod_deps = HashSet::new();
                        collect_expr_vars(p_start, &mut prod_deps);
                        collect_expr_vars(p_end, &mut prod_deps);
                        collect_expr_vars(&prod_expr, &mut prod_deps);
                        prod_deps.remove(p_var);

                        let mut prod_val_deps = HashSet::new();
                        collect_expr_vars(&prod_expr, &mut prod_val_deps);
                        prod_val_deps.remove(p_var);

                        let mut cons_target: Option<(usize, Option<String>)> = None;
                        let mut j = i + 2;
                        while j < blk.stmts.len() {
                            match &blk.stmts[j] {
                                HirStmt::ForRange {
                                    var: c_var,
                                    start: c_start,
                                    end: c_end,
                                    inclusive: false,
                                    exec: ExecSpace::Seq,
                                    body: c_body,
                                    ..
                                } => {
                                    let start_ok = matches!(&c_start.kind, HirExprKind::IntLit(0));
                                    let end_ok = matches!(
                                        &c_end.kind,
                                        HirExprKind::VecLen { vec } if matches!(&vec.kind, HirExprKind::Var(n) if n == vname)
                                    );
                                    let trap_ok = prod_trap_free
                                        || consumer_unconditionally_evals_vec_idx_trap_free(
                                            c_body, vname, c_var,
                                        );
                                    if start_ok
                                        && end_ok
                                        && trap_ok
                                        && block_uses_vec_only_at_idx(c_body, vname, c_var)
                                        && !block_mutates_any(c_body, &prod_val_deps)
                                        && !block_mutates_var(c_body, c_var)
                                    {
                                        // Verify `vname` never appears anywhere after consumer loop `j`
                                        let tail_ok = blk
                                            .tail_expr
                                            .as_deref()
                                            .is_none_or(|t| !expr_refs_var(t, vname));
                                        let after_ok = blk.stmts[j + 1..]
                                            .iter()
                                            .all(|st| !stmt_refs_var(st, vname));
                                        if tail_ok && after_ok {
                                            cons_target = Some((j, None));
                                        }
                                    }
                                    break;
                                }
                                // Desugared `for x in v { ... }`:
                                // `if true { let view = v[0..v.len()]; for c_var in 0..view.len() { ... view[c_var] ... } }`
                                HirStmt::If {
                                    cond: HirExpr { kind: HirExprKind::BoolLit(true), .. },
                                    then_block,
                                    else_block: None,
                                    ..
                                } if then_block.tail_expr.is_none() && then_block.stmts.len() == 2 => {
                                    if let (
                                        HirStmt::Let {
                                            name: view_name,
                                            mutable: false,
                                            value: HirExpr {
                                                kind: HirExprKind::VecSlice {
                                                    base,
                                                    start: s_start,
                                                    end: s_end,
                                                },
                                                ..
                                            },
                                            ..
                                        },
                                        HirStmt::ForRange {
                                            var: c_var,
                                            start: c_start,
                                            end: c_end,
                                            inclusive: false,
                                            exec: ExecSpace::Seq,
                                            body: c_body,
                                            ..
                                        },
                                    ) = (&then_block.stmts[0], &then_block.stmts[1])
                                    {
                                        let slice_ok = matches!(&base.kind, HirExprKind::Var(n) if n == vname)
                                            && matches!(&s_start.kind, HirExprKind::IntLit(0))
                                            && matches!(&s_end.kind, HirExprKind::VecLen { vec } if matches!(&vec.kind, HirExprKind::Var(n) if n == vname));
                                        let start_ok = matches!(&c_start.kind, HirExprKind::IntLit(0));
                                        let end_ok = matches!(
                                            &c_end.kind,
                                            HirExprKind::VecLen { vec } if matches!(&vec.kind, HirExprKind::Var(n) if n == view_name)
                                        );
                                        let trap_ok = prod_trap_free
                                            || consumer_unconditionally_evals_vec_idx_trap_free(
                                                c_body, view_name, c_var,
                                            );
                                        if slice_ok
                                            && start_ok
                                            && end_ok
                                            && trap_ok
                                            && view_name != vname
                                            && block_uses_vec_only_at_idx(c_body, view_name, c_var)
                                            && !block_refs_var(c_body, vname)
                                            && !block_mutates_any(c_body, &prod_val_deps)
                                            && !block_mutates_var(c_body, c_var)
                                        {
                                            let tail_ok = blk
                                                .tail_expr
                                                .as_deref()
                                                .is_none_or(|t| !expr_refs_var(t, vname) && !expr_refs_var(t, view_name));
                                            let after_ok = blk.stmts[j + 1..]
                                                .iter()
                                                .all(|st| !stmt_refs_var(st, vname) && !stmt_refs_var(st, view_name));
                                            if tail_ok && after_ok {
                                                cons_target = Some((j, Some(view_name.clone())));
                                            }
                                        }
                                        break;
                                    }
                                    if stmt_refs_var(&blk.stmts[j], vname)
                                        || stmt_mutates_any(&blk.stmts[j], &prod_deps)
                                        || (!prod_trap_free
                                            && !stmt_is_pure_trap_free_local(&blk.stmts[j]))
                                    {
                                        break;
                                    }
                                    j += 1;
                                }
                                _ => {
                                    if stmt_refs_var(&blk.stmts[j], vname)
                                        || stmt_mutates_any(&blk.stmts[j], &prod_deps)
                                        || (!prod_trap_free
                                            && !stmt_is_pure_trap_free_local(&blk.stmts[j]))
                                    {
                                        break;
                                    }
                                    j += 1;
                                }
                            }
                        }

                        cons_target.map(|(cj, view_opt)| {
                            (
                                vname.clone(),
                                elem_ty.as_ref().clone(),
                                *span,
                                p_var.clone(),
                                p_start.clone(),
                                p_end.clone(),
                                *p_inc,
                                prod_expr,
                                prod_val_deps,
                                cj,
                                view_opt,
                            )
                        })
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            _ => None,
        };

        if let Some((vname, elem_ty, span, p_var, p_start, p_end, p_inc, prod_expr, prod_val_deps, cj, view_opt)) = matched {
            let sid = *seq;
            *seq += 1;
            let s_tmp = format!("__vf_s_{}", sid);
            let e_tmp = format!("__vf_e_{}", sid);
            let iv_tmp = format!("__vf_iv_{}", sid);
            let val_tmp = format!("__vf_val_{}", sid);

            // If consumer was a desugared `for x in v` wrapped in `if true { let view = ...; for ... }`,
            // unwrap the inner `ForRange` directly into `blk.stmts[cj]`.
            let target_vec = if let Some(view_name) = view_opt {
                if let HirStmt::If { then_block, .. } = std::mem::replace(
                    &mut blk.stmts[cj],
                    HirStmt::Expr(HirExpr {
                        kind: HirExprKind::IntLit(0),
                        ty: Ty::I64,
                        span,
                    }),
                ) {
                    let mut stmts = then_block.stmts;
                    blk.stmts[cj] = stmts.pop().unwrap();
                }
                view_name
            } else {
                vname
            };

            if let HirStmt::ForRange {
                var: c_var,
                start,
                end,
                inclusive,
                body: c_body,
                ..
            } = &mut blk.stmts[cj]
            {
                let orig_c_var = c_var.clone();
                let mut mapped_prod = prod_expr;
                subst_var_in_expr(
                    &mut mapped_prod,
                    &p_var,
                    &HirExpr {
                        kind: HirExprKind::Var(iv_tmp.clone()),
                        ty: Ty::I64,
                        span,
                    },
                );
                let idx_count = count_vec_index_in_block(c_body, &target_vec, &orig_c_var);
                let needs_c_bind = block_refs_var(c_body, &orig_c_var);
                let direct_inline = idx_count == 1 && (!needs_c_bind || !prod_val_deps.contains(&orig_c_var));

                if direct_inline {
                    replace_vec_index_with_expr_in_block(c_body, &target_vec, &orig_c_var, &mapped_prod);
                } else {
                    replace_vec_index_in_block(c_body, &target_vec, &orig_c_var, &val_tmp, &elem_ty);
                }

                // Place `let orig_c_var = iv_tmp - s_tmp` AFTER `let __vf_val = mapped_prod`
                // so `orig_c_var` cannot shadow any free variable referenced by `mapped_prod`.
                if needs_c_bind {
                    let c_bind = HirStmt::Let {
                        name: orig_c_var,
                        mutable: false,
                        ty: Ty::I64,
                        value: HirExpr {
                            kind: HirExprKind::Binary {
                                op: BinOp::Sub,
                                lhs: Box::new(HirExpr {
                                    kind: HirExprKind::Var(iv_tmp.clone()),
                                    ty: Ty::I64,
                                    span,
                                }),
                                rhs: Box::new(HirExpr {
                                    kind: HirExprKind::Var(s_tmp.clone()),
                                    ty: Ty::I64,
                                    span,
                                }),
                            },
                            ty: Ty::I64,
                            span,
                        },
                        span,
                    };
                    c_body.stmts.insert(0, c_bind);
                }
                if !direct_inline {
                    let val_bind = HirStmt::Let {
                        name: val_tmp,
                        mutable: false,
                        ty: elem_ty,
                        value: mapped_prod,
                        span,
                    };
                    c_body.stmts.insert(0, val_bind);
                }
                *c_var = iv_tmp;
                *start = HirExpr {
                    kind: HirExprKind::Var(s_tmp.clone()),
                    ty: Ty::I64,
                    span,
                };
                *end = HirExpr {
                    kind: HirExprKind::Var(e_tmp.clone()),
                    ty: Ty::I64,
                    span,
                };
                *inclusive = p_inc;
            }

            blk.stmts[i] = HirStmt::Let {
                name: s_tmp,
                mutable: false,
                ty: Ty::I64,
                value: p_start,
                span,
            };
            blk.stmts[i + 1] = HirStmt::Let {
                name: e_tmp,
                mutable: false,
                ty: Ty::I64,
                value: p_end,
                span,
            };
            stats.fused_vec_allocs += 1;
            continue;
        }
        i += 1;
    }
}

fn is_scalar_elem(ty: &Ty) -> bool {
    ty.is_int() || ty.is_float() || *ty == Ty::Bool
}

pub(crate) fn is_pure_may_div_trap(e: &HirExpr) -> bool {
    match &e.kind {
        HirExprKind::IntLit(_)
        | HirExprKind::FloatLit(_)
        | HirExprKind::BoolLit(_)
        | HirExprKind::Var(_) => true,
        HirExprKind::Unary { op: UnaryOp::Neg | UnaryOp::Not, operand } => {
            is_pure_may_div_trap(operand)
        }
        HirExprKind::Cast { expr, .. } => is_pure_may_div_trap(expr),
        HirExprKind::Binary { lhs, rhs, .. } => {
            is_pure_may_div_trap(lhs) && is_pure_may_div_trap(rhs)
        }
        _ => false,
    }
}

fn is_pure_trap_free_allowing_vec_idx(e: &HirExpr, vname: &str, idx_var: &str) -> bool {
    match &e.kind {
        HirExprKind::VecIndex { vec, index } => {
            matches!(&vec.kind, HirExprKind::Var(n) if n == vname)
                && matches!(&index.kind, HirExprKind::Var(iv) if iv == idx_var)
        }
        HirExprKind::IntLit(_) | HirExprKind::FloatLit(_) | HirExprKind::BoolLit(_) => true,
        HirExprKind::Var(n) => n != vname,
        HirExprKind::Unary { op: UnaryOp::Neg | UnaryOp::Not, operand } => {
            is_pure_trap_free_allowing_vec_idx(operand, vname, idx_var)
        }
        HirExprKind::Cast { expr, .. } => is_pure_trap_free_allowing_vec_idx(expr, vname, idx_var),
        HirExprKind::Binary { op, lhs, rhs } => {
            if matches!(op, BinOp::Div | BinOp::Rem) {
                let safe_div = matches!(&rhs.kind, HirExprKind::IntLit(c) if *c != 0 && *c != -1);
                if !safe_div {
                    return false;
                }
            }
            is_pure_trap_free_allowing_vec_idx(lhs, vname, idx_var)
                && is_pure_trap_free_allowing_vec_idx(rhs, vname, idx_var)
        }
        _ => false,
    }
}

fn stmt_is_pure_trap_free_local(s: &HirStmt) -> bool {
    match s {
        HirStmt::Let { value, .. } => is_pure_trap_free(value),
        HirStmt::Assign { target: HirLValue::Var { .. }, value, .. } => is_pure_trap_free(value),
        _ => false,
    }
}

fn consumer_unconditionally_evals_vec_idx_trap_free(
    b: &HirBlock,
    vname: &str,
    idx_var: &str,
) -> bool {
    if b.tail_expr.is_some() || count_vec_index_in_block(b, vname, idx_var) < 1 {
        return false;
    }
    b.stmts.iter().all(|s| match s {
        HirStmt::Let { name, value, .. } => {
            name != idx_var && is_pure_trap_free_allowing_vec_idx(value, vname, idx_var)
        }
        HirStmt::Assign { target: HirLValue::Var { name, .. }, value, .. } => {
            name != vname
                && name != idx_var
                && is_pure_trap_free_allowing_vec_idx(value, vname, idx_var)
        }
        _ => false,
    })
}

fn extract_producer_push(p_body: &HirBlock, p_var: &str, vname: &str) -> Option<HirExpr> {
    let (leading_stmts, push_expr) = if let Some(te) = p_body.tail_expr.as_deref() {
        (&p_body.stmts[..], te)
    } else if !p_body.stmts.is_empty() {
        if let HirStmt::Expr(pe) = p_body.stmts.last().unwrap() {
            (&p_body.stmts[..p_body.stmts.len() - 1], pe)
        } else {
            return None;
        }
    } else {
        return None;
    };

    let HirExprKind::VecPush { vec, value } = &push_expr.kind else {
        return None;
    };
    if !matches!(&vec.kind, HirExprKind::Var(n) if n == vname) {
        return None;
    }

    let mut expanded = value.as_ref().clone();
    for st in leading_stmts.iter().rev() {
        match st {
            HirStmt::Let { name, mutable: false, value: lval, .. }
                if name != p_var && name != vname && !expr_refs_var(lval, vname) =>
            {
                if expr_refs_var(&expanded, name) {
                    if !is_pure_may_div_trap(lval) {
                        return None;
                    }
                    subst_var_in_expr(&mut expanded, name, lval);
                } else if !is_pure_trap_free(lval) {
                    return None;
                }
            }
            _ => return None,
        }
    }
    Some(expanded)
}

pub(crate) fn is_pure_trap_free(e: &HirExpr) -> bool {
    match &e.kind {
        HirExprKind::IntLit(_)
        | HirExprKind::FloatLit(_)
        | HirExprKind::BoolLit(_)
        | HirExprKind::Var(_) => true,
        HirExprKind::Unary { op: UnaryOp::Neg | UnaryOp::Not, operand } => is_pure_trap_free(operand),
        HirExprKind::Cast { expr, .. } => is_pure_trap_free(expr),
        HirExprKind::Binary { op, lhs, rhs } => {
            if matches!(op, BinOp::Div | BinOp::Rem) {
                let safe_div = matches!(&rhs.kind, HirExprKind::IntLit(c) if *c != 0 && *c != -1);
                if !safe_div {
                    return false;
                }
            }
            is_pure_trap_free(lhs) && is_pure_trap_free(rhs)
        }
        _ => false,
    }
}

pub(crate) fn collect_expr_vars(e: &HirExpr, out: &mut HashSet<String>) {
    match &e.kind {
        HirExprKind::Var(n) => {
            out.insert(n.clone());
        }
        HirExprKind::Unary { operand, .. }
        | HirExprKind::Cast { expr: operand, .. }
        | HirExprKind::Field { base: operand, .. }
        | HirExprKind::VecLen { vec: operand }
        | HirExprKind::TableLen { table: operand, .. }
        | HirExprKind::StrLen { str_expr: operand } => collect_expr_vars(operand, out),
        HirExprKind::Binary { lhs, rhs, .. } => {
            collect_expr_vars(lhs, out);
            collect_expr_vars(rhs, out);
        }
        HirExprKind::VecIndex { vec, index } => {
            collect_expr_vars(vec, out);
            collect_expr_vars(index, out);
        }
        HirExprKind::VecSlice { base, start, end } => {
            collect_expr_vars(base, out);
            collect_expr_vars(start, out);
            collect_expr_vars(end, out);
        }
        HirExprKind::Call { args, .. } => {
            for (_, a) in args {
                collect_expr_vars(a, out);
            }
        }
        HirExprKind::StructLit { fields, .. } => {
            for (_, fe) in fields {
                collect_expr_vars(fe, out);
            }
        }
        HirExprKind::EnumLit { payload, .. } => {
            for pe in payload {
                collect_expr_vars(pe, out);
            }
        }
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            collect_expr_vars(cond, out);
            collect_block_vars(then_block, out);
            collect_block_vars(else_block, out);
        }
        _ => {}
    }
}

fn collect_block_vars(b: &HirBlock, out: &mut HashSet<String>) {
    for s in &b.stmts {
        match s {
            HirStmt::Let { value, .. } | HirStmt::Expr(value) | HirStmt::Assert { cond: value, .. } => {
                collect_expr_vars(value, out);
            }
            HirStmt::Assign { target, value, .. } => {
                collect_lvalue_vars(target, out);
                collect_expr_vars(value, out);
            }
            HirStmt::If { cond, then_block, else_block, .. } => {
                collect_expr_vars(cond, out);
                collect_block_vars(then_block, out);
                if let Some(eb) = else_block {
                    collect_block_vars(eb, out);
                }
            }
            HirStmt::While { cond, body, .. } => {
                collect_expr_vars(cond, out);
                collect_block_vars(body, out);
            }
            HirStmt::ForRange { start, end, body, .. } => {
                collect_expr_vars(start, out);
                collect_expr_vars(end, out);
                collect_block_vars(body, out);
            }
            HirStmt::Return { value: Some(v), .. } => collect_expr_vars(v, out),
            _ => {}
        }
    }
    if let Some(t) = &b.tail_expr {
        collect_expr_vars(t, out);
    }
}

fn collect_lvalue_vars(lv: &HirLValue, out: &mut HashSet<String>) {
    match lv {
        HirLValue::Var { name, .. } => {
            out.insert(name.clone());
        }
        HirLValue::Field { base, .. } => collect_lvalue_vars(base, out),
        HirLValue::VecIndex { base, index, .. } => {
            collect_lvalue_vars(base, out);
            collect_expr_vars(index, out);
        }
        HirLValue::TableColIndex { table_var, index, .. } => {
            out.insert(table_var.clone());
            collect_expr_vars(index, out);
        }
        HirLValue::SharedIndex { row, col, .. } => {
            collect_expr_vars(row, out);
            if let Some(c) = col {
                collect_expr_vars(c, out);
            }
        }
    }
}

pub(crate) fn expr_refs_var(e: &HirExpr, name: &str) -> bool {
    let mut vars = HashSet::new();
    collect_expr_vars(e, &mut vars);
    vars.contains(name)
}

fn stmt_refs_var(s: &HirStmt, name: &str) -> bool {
    let mut vars = HashSet::new();
    match s {
        HirStmt::Let { value, .. } | HirStmt::Expr(value) | HirStmt::Assert { cond: value, .. } => {
            collect_expr_vars(value, &mut vars);
        }
        HirStmt::Assign { target, value, .. } => {
            collect_lvalue_vars(target, &mut vars);
            collect_expr_vars(value, &mut vars);
        }
        HirStmt::If { cond, then_block, else_block, .. } => {
            collect_expr_vars(cond, &mut vars);
            collect_block_vars(then_block, &mut vars);
            if let Some(eb) = else_block {
                collect_block_vars(eb, &mut vars);
            }
        }
        HirStmt::While { cond, body, .. } => {
            collect_expr_vars(cond, &mut vars);
            collect_block_vars(body, &mut vars);
        }
        HirStmt::ForRange { start, end, body, .. } => {
            collect_expr_vars(start, &mut vars);
            collect_expr_vars(end, &mut vars);
            collect_block_vars(body, &mut vars);
        }
        HirStmt::Return { value: Some(v), .. } => collect_expr_vars(v, &mut vars),
        HirStmt::Become { args, .. } => {
            for (_, a) in args {
                collect_expr_vars(a, &mut vars);
            }
        }
        _ => {}
    }
    vars.contains(name)
}

fn stmt_mutates_any(s: &HirStmt, vars: &HashSet<String>) -> bool {
    if vars.is_empty() {
        return false;
    }
    match s {
        HirStmt::Assign { target, .. } => {
            let mut r = HashSet::new();
            collect_lvalue_vars(target, &mut r);
            r.iter().any(|x| vars.contains(x))
        }
        HirStmt::If { then_block, else_block, .. } => {
            block_mutates_any(then_block, vars)
                || else_block.as_ref().is_some_and(|e| block_mutates_any(e, vars))
        }
        HirStmt::While { body, .. } | HirStmt::ForRange { body, .. } | HirStmt::GpuFor2D { body, .. } => {
            block_mutates_any(body, vars)
        }
        _ => false,
    }
}

fn block_mutates_any(b: &HirBlock, vars: &HashSet<String>) -> bool {
    b.stmts.iter().any(|s| stmt_mutates_any(s, vars))
}

fn block_mutates_var(b: &HirBlock, name: &str) -> bool {
    let mut s = HashSet::new();
    s.insert(name.to_string());
    block_mutates_any(b, &s)
}

fn expr_uses_vec_only_at_idx(e: &HirExpr, vname: &str, idx_var: &str) -> bool {
    match &e.kind {
        HirExprKind::Var(n) => n != vname,
        HirExprKind::VecIndex { vec, index } => {
            if matches!(&vec.kind, HirExprKind::Var(n) if n == vname) {
                matches!(&index.kind, HirExprKind::Var(iv) if iv == idx_var)
            } else {
                expr_uses_vec_only_at_idx(vec, vname, idx_var)
                    && expr_uses_vec_only_at_idx(index, vname, idx_var)
            }
        }
        HirExprKind::Binary { lhs, rhs, .. } => {
            expr_uses_vec_only_at_idx(lhs, vname, idx_var)
                && expr_uses_vec_only_at_idx(rhs, vname, idx_var)
        }
        HirExprKind::Unary { operand, .. } | HirExprKind::Cast { expr: operand, .. } => {
            expr_uses_vec_only_at_idx(operand, vname, idx_var)
        }
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            expr_uses_vec_only_at_idx(cond, vname, idx_var)
                && block_uses_vec_only_at_idx(then_block, vname, idx_var)
                && block_uses_vec_only_at_idx(else_block, vname, idx_var)
        }
        HirExprKind::Call { args, .. } => args
            .iter()
            .all(|(_, a)| expr_uses_vec_only_at_idx(a, vname, idx_var)),
        _ => !expr_refs_var(e, vname),
    }
}

fn lvalue_uses_vec_ok(lv: &HirLValue, vname: &str) -> bool {
    match lv {
        HirLValue::Var { name, .. } => name != vname,
        HirLValue::Field { base, .. } => lvalue_uses_vec_ok(base, vname),
        HirLValue::VecIndex { base, index, .. } => {
            lvalue_uses_vec_ok(base, vname) && !expr_refs_var(index, vname)
        }
        HirLValue::TableColIndex { index, .. } => !expr_refs_var(index, vname),
        HirLValue::SharedIndex { row, col, .. } => {
            !expr_refs_var(row, vname) && col.as_ref().is_none_or(|c| !expr_refs_var(c, vname))
        }
    }
}

fn block_uses_vec_only_at_idx(b: &HirBlock, vname: &str, idx_var: &str) -> bool {
    for s in &b.stmts {
        match s {
            HirStmt::Let { name, value, .. } => {
                if name == idx_var || !expr_uses_vec_only_at_idx(value, vname, idx_var) {
                    return false;
                }
            }
            HirStmt::Assign { target, value, .. } => {
                if !lvalue_uses_vec_ok(target, vname)
                    || !expr_uses_vec_only_at_idx(value, vname, idx_var)
                {
                    return false;
                }
            }
            HirStmt::Expr(e) | HirStmt::Assert { cond: e, .. } | HirStmt::Return { value: Some(e), .. } => {
                if !expr_uses_vec_only_at_idx(e, vname, idx_var) {
                    return false;
                }
            }
            HirStmt::If { cond, then_block, else_block, .. } => {
                if !expr_uses_vec_only_at_idx(cond, vname, idx_var)
                    || !block_uses_vec_only_at_idx(then_block, vname, idx_var)
                    || else_block
                        .as_ref()
                        .is_some_and(|e| !block_uses_vec_only_at_idx(e, vname, idx_var))
                {
                    return false;
                }
            }
            HirStmt::While { cond, body, .. } => {
                if !expr_uses_vec_only_at_idx(cond, vname, idx_var)
                    || !block_uses_vec_only_at_idx(body, vname, idx_var)
                {
                    return false;
                }
            }
            HirStmt::ForRange { var, start, end, body, .. } => {
                if var == idx_var
                    || !expr_uses_vec_only_at_idx(start, vname, idx_var)
                    || !expr_uses_vec_only_at_idx(end, vname, idx_var)
                    || !block_uses_vec_only_at_idx(body, vname, idx_var)
                {
                    return false;
                }
            }
            _ => {
                if stmt_refs_var(s, vname) {
                    return false;
                }
            }
        }
    }
    b.tail_expr
        .as_deref()
        .is_none_or(|t| expr_uses_vec_only_at_idx(t, vname, idx_var))
}

fn block_refs_var(b: &HirBlock, name: &str) -> bool {
    b.stmts.iter().any(|s| stmt_refs_var(s, name))
        || b.tail_expr.as_deref().is_some_and(|t| expr_refs_var(t, name))
}

pub(crate) fn subst_var_in_expr(e: &mut HirExpr, name: &str, replacement: &HirExpr) {
    match &mut e.kind {
        HirExprKind::Var(n) if n == name => {
            *e = replacement.clone();
        }
        HirExprKind::Unary { operand, .. }
        | HirExprKind::Cast { expr: operand, .. }
        | HirExprKind::Field { base: operand, .. }
        | HirExprKind::VecLen { vec: operand }
        | HirExprKind::TableLen { table: operand, .. }
        | HirExprKind::StrLen { str_expr: operand } => {
            subst_var_in_expr(operand, name, replacement);
        }
        HirExprKind::Binary { lhs, rhs, .. } => {
            subst_var_in_expr(lhs, name, replacement);
            subst_var_in_expr(rhs, name, replacement);
        }
        HirExprKind::VecIndex { vec, index } => {
            subst_var_in_expr(vec, name, replacement);
            subst_var_in_expr(index, name, replacement);
        }
        HirExprKind::VecSlice { base, start, end } => {
            subst_var_in_expr(base, name, replacement);
            subst_var_in_expr(start, name, replacement);
            subst_var_in_expr(end, name, replacement);
        }
        HirExprKind::Call { args, .. } => {
            for (_, a) in args {
                subst_var_in_expr(a, name, replacement);
            }
        }
        HirExprKind::StructLit { fields, .. } => {
            for (_, fe) in fields {
                subst_var_in_expr(fe, name, replacement);
            }
        }
        HirExprKind::EnumLit { payload, .. } => {
            for pe in payload {
                subst_var_in_expr(pe, name, replacement);
            }
        }
        _ => {}
    }
}

fn count_vec_index_in_expr(e: &HirExpr, vname: &str, idx_var: &str) -> usize {
    match &e.kind {
        HirExprKind::VecIndex { vec, index }
            if matches!(&vec.kind, HirExprKind::Var(n) if n == vname)
                && matches!(&index.kind, HirExprKind::Var(iv) if iv == idx_var) => 1,
        HirExprKind::Binary { lhs, rhs, .. } => {
            count_vec_index_in_expr(lhs, vname, idx_var)
                + count_vec_index_in_expr(rhs, vname, idx_var)
        }
        HirExprKind::Unary { operand, .. } | HirExprKind::Cast { expr: operand, .. } => {
            count_vec_index_in_expr(operand, vname, idx_var)
        }
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            count_vec_index_in_expr(cond, vname, idx_var)
                + count_vec_index_in_block(then_block, vname, idx_var)
                + count_vec_index_in_block(else_block, vname, idx_var)
        }
        HirExprKind::Call { args, .. } => args
            .iter()
            .map(|(_, a)| count_vec_index_in_expr(a, vname, idx_var))
            .sum(),
        _ => 0,
    }
}

fn count_vec_index_in_block(b: &HirBlock, vname: &str, idx_var: &str) -> usize {
    let mut n = 0usize;
    for s in &b.stmts {
        match s {
            HirStmt::Let { value, .. }
            | HirStmt::Assign { value, .. }
            | HirStmt::Expr(value)
            | HirStmt::Assert { cond: value, .. }
            | HirStmt::Return { value: Some(value), .. } => {
                n += count_vec_index_in_expr(value, vname, idx_var);
            }
            HirStmt::If { cond, then_block, else_block, .. } => {
                n += count_vec_index_in_expr(cond, vname, idx_var)
                    + count_vec_index_in_block(then_block, vname, idx_var)
                    + else_block.as_ref().map_or(0, |eb| count_vec_index_in_block(eb, vname, idx_var));
            }
            HirStmt::While { cond, body, .. } => {
                n += count_vec_index_in_expr(cond, vname, idx_var)
                    + count_vec_index_in_block(body, vname, idx_var);
            }
            HirStmt::ForRange { start, end, body, .. } => {
                n += count_vec_index_in_expr(start, vname, idx_var)
                    + count_vec_index_in_expr(end, vname, idx_var)
                    + count_vec_index_in_block(body, vname, idx_var);
            }
            _ => {}
        }
    }
    if let Some(t) = &b.tail_expr {
        n += count_vec_index_in_expr(t, vname, idx_var);
    }
    n
}

fn replace_vec_index_with_expr_in_expr(e: &mut HirExpr, vname: &str, idx_var: &str, replacement: &HirExpr) {
    match &mut e.kind {
        HirExprKind::VecIndex { vec, index }
            if matches!(&vec.kind, HirExprKind::Var(n) if n == vname)
                && matches!(&index.kind, HirExprKind::Var(iv) if iv == idx_var) =>
        {
            *e = replacement.clone();
        }
        HirExprKind::Binary { lhs, rhs, .. } => {
            replace_vec_index_with_expr_in_expr(lhs, vname, idx_var, replacement);
            replace_vec_index_with_expr_in_expr(rhs, vname, idx_var, replacement);
        }
        HirExprKind::Unary { operand, .. } | HirExprKind::Cast { expr: operand, .. } => {
            replace_vec_index_with_expr_in_expr(operand, vname, idx_var, replacement);
        }
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            replace_vec_index_with_expr_in_expr(cond, vname, idx_var, replacement);
            replace_vec_index_with_expr_in_block(then_block, vname, idx_var, replacement);
            replace_vec_index_with_expr_in_block(else_block, vname, idx_var, replacement);
        }
        HirExprKind::Call { args, .. } => {
            for (_, a) in args {
                replace_vec_index_with_expr_in_expr(a, vname, idx_var, replacement);
            }
        }
        _ => {}
    }
}

fn replace_vec_index_with_expr_in_block(b: &mut HirBlock, vname: &str, idx_var: &str, replacement: &HirExpr) {
    for s in &mut b.stmts {
        match s {
            HirStmt::Let { value, .. }
            | HirStmt::Assign { value, .. }
            | HirStmt::Expr(value)
            | HirStmt::Assert { cond: value, .. }
            | HirStmt::Return { value: Some(value), .. } => {
                replace_vec_index_with_expr_in_expr(value, vname, idx_var, replacement);
            }
            HirStmt::If { cond, then_block, else_block, .. } => {
                replace_vec_index_with_expr_in_expr(cond, vname, idx_var, replacement);
                replace_vec_index_with_expr_in_block(then_block, vname, idx_var, replacement);
                if let Some(eb) = else_block {
                    replace_vec_index_with_expr_in_block(eb, vname, idx_var, replacement);
                }
            }
            HirStmt::While { cond, body, .. } => {
                replace_vec_index_with_expr_in_expr(cond, vname, idx_var, replacement);
                replace_vec_index_with_expr_in_block(body, vname, idx_var, replacement);
            }
            HirStmt::ForRange { start, end, body, .. } => {
                replace_vec_index_with_expr_in_expr(start, vname, idx_var, replacement);
                replace_vec_index_with_expr_in_expr(end, vname, idx_var, replacement);
                replace_vec_index_with_expr_in_block(body, vname, idx_var, replacement);
            }
            _ => {}
        }
    }
    if let Some(t) = &mut b.tail_expr {
        replace_vec_index_with_expr_in_expr(t, vname, idx_var, replacement);
    }
}

fn replace_vec_index_in_expr(e: &mut HirExpr, vname: &str, idx_var: &str, val_tmp: &str, elem_ty: &Ty) {
    match &mut e.kind {
        HirExprKind::VecIndex { vec, index }
            if matches!(&vec.kind, HirExprKind::Var(n) if n == vname)
                && matches!(&index.kind, HirExprKind::Var(iv) if iv == idx_var) =>
        {
            e.kind = HirExprKind::Var(val_tmp.to_string());
            e.ty = elem_ty.clone();
        }
        HirExprKind::Binary { lhs, rhs, .. } => {
            replace_vec_index_in_expr(lhs, vname, idx_var, val_tmp, elem_ty);
            replace_vec_index_in_expr(rhs, vname, idx_var, val_tmp, elem_ty);
        }
        HirExprKind::Unary { operand, .. } | HirExprKind::Cast { expr: operand, .. } => {
            replace_vec_index_in_expr(operand, vname, idx_var, val_tmp, elem_ty);
        }
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            replace_vec_index_in_expr(cond, vname, idx_var, val_tmp, elem_ty);
            replace_vec_index_in_block(then_block, vname, idx_var, val_tmp, elem_ty);
            replace_vec_index_in_block(else_block, vname, idx_var, val_tmp, elem_ty);
        }
        HirExprKind::Call { args, .. } => {
            for (_, a) in args {
                replace_vec_index_in_expr(a, vname, idx_var, val_tmp, elem_ty);
            }
        }
        _ => {}
    }
}

fn replace_vec_index_in_block(b: &mut HirBlock, vname: &str, idx_var: &str, val_tmp: &str, elem_ty: &Ty) {
    for s in &mut b.stmts {
        match s {
            HirStmt::Let { value, .. }
            | HirStmt::Assign { value, .. }
            | HirStmt::Expr(value)
            | HirStmt::Assert { cond: value, .. }
            | HirStmt::Return { value: Some(value), .. } => {
                replace_vec_index_in_expr(value, vname, idx_var, val_tmp, elem_ty);
            }
            HirStmt::If { cond, then_block, else_block, .. } => {
                replace_vec_index_in_expr(cond, vname, idx_var, val_tmp, elem_ty);
                replace_vec_index_in_block(then_block, vname, idx_var, val_tmp, elem_ty);
                if let Some(eb) = else_block {
                    replace_vec_index_in_block(eb, vname, idx_var, val_tmp, elem_ty);
                }
            }
            HirStmt::While { cond, body, .. } => {
                replace_vec_index_in_expr(cond, vname, idx_var, val_tmp, elem_ty);
                replace_vec_index_in_block(body, vname, idx_var, val_tmp, elem_ty);
            }
            HirStmt::ForRange { start, end, body, .. } => {
                replace_vec_index_in_expr(start, vname, idx_var, val_tmp, elem_ty);
                replace_vec_index_in_expr(end, vname, idx_var, val_tmp, elem_ty);
                replace_vec_index_in_block(body, vname, idx_var, val_tmp, elem_ty);
            }
            _ => {}
        }
    }
    if let Some(t) = &mut b.tail_expr {
        replace_vec_index_in_expr(t, vname, idx_var, val_tmp, elem_ty);
    }
}
