use std::collections::HashMap;

use zelo_syntax::ast::{AssignOp, BinOp, ExecSpace, ParamMode, UnaryOp};
use zelo_syntax::diag::Span;
use zelo_syntax::hir::*;

use crate::vec_fusion::{expr_refs_var, is_pure_may_div_trap, is_pure_trap_free, subst_var_in_expr};
use crate::OptStats;

/// General Algebraic Loop Closed-Form & Tail-Call Normalization pass.
///
/// 1. Normalizes simple scalar tail-recursive functions into iterative `while` loops.
/// 2. Rewrites wrapping / power-of-2-masked affine recurrences (`x = (a * x + b) [& mask]`)
///    in `for` and `while` loops into O(log N) `__rt_affine_pow_u64`.
/// 3. Rewrites pure affine sums (`acc += a * i + b`) into O(1) `__rt_arith_sum_i64`.
/// 4. Rewrites periodic affine modulo sums (`acc += (a * i + b) % m`) into O(log M)
///    guarded Euclidean `floor_sum` (`__rt_can_affine_mod_sum` / `__rt_affine_mod_sum`).
pub fn run_loop_closed_form(prog: &mut HirProgram, stats: &mut OptStats) {
    let mut seq = 0usize;
    for func in &mut prog.functions {
        normalize_tail_rec(func, &mut seq);
        rewrite_block(&mut func.body, &mut seq, stats);
    }
}

fn normalize_tail_rec(func: &mut HirFn, seq: &mut usize) {
    if func.params.is_empty()
        || !func.params.iter().all(|p| p.mode == ParamMode::Read && p.ty.is_int())
        || !func.ret_ty.is_int()
    {
        return;
    }
    let fn_name = func.name.clone();
    let extract_base = |blk: &HirBlock| -> Option<HirExpr> {
        if blk.tail_expr.is_none() && blk.stmts.len() == 1 {
            if let HirStmt::Return { value: Some(base), .. } = &blk.stmts[0] {
                return Some(base.clone());
            }
        } else if blk.stmts.is_empty() {
            if let Some(base) = blk.tail_expr.as_deref() {
                return Some(base.clone());
            }
        }
        None
    };
    let (exit_cond, base_expr, next_args, span) = if func.body.tail_expr.is_none()
        && func.body.stmts.len() == 2
    {
        match (&func.body.stmts[0], &func.body.stmts[1]) {
            (
                HirStmt::If {
                    cond,
                    then_block,
                    else_block: None,
                    span,
                },
                HirStmt::Return {
                    value: Some(HirExpr {
                        kind: HirExprKind::Call { callee, args },
                        ..
                    }),
                    ..
                },
            ) if callee == &fn_name && args.len() == func.params.len() => {
                let Some(base) = extract_base(then_block) else { return; };
                (cond.clone(), base, args.clone(), *span)
            }
            (
                HirStmt::If {
                    cond,
                    then_block,
                    else_block: None,
                    span,
                },
                HirStmt::Become { callee, args, .. },
            ) if callee == &fn_name && args.len() == func.params.len() => {
                let Some(base) = extract_base(then_block) else { return; };
                (cond.clone(), base, args.clone(), *span)
            }
            _ => return,
        }
    } else if func.body.stmts.len() == 1 && func.body.tail_expr.is_some() {
        match (&func.body.stmts[0], func.body.tail_expr.as_deref()) {
            (
                HirStmt::If {
                    cond,
                    then_block,
                    else_block: None,
                    span,
                },
                Some(HirExpr {
                    kind: HirExprKind::Call { callee, args },
                    ..
                }),
            ) if callee == &fn_name && args.len() == func.params.len() => {
                let Some(base) = extract_base(then_block) else { return; };
                (cond.clone(), base, args.clone(), *span)
            }
            _ => return,
        }
    } else if func.body.stmts.is_empty() {
        if let Some(te) = &func.body.tail_expr {
            if let HirExprKind::IfExpr { cond, then_block, else_block } = &te.kind {
                if let (
                    Some(base),
                    Some(HirExpr {
                        kind: HirExprKind::Call { callee, args },
                        ..
                    }),
                ) = (then_block.tail_expr.as_deref(), else_block.tail_expr.as_deref())
                {
                    if then_block.stmts.is_empty()
                        && else_block.stmts.is_empty()
                        && callee == &fn_name
                        && args.len() == func.params.len()
                    {
                        (cond.as_ref().clone(), base.clone(), args.clone(), te.span)
                    } else {
                        return;
                    }
                } else {
                    return;
                }
            } else {
                return;
            }
        } else {
            return;
        }
    } else {
        return;
    };

    if !is_pure_trap_free(&exit_cond)
        || !is_pure_trap_free(&base_expr)
        || !next_args.iter().all(|(_, a)| is_pure_trap_free(a))
    {
        return;
    }

    let sid = *seq;
    *seq += 1;
    let mut subst = HashMap::new();
    let mut stmts = Vec::new();
    let mut shadow_names = Vec::new();
    for (idx, p) in func.params.iter().enumerate() {
        let sn = format!("__tr_p_{}_{}", sid, idx);
        subst.insert(p.name.clone(), sn.clone());
        shadow_names.push((sn.clone(), p.ty.clone()));
        stmts.push(HirStmt::Let {
            name: sn,
            mutable: true,
            ty: p.ty.clone(),
            value: HirExpr {
                kind: HirExprKind::Var(p.name.clone()),
                ty: p.ty.clone(),
                span,
            },
            span,
        });
    }

    let mut w_cond = exit_cond;
    subst_vars(&mut w_cond, &subst);
    let neg_cond = match w_cond.kind {
        HirExprKind::Binary { op: BinOp::Le, lhs, rhs } => HirExpr {
            kind: HirExprKind::Binary { op: BinOp::Gt, lhs, rhs },
            ty: Ty::Bool,
            span,
        },
        HirExprKind::Binary { op: BinOp::Lt, lhs, rhs } => HirExpr {
            kind: HirExprKind::Binary { op: BinOp::Ge, lhs, rhs },
            ty: Ty::Bool,
            span,
        },
        HirExprKind::Binary { op: BinOp::Ge, lhs, rhs } => HirExpr {
            kind: HirExprKind::Binary { op: BinOp::Lt, lhs, rhs },
            ty: Ty::Bool,
            span,
        },
        HirExprKind::Binary { op: BinOp::Gt, lhs, rhs } => HirExpr {
            kind: HirExprKind::Binary { op: BinOp::Le, lhs, rhs },
            ty: Ty::Bool,
            span,
        },
        HirExprKind::Binary { op: BinOp::Eq, lhs, rhs } => HirExpr {
            kind: HirExprKind::Binary { op: BinOp::Ne, lhs, rhs },
            ty: Ty::Bool,
            span,
        },
        HirExprKind::Binary { op: BinOp::Ne, lhs, rhs } => HirExpr {
            kind: HirExprKind::Binary { op: BinOp::Eq, lhs, rhs },
            ty: Ty::Bool,
            span,
        },
        _ => HirExpr {
            kind: HirExprKind::Unary {
                op: UnaryOp::Not,
                operand: Box::new(w_cond),
            },
            ty: Ty::Bool,
            span,
        },
    };

    // Emit direct in-place assignments when parameters don't cross-depend on each other
    // (exposes clean 2-stmt `while` bodies directly to `try_close_while_affine`!).
    let mut direct_ok = shadow_names.len() == 2;
    if direct_ok {
        let mut na0 = next_args[0].1.clone();
        let mut na1 = next_args[1].1.clone();
        subst_vars(&mut na0, &subst);
        subst_vars(&mut na1, &subst);
        if expr_refs_var(&na0, &shadow_names[1].0) || expr_refs_var(&na1, &shadow_names[0].0) {
            direct_ok = false;
        }
    }
    let mut w_body_stmts = Vec::new();
    if direct_ok {
        for ((_, arg), (sn, ty)) in next_args.iter().zip(shadow_names.iter()) {
            let mut na = arg.clone();
            subst_vars(&mut na, &subst);
            w_body_stmts.push(HirStmt::Assign {
                target: HirLValue::Var {
                    name: sn.clone(),
                    ty: ty.clone(),
                    span,
                },
                op: AssignOp::Assign,
                value: na,
                span,
            });
        }
    } else {
        let mut tmp_names = Vec::new();
        for (idx, ((_, arg), (_, ty))) in next_args.iter().zip(shadow_names.iter()).enumerate() {
            let mut na = arg.clone();
            subst_vars(&mut na, &subst);
            let tn = format!("__tr_n_{}_{}", sid, idx);
            tmp_names.push(tn.clone());
            w_body_stmts.push(HirStmt::Let {
                name: tn,
                mutable: false,
                ty: ty.clone(),
                value: na,
                span,
            });
        }
        for ((sn, ty), tn) in shadow_names.iter().zip(tmp_names.iter()) {
            w_body_stmts.push(HirStmt::Assign {
                target: HirLValue::Var {
                    name: sn.clone(),
                    ty: ty.clone(),
                    span,
                },
                op: AssignOp::Assign,
                value: HirExpr {
                    kind: HirExprKind::Var(tn.clone()),
                    ty: ty.clone(),
                    span,
                },
                span,
            });
        }
    }
    stmts.push(HirStmt::While {
        cond: neg_cond,
        body: HirBlock {
            stmts: w_body_stmts,
            tail_expr: None,
            ty: Ty::Void,
            span,
        },
        span,
    });
    let mut w_base = base_expr;
    subst_vars(&mut w_base, &subst);
    stmts.push(HirStmt::Return {
        value: Some(w_base),
        span,
    });
    func.body.stmts = stmts;
    func.body.tail_expr = None;
}

fn subst_vars(e: &mut HirExpr, map: &HashMap<String, String>) {
    match &mut e.kind {
        HirExprKind::Var(n) => {
            if let Some(nn) = map.get(n) {
                *n = nn.clone();
            }
        }
        HirExprKind::Binary { lhs, rhs, .. } => {
            subst_vars(lhs, map);
            subst_vars(rhs, map);
        }
        HirExprKind::Unary { operand, .. } | HirExprKind::Cast { expr: operand, .. } => {
            subst_vars(operand, map);
        }
        _ => {}
    }
}

fn rewrite_expr(expr: &mut HirExpr, seq: &mut usize, stats: &mut OptStats) {
    match &mut expr.kind {
        HirExprKind::IfExpr { then_block, else_block, cond } => {
            rewrite_expr(cond, seq, stats);
            rewrite_block(then_block, seq, stats);
            rewrite_block(else_block, seq, stats);
        }
        HirExprKind::Binary { lhs, rhs, .. } => {
            rewrite_expr(lhs, seq, stats);
            rewrite_expr(rhs, seq, stats);
        }
        HirExprKind::Unary { operand, .. } | HirExprKind::Cast { expr: operand, .. } => {
            rewrite_expr(operand, seq, stats);
        }
        HirExprKind::Call { args, .. } => {
            for (_, a) in args {
                rewrite_expr(a, seq, stats);
            }
        }
        _ => {}
    }
}

fn rewrite_block(blk: &mut HirBlock, seq: &mut usize, stats: &mut OptStats) {
    let mut out = Vec::with_capacity(blk.stmts.len());
    let stmts = std::mem::take(&mut blk.stmts);
    let mut i = 0usize;
    while i < stmts.len() {
        let mut s = stmts[i].clone();
        match &mut s {
            HirStmt::Let { value, .. } | HirStmt::Expr(value) => {
                rewrite_expr(value, seq, stats);
                out.push(s);
            }
            HirStmt::Assign { value, .. } => {
                rewrite_expr(value, seq, stats);
                out.push(s);
            }
            HirStmt::Return { value: Some(value), .. } => {
                rewrite_expr(value, seq, stats);
                out.push(s);
            }
            HirStmt::If { cond, then_block, else_block, .. } => {
                rewrite_expr(cond, seq, stats);
                rewrite_block(then_block, seq, stats);
                if let Some(eb) = else_block {
                    rewrite_block(eb, seq, stats);
                }
                out.push(s);
            }
            HirStmt::While { cond, body, span } => {
                rewrite_block(body, seq, stats);
                if let Some(closed) = try_close_while_affine(cond, body, *span, seq) {
                    stats.closed_form_loops += 1;
                    out.push(closed);
                } else {
                    out.push(s);
                }
            }
            HirStmt::ForRange { var, start, end, inclusive, exec, body, span } => {
                rewrite_block(body, seq, stats);
                if *exec == ExecSpace::Seq {
                    if let Some(closed) = try_close_for_affine_recurrence(var, start, end, *inclusive, body, *span, seq)
                        .or_else(|| try_close_for_sum_or_mod_sum(var, start, end, *inclusive, body, *span, seq))
                    {
                        stats.closed_form_loops += 1;
                        out.push(closed);
                        i += 1;
                        continue;
                    }
                }
                out.push(s);
            }
            HirStmt::GpuFor2D { body, .. } => {
                rewrite_block(body, seq, stats);
                out.push(s);
            }
            _ => out.push(s),
        }
        i += 1;
    }
    blk.stmts = out;
    if let Some(ref mut t) = blk.tail_expr {
        rewrite_expr(t, seq, stats);
    }
}

/// Matches `x = a * x + b`, `x = x * a + b`, `x = x + b`, `x = (a * x + b) & mask` (with power-of-2-minus-1 mask).
fn extract_affine_step(
    target_var: &str,
    op: AssignOp,
    rhs: &HirExpr,
    span: Span,
) -> Option<(HirExpr, HirExpr, Option<i64>)> {
    let one = HirExpr { kind: HirExprKind::IntLit(1), ty: Ty::I64, span };
    let zero = HirExpr { kind: HirExprKind::IntLit(0), ty: Ty::I64, span };
    match op {
        AssignOp::AddAssign => {
            if is_pure_trap_free(rhs) && !expr_refs_var(rhs, target_var) {
                Some((one, rhs.clone(), None))
            } else {
                None
            }
        }
        AssignOp::SubAssign => {
            if is_pure_trap_free(rhs) && !expr_refs_var(rhs, target_var) {
                let neg = HirExpr {
                    kind: HirExprKind::Unary { op: UnaryOp::Neg, operand: Box::new(rhs.clone()) },
                    ty: Ty::I64,
                    span,
                };
                Some((one, neg, None))
            } else {
                None
            }
        }
        AssignOp::MulAssign => {
            if is_pure_trap_free(rhs) && !expr_refs_var(rhs, target_var) {
                Some((rhs.clone(), zero, None))
            } else {
                None
            }
        }
        AssignOp::Assign => {
            let (inner, mask) = match &rhs.kind {
                HirExprKind::Binary { op: BinOp::BitAnd, lhs, rhs: mr } => {
                    if let HirExprKind::IntLit(m) = mr.kind {
                        if m > 0 && (m as u64 & ((m as u64).wrapping_add(1))) == 0 {
                            (lhs.as_ref(), Some(m))
                        } else {
                            return None;
                        }
                    } else {
                        return None;
                    }
                }
                _ => (rhs, None),
            };
            let (a, b) = decompose_linear_in_var(inner, target_var, span)?;
            Some((a, b, mask))
        }
        _ => None,
    }
}

/// Decomposes `expr` into `(a, b)` such that `expr == a * var + b`, with `a, b` pure, trap-free, and free of `var`.
fn decompose_linear_in_var(expr: &HirExpr, var: &str, span: Span) -> Option<(HirExpr, HirExpr)> {
    let one = HirExpr { kind: HirExprKind::IntLit(1), ty: Ty::I64, span };
    let zero = HirExpr { kind: HirExprKind::IntLit(0), ty: Ty::I64, span };
    if matches!(&expr.kind, HirExprKind::Var(n) if n == var) {
        return Some((one, zero));
    }
    if is_pure_trap_free(expr) && !expr_refs_var(expr, var) {
        return Some((zero, expr.clone()));
    }
    if let HirExprKind::Binary { op, lhs, rhs } = &expr.kind {
        match op {
            BinOp::Add => {
                if let (Some((a1, b1)), Some((a2, b2))) = (
                    decompose_linear_in_var(lhs, var, span),
                    decompose_linear_in_var(rhs, var, span),
                ) {
                    let a = combine_bin(BinOp::Add, a1, a2, span);
                    let b = combine_bin(BinOp::Add, b1, b2, span);
                    return Some((a, b));
                }
            }
            BinOp::Sub => {
                if let (Some((a1, b1)), Some((a2, b2))) = (
                    decompose_linear_in_var(lhs, var, span),
                    decompose_linear_in_var(rhs, var, span),
                ) {
                    let a = combine_bin(BinOp::Sub, a1, a2, span);
                    let b = combine_bin(BinOp::Sub, b1, b2, span);
                    return Some((a, b));
                }
            }
            BinOp::Mul => {
                if is_pure_trap_free(lhs) && !expr_refs_var(lhs, var) {
                    let (a2, b2) = decompose_linear_in_var(rhs, var, span)?;
                    return Some((
                        combine_bin(BinOp::Mul, lhs.as_ref().clone(), a2, span),
                        combine_bin(BinOp::Mul, lhs.as_ref().clone(), b2, span),
                    ));
                }
                if is_pure_trap_free(rhs) && !expr_refs_var(rhs, var) {
                    let (a1, b1) = decompose_linear_in_var(lhs, var, span)?;
                    return Some((
                        combine_bin(BinOp::Mul, a1, rhs.as_ref().clone(), span),
                        combine_bin(BinOp::Mul, b1, rhs.as_ref().clone(), span),
                    ));
                }
            }
            _ => {}
        }
    }
    None
}

fn combine_bin(op: BinOp, lhs: HirExpr, rhs: HirExpr, span: Span) -> HirExpr {
    match (op, &lhs.kind, &rhs.kind) {
        (BinOp::Add, HirExprKind::IntLit(0), _) => return rhs,
        (BinOp::Add, _, HirExprKind::IntLit(0)) => return lhs,
        (BinOp::Sub, _, HirExprKind::IntLit(0)) => return lhs,
        (BinOp::Mul, HirExprKind::IntLit(0), _) | (BinOp::Mul, _, HirExprKind::IntLit(0)) => {
            return HirExpr { kind: HirExprKind::IntLit(0), ty: Ty::I64, span };
        }
        (BinOp::Mul, HirExprKind::IntLit(1), _) => return rhs,
        (BinOp::Mul, _, HirExprKind::IntLit(1)) => return lhs,
        _ => {}
    }
    HirExpr {
        kind: HirExprKind::Binary {
            op,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
        },
        ty: Ty::I64,
        span,
    }
}

fn make_affine_pow_assign(target: &str, tty: &Ty, a: HirExpr, b: HirExpr, mask: Option<i64>, steps: HirExpr, span: Span) -> HirStmt {
    let cur = HirExpr {
        kind: HirExprKind::Var(target.to_string()),
        ty: tty.clone(),
        span,
    };
    let mut pow_call = HirExpr {
        kind: HirExprKind::Call {
            callee: "__rt_affine_pow_u64".to_string(),
            args: vec![
                (ParamMode::Read, cur),
                (ParamMode::Read, a),
                (ParamMode::Read, b),
                (ParamMode::Read, steps),
            ],
        },
        ty: Ty::I64,
        span,
    };
    if let Some(m) = mask {
        pow_call = HirExpr {
            kind: HirExprKind::Binary {
                op: BinOp::BitAnd,
                lhs: Box::new(pow_call),
                rhs: Box::new(HirExpr {
                    kind: HirExprKind::IntLit(m),
                    ty: Ty::I64,
                    span,
                }),
            },
            ty: Ty::I64,
            span,
        };
    }
    if *tty == Ty::U64 {
        pow_call = HirExpr {
            kind: HirExprKind::Cast {
                expr: Box::new(pow_call),
                to: Ty::U64,
            },
            ty: Ty::U64,
            span,
        };
    }
    HirStmt::Assign {
        target: HirLValue::Var {
            name: target.to_string(),
            ty: tty.clone(),
            span,
        },
        op: AssignOp::Assign,
        value: pow_call,
        span,
    }
}

fn try_close_for_affine_recurrence(
    iv: &str,
    start: &HirExpr,
    end: &HirExpr,
    inclusive: bool,
    body: &HirBlock,
    span: Span,
    seq: &mut usize,
) -> Option<HirStmt> {
    if body.tail_expr.is_some() || body.stmts.len() != 1 {
        return None;
    }
    let (x_name, x_ty, op, rhs) = match &body.stmts[0] {
        HirStmt::Assign {
            target: HirLValue::Var { name, ty, .. },
            op,
            value,
            ..
        } if matches!(ty, Ty::I64 | Ty::U64) && name != iv => (name, ty, *op, value),
        _ => return None,
    };
    if !is_pure_trap_free(start)
        || !is_pure_trap_free(end)
        || expr_refs_var(start, x_name)
        || expr_refs_var(end, x_name)
    {
        return None;
    }
    let (a, b, mask) = extract_affine_step(x_name, op, rhs, span)?;
    if expr_refs_var(&a, iv) || expr_refs_var(&b, iv) {
        return None;
    }
    let sid = *seq;
    *seq += 1;
    let cnt_name = format!("__cf_cnt_{}", sid);
    let diff = combine_bin(BinOp::Sub, end.clone(), start.clone(), span);
    let cnt_expr = if inclusive {
        combine_bin(BinOp::Add, diff, HirExpr { kind: HirExprKind::IntLit(1), ty: Ty::I64, span }, span)
    } else {
        diff
    };
    let cnt_var = HirExpr { kind: HirExprKind::Var(cnt_name.clone()), ty: Ty::I64, span };
    Some(HirStmt::If {
        cond: HirExpr { kind: HirExprKind::BoolLit(true), ty: Ty::Bool, span },
        then_block: HirBlock {
            stmts: vec![
                HirStmt::Let { name: cnt_name, mutable: false, ty: Ty::I64, value: cnt_expr, span },
                HirStmt::If {
                    cond: HirExpr {
                        kind: HirExprKind::Binary {
                            op: BinOp::Gt,
                            lhs: Box::new(cnt_var.clone()),
                            rhs: Box::new(HirExpr { kind: HirExprKind::IntLit(0), ty: Ty::I64, span }),
                        },
                        ty: Ty::Bool,
                        span,
                    },
                    then_block: HirBlock {
                        stmts: vec![make_affine_pow_assign(x_name, x_ty, a, b, mask, cnt_var, span)],
                        tail_expr: None,
                        ty: Ty::Void,
                        span,
                    },
                    else_block: None,
                    span,
                },
            ],
            tail_expr: None,
            ty: Ty::Void,
            span,
        },
        else_block: None,
        span,
    })
}

fn try_close_while_affine(
    cond: &HirExpr,
    body: &HirBlock,
    span: Span,
    seq: &mut usize,
) -> Option<HirStmt> {
    if body.tail_expr.is_some() || body.stmts.len() != 2 {
        return None;
    }
    let (cnt_name, cnt_ty, is_countdown, lim_expr) = match &cond.kind {
        HirExprKind::Binary { op: BinOp::Gt, lhs, rhs } => {
            if let HirExprKind::Var(cn) = &lhs.kind {
                if is_pure_trap_free(rhs) && !expr_refs_var(rhs, cn) {
                    (cn.clone(), lhs.ty.clone(), true, rhs.as_ref().clone())
                } else {
                    return None;
                }
            } else {
                return None;
            }
        }
        HirExprKind::Binary { op: BinOp::Lt, lhs, rhs } => {
            if let HirExprKind::Var(cn) = &lhs.kind {
                if is_pure_trap_free(rhs) && !expr_refs_var(rhs, cn) {
                    (cn.clone(), lhs.ty.clone(), false, rhs.as_ref().clone())
                } else {
                    return None;
                }
            } else {
                return None;
            }
        }
        _ => return None,
    };

    // Either `[state_update, cnt_step]` or `[cnt_step, state_update]`
    let (upd_stmt, step_stmt) = match (&body.stmts[0], &body.stmts[1]) {
        (u, st @ HirStmt::Assign { target: HirLValue::Var { name, .. }, .. }) if name == &cnt_name => (u, st),
        (st @ HirStmt::Assign { target: HirLValue::Var { name, .. }, .. }, u) if name == &cnt_name => (u, st),
        _ => return None,
    };
    let step_ok = match step_stmt {
        HirStmt::Assign { op: AssignOp::SubAssign, value, .. } if is_countdown => {
            matches!(&value.kind, HirExprKind::IntLit(1))
        }
        HirStmt::Assign { op: AssignOp::AddAssign, value, .. } if !is_countdown => {
            matches!(&value.kind, HirExprKind::IntLit(1))
        }
        HirStmt::Assign { op: AssignOp::Assign, value, .. } => {
            if let HirExprKind::Binary { op, lhs, rhs } = &value.kind {
                let want_op = if is_countdown { BinOp::Sub } else { BinOp::Add };
                *op == want_op
                    && matches!(&lhs.kind, HirExprKind::Var(n) if n == &cnt_name)
                    && matches!(&rhs.kind, HirExprKind::IntLit(1))
            } else {
                false
            }
        }
        _ => false,
    };
    if !step_ok {
        return None;
    }

    let (x_name, x_ty, op, rhs) = match upd_stmt {
        HirStmt::Assign {
            target: HirLValue::Var { name, ty, .. },
            op,
            value,
            ..
        } if matches!(ty, Ty::I64 | Ty::U64) && name != &cnt_name => (name, ty, *op, value),
        _ => return None,
    };
    let (a, b, mask) = extract_affine_step(x_name, op, rhs, span)?;
    if expr_refs_var(&a, &cnt_name) || expr_refs_var(&b, &cnt_name) {
        return None;
    }
    let sid = *seq;
    *seq += 1;
    let steps_name = format!("__cf_steps_{}", sid);
    let cnt_var = HirExpr { kind: HirExprKind::Var(cnt_name.clone()), ty: cnt_ty.clone(), span };
    let steps_expr = if is_countdown {
        combine_bin(BinOp::Sub, cnt_var, lim_expr.clone(), span)
    } else {
        combine_bin(BinOp::Sub, lim_expr.clone(), cnt_var, span)
    };
    let steps_var = HirExpr { kind: HirExprKind::Var(steps_name.clone()), ty: Ty::I64, span };
    Some(HirStmt::If {
        cond: HirExpr { kind: HirExprKind::BoolLit(true), ty: Ty::Bool, span },
        then_block: HirBlock {
            stmts: vec![
                HirStmt::Let { name: steps_name, mutable: false, ty: Ty::I64, value: steps_expr, span },
                HirStmt::If {
                    cond: HirExpr {
                        kind: HirExprKind::Binary {
                            op: BinOp::Gt,
                            lhs: Box::new(steps_var.clone()),
                            rhs: Box::new(HirExpr { kind: HirExprKind::IntLit(0), ty: Ty::I64, span }),
                        },
                        ty: Ty::Bool,
                        span,
                    },
                    then_block: HirBlock {
                        stmts: vec![
                            make_affine_pow_assign(x_name, x_ty, a, b, mask, steps_var, span),
                            HirStmt::Assign {
                                target: HirLValue::Var { name: cnt_name, ty: cnt_ty, span },
                                op: AssignOp::Assign,
                                value: lim_expr,
                                span,
                            },
                        ],
                        tail_expr: None,
                        ty: Ty::Void,
                        span,
                    },
                    else_block: None,
                    span,
                },
            ],
            tail_expr: None,
            ty: Ty::Void,
            span,
        },
        else_block: None,
        span,
    })
}

fn try_close_for_sum_or_mod_sum(
    iv: &str,
    start: &HirExpr,
    end: &HirExpr,
    inclusive: bool,
    body: &HirBlock,
    span: Span,
    seq: &mut usize,
) -> Option<HirStmt> {
    if body.tail_expr.is_some() || body.stmts.is_empty() {
        return None;
    }
    let last_stmt = body.stmts.last()?;
    let (acc_name, raw_term) = match last_stmt {
        HirStmt::Assign {
            target: HirLValue::Var { name, ty: Ty::I64, .. },
            op: AssignOp::AddAssign,
            value,
            ..
        } if name != iv => (name, value),
        HirStmt::Assign {
            target: HirLValue::Var { name, ty: Ty::I64, .. },
            op: AssignOp::Assign,
            value: HirExpr {
                kind: HirExprKind::Binary { op: BinOp::Add, lhs, rhs },
                ..
            },
            ..
        } if name != iv => {
            if matches!(&lhs.kind, HirExprKind::Var(n) if n == name) {
                (name, rhs.as_ref())
            } else if matches!(&rhs.kind, HirExprKind::Var(n) if n == name) {
                (name, lhs.as_ref())
            } else {
                return None;
            }
        }
        _ => return None,
    };
    let mut expanded_term = raw_term.clone();
    for st in body.stmts[..body.stmts.len() - 1].iter().rev() {
        match st {
            HirStmt::Let { name, mutable: false, value, .. }
                if name != iv && name != acc_name && !expr_refs_var(value, acc_name) =>
            {
                if expr_refs_var(&expanded_term, name) {
                    if !is_pure_may_div_trap(value) {
                        return None;
                    }
                    subst_var_in_expr(&mut expanded_term, name, value);
                } else if !is_pure_trap_free(value) {
                    return None;
                }
            }
            _ => return None,
        }
    }
    let term = &expanded_term;
    if !is_pure_trap_free(start)
        || !is_pure_trap_free(end)
        || expr_refs_var(start, acc_name)
        || expr_refs_var(end, acc_name)
        || expr_refs_var(term, acc_name)
    {
        return None;
    }

    // Case 1: Pure affine sum `acc += a * iv + b`
    if let Some((a, b)) = decompose_linear_in_var(term, iv, span) {
        let sid = *seq;
        *seq += 1;
        let sn = format!("__cf_s_{}", sid);
        let cn = format!("__cf_cnt_{}", sid);
        let sv = HirExpr { kind: HirExprKind::Var(sn.clone()), ty: Ty::I64, span };
        let cv = HirExpr { kind: HirExprKind::Var(cn.clone()), ty: Ty::I64, span };
        let diff = combine_bin(BinOp::Sub, end.clone(), sv.clone(), span);
        let cnt_expr = if inclusive {
            combine_bin(BinOp::Add, diff, HirExpr { kind: HirExprKind::IntLit(1), ty: Ty::I64, span }, span)
        } else {
            diff
        };
        return Some(HirStmt::If {
            cond: HirExpr { kind: HirExprKind::BoolLit(true), ty: Ty::Bool, span },
            then_block: HirBlock {
                stmts: vec![
                    HirStmt::Let { name: sn, mutable: false, ty: Ty::I64, value: start.clone(), span },
                    HirStmt::Let { name: cn, mutable: false, ty: Ty::I64, value: cnt_expr, span },
                    HirStmt::If {
                        cond: HirExpr {
                            kind: HirExprKind::Binary {
                                op: BinOp::Gt,
                                lhs: Box::new(cv.clone()),
                                rhs: Box::new(HirExpr { kind: HirExprKind::IntLit(0), ty: Ty::I64, span }),
                            },
                            ty: Ty::Bool,
                            span,
                        },
                        then_block: HirBlock {
                            stmts: vec![HirStmt::Assign {
                                target: HirLValue::Var { name: acc_name.clone(), ty: Ty::I64, span },
                                op: AssignOp::AddAssign,
                                value: HirExpr {
                                    kind: HirExprKind::Call {
                                        callee: "__rt_arith_sum_i64".to_string(),
                                        args: vec![
                                            (ParamMode::Read, sv),
                                            (ParamMode::Read, cv),
                                            (ParamMode::Read, a),
                                            (ParamMode::Read, b),
                                        ],
                                    },
                                    ty: Ty::I64,
                                    span,
                                },
                                span,
                            }],
                            tail_expr: None,
                            ty: Ty::Void,
                            span,
                        },
                        else_block: None,
                        span,
                    },
                ],
                tail_expr: None,
                ty: Ty::Void,
                span,
            },
            else_block: None,
            span,
        });
    }

    // Case 2: Periodic affine modulo sum `acc += (a * iv + b) % m`
    if let HirExprKind::Binary { op: BinOp::Rem, lhs, rhs: m_expr } = &term.kind {
        if is_pure_trap_free(m_expr) && !expr_refs_var(m_expr, iv) {
            if let Some((a, b)) = decompose_linear_in_var(lhs, iv, span) {
                let sid = *seq;
                *seq += 1;
                let sn = format!("__cf_ms_{}", sid);
                let en = format!("__cf_me_{}", sid);
                let cn = format!("__cf_mc_{}", sid);
                let an = format!("__cf_ma_{}", sid);
                let bn = format!("__cf_mb_{}", sid);
                let mn = format!("__cf_mm_{}", sid);
                let sv = HirExpr { kind: HirExprKind::Var(sn.clone()), ty: Ty::I64, span };
                let ev = HirExpr { kind: HirExprKind::Var(en.clone()), ty: Ty::I64, span };
                let cv = HirExpr { kind: HirExprKind::Var(cn.clone()), ty: Ty::I64, span };
                let av = HirExpr { kind: HirExprKind::Var(an.clone()), ty: Ty::I64, span };
                let bv = HirExpr { kind: HirExprKind::Var(bn.clone()), ty: Ty::I64, span };
                let mv = HirExpr { kind: HirExprKind::Var(mn.clone()), ty: Ty::I64, span };
                let diff = combine_bin(BinOp::Sub, ev.clone(), sv.clone(), span);
                let cnt_expr = if inclusive {
                    combine_bin(BinOp::Add, diff, HirExpr { kind: HirExprKind::IntLit(1), ty: Ty::I64, span }, span)
                } else {
                    diff
                };
                return Some(HirStmt::If {
                    cond: HirExpr { kind: HirExprKind::BoolLit(true), ty: Ty::Bool, span },
                    then_block: HirBlock {
                        stmts: vec![
                            HirStmt::Let { name: sn, mutable: false, ty: Ty::I64, value: start.clone(), span },
                            HirStmt::Let { name: en, mutable: false, ty: Ty::I64, value: end.clone(), span },
                            HirStmt::Let { name: cn, mutable: false, ty: Ty::I64, value: cnt_expr, span },
                            HirStmt::Let { name: an, mutable: false, ty: Ty::I64, value: a, span },
                            HirStmt::Let { name: bn, mutable: false, ty: Ty::I64, value: b, span },
                            HirStmt::Let { name: mn, mutable: false, ty: Ty::I64, value: m_expr.as_ref().clone(), span },
                            HirStmt::If {
                                cond: HirExpr {
                                    kind: HirExprKind::Call {
                                        callee: "__rt_can_affine_mod_sum".to_string(),
                                        args: vec![
                                            (ParamMode::Read, sv.clone()),
                                            (ParamMode::Read, cv.clone()),
                                            (ParamMode::Read, av.clone()),
                                            (ParamMode::Read, bv.clone()),
                                            (ParamMode::Read, mv.clone()),
                                        ],
                                    },
                                    ty: Ty::Bool,
                                    span,
                                },
                                then_block: HirBlock {
                                    stmts: vec![HirStmt::Assign {
                                        target: HirLValue::Var { name: acc_name.clone(), ty: Ty::I64, span },
                                        op: AssignOp::AddAssign,
                                        value: HirExpr {
                                            kind: HirExprKind::Call {
                                                callee: "__rt_affine_mod_sum".to_string(),
                                                args: vec![
                                                    (ParamMode::Read, sv.clone()),
                                                    (ParamMode::Read, cv),
                                                    (ParamMode::Read, av),
                                                    (ParamMode::Read, bv),
                                                    (ParamMode::Read, mv),
                                                ],
                                            },
                                            ty: Ty::I64,
                                            span,
                                        },
                                        span,
                                    }],
                                    tail_expr: None,
                                    ty: Ty::Void,
                                    span,
                                },
                                else_block: Some(HirBlock {
                                    stmts: vec![HirStmt::ForRange {
                                        var: iv.to_string(),
                                        start: sv,
                                        end: ev,
                                        inclusive,
                                        exec: ExecSpace::Seq,
                                        body: body.clone(),
                                        span,
                                    }],
                                    tail_expr: None,
                                    ty: Ty::Void,
                                    span,
                                }),
                                span,
                            },
                        ],
                        tail_expr: None,
                        ty: Ty::Void,
                        span,
                    },
                    else_block: None,
                    span,
                });
            }
        }
    }
    None
}
