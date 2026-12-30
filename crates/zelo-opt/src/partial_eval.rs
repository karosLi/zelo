use std::collections::HashMap;

use zelo_syntax::ast::{BinOp, ParamMode, UnaryOp};
use zelo_syntax::cache::fnv1a_64;
use zelo_syntax::diag::Span;
use zelo_syntax::hir::*;

use crate::OptStats;

#[derive(Debug, Clone)]
enum StaticVal {
    Int(i64),
    Float(f64),
    Bool(bool),
}

/// True Open-Program Partial Evaluator (`@specialize`):
/// Specializes `@specialize` functions at call sites where SOME arguments are compile-time
/// constants and OTHER arguments are dynamic runtime inputs!
/// - Substitutes static parameters into the callee body
/// - Unrolls bounded static `for` loops (up to 64 iterations)
/// - Eliminates dead `if` branches whose condition evaluates statically
/// - Emits a new residualized specialized function taking ONLY the dynamic arguments
pub fn run_partial_evaluation(prog: &mut HirProgram, stats: &mut OptStats) {
    let mut const_env: HashMap<String, StaticVal> = HashMap::new();
    for c in &prog.consts {
        if let Some(sv) = try_eval_static(&c.value, &const_env) {
            const_env.insert(c.name.clone(), sv);
        }
    }

    let templates: HashMap<String, HirFn> = prog
        .functions
        .iter()
        .filter(|f| f.specialize)
        .map(|f| (f.name.clone(), f.clone()))
        .collect();

    if templates.is_empty() {
        return;
    }

    let mut specialized_map: HashMap<String, HirFn> = HashMap::new();

    for func in &mut prog.functions {
        rewrite_block_calls(
            &mut func.body,
            &const_env,
            &templates,
            &mut specialized_map,
            stats,
        );
    }

    for (_, spec_fn) in specialized_map {
        prog.functions.push(spec_fn);
    }
}

fn rewrite_block_calls(
    blk: &mut HirBlock,
    consts: &HashMap<String, StaticVal>,
    templates: &HashMap<String, HirFn>,
    spec_map: &mut HashMap<String, HirFn>,
    stats: &mut OptStats,
) {
    for stmt in &mut blk.stmts {
        match stmt {
            HirStmt::Let { value, .. } | HirStmt::Assert { cond: value, .. } | HirStmt::Expr(value) => {
                rewrite_expr_calls(value, consts, templates, spec_map, stats);
            }
            HirStmt::Assign { target, value, .. } => {
                rewrite_lvalue_calls(target, consts, templates, spec_map, stats);
                rewrite_expr_calls(value, consts, templates, spec_map, stats);
            }
            HirStmt::If { cond, then_block, else_block, .. } => {
                rewrite_expr_calls(cond, consts, templates, spec_map, stats);
                rewrite_block_calls(then_block, consts, templates, spec_map, stats);
                if let Some(eb) = else_block {
                    rewrite_block_calls(eb, consts, templates, spec_map, stats);
                }
            }
            HirStmt::While { cond, body, .. } => {
                rewrite_expr_calls(cond, consts, templates, spec_map, stats);
                rewrite_block_calls(body, consts, templates, spec_map, stats);
            }
            HirStmt::ForRange { start, end, body, .. } => {
                rewrite_expr_calls(start, consts, templates, spec_map, stats);
                rewrite_expr_calls(end, consts, templates, spec_map, stats);
                rewrite_block_calls(body, consts, templates, spec_map, stats);
            }
            HirStmt::GpuFor2D { r_start, r_end, c_start, c_end, body, .. } => {
                rewrite_expr_calls(r_start, consts, templates, spec_map, stats);
                rewrite_expr_calls(r_end, consts, templates, spec_map, stats);
                rewrite_expr_calls(c_start, consts, templates, spec_map, stats);
                rewrite_expr_calls(c_end, consts, templates, spec_map, stats);
                rewrite_block_calls(body, consts, templates, spec_map, stats);
            }
            HirStmt::Return { value, .. } => {
                if let Some(v) = value {
                    rewrite_expr_calls(v, consts, templates, spec_map, stats);
                }
            }
            HirStmt::Become { args, .. } => {
                for (_, a) in args {
                    rewrite_expr_calls(a, consts, templates, spec_map, stats);
                }
            }
            HirStmt::SharedTile { .. } | HirStmt::Break(_) | HirStmt::Continue(_) => {}
        }
    }
    if let Some(t) = &mut blk.tail_expr {
        rewrite_expr_calls(t, consts, templates, spec_map, stats);
    }
}

fn rewrite_lvalue_calls(
    lv: &mut HirLValue,
    consts: &HashMap<String, StaticVal>,
    templates: &HashMap<String, HirFn>,
    spec_map: &mut HashMap<String, HirFn>,
    stats: &mut OptStats,
) {
    match lv {
        HirLValue::Var { .. } => {}
        HirLValue::Field { base, .. } => rewrite_lvalue_calls(base, consts, templates, spec_map, stats),
        HirLValue::TableColIndex { index, .. } => rewrite_expr_calls(index, consts, templates, spec_map, stats),
        HirLValue::VecIndex { base, index, .. } => {
            rewrite_lvalue_calls(base, consts, templates, spec_map, stats);
            rewrite_expr_calls(index, consts, templates, spec_map, stats);
        }
        HirLValue::SharedIndex { row, col, .. } => {
            rewrite_expr_calls(row, consts, templates, spec_map, stats);
            if let Some(c) = col {
                rewrite_expr_calls(c, consts, templates, spec_map, stats);
            }
        }
    }
}

fn rewrite_expr_calls(
    expr: &mut HirExpr,
    consts: &HashMap<String, StaticVal>,
    templates: &HashMap<String, HirFn>,
    spec_map: &mut HashMap<String, HirFn>,
    stats: &mut OptStats,
) {
    match &mut expr.kind {
        HirExprKind::Binary { lhs, rhs, .. } => {
            rewrite_expr_calls(lhs, consts, templates, spec_map, stats);
            rewrite_expr_calls(rhs, consts, templates, spec_map, stats);
        }
        HirExprKind::Unary { operand, .. } | HirExprKind::Cast { expr: operand, .. } => {
            rewrite_expr_calls(operand, consts, templates, spec_map, stats);
        }
        HirExprKind::StructLit { fields, .. } => {
            for (_, f) in fields {
                rewrite_expr_calls(f, consts, templates, spec_map, stats);
            }
        }
        HirExprKind::Field { base, .. }
        | HirExprKind::VecLen { vec: base }
        | HirExprKind::TableLen { table: base, .. } => {
            rewrite_expr_calls(base, consts, templates, spec_map, stats);
        }
        HirExprKind::VecNew { capacity, .. } => {
            if let Some(c) = capacity {
                rewrite_expr_calls(c, consts, templates, spec_map, stats);
            }
        }
        HirExprKind::TableNew { capacity, .. } => {
            rewrite_expr_calls(capacity, consts, templates, spec_map, stats);
        }
        HirExprKind::VecPush { vec, value } | HirExprKind::VecIndex { vec, index: value } => {
            rewrite_expr_calls(vec, consts, templates, spec_map, stats);
            rewrite_expr_calls(value, consts, templates, spec_map, stats);
        }
        HirExprKind::TablePush { table, values, .. } => {
            rewrite_expr_calls(table, consts, templates, spec_map, stats);
            for v in values {
                rewrite_expr_calls(v, consts, templates, spec_map, stats);
            }
        }
        HirExprKind::TableColIndex { table, index, .. } => {
            rewrite_expr_calls(table, consts, templates, spec_map, stats);
            rewrite_expr_calls(index, consts, templates, spec_map, stats);
        }
        HirExprKind::SharedIndex { row, col, .. } => {
            rewrite_expr_calls(row, consts, templates, spec_map, stats);
            if let Some(c) = col {
                rewrite_expr_calls(c, consts, templates, spec_map, stats);
            }
        }
        HirExprKind::EnumLit { payload, .. } => {
            for p in payload {
                rewrite_expr_calls(p, consts, templates, spec_map, stats);
            }
        }
        HirExprKind::Match { scrutinee, arms } => {
            rewrite_expr_calls(scrutinee, consts, templates, spec_map, stats);
            for arm in arms {
                rewrite_block_calls(&mut arm.body, consts, templates, spec_map, stats);
            }
        }
        HirExprKind::StrLen { str_expr } => {
            rewrite_expr_calls(str_expr, consts, templates, spec_map, stats);
        }
        HirExprKind::StrSlice { base, start, end }
        | HirExprKind::VecSlice { base, start, end } => {
            rewrite_expr_calls(base, consts, templates, spec_map, stats);
            rewrite_expr_calls(start, consts, templates, spec_map, stats);
            rewrite_expr_calls(end, consts, templates, spec_map, stats);
        }
        HirExprKind::StrInterp { parts } => {
            for p in parts {
                if let HirInterpPart::Expr(e) = p {
                    rewrite_expr_calls(e, consts, templates, spec_map, stats);
                }
            }
        }
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            rewrite_expr_calls(cond, consts, templates, spec_map, stats);
            rewrite_block_calls(then_block, consts, templates, spec_map, stats);
            rewrite_block_calls(else_block, consts, templates, spec_map, stats);
        }
        HirExprKind::ParReduce { init, start, end, body, .. } => {
            rewrite_expr_calls(init, consts, templates, spec_map, stats);
            rewrite_expr_calls(start, consts, templates, spec_map, stats);
            rewrite_expr_calls(end, consts, templates, spec_map, stats);
            rewrite_block_calls(body, consts, templates, spec_map, stats);
        }
        HirExprKind::Call { callee, args } => {
            for (_, a) in args.iter_mut() {
                rewrite_expr_calls(a, consts, templates, spec_map, stats);
            }
            if let Some(template) = templates.get(callee.as_str()) {
                // Never drop `requires` / `ensures` contracts by cloning into an uncontracted specialization!
                if template.params.len() == args.len()
                    && template.requires.is_empty()
                    && template.ensures.is_empty()
                {
                    let mut static_bindings: Vec<Option<StaticVal>> = Vec::with_capacity(args.len());
                    let mut has_static = false;
                    for (mode, arg) in args.iter() {
                        if matches!(mode, ParamMode::Read) {
                            if let Some(sv) = try_eval_static(arg, consts) {
                                has_static = true;
                                static_bindings.push(Some(sv));
                                continue;
                            }
                        }
                        static_bindings.push(None);
                    }
                    if has_static {
                        let key = build_spec_key(callee, &static_bindings);
                        if !spec_map.contains_key(&key) {
                            let spec_fn = specialize_fn(template, &key, &static_bindings, consts, stats);
                            spec_map.insert(key.clone(), spec_fn);
                            stats.specialized_functions += 1;
                        }
                        // Rewrite call to pass ONLY dynamic arguments!
                        let mut dyn_args = Vec::new();
                        for (arg, sb) in args.drain(..).zip(static_bindings.into_iter()) {
                            if sb.is_none() {
                                dyn_args.push(arg);
                            }
                        }
                        *callee = key;
                        *args = dyn_args;
                    }
                }
            }
        }
        _ => {}
    }
}

fn build_spec_key(callee: &str, bindings: &[Option<StaticVal>]) -> String {
    let mut sig = String::from(callee);
    for b in bindings {
        sig.push('|');
        match b {
            None => sig.push('_'),
            Some(StaticVal::Int(v)) => sig.push_str(&format!("i{}", v)),
            Some(StaticVal::Float(v)) => sig.push_str(&format!("f{:x}", v.to_bits())),
            Some(StaticVal::Bool(b)) => sig.push_str(if *b { "b1" } else { "b0" }),
        }
    }
    let h = fnv1a_64(sig.as_bytes());
    format!("{}__spec_{:08x}", callee, (h & 0xffff_ffff) as u32)
}

fn specialize_fn(
    template: &HirFn,
    new_name: &str,
    bindings: &[Option<StaticVal>],
    consts: &HashMap<String, StaticVal>,
    stats: &mut OptStats,
) -> HirFn {
    let mut env = consts.clone();
    let mut dyn_params = Vec::new();
    for (p, sb) in template.params.iter().zip(bindings.iter()) {
        match sb {
            Some(sv) => {
                env.insert(p.name.clone(), sv.clone());
            }
            None => {
                dyn_params.push(p.clone());
            }
        }
    }
    let body = pe_block(&template.body, &mut env, stats);
    HirFn {
        name: new_name.to_string(),
        is_pub: false,
        params: dyn_params,
        ret_ty: template.ret_ty.clone(),
        provenance_of: template.provenance_of.clone(),
        effects: template.effects.clone(),
        requires: Vec::new(),
        ensures: Vec::new(),
        specialize: false,
        is_test: false,
        is_bench: false,
        package_origin: template.package_origin.clone(),
        allowed_caps: template.allowed_caps.clone(),
        effect_insert_pos: None,
        body,
        span: template.span,
    }
}

fn pe_block(blk: &HirBlock, env: &mut HashMap<String, StaticVal>, stats: &mut OptStats) -> HirBlock {
    let mut out_stmts = Vec::new();
    for stmt in &blk.stmts {
        pe_stmt(stmt, env, &mut out_stmts, stats);
    }
    let tail_expr = blk.tail_expr.as_ref().map(|e| Box::new(pe_expr(e, env, stats)));
    HirBlock {
        stmts: out_stmts,
        tail_expr,
        ty: blk.ty.clone(),
        span: blk.span,
    }
}

fn pe_stmt(
    stmt: &HirStmt,
    env: &mut HashMap<String, StaticVal>,
    out: &mut Vec<HirStmt>,
    stats: &mut OptStats,
) {
    match stmt {
        HirStmt::Let { name, mutable, ty, value, span } => {
            let pv = pe_expr(value, env, stats);
            if !mutable {
                if let Some(sv) = try_eval_static(&pv, env) {
                    env.insert(name.clone(), sv);
                }
            } else {
                env.remove(name);
            }
            out.push(HirStmt::Let {
                name: name.clone(),
                mutable: *mutable,
                ty: ty.clone(),
                value: pv,
                span: *span,
            });
        }
        HirStmt::Assign { target, op, value, span } => {
            let pv = pe_expr(value, env, stats);
            if let HirLValue::Var { name, .. } = target {
                env.remove(name);
            }
            out.push(HirStmt::Assign {
                target: target.clone(),
                op: *op,
                value: pv,
                span: *span,
            });
        }
        HirStmt::If { cond, then_block, else_block, span } => {
            let pc = pe_expr(cond, env, stats);
            if let Some(StaticVal::Bool(b)) = try_eval_static(&pc, env) {
                stats.dead_branches_eliminated += 1;
                if b {
                    let pb = pe_block(then_block, env, stats);
                    out.extend(pb.stmts);
                    if let Some(t) = pb.tail_expr {
                        out.push(HirStmt::Expr(*t));
                    }
                } else if let Some(eb) = else_block {
                    let pb = pe_block(eb, env, stats);
                    out.extend(pb.stmts);
                    if let Some(t) = pb.tail_expr {
                        out.push(HirStmt::Expr(*t));
                    }
                }
                return;
            }
            let mut te = env.clone();
            let mut ee = env.clone();
            let pt = pe_block(then_block, &mut te, stats);
            let pe = else_block.as_ref().map(|b| pe_block(b, &mut ee, stats));
            out.push(HirStmt::If {
                cond: pc,
                then_block: pt,
                else_block: pe,
                span: *span,
            });
        }
        HirStmt::ForRange { var, start, end, inclusive, exec, body, span } => {
            let ps = pe_expr(start, env, stats);
            let pe_end = pe_expr(end, env, stats);
            // Unroll bounded static loops when count <= 64!
            if matches!(exec, zelo_syntax::ast::ExecSpace::Seq) {
                if let (Some(StaticVal::Int(lo)), Some(StaticVal::Int(hi))) =
                    (try_eval_static(&ps, env), try_eval_static(&pe_end, env))
                {
                    let upper = if *inclusive { hi + 1 } else { hi };
                    let count = (upper - lo).max(0);
                    if count <= 64 {
                        stats.unrolled_loops += 1;
                        for idx in lo..upper {
                            let mut iter_env = env.clone();
                            iter_env.insert(var.clone(), StaticVal::Int(idx));
                            let pb = pe_block(body, &mut iter_env, stats);
                            out.extend(pb.stmts);
                            if let Some(t) = pb.tail_expr {
                                out.push(HirStmt::Expr(*t));
                            }
                        }
                        return;
                    }
                }
            }
            let mut be = env.clone();
            be.remove(var);
            let pb = pe_block(body, &mut be, stats);
            out.push(HirStmt::ForRange {
                var: var.clone(),
                start: ps,
                end: pe_end,
                inclusive: *inclusive,
                exec: *exec,
                body: pb,
                span: *span,
            });
        }
        HirStmt::While { cond, body, span } => {
            let pc = pe_expr(cond, env, stats);
            let mut be = env.clone();
            let pb = pe_block(body, &mut be, stats);
            out.push(HirStmt::While {
                cond: pc,
                body: pb,
                span: *span,
            });
        }
        HirStmt::GpuFor2D { row_var, col_var, r_start, r_end, c_start, c_end, body, span } => {
            let prs = pe_expr(r_start, env, stats);
            let pre = pe_expr(r_end, env, stats);
            let pcs = pe_expr(c_start, env, stats);
            let pce = pe_expr(c_end, env, stats);
            let mut be = env.clone();
            be.remove(row_var);
            be.remove(col_var);
            out.push(HirStmt::GpuFor2D {
                row_var: row_var.clone(),
                col_var: col_var.clone(),
                r_start: prs,
                r_end: pre,
                c_start: pcs,
                c_end: pce,
                body: pe_block(body, &mut be, stats),
                span: *span,
            });
        }
        HirStmt::Return { value, span } => {
            out.push(HirStmt::Return {
                value: value.as_ref().map(|v| pe_expr(v, env, stats)),
                span: *span,
            });
        }
        HirStmt::Become { callee, args, span } => {
            out.push(HirStmt::Become {
                callee: callee.clone(),
                args: args.iter().map(|(m, a)| (*m, pe_expr(a, env, stats))).collect(),
                span: *span,
            });
        }
        HirStmt::Assert { cond, span } => {
            out.push(HirStmt::Assert {
                cond: pe_expr(cond, env, stats),
                span: *span,
            });
        }
        HirStmt::SharedTile { name, elem_ty, rows, cols, span } => {
            out.push(HirStmt::SharedTile {
                name: name.clone(),
                elem_ty: elem_ty.clone(),
                rows: *rows,
                cols: *cols,
                span: *span,
            });
        }
        HirStmt::Expr(e) => out.push(HirStmt::Expr(pe_expr(e, env, stats))),
        HirStmt::Break(sp) => out.push(HirStmt::Break(*sp)),
        HirStmt::Continue(sp) => out.push(HirStmt::Continue(*sp)),
    }
}

fn pe_expr(expr: &HirExpr, env: &mut HashMap<String, StaticVal>, stats: &mut OptStats) -> HirExpr {
    let span = expr.span;
    let ty = expr.ty.clone();
    match &expr.kind {
        HirExprKind::Var(name) => {
            if let Some(sv) = env.get(name) {
                return static_val_to_expr(sv, ty, span);
            }
            expr.clone()
        }
        HirExprKind::Binary { op, lhs, rhs } => {
            let pl = pe_expr(lhs, env, stats);
            let pr = pe_expr(rhs, env, stats);
            let cand = HirExpr {
                kind: HirExprKind::Binary {
                    op: *op,
                    lhs: Box::new(pl),
                    rhs: Box::new(pr),
                },
                ty: ty.clone(),
                span,
            };
            if let Some(sv) = try_eval_static(&cand, env) {
                return static_val_to_expr(&sv, ty, span);
            }
            cand
        }
        HirExprKind::Unary { op, operand } => {
            let po = pe_expr(operand, env, stats);
            let cand = HirExpr {
                kind: HirExprKind::Unary {
                    op: *op,
                    operand: Box::new(po),
                },
                ty: ty.clone(),
                span,
            };
            if let Some(sv) = try_eval_static(&cand, env) {
                return static_val_to_expr(&sv, ty, span);
            }
            cand
        }
        HirExprKind::Cast { expr: inner, to } => {
            let pi = pe_expr(inner, env, stats);
            let cand = HirExpr {
                kind: HirExprKind::Cast {
                    expr: Box::new(pi),
                    to: to.clone(),
                },
                ty: ty.clone(),
                span,
            };
            if let Some(sv) = try_eval_static(&cand, env) {
                return static_val_to_expr(&sv, ty, span);
            }
            cand
        }
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            let pc = pe_expr(cond, env, stats);
            if let Some(StaticVal::Bool(b)) = try_eval_static(&pc, env) {
                stats.dead_branches_eliminated += 1;
                let chosen = if b { then_block } else { else_block };
                let pb = pe_block(chosen, env, stats);
                if pb.stmts.is_empty() {
                    if let Some(t) = pb.tail_expr {
                        return *t;
                    }
                }
            }
            let mut te = env.clone();
            let mut ee = env.clone();
            HirExpr {
                kind: HirExprKind::IfExpr {
                    cond: Box::new(pc),
                    then_block: pe_block(then_block, &mut te, stats),
                    else_block: pe_block(else_block, &mut ee, stats),
                },
                ty,
                span,
            }
        }
        HirExprKind::Call { callee, args } => HirExpr {
            kind: HirExprKind::Call {
                callee: callee.clone(),
                args: args.iter().map(|(m, a)| (*m, pe_expr(a, env, stats))).collect(),
            },
            ty,
            span,
        },
        _ => expr.clone(),
    }
}

fn static_val_to_expr(sv: &StaticVal, ty: Ty, span: Span) -> HirExpr {
    match sv {
        StaticVal::Int(v) => HirExpr { kind: HirExprKind::IntLit(*v), ty, span },
        StaticVal::Float(v) => HirExpr { kind: HirExprKind::FloatLit(*v), ty, span },
        StaticVal::Bool(b) => HirExpr { kind: HirExprKind::BoolLit(*b), ty, span },
    }
}

fn try_eval_static(expr: &HirExpr, env: &HashMap<String, StaticVal>) -> Option<StaticVal> {
    match &expr.kind {
        HirExprKind::IntLit(v) => Some(StaticVal::Int(*v)),
        HirExprKind::FloatLit(v) => Some(StaticVal::Float(*v)),
        HirExprKind::BoolLit(b) => Some(StaticVal::Bool(*b)),
        HirExprKind::Var(n) => env.get(n).cloned(),
        HirExprKind::Unary { op, operand } => {
            let v = try_eval_static(operand, env)?;
            match (op, v) {
                (UnaryOp::Neg, StaticVal::Int(x)) => Some(StaticVal::Int(x.wrapping_neg())),
                (UnaryOp::Neg, StaticVal::Float(x)) => Some(StaticVal::Float(-x)),
                (UnaryOp::Not, StaticVal::Bool(b)) => Some(StaticVal::Bool(!b)),
                (UnaryOp::BitNot, StaticVal::Int(x)) => Some(StaticVal::Int(!x)),
                _ => None,
            }
        }
        HirExprKind::Cast { expr: inner, to } => {
            let v = try_eval_static(inner, env)?;
            match (v, to) {
                (StaticVal::Int(x), Ty::F64 | Ty::F32 | Ty::F16) => {
                    let f = if inner.ty == Ty::U8 {
                        ((x as u8) as u64) as f64
                    } else if inner.ty == Ty::U32 {
                        ((x as u32) as u64) as f64
                    } else if inner.ty == Ty::U64 {
                        (x as u64) as f64
                    } else {
                        x as f64
                    };
                    Some(StaticVal::Float(f))
                }
                (StaticVal::Float(x), Ty::U8) => Some(StaticVal::Int((x as u8) as i64)),
                (StaticVal::Float(x), Ty::U32) => Some(StaticVal::Int((x as u32) as i64)),
                (StaticVal::Float(x), Ty::U64) => Some(StaticVal::Int((x as u64) as i64)),
                (StaticVal::Float(x), Ty::I64 | Ty::I32) => Some(StaticVal::Int(x as i64)),
                (StaticVal::Int(x), Ty::U8) => Some(StaticVal::Int(x & 0xff)),
                (StaticVal::Int(x), Ty::U32) => Some(StaticVal::Int(x & 0xffff_ffff)),
                (StaticVal::Int(x), Ty::I64 | Ty::U64) if inner.ty == Ty::U8 => Some(StaticVal::Int(x & 0xff)),
                (StaticVal::Int(x), Ty::I64 | Ty::U64) if inner.ty == Ty::U32 => Some(StaticVal::Int(x & 0xffff_ffff)),
                (other, _) => Some(other),
            }
        }
        HirExprKind::Binary { op, lhs, rhs } => {
            let l = try_eval_static(lhs, env)?;
            let r = try_eval_static(rhs, env)?;
            let is_u = lhs.ty.is_unsigned();
            match (l, r) {
                (StaticVal::Int(a), StaticVal::Int(b)) => {
                    let ua = match lhs.ty {
                        Ty::U8 => (a as u8) as u64,
                        Ty::U32 => (a as u32) as u64,
                        _ => a as u64,
                    };
                    let ub = match lhs.ty {
                        Ty::U8 => (b as u8) as u64,
                        Ty::U32 => (b as u32) as u64,
                        _ => b as u64,
                    };
                    match op {
                        BinOp::Add => Some(StaticVal::Int(if lhs.ty == Ty::U8 { (a.wrapping_add(b)) & 0xff } else if lhs.ty == Ty::U32 { (a.wrapping_add(b)) & 0xffff_ffff } else { a.wrapping_add(b) })),
                        BinOp::Sub => Some(StaticVal::Int(if lhs.ty == Ty::U8 { (a.wrapping_sub(b)) & 0xff } else if lhs.ty == Ty::U32 { (a.wrapping_sub(b)) & 0xffff_ffff } else { a.wrapping_sub(b) })),
                        BinOp::Mul => Some(StaticVal::Int(if lhs.ty == Ty::U8 { (a.wrapping_mul(b)) & 0xff } else if lhs.ty == Ty::U32 { (a.wrapping_mul(b)) & 0xffff_ffff } else { a.wrapping_mul(b) })),
                        BinOp::Div if (if is_u { ub != 0 } else { b != 0 }) => Some(StaticVal::Int(if is_u { (ua / ub) as i64 } else { a.wrapping_div(b) })),
                        BinOp::Rem if (if is_u { ub != 0 } else { b != 0 }) => Some(StaticVal::Int(if is_u { (ua % ub) as i64 } else { a.wrapping_rem(b) })),
                        BinOp::BitAnd => Some(StaticVal::Int(a & b)),
                        BinOp::BitOr => Some(StaticVal::Int(a | b)),
                        BinOp::BitXor => Some(StaticVal::Int(a ^ b)),
                        BinOp::Shl => Some(StaticVal::Int(if lhs.ty == Ty::U8 { (a.wrapping_shl(b as u32)) & 0xff } else if lhs.ty == Ty::U32 { (a.wrapping_shl(b as u32)) & 0xffff_ffff } else { a.wrapping_shl(b as u32) })),
                        BinOp::Shr => Some(StaticVal::Int(if is_u { (ua.wrapping_shr(b as u32)) as i64 } else { a.wrapping_shr(b as u32) })),
                        BinOp::Eq => Some(StaticVal::Bool(if is_u { ua == ub } else { a == b })),
                        BinOp::Ne => Some(StaticVal::Bool(if is_u { ua != ub } else { a != b })),
                        BinOp::Lt => Some(StaticVal::Bool(if is_u { ua < ub } else { a < b })),
                        BinOp::Le => Some(StaticVal::Bool(if is_u { ua <= ub } else { a <= b })),
                        BinOp::Gt => Some(StaticVal::Bool(if is_u { ua > ub } else { a > b })),
                        BinOp::Ge => Some(StaticVal::Bool(if is_u { ua >= ub } else { a >= b })),
                        _ => None,
                    }
                }
                (StaticVal::Float(a), StaticVal::Float(b)) => match op {
                    BinOp::Add => Some(StaticVal::Float(a + b)),
                    BinOp::Sub => Some(StaticVal::Float(a - b)),
                    BinOp::Mul => Some(StaticVal::Float(a * b)),
                    BinOp::Div if b != 0.0 => Some(StaticVal::Float(a / b)),
                    BinOp::Eq => Some(StaticVal::Bool(a == b)),
                    BinOp::Ne => Some(StaticVal::Bool(a != b)),
                    BinOp::Lt => Some(StaticVal::Bool(a < b)),
                    BinOp::Le => Some(StaticVal::Bool(a <= b)),
                    BinOp::Gt => Some(StaticVal::Bool(a > b)),
                    BinOp::Ge => Some(StaticVal::Bool(a >= b)),
                    _ => None,
                },
                (StaticVal::Bool(a), StaticVal::Bool(b)) => match op {
                    BinOp::And => Some(StaticVal::Bool(a && b)),
                    BinOp::Or => Some(StaticVal::Bool(a || b)),
                    BinOp::Eq => Some(StaticVal::Bool(a == b)),
                    BinOp::Ne => Some(StaticVal::Bool(a != b)),
                    _ => None,
                },
                _ => None,
            }
        }
        _ => None,
    }
}
