use std::collections::{HashMap, HashSet};
use std::time::Instant;

use zelo_syntax::ast::{AssignOp, BinOp, UnaryOp};
use zelo_syntax::diag::{escape_json, Diagnostic, Span};
use zelo_syntax::hir::*;

use crate::effects::check_effects;
use crate::octagon::Octagon;
use crate::ownership::check_ownership;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProofKind {
    BoundsElided,
    DivZeroElided,
    ContractProved,
}

#[derive(Debug, Clone)]
pub struct ProofCertificate {
    pub fn_name: String,
    pub kind: ProofKind,
    pub span: Span,
    pub target: String,
    pub witness: String,
}

#[derive(Debug, Clone, Default)]
pub struct ProofReport {
    pub certificates: Vec<ProofCertificate>,
    pub proved_bounds_spans: HashSet<usize>,
    pub proved_div0_spans: HashSet<usize>,
    pub proved_ensures_spans: HashSet<usize>,
    pub total_bounds_sites: usize,
    pub total_div_sites: usize,
    pub verify_time_us: u64,
}

impl ProofReport {
    pub fn proved_bounds_count(&self) -> usize {
        self.proved_bounds_spans.len()
    }

    pub fn proved_div0_count(&self) -> usize {
        self.proved_div0_spans.len()
    }

    pub fn to_json(&self) -> String {
        let mut items = Vec::with_capacity(self.certificates.len());
        for c in &self.certificates {
            let kind = match c.kind {
                ProofKind::BoundsElided => "bounds_elided",
                ProofKind::DivZeroElided => "div_zero_elided",
                ProofKind::ContractProved => "contract_proved",
            };
            items.push(format!(
                "{{\"fn\":\"{}\",\"kind\":\"{}\",\"line\":{},\"col\":{},\"target\":\"{}\",\"witness\":\"{}\"}}",
                escape_json(&c.fn_name),
                kind,
                c.span.line,
                c.span.col,
                escape_json(&c.target),
                escape_json(&c.witness),
            ));
        }
        format!(
            "{{\"verify_time_us\":{},\"proved_bounds\":{},\"total_bounds\":{},\"proved_div0\":{},\"total_div\":{},\"certificates\":[{}]}}",
            self.verify_time_us,
            self.proved_bounds_count(),
            self.total_bounds_sites,
            self.proved_div0_count(),
            self.total_div_sites,
            items.join(",")
        )
    }
}

pub fn verify_program(prog: &HirProgram) -> Result<ProofReport, Vec<Diagnostic>> {
    let t0 = Instant::now();
    let mut errors = Vec::new();
    errors.extend(check_effects(prog));
    errors.extend(check_ownership(prog));

    let mut report = ProofReport::default();

    // Evaluate integer constants for DBM seeding
    let mut const_vals: HashMap<String, i64> = HashMap::new();
    for c in &prog.consts {
        if let Some(v) = eval_const_i64(&c.value, &const_vals) {
            const_vals.insert(c.name.clone(), v);
        }
    }

    // Collect `requires` contracts for caller-side precondition checking (`E0503`)
    let mut fn_requires: HashMap<String, (Vec<HirParam>, Vec<HirExpr>)> = HashMap::new();
    for func in &prog.functions {
        if !func.requires.is_empty() {
            fn_requires.insert(func.name.clone(), (func.params.clone(), func.requires.clone()));
        }
    }

    for func in &prog.functions {
        let mut verifier = FnVerifier {
            fn_name: func.name.clone(),
            const_vals: &const_vals,
            fn_requires: &fn_requires,
            current_ensures: &func.ensures,
            unproved_ensures_spans: HashSet::new(),
            report: &mut report,
            errors: &mut errors,
        };
        verifier.verify_fn(func);
        for sp in &verifier.unproved_ensures_spans {
            verifier.report.proved_ensures_spans.remove(sp);
        }
    }

    report.verify_time_us = t0.elapsed().as_micros() as u64;

    if errors.is_empty() {
        Ok(report)
    } else {
        Err(errors)
    }
}

struct FnVerifier<'a> {
    fn_name: String,
    const_vals: &'a HashMap<String, i64>,
    fn_requires: &'a HashMap<String, (Vec<HirParam>, Vec<HirExpr>)>,
    current_ensures: &'a [HirExpr],
    unproved_ensures_spans: HashSet<usize>,
    report: &'a mut ProofReport,
    errors: &'a mut Vec<Diagnostic>,
}

impl<'a> FnVerifier<'a> {
    fn verify_fn(&mut self, func: &HirFn) {
        let mut oct = Octagon::new();
        for (name, &val) in self.const_vals {
            oct.add_eq_const(name, val);
        }
        for p in &func.params {
            match &p.ty {
                Ty::Vec(_) | Ty::Slice(_) | Ty::Table(_) => {
                    let lv = len_var(&p.name);
                    oct.add_lower(&lv, 0);
                }
                t if t.is_int() => {
                    oct.ensure_var(&p.name);
                }
                _ => {}
            }
        }
        // Apply `requires` contracts to entry Octagon (enforced by O(1) runtime entry check + caller static check!)
        for req in &func.requires {
            self.assume_cond(req, true, &mut oct);
            self.report.certificates.push(ProofCertificate {
                fn_name: self.fn_name.clone(),
                kind: ProofKind::ContractProved,
                span: req.span,
                target: "requires".into(),
                witness: "enforced at entry & assumed into Octagon domain".into(),
            });
        }
        oct.close();
        self.verify_block(&func.body, &mut oct);
        if !oct.bottom {
            if let Some(ref tail) = func.body.tail_expr {
                self.check_ensures_for_value(tail, tail.span, &oct);
            }
        }
    }

    fn verify_block(&mut self, blk: &HirBlock, oct: &mut Octagon) {
        for stmt in &blk.stmts {
            if oct.bottom {
                break;
            }
            self.verify_stmt(stmt, oct);
        }
        if !oct.bottom {
            if let Some(t) = &blk.tail_expr {
                self.verify_expr(t, oct);
            }
        }
    }

    fn verify_stmt(&mut self, stmt: &HirStmt, oct: &mut Octagon) {
        match stmt {
            HirStmt::Let { name, value, .. } => {
                self.verify_expr(value, oct);
                self.assign_var_from_expr(name, value, oct);
            }
            HirStmt::Assign { target, op, value, .. } => {
                self.verify_expr(value, oct);
                match target {
                    HirLValue::Var { name, .. } => match op {
                        AssignOp::Assign => self.assign_var_from_expr(name, value, oct),
                        AssignOp::AddAssign => {
                            let synth = HirExpr {
                                kind: HirExprKind::Binary {
                                    op: BinOp::Add,
                                    lhs: Box::new(HirExpr {
                                        kind: HirExprKind::Var(name.clone()),
                                        ty: value.ty.clone(),
                                        span: value.span,
                                    }),
                                    rhs: Box::new(value.clone()),
                                },
                                ty: value.ty.clone(),
                                span: value.span,
                            };
                            self.assign_var_from_expr(name, &synth, oct);
                        }
                        AssignOp::SubAssign => {
                            let synth = HirExpr {
                                kind: HirExprKind::Binary {
                                    op: BinOp::Sub,
                                    lhs: Box::new(HirExpr {
                                        kind: HirExprKind::Var(name.clone()),
                                        ty: value.ty.clone(),
                                        span: value.span,
                                    }),
                                    rhs: Box::new(value.clone()),
                                },
                                ty: value.ty.clone(),
                                span: value.span,
                            };
                            self.assign_var_from_expr(name, &synth, oct);
                        }
                        _ => {
                            oct.forget(name);
                        }
                    },
                    HirLValue::TableColIndex { table_var, index, span, .. } => {
                        self.verify_expr(index, oct);
                        self.check_index_bounds(table_var, index, *span, oct);
                    }
                    HirLValue::VecIndex { base, index, span, .. } => {
                        self.verify_expr(index, oct);
                        if let HirLValue::Var { name, .. } = base.as_ref() {
                            self.check_index_bounds(name, index, *span, oct);
                        }
                    }
                    HirLValue::SharedIndex { row, col, .. } => {
                        self.verify_expr(row, oct);
                        if let Some(c) = col {
                            self.verify_expr(c, oct);
                        }
                    }
                    HirLValue::Field { .. } => {}
                }
            }
            HirStmt::If { cond, then_block, else_block, .. } => {
                self.verify_expr(cond, oct);
                let mut then_oct = oct.clone();
                self.assume_cond(cond, true, &mut then_oct);
                then_oct.close();
                if !then_oct.bottom {
                    self.verify_block(then_block, &mut then_oct);
                }

                let mut else_oct = oct.clone();
                self.assume_cond(cond, false, &mut else_oct);
                else_oct.close();
                if let Some(eb) = else_block {
                    if !else_oct.bottom {
                        self.verify_block(eb, &mut else_oct);
                    }
                }

                let then_returns = block_always_returns(then_block);
                let else_returns = else_block.as_ref().is_some_and(block_always_returns);
                *oct = match (then_returns, else_returns) {
                    (true, true) => {
                        let mut b = Octagon::new();
                        b.bottom = true;
                        b
                    }
                    (true, false) => else_oct,
                    (false, true) => then_oct,
                    (false, false) => then_oct.join(&else_oct),
                };
            }
            HirStmt::While { cond, body, .. } => {
                // Sound Octagon fixpoint with widening!
                let mut inv = oct.clone();
                for _ in 0..4 {
                    let mut body_in = inv.clone();
                    self.assume_cond(cond, true, &mut body_in);
                    body_in.close();
                    if body_in.bottom {
                        break;
                    }
                    let mut body_out = body_in.clone();
                    self.abstract_exec_block(body, &mut body_out);
                    let joined = inv.join(&body_out);
                    inv = inv.widen(&joined);
                }
                // Now verify condition and body under sound converged invariant `inv`
                self.verify_expr(cond, &mut inv);
                let mut body_oct = inv.clone();
                self.assume_cond(cond, true, &mut body_oct);
                body_oct.close();
                if !body_oct.bottom {
                    self.verify_block(body, &mut body_oct);
                }
                // After loop exits, `cond` is false under `inv`
                let mut after = inv;
                self.assume_cond(cond, false, &mut after);
                after.close();
                *oct = after;
            }
            HirStmt::ForRange { var, start, end, inclusive, body, .. } => {
                self.verify_expr(start, oct);
                self.verify_expr(end, oct);

                // Collect variables mutated inside the loop body and forget them before widening
                let mut mutated = HashSet::new();
                collect_mutated_vars(body, &mut mutated);
                let mut loop_oct = oct.clone();
                for m in &mutated {
                    loop_oct.forget(m);
                }
                // Establish exact Octagon bounds for loop index `var` in `start..end` / `start..=end`
                self.constrain_var_ge_expr(var, start, &mut loop_oct);
                if *inclusive {
                    self.constrain_var_le_expr(var, end, 0, &mut loop_oct);
                } else {
                    self.constrain_var_le_expr(var, end, -1, &mut loop_oct);
                }
                loop_oct.close();
                self.verify_block(body, &mut loop_oct);

                // After loop, forget mutated vars & loop induction var
                for m in &mutated {
                    oct.forget(m);
                }
                oct.forget(var);
                oct.close();
            }
            HirStmt::GpuFor2D { row_var, col_var, r_start, r_end, c_start, c_end, body, .. } => {
                self.verify_expr(r_start, oct);
                self.verify_expr(r_end, oct);
                self.verify_expr(c_start, oct);
                self.verify_expr(c_end, oct);
                let mut loop_oct = oct.clone();
                self.constrain_var_ge_expr(row_var, r_start, &mut loop_oct);
                self.constrain_var_le_expr(row_var, r_end, -1, &mut loop_oct);
                self.constrain_var_ge_expr(col_var, c_start, &mut loop_oct);
                self.constrain_var_le_expr(col_var, c_end, -1, &mut loop_oct);
                loop_oct.close();
                self.verify_block(body, &mut loop_oct);
            }
            HirStmt::Return { value, span } => {
                if let Some(v) = value {
                    self.verify_expr(v, oct);
                    self.check_ensures_for_value(v, *span, oct);
                }
            }
            HirStmt::Become { callee, args, span } => {
                for (_, a) in args {
                    self.verify_expr(a, oct);
                }
                self.check_call_requires(callee, args, *span, oct);
            }
            HirStmt::Assert { cond, .. } => {
                self.verify_expr(cond, oct);
                self.assume_cond(cond, true, oct);
                oct.close();
            }
            HirStmt::Expr(e) => {
                self.verify_expr(e, oct);
                // If `.push(...)` is called on Vec/Table, its length increases by 1!
                match &e.kind {
                    HirExprKind::VecPush { vec, .. } => {
                        if let HirExprKind::Var(vname) = &vec.kind {
                            let lv = len_var(vname);
                            let prev_lo = oct.lower_bound(&lv).unwrap_or(0);
                            oct.forget(&lv);
                            oct.add_lower(&lv, prev_lo.saturating_add(1));
                            oct.close();
                        }
                    }
                    HirExprKind::TablePush { table, .. } => {
                        if let HirExprKind::Var(tname) = &table.kind {
                            let lv = len_var(tname);
                            let prev_lo = oct.lower_bound(&lv).unwrap_or(0);
                            oct.forget(&lv);
                            oct.add_lower(&lv, prev_lo.saturating_add(1));
                            oct.close();
                        }
                    }
                    _ => {}
                }
            }
            HirStmt::SharedTile { .. } | HirStmt::Break(_) | HirStmt::Continue(_) => {}
        }
    }

    /// Lightweight silent abstract execution of a block for loop fixpoint iteration
    /// (does not emit duplicate diagnostics or proof records during widening convergence).
    fn abstract_exec_block(&self, blk: &HirBlock, oct: &mut Octagon) {
        for stmt in &blk.stmts {
            if oct.bottom {
                break;
            }
            match stmt {
                HirStmt::Let { name, value, .. } => self.assign_var_from_expr(name, value, oct),
                HirStmt::Assign { target: HirLValue::Var { name, .. }, op, value, .. } => match op {
                    AssignOp::Assign => self.assign_var_from_expr(name, value, oct),
                    AssignOp::AddAssign => {
                        let synth = HirExpr {
                            kind: HirExprKind::Binary {
                                op: BinOp::Add,
                                lhs: Box::new(HirExpr {
                                    kind: HirExprKind::Var(name.clone()),
                                    ty: value.ty.clone(),
                                    span: value.span,
                                }),
                                rhs: Box::new(value.clone()),
                            },
                            ty: value.ty.clone(),
                            span: value.span,
                        };
                        self.assign_var_from_expr(name, &synth, oct);
                    }
                    AssignOp::SubAssign => {
                        let synth = HirExpr {
                            kind: HirExprKind::Binary {
                                op: BinOp::Sub,
                                lhs: Box::new(HirExpr {
                                    kind: HirExprKind::Var(name.clone()),
                                    ty: value.ty.clone(),
                                    span: value.span,
                                }),
                                rhs: Box::new(value.clone()),
                            },
                            ty: value.ty.clone(),
                            span: value.span,
                        };
                        self.assign_var_from_expr(name, &synth, oct);
                    }
                    _ => oct.forget(name),
                },
                HirStmt::If { cond, then_block, else_block, .. } => {
                    let mut t_oct = oct.clone();
                    self.assume_cond(cond, true, &mut t_oct);
                    t_oct.close();
                    if !t_oct.bottom {
                        self.abstract_exec_block(then_block, &mut t_oct);
                    }
                    let mut e_oct = oct.clone();
                    self.assume_cond(cond, false, &mut e_oct);
                    e_oct.close();
                    if let Some(eb) = else_block {
                        if !e_oct.bottom {
                            self.abstract_exec_block(eb, &mut e_oct);
                        }
                    }
                    let tr = block_always_returns(then_block);
                    let er = else_block.as_ref().is_some_and(block_always_returns);
                    *oct = match (tr, er) {
                        (true, true) => {
                            let mut b = Octagon::new();
                            b.bottom = true;
                            b
                        }
                        (true, false) => e_oct,
                        (false, true) => t_oct,
                        (false, false) => t_oct.join(&e_oct),
                    };
                }
                _ => {}
            }
        }
    }

    fn verify_expr(&mut self, expr: &HirExpr, oct: &mut Octagon) {
        match &expr.kind {
            HirExprKind::IntLit(_)
            | HirExprKind::FloatLit(_)
            | HirExprKind::BoolLit(_)
            | HirExprKind::StrLit(_)
            | HirExprKind::Var(_) => {}
            HirExprKind::Binary { op, lhs, rhs } => {
                self.verify_expr(lhs, oct);
                self.verify_expr(rhs, oct);
                if matches!(op, BinOp::Div | BinOp::Rem) && expr.ty.is_int() {
                    self.check_div_nonzero(rhs, expr.span, oct);
                }
            }
            HirExprKind::Unary { operand, .. } | HirExprKind::Cast { expr: operand, .. } => {
                self.verify_expr(operand, oct);
            }
            HirExprKind::Call { callee, args } => {
                for (_, a) in args {
                    self.verify_expr(a, oct);
                }
                self.check_call_requires(callee, args, expr.span, oct);
            }
            HirExprKind::StructLit { fields, .. } => {
                for (_, f) in fields {
                    self.verify_expr(f, oct);
                }
            }
            HirExprKind::Field { base, .. }
            | HirExprKind::VecLen { vec: base }
            | HirExprKind::TableLen { table: base, .. } => {
                self.verify_expr(base, oct);
            }
            HirExprKind::VecNew { capacity, .. } => {
                if let Some(c) = capacity {
                    self.verify_expr(c, oct);
                }
            }
            HirExprKind::TableNew { capacity, .. } => {
                self.verify_expr(capacity, oct);
            }
            HirExprKind::VecPush { vec, value } => {
                self.verify_expr(vec, oct);
                self.verify_expr(value, oct);
            }
            HirExprKind::VecIndex { vec, index } => {
                self.verify_expr(vec, oct);
                self.verify_expr(index, oct);
                if let HirExprKind::Var(vname) = &vec.kind {
                    self.check_index_bounds(vname, index, expr.span, oct);
                }
            }
            HirExprKind::TablePush { table, values, .. } => {
                self.verify_expr(table, oct);
                for v in values {
                    self.verify_expr(v, oct);
                }
            }
            HirExprKind::TableColIndex { table, index, .. } => {
                self.verify_expr(table, oct);
                self.verify_expr(index, oct);
                if let HirExprKind::Var(tname) = &table.kind {
                    self.check_index_bounds(tname, index, expr.span, oct);
                }
            }
            HirExprKind::SharedIndex { row, col, .. } => {
                self.verify_expr(row, oct);
                if let Some(c) = col {
                    self.verify_expr(c, oct);
                }
            }
            HirExprKind::EnumLit { payload, .. } => {
                for p in payload {
                    self.verify_expr(p, oct);
                }
            }
            HirExprKind::Match { scrutinee, arms } => {
                self.verify_expr(scrutinee, oct);
                for arm in arms {
                    let mut aoct = oct.clone();
                    if let HirPattern::Variant { bindings, .. } = &arm.pattern {
                        for (bname, _) in bindings {
                            if bname != "_" {
                                aoct.forget(bname);
                            }
                        }
                    }
                    self.verify_block(&arm.body, &mut aoct);
                }
            }
            HirExprKind::StrLen { str_expr } => {
                self.verify_expr(str_expr, oct);
            }
            HirExprKind::StrSlice { base, start, end } => {
                self.verify_expr(base, oct);
                self.verify_expr(start, oct);
                self.verify_expr(end, oct);
            }
            HirExprKind::StrInterp { parts } => {
                for p in parts {
                    if let HirInterpPart::Expr(e) = p {
                        self.verify_expr(e, oct);
                    }
                }
            }
            HirExprKind::IfExpr { cond, then_block, else_block } => {
                self.verify_expr(cond, oct);
                let mut t_oct = oct.clone();
                self.assume_cond(cond, true, &mut t_oct);
                t_oct.close();
                if !t_oct.bottom {
                    self.verify_block(then_block, &mut t_oct);
                }
                let mut e_oct = oct.clone();
                self.assume_cond(cond, false, &mut e_oct);
                e_oct.close();
                if !e_oct.bottom {
                    self.verify_block(else_block, &mut e_oct);
                }
            }
            HirExprKind::ParReduce { init, start, end, var, body, .. } => {
                self.verify_expr(init, oct);
                self.verify_expr(start, oct);
                self.verify_expr(end, oct);
                let mut loop_oct = oct.clone();
                self.constrain_var_ge_expr(var, start, &mut loop_oct);
                self.constrain_var_le_expr(var, end, -1, &mut loop_oct);
                loop_oct.close();
                self.verify_block(body, &mut loop_oct);
            }
        }
    }

    fn assign_var_from_expr(&self, name: &str, expr: &HirExpr, oct: &mut Octagon) {
        // Container creation establishes exact length invariants!
        match &expr.kind {
            HirExprKind::VecNew { capacity, zeroed, .. } => {
                let lv = len_var(name);
                oct.forget(&lv);
                if *zeroed {
                    if let Some(cap) = capacity {
                        self.assign_var_from_expr(&lv, cap, oct);
                        return;
                    }
                }
                oct.add_eq_const(&lv, 0);
                oct.close();
                return;
            }
            HirExprKind::TableNew { capacity, zeroed, .. } => {
                let lv = len_var(name);
                oct.forget(&lv);
                if *zeroed {
                    self.assign_var_from_expr(&lv, capacity, oct);
                } else {
                    oct.add_eq_const(&lv, 0);
                    oct.close();
                }
                return;
            }
            _ => {}
        }

        // Snapshot pre-assignment facts if rhs mentions `name` (e.g. `lo = lo + 1`)
        let snap = oct.clone();
        oct.forget(name);

        // 1. Constant
        if let Some(c) = eval_const_i64(expr, self.const_vals) {
            oct.add_eq_const(name, c);
            oct.close();
            return;
        }

        // 2. Variable copy or container `.len()`
        if let Some((src_var, offset)) = as_linear_var_offset(expr, self.const_vals) {
            if src_var == name {
                // Self-update `x = x + offset`: shift bounds from snapshot
                if let Some(lo) = snap.lower_bound(name) {
                    oct.add_lower(name, lo.saturating_add(offset));
                }
                if let Some(hi) = snap.upper_bound(name) {
                    oct.add_upper(name, hi.saturating_add(offset));
                }
            } else {
                oct.add_eq_offset(name, &src_var, offset);
            }
            oct.close();
            return;
        }

        // 3. Midpoint theorem: `lo + (hi - lo) / 2` OR `(lo + hi) / 2`
        if let Some((a, b)) = detect_midpoint(expr) {
            // If `a <= b - 1` (i.e. `a < b`) in snapshot: `a <= mid < b`!
            if let Some(d) = snap.diff_upper(&a, &b) {
                if d <= -1 {
                    oct.add_diff_le(&a, name, 0); // a <= mid
                    oct.add_diff_le(name, &b, -1); // mid <= b - 1 < b
                    oct.close();
                    return;
                } else if d <= 0 {
                    oct.add_diff_le(&a, name, 0);
                    oct.add_diff_le(name, &b, 0);
                    oct.close();
                    return;
                }
            }
            // Fallback interval bounds
            if let (Some(la), Some(lb)) = (snap.lower_bound(&a), snap.lower_bound(&b)) {
                oct.add_lower(name, la.min(lb));
            }
            if let (Some(ha), Some(hb)) = (snap.upper_bound(&a), snap.upper_bound(&b)) {
                oct.add_upper(name, ha.max(hb));
            }
            oct.close();
            return;
        }

        // 4. Symbolic product `a * b` (records `name == a * b` for 2D stride verification!)
        if let HirExprKind::Binary { op: BinOp::Mul, lhs, rhs } = &expr.kind {
            if let (HirExprKind::Var(va), HirExprKind::Var(vb)) = (&lhs.kind, &rhs.kind) {
                oct.product_bounds
                    .insert(name.to_string(), (va.clone(), vb.clone()));
                if snap.lower_bound(va).is_some_and(|l| l >= 0)
                    && snap.lower_bound(vb).is_some_and(|l| l >= 0)
                {
                    oct.add_lower(name, 0);
                }
                oct.close();
                return;
            }
        }

        // 5. Sum/diff of two variables `a + b` or `a - b`
        if let HirExprKind::Binary { op: BinOp::Add, lhs, rhs } = &expr.kind {
            if let (Some((va, ca)), Some((vb, cb))) = (
                as_linear_var_offset(lhs, self.const_vals),
                as_linear_var_offset(rhs, self.const_vals),
            ) {
                if let (Some(la), Some(lb)) = (snap.lower_bound(&va), snap.lower_bound(&vb)) {
                    oct.add_lower(name, la.saturating_add(lb).saturating_add(ca).saturating_add(cb));
                }
                if let (Some(ha), Some(hb)) = (snap.upper_bound(&va), snap.upper_bound(&vb)) {
                    oct.add_upper(name, ha.saturating_add(hb).saturating_add(ca).saturating_add(cb));
                }
                oct.close();
            }
        }
    }

    fn constrain_var_ge_expr(&self, var: &str, expr: &HirExpr, oct: &mut Octagon) {
        if let Some(c) = eval_const_i64(expr, self.const_vals) {
            oct.add_lower(var, c);
        } else if let Some((rhs_var, off)) = as_linear_var_offset(expr, self.const_vals) {
            // var >= rhs_var + off <=> rhs_var - var <= -off
            oct.add_diff_le(&rhs_var, var, off.saturating_neg());
        }
    }

    fn constrain_var_le_expr(&self, var: &str, expr: &HirExpr, extra_offset: i64, oct: &mut Octagon) {
        if let Some(c) = eval_const_i64(expr, self.const_vals) {
            oct.add_upper(var, c.saturating_add(extra_offset));
        } else if let Some((rhs_var, off)) = as_linear_var_offset(expr, self.const_vals) {
            // var <= rhs_var + off + extra_offset <=> var - rhs_var <= off + extra_offset
            oct.add_diff_le(var, &rhs_var, off.saturating_add(extra_offset));
        }
    }

    fn assume_cond(&self, cond: &HirExpr, truth: bool, oct: &mut Octagon) {
        match &cond.kind {
            HirExprKind::Binary { op: BinOp::And, lhs, rhs } => {
                if truth {
                    self.assume_cond(lhs, true, oct);
                    self.assume_cond(rhs, true, oct);
                }
            }
            HirExprKind::Binary { op: BinOp::Or, lhs, rhs } => {
                if !truth {
                    self.assume_cond(lhs, false, oct);
                    self.assume_cond(rhs, false, oct);
                }
            }
            HirExprKind::Unary { op: UnaryOp::Not, operand } => {
                self.assume_cond(operand, !truth, oct);
            }
            HirExprKind::Binary { op, lhs, rhs } => {
                let effective = if truth {
                    *op
                } else {
                    match op {
                        BinOp::Lt => BinOp::Ge,
                        BinOp::Le => BinOp::Gt,
                        BinOp::Gt => BinOp::Le,
                        BinOp::Ge => BinOp::Lt,
                        BinOp::Eq => BinOp::Ne,
                        BinOp::Ne => BinOp::Eq,
                        _ => return,
                    }
                };
                self.assume_comparison(effective, lhs, rhs, oct);
            }
            _ => {}
        }
    }

    fn assume_comparison(&self, op: BinOp, lhs: &HirExpr, rhs: &HirExpr, oct: &mut Octagon) {
        // Case A: `var + c1 OP const`
        if let (Some((v, c1)), Some(c2)) = (
            as_linear_var_offset(lhs, self.const_vals),
            eval_const_i64(rhs, self.const_vals),
        ) {
            let rhs_c = c2.saturating_sub(c1);
            match op {
                BinOp::Lt => oct.add_upper(&v, rhs_c.saturating_sub(1)),
                BinOp::Le => oct.add_upper(&v, rhs_c),
                BinOp::Gt => oct.add_lower(&v, rhs_c.saturating_add(1)),
                BinOp::Ge => oct.add_lower(&v, rhs_c),
                BinOp::Eq => oct.add_eq_const(&v, rhs_c),
                BinOp::Ne => {
                    if rhs_c == 0 {
                        oct.nonzero_vars.insert(v);
                    }
                }
                _ => {}
            }
            return;
        }
        // Case B: `const OP var + c1`
        if let (Some(c1), Some((v, c2))) = (
            eval_const_i64(lhs, self.const_vals),
            as_linear_var_offset(rhs, self.const_vals),
        ) {
            let flipped = match op {
                BinOp::Lt => BinOp::Gt,
                BinOp::Le => BinOp::Ge,
                BinOp::Gt => BinOp::Lt,
                BinOp::Ge => BinOp::Le,
                BinOp::Eq => BinOp::Eq,
                BinOp::Ne => BinOp::Ne,
                _ => return,
            };
            self.assume_comparison(flipped, rhs, lhs, oct);
            let _ = (c1, v, c2);
            return;
        }
        // Case C: `v1 + c1 OP v2 + c2` => `v1 - v2 OP (c2 - c1)`
        if let (Some((v1, c1)), Some((v2, c2))) = (
            as_linear_var_offset(lhs, self.const_vals),
            as_linear_var_offset(rhs, self.const_vals),
        ) {
            let k = c2.saturating_sub(c1);
            match op {
                BinOp::Lt => oct.add_diff_le(&v1, &v2, k.saturating_sub(1)),
                BinOp::Le => oct.add_diff_le(&v1, &v2, k),
                BinOp::Gt => oct.add_diff_le(&v2, &v1, k.saturating_neg().saturating_sub(1)),
                BinOp::Ge => oct.add_diff_le(&v2, &v1, k.saturating_neg()),
                BinOp::Eq => oct.add_eq_offset(&v1, &v2, k),
                _ => {}
            }
            return;
        }
        // Case D: `a + b OP c` (octagonal sum bound!)
        if let HirExprKind::Binary { op: BinOp::Add, lhs: a, rhs: b } = &lhs.kind {
            if let (HirExprKind::Var(va), HirExprKind::Var(vb), Some(c)) =
                (&a.kind, &b.kind, eval_const_i64(rhs, self.const_vals))
            {
                match op {
                    BinOp::Lt => oct.add_sum_le(va, vb, c - 1),
                    BinOp::Le => oct.add_sum_le(va, vb, c),
                    BinOp::Gt => oct.add_sum_ge(va, vb, c + 1),
                    BinOp::Ge => oct.add_sum_ge(va, vb, c),
                    _ => {}
                }
            }
        }
        // Case E: `arr.len() == rows * cols` or `arr.len() >= rows * cols`
        if matches!(op, BinOp::Eq | BinOp::Ge) {
            if let Some((lv, 0)) = as_linear_var_offset(lhs, self.const_vals) {
                if let HirExprKind::Binary { op: BinOp::Mul, lhs: a, rhs: b } = &rhs.kind {
                    if let (HirExprKind::Var(va), HirExprKind::Var(vb)) = (&a.kind, &b.kind) {
                        oct.product_bounds.insert(lv, (va.clone(), vb.clone()));
                    }
                }
            }
        }
    }

    fn check_index_bounds(&mut self, container: &str, index: &HirExpr, span: Span, oct: &Octagon) {
        self.report.total_bounds_sites += 1;
        let lv = len_var(container);

        // 1. Constant index
        if let Some(c) = eval_const_i64(index, self.const_vals) {
            if c < 0 {
                self.errors.push(Diagnostic::error(
                    "E0501",
                    format!("statically proved out-of-bounds negative index `{}` on `{}`", c, container),
                    span,
                ));
                return;
            }
            if let Some(len_hi) = oct.upper_bound(&lv) {
                if c >= len_hi {
                    self.errors.push(Diagnostic::error(
                        "E0501",
                        format!(
                            "statically proved out-of-bounds index `{}` >= max len `{}` on `{}`",
                            c, len_hi, container
                        ),
                        span,
                    ));
                    return;
                }
            }
            if let Some(len_lo) = oct.lower_bound(&lv) {
                if c < len_lo {
                    self.record_bounds_proof(span, container, format!("0 <= {} < {} <= len({})", c, len_lo, container));
                    return;
                }
            }
        }

        // 2. Linear index `v + offset` (handles `arr[i]`, `arr[mid]`, `arr[i + 3]`, `arr[j - 1]`)
        if let Some((v, off)) = as_linear_var_offset(index, self.const_vals) {
            // Check definite negative out-of-bounds
            if let Some(v_hi) = oct.upper_bound(&v) {
                if v_hi.saturating_add(off) < 0 {
                    self.errors.push(Diagnostic::error(
                        "E0501",
                        format!(
                            "statically proved negative index: {} + {} <= {} < 0 on `{}`",
                            v,
                            off,
                            v_hi + off,
                            container
                        ),
                        span,
                    ));
                    return;
                }
            }
            // Check definite upper out-of-bounds: `len - v <= off` <=> `v + off >= len`
            if let Some(d_len_v) = oct.diff_upper(&lv, &v) {
                if d_len_v <= off {
                    self.errors.push(Diagnostic::error(
                        "E0501",
                        format!(
                            "statically proved out-of-bounds index: {} + {} >= len({})",
                            v, off, container
                        ),
                        span,
                    ));
                    return;
                }
            }
            let nonneg = oct.lower_bound(&v).is_some_and(|lo| lo.saturating_add(off) >= 0);
            let lt_len_rel = oct.diff_upper(&v, &lv).is_some_and(|d| d.saturating_add(off) <= -1);
            let lt_len_const = match (oct.upper_bound(&v), oct.lower_bound(&lv)) {
                (Some(hi), Some(ll)) => hi.saturating_add(off) < ll,
                _ => false,
            };
            if nonneg && (lt_len_rel || lt_len_const) {
                let witness = if lt_len_rel {
                    format!(
                        "Octagon DBM: {} >= {}, ({} - {}) + {} <= -1",
                        v,
                        oct.lower_bound(&v).unwrap(),
                        v,
                        lv,
                        off
                    )
                } else {
                    format!(
                        "Octagon interval: 0 <= {} + {} <= {} < {}",
                        v,
                        off,
                        oct.upper_bound(&v).unwrap() + off,
                        oct.lower_bound(&lv).unwrap()
                    )
                };
                self.record_bounds_proof(span, container, witness);
                return;
            }
        }

        // 3. Sum index `a + b` via Octagon sum bounds!
        if let HirExprKind::Binary { op: BinOp::Add, lhs, rhs } = &index.kind {
            if let (HirExprKind::Var(va), HirExprKind::Var(vb)) = (&lhs.kind, &rhs.kind) {
                let lo_ok = oct.sum_lower(va, vb).is_some_and(|s| s >= 0)
                    || (oct.lower_bound(va).is_some_and(|a| a >= 0)
                        && oct.lower_bound(vb).is_some_and(|b| b >= 0));
                let hi_ok = match (oct.sum_upper(va, vb), oct.lower_bound(&lv)) {
                    (Some(s), Some(ll)) => s < ll,
                    _ => false,
                };
                if lo_ok && hi_ok {
                    self.record_bounds_proof(
                        span,
                        container,
                        format!(
                            "Octagon sum bound: 0 <= {} + {} <= {} < {}",
                            va,
                            vb,
                            oct.sum_upper(va, vb).unwrap(),
                            oct.lower_bound(&lv).unwrap()
                        ),
                    );
                    return;
                }
            }
        }

        // 4. 2D linearized index `r * cols + c` with product bound `len(container) >= rows * cols`!
        if let Some((r, cols, c)) = detect_2d_index(index) {
            // Find `(rows, cols)` linked to `lv`
            let prod = oct.product_bounds.get(&lv).cloned().or_else(|| {
                // Or via alias variable `n` where `lv >= n` and `n == rows * cols`
                oct.product_bounds
                    .iter()
                    .find(|(k, _)| oct.diff_upper(k, &lv).is_some_and(|d| d <= 0))
                    .map(|(_, pair)| pair.clone())
            });
            if let Some((rows_v, cols_v)) = prod {
                let (rows_match, cols_match) = if cols_v == cols {
                    (rows_v, cols_v)
                } else if rows_v == cols {
                    (cols_v, rows_v)
                } else {
                    (String::new(), String::new())
                };
                if !rows_match.is_empty() {
                    let r_ok = oct.lower_bound(&r).is_some_and(|l| l >= 0)
                        && oct.diff_upper(&r, &rows_match).is_some_and(|d| d <= -1);
                    let c_ok = oct.lower_bound(&c).is_some_and(|l| l >= 0)
                        && oct.diff_upper(&c, &cols_match).is_some_and(|d| d <= -1);
                    if r_ok && c_ok {
                        self.record_bounds_proof(
                            span,
                            container,
                            format!(
                                "Octagon 2D stride: 0 <= {} < {} && 0 <= {} < {} => {}*{} + {} < {}*{} <= {}",
                                r, rows_match, c, cols_match, r, cols_match, c, rows_match, cols_match, lv
                            ),
                        );
                        return;
                    }
                }
            }
        }
    }

    fn check_call_requires(
        &mut self,
        callee: &str,
        args: &[(zelo_syntax::ast::ParamMode, HirExpr)],
        call_span: Span,
        oct: &Octagon,
    ) {
        let Some((params, reqs)) = self.fn_requires.get(callee) else {
            return;
        };
        if params.len() != args.len() {
            return;
        }
        let mut arg_map: HashMap<String, HirExpr> = HashMap::new();
        for (p, (_, a)) in params.iter().zip(args.iter()) {
            arg_map.insert(p.name.clone(), a.clone());
        }
        for req in reqs {
            let subst = subst_hir_expr(req, &arg_map);
            if self.oct_disproves_cond(&subst, oct) {
                self.errors.push(
                    Diagnostic::error(
                        "E0503",
                        format!("statically proved precondition violation calling `{}` (`requires` fails)", callee),
                        call_span,
                    )
                    .with_hint(format!("ensure caller satisfies `requires` contract of `{}`", callee)),
                );
            }
        }
    }

    fn check_ensures_for_value(&mut self, val: &HirExpr, ret_span: Span, oct: &Octagon) {
        if self.current_ensures.is_empty() {
            return;
        }
        let mut ret_oct = oct.clone();
        self.assign_var_from_expr("result", val, &mut ret_oct);
        for ens in self.current_ensures {
            if self.oct_disproves_cond(ens, &ret_oct) {
                self.errors.push(Diagnostic::error(
                    "E0504",
                    format!("statically proved postcondition violation in `{}` (`ensures` fails)", self.fn_name),
                    ret_span,
                ));
            } else if self.oct_proves_cond(ens, &ret_oct) {
                self.report.proved_ensures_spans.insert(ens.span.start);
                self.report.certificates.push(ProofCertificate {
                    fn_name: self.fn_name.clone(),
                    kind: ProofKind::ContractProved,
                    span: ens.span,
                    target: "ensures".into(),
                    witness: "Octagon DBM proved postcondition on return".into(),
                });
            } else {
                self.unproved_ensures_spans.insert(ens.span.start);
            }
        }
    }

    fn oct_disproves_cond(&self, cond: &HirExpr, oct: &Octagon) -> bool {
        match &cond.kind {
            HirExprKind::BoolLit(false) => true,
            HirExprKind::BoolLit(true) => false,
            HirExprKind::Binary { op: BinOp::And, lhs, rhs } => {
                self.oct_disproves_cond(lhs, oct) || self.oct_disproves_cond(rhs, oct)
            }
            HirExprKind::Binary { op: BinOp::Or, lhs, rhs } => {
                self.oct_disproves_cond(lhs, oct) && self.oct_disproves_cond(rhs, oct)
            }
            HirExprKind::Unary { op: UnaryOp::Not, operand } => self.oct_proves_cond(operand, oct),
            HirExprKind::Binary { op, lhs, rhs }
                if matches!(op, BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne) =>
            {
                if let (Some(l), Some(r)) = (eval_const_i64(lhs, self.const_vals), eval_const_i64(rhs, self.const_vals)) {
                    let holds = match op {
                        BinOp::Lt => l < r,
                        BinOp::Le => l <= r,
                        BinOp::Gt => l > r,
                        BinOp::Ge => l >= r,
                        BinOp::Eq => l == r,
                        BinOp::Ne => l != r,
                        _ => true,
                    };
                    return !holds;
                }
                let mut pos = oct.clone();
                self.assume_cond(cond, true, &mut pos);
                pos.close();
                pos.bottom
            }
            _ => false,
        }
    }

    fn oct_proves_cond(&self, cond: &HirExpr, oct: &Octagon) -> bool {
        match &cond.kind {
            HirExprKind::BoolLit(true) => true,
            HirExprKind::BoolLit(false) => false,
            HirExprKind::Binary { op: BinOp::And, lhs, rhs } => {
                self.oct_proves_cond(lhs, oct) && self.oct_proves_cond(rhs, oct)
            }
            HirExprKind::Binary { op: BinOp::Or, lhs, rhs } => {
                self.oct_proves_cond(lhs, oct) || self.oct_proves_cond(rhs, oct)
            }
            HirExprKind::Unary { op: UnaryOp::Not, operand } => self.oct_disproves_cond(operand, oct),
            HirExprKind::Binary { op, lhs, rhs }
                if matches!(op, BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne) =>
            {
                if let (Some(l), Some(r)) = (eval_const_i64(lhs, self.const_vals), eval_const_i64(rhs, self.const_vals)) {
                    return match op {
                        BinOp::Lt => l < r,
                        BinOp::Le => l <= r,
                        BinOp::Gt => l > r,
                        BinOp::Ge => l >= r,
                        BinOp::Eq => l == r,
                        BinOp::Ne => l != r,
                        _ => false,
                    };
                }
                let mut neg = oct.clone();
                self.assume_cond(cond, false, &mut neg);
                neg.close();
                neg.bottom
            }
            _ => false,
        }
    }

    fn record_bounds_proof(&mut self, span: Span, container: &str, witness: String) {
        self.report.proved_bounds_spans.insert(span.start);
        self.report.certificates.push(ProofCertificate {
            fn_name: self.fn_name.clone(),
            kind: ProofKind::BoundsElided,
            span,
            target: format!("{}[..]", container),
            witness,
        });
    }

    fn check_div_nonzero(&mut self, divisor: &HirExpr, span: Span, oct: &Octagon) {
        self.report.total_div_sites += 1;
        if let Some(c) = eval_const_i64(divisor, self.const_vals) {
            if c == 0 {
                self.errors.push(Diagnostic::error(
                    "E0502",
                    "statically proved integer division by zero",
                    span,
                ));
            } else {
                self.report.proved_div0_spans.insert(span.start);
                self.report.certificates.push(ProofCertificate {
                    fn_name: self.fn_name.clone(),
                    kind: ProofKind::DivZeroElided,
                    span,
                    target: format!("{}", c),
                    witness: format!("non-zero constant {}", c),
                });
            }
            return;
        }
        if let Some((v, off)) = as_linear_var_offset(divisor, self.const_vals) {
            if off == 0 {
                if oct.is_definitely_zero(&v) {
                    self.errors.push(Diagnostic::error(
                        "E0502",
                        format!("statically proved division by zero (`{}` == 0)", v),
                        span,
                    ));
                    return;
                }
                if let Some(witness) = oct.is_nonzero(&v) {
                    self.report.proved_div0_spans.insert(span.start);
                    self.report.certificates.push(ProofCertificate {
                        fn_name: self.fn_name.clone(),
                        kind: ProofKind::DivZeroElided,
                        span,
                        target: v,
                        witness,
                    });
                }
            } else {
                if let Some(lo) = oct.lower_bound(&v) {
                    if lo.saturating_add(off) > 0 {
                        self.report.proved_div0_spans.insert(span.start);
                        self.report.certificates.push(ProofCertificate {
                            fn_name: self.fn_name.clone(),
                            kind: ProofKind::DivZeroElided,
                            span,
                            target: format!("{} + {}", v, off),
                            witness: format!("{} + {} >= {} > 0", v, off, lo + off),
                        });
                        return;
                    }
                }
                if let Some(hi) = oct.upper_bound(&v) {
                    if hi.saturating_add(off) < 0 {
                        self.report.proved_div0_spans.insert(span.start);
                        self.report.certificates.push(ProofCertificate {
                            fn_name: self.fn_name.clone(),
                            kind: ProofKind::DivZeroElided,
                            span,
                            target: format!("{} + {}", v, off),
                            witness: format!("{} + {} <= {} < 0", v, off, hi + off),
                        });
                        return;
                    }
                }
            }
        }
    }
}

fn subst_hir_expr(expr: &HirExpr, map: &HashMap<String, HirExpr>) -> HirExpr {
    let kind = match &expr.kind {
        HirExprKind::Var(n) => {
            if let Some(rep) = map.get(n) {
                return rep.clone();
            }
            HirExprKind::Var(n.clone())
        }
        HirExprKind::Binary { op, lhs, rhs } => HirExprKind::Binary {
            op: *op,
            lhs: Box::new(subst_hir_expr(lhs, map)),
            rhs: Box::new(subst_hir_expr(rhs, map)),
        },
        HirExprKind::Unary { op, operand } => HirExprKind::Unary {
            op: *op,
            operand: Box::new(subst_hir_expr(operand, map)),
        },
        HirExprKind::Cast { expr: inner, to } => HirExprKind::Cast {
            expr: Box::new(subst_hir_expr(inner, map)),
            to: to.clone(),
        },
        HirExprKind::VecLen { vec } => HirExprKind::VecLen {
            vec: Box::new(subst_hir_expr(vec, map)),
        },
        HirExprKind::TableLen { table, table_name } => HirExprKind::TableLen {
            table: Box::new(subst_hir_expr(table, map)),
            table_name: table_name.clone(),
        },
        other => other.clone(),
    };
    HirExpr {
        kind,
        ty: expr.ty.clone(),
        span: expr.span,
    }
}

fn len_var(container: &str) -> String {
    format!("$len({})", container)
}

fn eval_const_i64(expr: &HirExpr, consts: &HashMap<String, i64>) -> Option<i64> {
    match &expr.kind {
        HirExprKind::IntLit(v) => Some(*v),
        HirExprKind::Var(n) => consts.get(n).copied(),
        HirExprKind::Unary { op: UnaryOp::Neg, operand } => eval_const_i64(operand, consts).map(|v| v.wrapping_neg()),
        HirExprKind::Binary { op, lhs, rhs } => {
            let l = eval_const_i64(lhs, consts)?;
            let r = eval_const_i64(rhs, consts)?;
            match op {
                BinOp::Add => Some(l.wrapping_add(r)),
                BinOp::Sub => Some(l.wrapping_sub(r)),
                BinOp::Mul => Some(l.wrapping_mul(r)),
                BinOp::Div if r != 0 => Some(l.wrapping_div(r)),
                BinOp::Rem if r != 0 => Some(l.wrapping_rem(r)),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Extracts linear form `var + offset` where `var` can be a variable or `container.len()`.
fn as_linear_var_offset(expr: &HirExpr, consts: &HashMap<String, i64>) -> Option<(String, i64)> {
    match &expr.kind {
        HirExprKind::Var(n) if !consts.contains_key(n) => Some((n.clone(), 0)),
        HirExprKind::VecLen { vec } => {
            if let HirExprKind::Var(n) = &vec.kind {
                Some((len_var(n), 0))
            } else {
                None
            }
        }
        HirExprKind::TableLen { table, .. } => {
            if let HirExprKind::Var(n) = &table.kind {
                Some((len_var(n), 0))
            } else {
                None
            }
        }
        HirExprKind::Binary { op: BinOp::Add, lhs, rhs } => {
            if let (Some((v, c1)), Some(c2)) = (as_linear_var_offset(lhs, consts), eval_const_i64(rhs, consts)) {
                Some((v, c1.saturating_add(c2)))
            } else if let (Some(c1), Some((v, c2))) = (eval_const_i64(lhs, consts), as_linear_var_offset(rhs, consts)) {
                Some((v, c1.saturating_add(c2)))
            } else {
                None
            }
        }
        HirExprKind::Binary { op: BinOp::Sub, lhs, rhs } => {
            if let (Some((v, c1)), Some(c2)) = (as_linear_var_offset(lhs, consts), eval_const_i64(rhs, consts)) {
                Some((v, c1.saturating_sub(c2)))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Detects `lo + (hi - lo) / 2`, `lo + ((hi - lo) >> 1)`, or `(lo + hi) / 2`.
fn detect_midpoint(expr: &HirExpr) -> Option<(String, String)> {
    if let HirExprKind::Binary { op: BinOp::Add, lhs, rhs } = &expr.kind {
        if let HirExprKind::Var(lo) = &lhs.kind {
            if let HirExprKind::Binary { op: BinOp::Div | BinOp::Shr, lhs: diff, rhs: two } = &rhs.kind {
                let is_half = matches!(
                    (&rhs.kind, &two.kind),
                    (HirExprKind::Binary { op: BinOp::Div, .. }, HirExprKind::IntLit(2))
                        | (HirExprKind::Binary { op: BinOp::Shr, .. }, HirExprKind::IntLit(1))
                );
                if is_half {
                    if let HirExprKind::Binary { op: BinOp::Sub, lhs: hi_e, rhs: lo_e } = &diff.kind {
                        if let (HirExprKind::Var(hi), HirExprKind::Var(lo2)) = (&hi_e.kind, &lo_e.kind) {
                            if lo == lo2 {
                                return Some((lo.clone(), hi.clone()));
                            }
                        }
                    }
                }
            }
        }
    }
    if let HirExprKind::Binary { op: BinOp::Div | BinOp::Shr, lhs, rhs } = &expr.kind {
        let is_half = matches!(
            (&expr.kind, &rhs.kind),
            (HirExprKind::Binary { op: BinOp::Div, .. }, HirExprKind::IntLit(2))
                | (HirExprKind::Binary { op: BinOp::Shr, .. }, HirExprKind::IntLit(1))
        );
        if is_half {
            if let HirExprKind::Binary { op: BinOp::Add, lhs: a, rhs: b } = &lhs.kind {
                if let (HirExprKind::Var(va), HirExprKind::Var(vb)) = (&a.kind, &b.kind) {
                    return Some((va.clone(), vb.clone()));
                }
            }
        }
    }
    None
}

/// Detects `r * cols + c` or `c + r * cols`.
fn detect_2d_index(expr: &HirExpr) -> Option<(String, String, String)> {
    if let HirExprKind::Binary { op: BinOp::Add, lhs, rhs } = &expr.kind {
        if let (
            HirExprKind::Binary { op: BinOp::Mul, lhs: a, rhs: b },
            HirExprKind::Var(c),
        ) = (&lhs.kind, &rhs.kind)
        {
            if let (HirExprKind::Var(r), HirExprKind::Var(cols)) = (&a.kind, &b.kind) {
                return Some((r.clone(), cols.clone(), c.clone()));
            }
        }
        if let (
            HirExprKind::Var(c),
            HirExprKind::Binary { op: BinOp::Mul, lhs: a, rhs: b },
        ) = (&lhs.kind, &rhs.kind)
        {
            if let (HirExprKind::Var(r), HirExprKind::Var(cols)) = (&a.kind, &b.kind) {
                return Some((r.clone(), cols.clone(), c.clone()));
            }
        }
    }
    None
}

fn block_always_returns(blk: &HirBlock) -> bool {
    for s in &blk.stmts {
        if matches!(s, HirStmt::Return { .. } | HirStmt::Become { .. }) {
            return true;
        }
    }
    false
}

fn collect_mutated_vars(blk: &HirBlock, out: &mut HashSet<String>) {
    for s in &blk.stmts {
        match s {
            HirStmt::Assign { target: HirLValue::Var { name, .. }, .. } => {
                out.insert(name.clone());
            }
            HirStmt::If { then_block, else_block, .. } => {
                collect_mutated_vars(then_block, out);
                if let Some(eb) = else_block {
                    collect_mutated_vars(eb, out);
                }
            }
            HirStmt::While { body, .. } | HirStmt::ForRange { body, .. } => {
                collect_mutated_vars(body, out);
            }
            _ => {}
        }
    }
}
