use std::collections::{HashMap, HashSet};
use std::time::Instant;

use zelo_syntax::ast::{AssignOp, BinOp, ParamMode, UnaryOp};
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

#[derive(Debug, Clone)]
pub struct UnprovedSite {
    pub fn_name: String,
    pub kind: &'static str,
    pub span: Span,
    pub target: String,
    pub counterexample: Option<String>,
}

/// Unique HIR proof site key: `(fn_name, span.start, span.end)` avoids collisions across
/// nested left-associative ops (`x / 3 / d`), multi-file modules, and generic monomorphizations!
pub type ProofKey = (String, usize, usize);

#[derive(Debug, Clone, Default)]
pub struct ProofReport {
    pub certificates: Vec<ProofCertificate>,
    pub unproved: Vec<UnprovedSite>,
    pub proved_bounds_spans: HashSet<ProofKey>,
    pub proved_div0_spans: HashSet<ProofKey>,
    pub proved_nonneg_div_spans: HashSet<ProofKey>,
    pub proved_nonneg_shr_spans: HashSet<ProofKey>,
    pub proved_push_spans: HashSet<ProofKey>,
    pub proved_ensures_spans: HashSet<ProofKey>,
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

    pub fn proved_push_count(&self) -> usize {
        self.proved_push_spans.len()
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
        let mut unproved_items = Vec::with_capacity(self.unproved.len());
        for u in &self.unproved {
            let cex_json = match &u.counterexample {
                Some(c) => format!("\"{}\"", escape_json(c)),
                None => "null".to_string(),
            };
            unproved_items.push(format!(
                "{{\"fn\":\"{}\",\"kind\":\"{}\",\"line\":{},\"col\":{},\"target\":\"{}\",\"counterexample\":{}}}",
                escape_json(&u.fn_name),
                u.kind,
                u.span.line,
                u.span.col,
                escape_json(&u.target),
                cex_json
            ));
        }
        format!(
            "{{\"verify_time_us\":{},\"proved_bounds\":{},\"total_bounds\":{},\"proved_div0\":{},\"total_div\":{},\"certificates\":[{}],\"unproved\":[{}]}}",
            self.verify_time_us,
            self.proved_bounds_count(),
            self.total_bounds_sites,
            self.proved_div0_count(),
            self.total_div_sites,
            items.join(","),
            unproved_items.join(",")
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

    // Collect `requires` contracts, pure struct-constructor return summaries, AND declared parameter modes
    let mut fn_requires: HashMap<String, (Vec<HirParam>, Vec<HirExpr>)> = HashMap::new();
    let mut fn_struct_ctors: HashMap<String, (Vec<HirParam>, Vec<(String, HirExpr)>)> = HashMap::new();
    let mut fn_param_modes: HashMap<String, Vec<ParamMode>> = HashMap::new();
    for func in &prog.functions {
        fn_param_modes.insert(
            func.name.clone(),
            func.params.iter().map(|p| p.mode).collect(),
        );
        if !func.requires.is_empty() {
            fn_requires.insert(func.name.clone(), (func.params.clone(), func.requires.clone()));
        }
        if func.effects.is_empty() && func.body.stmts.is_empty() {
            if let Some(tail) = &func.body.tail_expr {
                if let HirExprKind::StructLit { fields, .. } = &tail.kind {
                    fn_struct_ctors.insert(func.name.clone(), (func.params.clone(), fields.clone()));
                }
            }
        }
    }
    for ef in &prog.extern_fns {
        fn_param_modes.insert(
            ef.name.clone(),
            ef.params.iter().map(|p| p.mode).collect(),
        );
    }

    for func in &prog.functions {
        let mut verifier = FnVerifier {
            fn_name: func.name.clone(),
            const_vals: &const_vals,
            fn_requires: &fn_requires,
            fn_struct_ctors: &fn_struct_ctors,
            fn_param_modes: &fn_param_modes,
            current_ensures: &func.ensures,
            unproved_ensures_spans: HashSet::new(),
            unproved_bounds_spans: HashSet::new(),
            unproved_div0_spans: HashSet::new(),
            unproved_nonneg_div_spans: HashSet::new(),
            unproved_nonneg_shr_spans: HashSet::new(),
            unproved_push_spans: HashSet::new(),
            in_requires_assumption: false,
            loop_break_stack: Vec::new(),
            report: &mut report,
            errors: &mut errors,
        };
        verifier.verify_fn(func);
        for sp in &verifier.unproved_ensures_spans {
            verifier.report.proved_ensures_spans.remove(sp);
        }
        for sp in &verifier.unproved_bounds_spans {
            verifier.report.proved_bounds_spans.remove(sp);
        }
        for sp in &verifier.unproved_div0_spans {
            verifier.report.proved_div0_spans.remove(sp);
        }
        for sp in &verifier.unproved_nonneg_div_spans {
            verifier.report.proved_nonneg_div_spans.remove(sp);
        }
        for sp in &verifier.unproved_nonneg_shr_spans {
            verifier.report.proved_nonneg_shr_spans.remove(sp);
        }
        for sp in &verifier.unproved_push_spans {
            verifier.report.proved_push_spans.remove(sp);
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
    fn_struct_ctors: &'a HashMap<String, (Vec<HirParam>, Vec<(String, HirExpr)>)>,
    fn_param_modes: &'a HashMap<String, Vec<ParamMode>>,
    current_ensures: &'a [HirExpr],
    unproved_ensures_spans: HashSet<ProofKey>,
    unproved_bounds_spans: HashSet<ProofKey>,
    unproved_div0_spans: HashSet<ProofKey>,
    unproved_nonneg_div_spans: HashSet<ProofKey>,
    unproved_nonneg_shr_spans: HashSet<ProofKey>,
    unproved_push_spans: HashSet<ProofKey>,
    in_requires_assumption: bool,
    loop_break_stack: Vec<Vec<Octagon>>,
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
        self.in_requires_assumption = true;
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
        self.in_requires_assumption = false;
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
                        if let Some(bpath) = lvalue_var_path(base) {
                            self.check_index_bounds(&bpath, index, *span, oct);
                        }
                    }
                    HirLValue::SharedIndex { row, col, .. } => {
                        self.verify_expr(row, oct);
                        if let Some(c) = col {
                            self.verify_expr(c, oct);
                        }
                    }
                    HirLValue::Field { .. } => {
                        if let Some(fpath) = lvalue_var_path(target) {
                            oct.forget(&fpath);
                            oct.close();
                        } else if let Some(root) = lvalue_root_var_name(target) {
                            oct.forget(root);
                            oct.close();
                        }
                    }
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
                // Sound Octagon fixpoint with widening (including `continue` backedges)!
                let mut inv = oct.clone();
                for _ in 0..4 {
                    let mut body_in = inv.clone();
                    self.abstract_forget_expr_mutations(cond, &mut body_in);
                    self.assume_cond(cond, true, &mut body_in);
                    self.constrain_monotone_square_guard(cond, body, &mut body_in);
                    body_in.close();
                    if body_in.bottom {
                        break;
                    }
                    let mut body_out = body_in.clone();
                    let mut cont_states = Vec::new();
                    self.abstract_exec_block(body, &mut body_out, Some(&mut cont_states));
                    let mut joined = inv.clone();
                    if !body_out.bottom {
                        joined = joined.join(&body_out);
                    }
                    for cs in &cont_states {
                        if !cs.bottom {
                            joined = joined.join(cs);
                        }
                    }
                    inv = inv.widen(&joined);
                }
                // Now verify condition and body under sound converged invariant `inv`
                let mut header_oct = inv.clone();
                self.verify_expr(cond, &mut header_oct);
                let mut body_oct = header_oct.clone();
                self.assume_cond(cond, true, &mut body_oct);
                self.constrain_monotone_square_guard(cond, body, &mut body_oct);
                body_oct.close();
                self.loop_break_stack.push(Vec::new());
                if !body_oct.bottom {
                    self.verify_block(body, &mut body_oct);
                }
                let break_states = self.loop_break_stack.pop().unwrap_or_default();
                // After loop exits, either `cond` became false OR a `break` exited the loop
                let mut after = header_oct;
                self.assume_cond(cond, false, &mut after);
                after.close();
                for bs in break_states {
                    after = join_reachable_oct(after, bs);
                }
                *oct = after;
            }
            HirStmt::ForRange { var, start, end, inclusive, body, .. } => {
                self.verify_expr(start, oct);
                self.verify_expr(end, oct);

                // Collect variables (including container `$len(...)`, lvalue indices, and `mut` call args) mutated inside the loop body
                let mut mutated = HashSet::new();
                collect_mutated_vars(body, self.fn_param_modes, &mut mutated);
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

                // Sound Octagon-proved single-push capacity-check elision (`Vec::with_capacity` + `for i in S0..end { v.push(x) }`)
                let mut post_loop_len_update: Option<String> = None;
                if !*inclusive {
                    if let Some((vname, push_span, push_val)) = find_clean_single_push_loop(body) {
                        let v_mutated = mutated.contains(&vname) || mutated.contains(&cap_var(&vname));
                        let val_mutates_v = {
                            let mut vm = HashSet::new();
                            collect_mutated_vars_expr(push_val, self.fn_param_modes, &mut vm);
                            vm.contains(&vname) || vm.contains(&len_var(&vname)) || vm.contains(&cap_var(&vname))
                        };
                        let bounds_stable = !expr_references_any(start, &mutated)
                            && !expr_references_any(end, &mutated);
                        if !v_mutated
                            && !val_mutates_v
                            && bounds_stable
                            && !block_has_early_exit(body)
                            && count_vec_pushes_in_block(body, &vname) == 1
                        {
                            let lv = len_var(&vname);
                            let cv = cap_var(&vname);
                            let l0_opt = match (oct.lower_bound(&lv), oct.upper_bound(&lv)) {
                                (Some(lo), Some(hi)) if lo == hi => Some(lo),
                                _ => None,
                            };
                            let s0_opt = eval_const_i64(start, self.const_vals);
                            if let (Some(l0), Some(s0)) = (l0_opt, s0_opt) {
                                let delta = l0.saturating_sub(s0);
                                let push_key = (self.fn_name.clone(), push_span.start, push_span.end);
                                let cap_ge_1 = loop_oct.lower_bound(&cv).is_some_and(|c| c >= 1);
                                let within_cap = loop_oct
                                    .diff_upper(var, &cv)
                                    .is_some_and(|d| d <= (-1i64).saturating_sub(delta));
                                if cap_ge_1 && within_cap {
                                    self.report.proved_push_spans.insert(push_key);
                                } else {
                                    self.unproved_push_spans.insert(push_key);
                                }
                                if l0 == 0 && s0 == 0 {
                                    if eval_expr_lower_bound(end, oct, self.const_vals)
                                        .is_some_and(|lo| lo >= 0)
                                    {
                                        post_loop_len_update = Some(lv);
                                    }
                                }
                            }
                        }
                    }
                }

                self.loop_break_stack.push(Vec::new());
                self.verify_block(body, &mut loop_oct);
                let _ = self.loop_break_stack.pop();

                // After loop, forget mutated vars & loop induction var
                for m in &mutated {
                    oct.forget(m);
                }
                oct.forget(var);
                if let Some(lv) = post_loop_len_update {
                    self.assign_var_from_expr(&lv, end, oct);
                }
                oct.close();
            }
            HirStmt::GpuFor2D { row_var, col_var, r_start, r_end, c_start, c_end, body, .. } => {
                self.verify_expr(r_start, oct);
                self.verify_expr(r_end, oct);
                self.verify_expr(c_start, oct);
                self.verify_expr(c_end, oct);
                let mut mutated = HashSet::new();
                collect_mutated_vars(body, self.fn_param_modes, &mut mutated);
                let mut loop_oct = oct.clone();
                for m in &mutated {
                    loop_oct.forget(m);
                }
                self.constrain_var_ge_expr(row_var, r_start, &mut loop_oct);
                self.constrain_var_le_expr(row_var, r_end, -1, &mut loop_oct);
                self.constrain_var_ge_expr(col_var, c_start, &mut loop_oct);
                self.constrain_var_le_expr(col_var, c_end, -1, &mut loop_oct);
                loop_oct.close();
                self.loop_break_stack.push(Vec::new());
                self.verify_block(body, &mut loop_oct);
                let _ = self.loop_break_stack.pop();
                for m in &mutated {
                    oct.forget(m);
                }
                oct.forget(row_var);
                oct.forget(col_var);
                oct.close();
            }
            HirStmt::Return { value, span } => {
                if let Some(v) = value {
                    self.verify_expr(v, oct);
                    self.check_ensures_for_value(v, *span, oct);
                }
                oct.bottom = true;
            }
            HirStmt::Become { callee, args, span } => {
                for (_, a) in args {
                    self.verify_expr(a, oct);
                }
                self.check_call_requires(callee, args, *span, oct);
                // Callee's result is not statically proved against caller's `ensures`; retain runtime checks!
                for ens in self.current_ensures {
                    self.unproved_ensures_spans
                        .insert((self.fn_name.clone(), ens.span.start, ens.span.end));
                }
                oct.bottom = true;
            }
            HirStmt::Assert { cond, .. } => {
                self.verify_expr(cond, oct);
                self.assume_cond(cond, true, oct);
                oct.close();
            }
            HirStmt::Expr(e) => {
                self.verify_expr(e, oct);
            }
            HirStmt::Break(_) => {
                if let Some(top) = self.loop_break_stack.last_mut() {
                    top.push(oct.clone());
                }
                oct.bottom = true;
            }
            HirStmt::Continue(_) => {
                oct.bottom = true;
            }
            HirStmt::SharedTile { .. } => {}
        }
    }

    /// Lightweight silent abstract execution of a block for loop fixpoint iteration
    /// (does not emit duplicate diagnostics or proof records during widening convergence).
    fn abstract_exec_block(
        &self,
        blk: &HirBlock,
        oct: &mut Octagon,
        mut cont_out: Option<&mut Vec<Octagon>>,
    ) {
        for stmt in &blk.stmts {
            if oct.bottom {
                break;
            }
            match stmt {
                HirStmt::Let { name, value, .. } => {
                    self.abstract_forget_expr_mutations(value, oct);
                    self.assign_var_from_expr(name, value, oct);
                }
                HirStmt::Assign { target, op, value, .. } => {
                    self.abstract_forget_expr_mutations(value, oct);
                    if let HirLValue::Var { name, .. } = target {
                        oct.forget(&len_var(name));
                        oct.forget(&cap_var(name));
                        match op {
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
                                self.abstract_forget_lvalue_mutations(target, oct);
                                oct.forget(name);
                            }
                        }
                    } else {
                        self.abstract_forget_lvalue_mutations(target, oct);
                        if let HirLValue::Field { .. } = target {
                            if let Some(fpath) = lvalue_var_path(target) {
                                if *op == AssignOp::Assign {
                                    self.assign_var_from_expr(&fpath, value, oct);
                                } else {
                                    oct.forget(&fpath);
                                    oct.close();
                                }
                            }
                        }
                    }
                }
                HirStmt::If { cond, then_block, else_block, .. } => {
                    self.abstract_forget_expr_mutations(cond, oct);
                    let mut t_oct = oct.clone();
                    self.assume_cond(cond, true, &mut t_oct);
                    t_oct.close();
                    if !t_oct.bottom {
                        self.abstract_exec_block(then_block, &mut t_oct, cont_out.as_deref_mut());
                    }
                    let mut e_oct = oct.clone();
                    self.assume_cond(cond, false, &mut e_oct);
                    e_oct.close();
                    if let Some(eb) = else_block {
                        if !e_oct.bottom {
                            self.abstract_exec_block(eb, &mut e_oct, cont_out.as_deref_mut());
                        }
                    }
                    *oct = join_reachable_oct(t_oct, e_oct);
                }
                HirStmt::While { cond, body, .. } => {
                    self.abstract_forget_expr_mutations(cond, oct);
                    let mut mutated = HashSet::new();
                    collect_mutated_vars(body, self.fn_param_modes, &mut mutated);
                    for m in &mutated {
                        oct.forget(m);
                    }
                    oct.close();
                }
                HirStmt::ForRange { var, start, end, body, .. } => {
                    self.abstract_forget_expr_mutations(start, oct);
                    self.abstract_forget_expr_mutations(end, oct);
                    let mut mutated = HashSet::new();
                    collect_mutated_vars(body, self.fn_param_modes, &mut mutated);
                    for m in &mutated {
                        oct.forget(m);
                    }
                    oct.forget(var);
                    oct.close();
                }
                HirStmt::Expr(e) => {
                    self.abstract_forget_expr_mutations(e, oct);
                }
                HirStmt::Return { value, .. } => {
                    if let Some(v) = value {
                        self.abstract_forget_expr_mutations(v, oct);
                    }
                    oct.bottom = true;
                }
                HirStmt::Become { args, .. } => {
                    for (_, a) in args {
                        self.abstract_forget_expr_mutations(a, oct);
                    }
                    oct.bottom = true;
                }
                HirStmt::Break(_) => {
                    oct.bottom = true;
                }
                HirStmt::Continue(_) => {
                    if let Some(co) = cont_out.as_deref_mut() {
                        co.push(oct.clone());
                    }
                    oct.bottom = true;
                }
                HirStmt::Assert { cond, .. } => {
                    self.abstract_forget_expr_mutations(cond, oct);
                }
                _ => {}
            }
        }
        if !oct.bottom {
            if let Some(t) = &blk.tail_expr {
                self.abstract_forget_expr_mutations(t, oct);
            }
        }
    }

    fn abstract_forget_lvalue_mutations(&self, lv: &HirLValue, oct: &mut Octagon) {
        let mut mutated = HashSet::new();
        collect_mutated_vars_lvalue(lv, self.fn_param_modes, &mut mutated);
        if !mutated.is_empty() {
            for m in &mutated {
                oct.forget(m);
            }
            oct.close();
        }
    }

    fn abstract_forget_expr_mutations(&self, expr: &HirExpr, oct: &mut Octagon) {
        let mut mutated = HashSet::new();
        collect_mutated_vars_expr(expr, self.fn_param_modes, &mut mutated);
        if !mutated.is_empty() {
            for m in &mutated {
                oct.forget(m);
            }
            oct.close();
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
                if *op == BinOp::And {
                    let mut false_oct = oct.clone();
                    self.assume_cond(lhs, false, &mut false_oct);
                    false_oct.close();
                    let mut rhs_oct = oct.clone();
                    self.assume_cond(lhs, true, &mut rhs_oct);
                    rhs_oct.close();
                    if !rhs_oct.bottom {
                        self.verify_expr(rhs, &mut rhs_oct);
                    }
                    *oct = join_reachable_oct(false_oct, rhs_oct);
                    return;
                }
                if *op == BinOp::Or {
                    let mut true_oct = oct.clone();
                    self.assume_cond(lhs, true, &mut true_oct);
                    true_oct.close();
                    let mut rhs_oct = oct.clone();
                    self.assume_cond(lhs, false, &mut rhs_oct);
                    rhs_oct.close();
                    if !rhs_oct.bottom {
                        self.verify_expr(rhs, &mut rhs_oct);
                    }
                    *oct = join_reachable_oct(true_oct, rhs_oct);
                    return;
                }
                self.verify_expr(rhs, oct);
                if matches!(op, BinOp::Div | BinOp::Rem) && expr.ty.is_int() {
                    self.check_div_nonzero(rhs, expr.span, oct);
                    if matches!(expr.ty, Ty::I64 | Ty::I32) {
                        let key = (self.fn_name.clone(), expr.span.start, expr.span.end);
                        let lhs_nn = eval_expr_lower_bound(lhs, oct, self.const_vals)
                            .is_some_and(|lo| lo >= 0);
                        let rhs_pos = eval_expr_lower_bound(rhs, oct, self.const_vals)
                            .is_some_and(|lo| lo >= 1);
                        if lhs_nn && rhs_pos {
                            self.report.proved_nonneg_div_spans.insert(key);
                        } else {
                            self.unproved_nonneg_div_spans.insert(key);
                        }
                    }
                } else if *op == BinOp::Shr && matches!(expr.ty, Ty::I64 | Ty::I32) {
                    let key = (self.fn_name.clone(), expr.span.start, expr.span.end);
                    let bitw = if expr.ty == Ty::I32 { 32 } else { 64 };
                    let lhs_nn = eval_expr_lower_bound(lhs, oct, self.const_vals)
                        .is_some_and(|lo| lo >= 0);
                    let rhs_lo_ok = eval_expr_lower_bound(rhs, oct, self.const_vals)
                        .is_some_and(|lo| lo >= 0);
                    let rhs_hi_ok = eval_const_i64(rhs, self.const_vals)
                        .is_some_and(|c| c < bitw)
                        || as_linear_var_offset(rhs, self.const_vals).is_some_and(|(v, off)| {
                            oct.upper_bound(&v)
                                .is_some_and(|hi| hi.saturating_add(off) < bitw)
                        });
                    if lhs_nn && rhs_lo_ok && rhs_hi_ok {
                        self.report.proved_nonneg_shr_spans.insert(key);
                    } else {
                        self.unproved_nonneg_shr_spans.insert(key);
                    }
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
                // Invalidate Octagon facts for any argument passed mutably (`mut` at call site OR callee decl)!
                let callee_modes = self.fn_param_modes.get(callee);
                let mut invalidated = false;
                for (idx, (arg_mode, arg_expr)) in args.iter().enumerate() {
                    let is_mut = matches!(arg_mode, ParamMode::Mut)
                        || callee_modes
                            .and_then(|ms| ms.get(idx))
                            .is_some_and(|m| matches!(m, ParamMode::Mut));
                    if is_mut {
                        if let Some(root) = expr_root_var_name(arg_expr) {
                            oct.forget(root);
                            oct.forget(&len_var(root));
                            oct.forget(&cap_var(root));
                            invalidated = true;
                        }
                    }
                }
                if invalidated {
                    oct.close();
                }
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
                if let Some(vpath) = expr_var_path(vec) {
                    let lv = len_var(&vpath);
                    let prev_lo = oct.lower_bound(&lv).unwrap_or(0);
                    oct.forget(&lv);
                    let next_lo = if matches!(vec.kind, HirExprKind::Var(_)) {
                        prev_lo.saturating_add(1)
                    } else {
                        prev_lo
                    };
                    oct.add_lower(&lv, next_lo);
                    oct.close();
                }
            }
            HirExprKind::VecIndex { vec, index } => {
                self.verify_expr(vec, oct);
                self.verify_expr(index, oct);
                if let Some(vname) = expr_var_path(vec) {
                    self.check_index_bounds(&vname, index, expr.span, oct);
                }
            }
            HirExprKind::TablePush { table, values, .. } => {
                self.verify_expr(table, oct);
                for v in values {
                    self.verify_expr(v, oct);
                }
                if let Some(tpath) = expr_var_path(table) {
                    let lv = len_var(&tpath);
                    let prev_lo = oct.lower_bound(&lv).unwrap_or(0);
                    oct.forget(&lv);
                    let next_lo = if matches!(table.kind, HirExprKind::Var(_)) {
                        prev_lo.saturating_add(1)
                    } else {
                        prev_lo
                    };
                    oct.add_lower(&lv, next_lo);
                    oct.close();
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
                let mut joined: Option<Octagon> = None;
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
                    if !aoct.bottom {
                        joined = Some(match joined {
                            Some(prev) => prev.join(&aoct),
                            None => aoct,
                        });
                    }
                }
                if let Some(j) = joined {
                    *oct = j;
                } else if !arms.is_empty() {
                    oct.bottom = true;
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
            HirExprKind::VecSlice { base, start, end } => {
                self.verify_expr(base, oct);
                self.verify_expr(start, oct);
                self.verify_expr(end, oct);
                if let Some(bname) = expr_var_path(base) {
                    self.check_slice_bounds(&bname, start, end, expr.span, oct);
                } else {
                    self.report.total_bounds_sites += 1;
                    self.unproved_bounds_spans
                        .insert((self.fn_name.clone(), expr.span.start, expr.span.end));
                }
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
                *oct = join_reachable_oct(t_oct, e_oct);
            }
            HirExprKind::ParReduce { init, start, end, var, body, .. } => {
                self.verify_expr(init, oct);
                self.verify_expr(start, oct);
                self.verify_expr(end, oct);
                let mut mutated = HashSet::new();
                collect_mutated_vars(body, self.fn_param_modes, &mut mutated);
                let mut loop_oct = oct.clone();
                for m in &mutated {
                    loop_oct.forget(m);
                }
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
                let cv = cap_var(name);
                let snap = oct.clone();
                oct.forget(&lv);
                oct.forget(&cv);
                if *zeroed {
                    if let Some(cap) = capacity {
                        self.assign_var_from_expr(&lv, cap, oct);
                        if eval_expr_lower_bound(cap, &snap, self.const_vals).is_some_and(|lo| lo >= 0) {
                            self.constrain_var_ge_expr(&cv, cap, oct);
                            oct.close();
                        }
                        return;
                    }
                }
                oct.add_eq_const(&lv, 0);
                if let Some(cap) = capacity {
                    oct.add_lower(&cv, 1);
                    if eval_expr_lower_bound(cap, &snap, self.const_vals).is_some_and(|lo| lo >= 0) {
                        self.constrain_var_ge_expr(&cv, cap, oct);
                    }
                } else {
                    oct.add_lower(&cv, 8);
                }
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
            HirExprKind::VecSlice { base, start, end } => {
                let lv = len_var(name);
                let snap = oct.clone();
                oct.forget(&lv);
                oct.add_lower(&lv, 0);
                if let Some(bpath) = expr_var_path(base) {
                    let blv = len_var(&bpath);
                    oct.add_diff_le(&lv, &blv, 0); // slice.len <= base.len
                }
                if let (Some(sc), Some(ec)) = (
                    eval_const_i64(start, self.const_vals),
                    eval_const_i64(end, self.const_vals),
                ) {
                    if ec >= sc {
                        oct.add_eq_const(&lv, ec.saturating_sub(sc));
                    }
                } else if let (Some(0), Some((ev, eoff))) = (
                    eval_const_i64(start, self.const_vals),
                    as_linear_var_offset(end, self.const_vals),
                ) {
                    oct.add_eq_offset(&lv, &ev, eoff);
                } else if let (Some((sv, soff)), Some((ev, eoff))) = (
                    as_linear_var_offset(start, self.const_vals),
                    as_linear_var_offset(end, self.const_vals),
                ) {
                    if sv == ev {
                        let diff = eoff.saturating_sub(soff);
                        if diff >= 0 {
                            oct.add_eq_const(&lv, diff);
                        }
                    } else if let Some(d_se) = snap.diff_upper(&sv, &ev) {
                        // sv - ev <= d_se  =>  ev - sv >= -d_se
                        let min_len = eoff.saturating_sub(soff).saturating_sub(d_se);
                        if min_len >= 0 {
                            oct.add_lower(&lv, min_len);
                        }
                    }
                    if let Some(d_es) = snap.diff_upper(&ev, &sv) {
                        // ev - sv <= d_es  =>  (ev + eoff) - (sv + soff) <= d_es + eoff - soff
                        let max_len = d_es.saturating_add(eoff.saturating_sub(soff));
                        if max_len >= 0 {
                            oct.add_upper(&lv, max_len);
                        }
                    }
                }
                oct.close();
                return;
            }
            HirExprKind::StructLit { fields, .. } => {
                oct.forget(name);
                for (fname, fexpr) in fields {
                    let fpath = format!("{}.{}", name, fname);
                    self.assign_var_from_expr(&fpath, fexpr, oct);
                }
                return;
            }
            HirExprKind::Call { callee, args } => {
                if let Some((params, fields)) = self.fn_struct_ctors.get(callee) {
                    if params.len() == args.len() {
                        let mut arg_map: HashMap<String, HirExpr> = HashMap::new();
                        for (p, (_, a)) in params.iter().zip(args.iter()) {
                            arg_map.insert(p.name.clone(), a.clone());
                        }
                        oct.forget(name);
                        for (fname, fexpr) in fields {
                            let subst_f = subst_hir_expr(fexpr, &arg_map);
                            let fpath = format!("{}.{}", name, fname);
                            self.assign_var_from_expr(&fpath, &subst_f, oct);
                        }
                        return;
                    }
                }
            }
            _ => {}
        }

        // Snapshot pre-assignment facts if rhs mentions `name` (e.g. `lo = lo + 1`)
        if let HirExprKind::IfExpr { cond, then_block, else_block } = &expr.kind {
            if then_block.stmts.is_empty() && else_block.stmts.is_empty() {
                if let (Some(te), Some(ee)) = (&then_block.tail_expr, &else_block.tail_expr) {
                    let mut m = HashSet::new();
                    collect_mutated_vars_expr(expr, self.fn_param_modes, &mut m);
                    if m.is_empty() {
                        let mut t_oct = oct.clone();
                        self.assume_cond(cond, true, &mut t_oct);
                        t_oct.close();
                        if !t_oct.bottom {
                            self.assign_var_from_expr(name, te, &mut t_oct);
                        }
                        let mut e_oct = oct.clone();
                        self.assume_cond(cond, false, &mut e_oct);
                        e_oct.close();
                        if !e_oct.bottom {
                            self.assign_var_from_expr(name, ee, &mut e_oct);
                        }
                        *oct = join_reachable_oct(t_oct, e_oct);
                        return;
                    }
                }
            }
        }
        let snap = oct.clone();
        oct.forget(name);
        if !name.starts_with("$len(") && !name.starts_with("$cap(") {
            let lv = len_var(name);
            let cv = cap_var(name);
            oct.forget(&lv);
            oct.forget(&cv);
            if matches!(expr.ty, Ty::Vec(_) | Ty::Slice(_) | Ty::Table(_)) {
                if let Some(src_name) = expr_var_path(expr) {
                    let slv = len_var(&src_name);
                    if src_name != name {
                        oct.add_eq_offset(&lv, &slv, 0);
                    } else {
                        if let Some(lo) = snap.lower_bound(&slv) {
                            oct.add_lower(&lv, lo);
                        }
                        if let Some(hi) = snap.upper_bound(&slv) {
                            oct.add_upper(&lv, hi);
                        }
                    }
                    oct.close();
                }
                return;
            }
        }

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

        // 3b. Right-shift quotient `(x + c1) >> k` with `0 <= x + c1 <= i64::MAX`
        if let HirExprKind::Binary { op: BinOp::Shr, lhs, rhs } = &expr.kind {
            if let (Some((x, c1)), Some(k)) = (
                as_linear_var_offset(lhs, self.const_vals),
                eval_const_i64(rhs, self.const_vals),
            ) {
                if (1..=30).contains(&k) {
                    let lo_ok = snap
                        .lower_bound(&x)
                        .and_then(|xl| xl.checked_add(c1))
                        .filter(|&v| v >= 0);
                    let no_hi_ov = c1 <= 0
                        || snap
                            .upper_bound(&x)
                            .is_some_and(|xh| (xh as i128) + (c1 as i128) <= (i64::MAX as i128));
                    if let (Some(xc_lo), true) = (lo_ok, no_hi_ov) {
                        oct.add_lower(name, xc_lo >> (k as u32));
                        if let Some(xh) = snap.upper_bound(&x) {
                            let xc_hi = ((xh as i128) + (c1 as i128)) as i64;
                            oct.add_upper(name, xc_hi >> (k as u32));
                        }
                        if x != name {
                            if xc_lo >= 1 {
                                oct.add_diff_le(name, &x, c1.saturating_sub(1));
                            } else {
                                oct.add_diff_le(name, &x, c1);
                            }
                            oct.shr_bounds.insert(name.to_string(), (x, c1, k as u32));
                        }
                        oct.close();
                        return;
                    }
                }
            }
        }

        // 3c. Left-shift affine `(v << k) + c` with `v >= 0`
        if let Some((v, k, c)) = as_shifted_var_offset(expr, self.const_vals) {
            if let Some(v_lo) = snap.lower_bound(&v) {
                if v_lo >= 0 {
                    let mut proved_no_ov = false;
                    if let Some(v_hi) = snap.upper_bound(&v) {
                        let lo128 = (v_lo as i128) * (1i128 << k) + (c as i128);
                        let hi128 = (v_hi as i128) * (1i128 << k) + (c as i128);
                        if lo128 >= (i64::MIN as i128) && hi128 <= (i64::MAX as i128) {
                            proved_no_ov = true;
                            oct.add_lower(name, lo128 as i64);
                            oct.add_upper(name, hi128 as i64);
                        }
                    }
                    for (q, (x, c1, k_q)) in &snap.shr_bounds {
                        if *k_q != k || x == name {
                            continue;
                        }
                        if let Some(d_vq) = snap.diff_upper(&v, q) {
                            if d_vq <= 0 {
                                let net_off =
                                    (*c1 as i128) + (d_vq as i128) * (1i128 << k) + (c as i128);
                                let lo128 = (v_lo as i128) * (1i128 << k) + (c as i128);
                                let no_x_ov = net_off <= 0
                                    || snap
                                        .upper_bound(x)
                                        .is_some_and(|xh| (xh as i128) + net_off <= (i64::MAX as i128));
                                if no_x_ov
                                    && lo128 >= (i64::MIN as i128)
                                    && lo128 <= (i64::MAX as i128)
                                    && net_off >= (-crate::octagon::INF as i128)
                                    && net_off <= (crate::octagon::INF as i128)
                                {
                                    proved_no_ov = true;
                                    oct.add_lower(name, lo128 as i64);
                                    oct.add_diff_le(name, x, net_off as i64);
                                }
                            }
                        }
                    }
                    if proved_no_ov && v != name {
                        oct.add_diff_le(&v, name, c.saturating_neg());
                        oct.close();
                        return;
                    }
                    if proved_no_ov {
                        oct.close();
                        return;
                    }
                }
            }
        }

        // 4. Symbolic product `a * b` or `a * b * c` (for 2D & 3D stride verification!)
        // Only assert `name >= 0` when `i128` upper bounds prove `i64` multiplication cannot wrap negative!
        if let Some((va, vb, vc)) = detect_3d_product(expr) {
            oct.product3_bounds
                .insert(name.to_string(), (va.clone(), vb.clone(), vc.clone(), false));
            if snap.lower_bound(&va).is_some_and(|l| l >= 0)
                && snap.lower_bound(&vb).is_some_and(|l| l >= 0)
                && snap.lower_bound(&vc).is_some_and(|l| l >= 0)
            {
                if let (Some(ha), Some(hb), Some(hc)) = (
                    snap.upper_bound(&va),
                    snap.upper_bound(&vb),
                    snap.upper_bound(&vc),
                ) {
                    if ha >= 0 && hb >= 0 && hc >= 0 {
                        let prod_hi = (ha as i128) * (hb as i128) * (hc as i128);
                        if prod_hi <= (i64::MAX as i128) {
                            oct.add_lower(name, 0);
                            oct.add_upper(name, prod_hi as i64);
                        }
                    }
                }
            }
            oct.close();
            return;
        }
        if let Some((va, vb)) = detect_2d_product(expr) {
            oct.product_bounds
                .insert(name.to_string(), (va.clone(), vb.clone(), false));
            if va == vb {
                if let (Some(lo), Some(hi)) = (snap.lower_bound(&va), snap.upper_bound(&va)) {
                    if lo >= 0 && hi <= 3_037_000_499 {
                        oct.add_lower(name, lo * lo);
                        oct.add_upper(name, hi * hi);
                        oct.close();
                        return;
                    }
                }
            }
            if snap.lower_bound(&va).is_some_and(|l| l >= 0)
                && snap.lower_bound(&vb).is_some_and(|l| l >= 0)
            {
                if let (Some(ha), Some(hb)) = (snap.upper_bound(&va), snap.upper_bound(&vb)) {
                    if ha >= 0 && hb >= 0 {
                        let prod_hi = (ha as i128) * (hb as i128);
                        if prod_hi <= (i64::MAX as i128) {
                            oct.add_lower(name, 0);
                            oct.add_upper(name, prod_hi as i64);
                        }
                    }
                }
            }
            oct.close();
            return;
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
                return;
            }
        }

        // 6. Non-negative integer division & remainder: `lhs >= 0 && rhs >= 1 => res >= 0`
        if let HirExprKind::Binary { op, lhs, rhs } = &expr.kind {
            if matches!(op, BinOp::Div | BinOp::Rem) && matches!(expr.ty, Ty::I64 | Ty::I32) {
                let lhs_nn = eval_expr_lower_bound(lhs, &snap, self.const_vals)
                    .is_some_and(|lo| lo >= 0);
                let rhs_pos = eval_expr_lower_bound(rhs, &snap, self.const_vals)
                    .is_some_and(|lo| lo >= 1);
                if lhs_nn && rhs_pos {
                    oct.add_lower(name, 0);
                    if *op == BinOp::Rem {
                        if let Some(c) = eval_const_i64(rhs, self.const_vals) {
                            if c >= 1 {
                                oct.add_upper(name, c - 1);
                            }
                        }
                    }
                    oct.close();
                }
            }
        }
    }

    fn constrain_monotone_square_guard(&self, cond: &HirExpr, body: &HirBlock, oct: &mut Octagon) {
        let HirExprKind::Binary { op, lhs, rhs } = &cond.kind else {
            return;
        };
        if !matches!(op, BinOp::Lt | BinOp::Le) {
            return;
        }
        let HirExprKind::Binary { op: BinOp::Mul, lhs: ml, rhs: mr } = &lhs.kind else {
            return;
        };
        let (HirExprKind::Var(p1), HirExprKind::Var(p2)) = (&ml.kind, &mr.kind) else {
            return;
        };
        if p1 != p2 {
            return;
        }
        let p = p1;
        if !oct.lower_bound(p).is_some_and(|lo| lo >= 0) {
            return;
        }
        let mut mutated = HashSet::new();
        collect_mutated_vars(body, self.fn_param_modes, &mut mutated);
        if expr_references_any(rhs, &mutated) {
            return;
        }
        let hi_opt = if let Some(c) = eval_const_i64(rhs, self.const_vals) {
            Some(c)
        } else if let Some((rv, off)) = as_linear_var_offset(rhs, self.const_vals) {
            oct.upper_bound(&rv).and_then(|u| u.checked_add(off))
        } else {
            None
        };
        let Some(hi) = hi_opt else {
            return;
        };
        const MAX_SQRT_I64: i64 = 3_037_000_499;
        let max_sq = MAX_SQRT_I64 * MAX_SQRT_I64;
        if hi < 1 || hi > max_sq {
            return;
        }
        let Some(max_step) = block_monotone_add_step(body, p, self.const_vals) else {
            return;
        };
        let limit = if *op == BinOp::Lt { hi - 1 } else { hi };
        if limit < 0 {
            oct.bottom = true;
            return;
        }
        let bound = isqrt_i64(limit);
        let next_p = (bound as i128) + (max_step as i128);
        if next_p * next_p <= (i64::MAX as i128) {
            oct.add_upper(p, bound);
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
            HirExprKind::BoolLit(b) => {
                if *b != truth {
                    oct.bottom = true;
                }
            }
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
        // Case E: `arr.len() >= rows * cols` or `arr.len() >= d0 * d1 * d2`
        if matches!(op, BinOp::Eq | BinOp::Ge) {
            if let Some((lv, 0)) = as_linear_var_offset(lhs, self.const_vals) {
                if let Some((d0, d1, d2)) = detect_3d_product(rhs) {
                    if self.in_requires_assumption {
                        oct.add_lower(&lv, 0);
                    }
                    oct.product3_bounds
                        .insert(lv, (d0, d1, d2, self.in_requires_assumption));
                } else if let Some((va, vb)) = detect_2d_product(rhs) {
                    if self.in_requires_assumption {
                        oct.add_lower(&lv, 0);
                    }
                    oct.product_bounds
                        .insert(lv, (va, vb, self.in_requires_assumption));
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
                    let mut d = Diagnostic::error(
                        "E0501",
                        format!(
                            "statically proved out-of-bounds index `{}` >= max len `{}` on `{}`",
                            c, len_hi, container
                        ),
                        span,
                    );
                    if let Some(cex) = oct.extract_counterexample(&[lv.clone()]) {
                        d = d.with_counterexample(cex);
                    }
                    self.errors.push(d);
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
                    let mut d = Diagnostic::error(
                        "E0501",
                        format!(
                            "statically proved negative index: {} + {} <= {} < 0 on `{}`",
                            v,
                            off,
                            v_hi + off,
                            container
                        ),
                        span,
                    );
                    if let Some(cex) = oct.extract_counterexample(&[v.clone(), lv.clone()]) {
                        d = d.with_counterexample(cex);
                    }
                    self.errors.push(d);
                    return;
                }
            }
            // Check definite upper out-of-bounds: `len - v <= off` <=> `v + off >= len`
            if let Some(d_len_v) = oct.diff_upper(&lv, &v) {
                if d_len_v <= off {
                    let mut d = Diagnostic::error(
                        "E0501",
                        format!(
                            "statically proved out-of-bounds index: {} + {} >= len({})",
                            v, off, container
                        ),
                        span,
                    );
                    if let Some(cex) = oct.extract_counterexample(&[v.clone(), lv.clone()]) {
                        d = d.with_counterexample(cex);
                    }
                    self.errors.push(d);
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
            if let Some((rows_v, cols_v, checked_overflow)) = prod {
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
                    let no_i64_overflow = checked_overflow
                        || match (oct.upper_bound(&rows_match), oct.upper_bound(&cols_match)) {
                            (Some(rh), Some(ch)) if rh >= 0 && ch >= 0 => {
                                (rh as i128) * (ch as i128) <= (i64::MAX as i128)
                            }
                            _ => false,
                        };
                    if r_ok && c_ok && no_i64_overflow {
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
        // 4b. 3D linearized index `(i * d1 + j) * d2 + k` with product bound `len(container) >= d0 * d1 * d2`!
        if let Some((iv, d1_idx, jv, d2_idx, kv)) = detect_3d_index(index) {
            let prod3 = oct.product3_bounds.get(&lv).cloned().or_else(|| {
                oct.product3_bounds
                    .iter()
                    .find(|(k, _)| oct.diff_upper(k, &lv).is_some_and(|d| d <= 0))
                    .map(|(_, triple)| triple.clone())
            });
            if let Some((d0_v, d1_v, d2_v, checked_overflow)) = prod3 {
                if d1_idx == d1_v && d2_idx == d2_v {
                    let i_ok = oct.lower_bound(&iv).is_some_and(|l| l >= 0)
                        && oct.diff_upper(&iv, &d0_v).is_some_and(|d| d <= -1);
                    let j_ok = oct.lower_bound(&jv).is_some_and(|l| l >= 0)
                        && oct.diff_upper(&jv, &d1_v).is_some_and(|d| d <= -1);
                    let k_ok = oct.lower_bound(&kv).is_some_and(|l| l >= 0)
                        && oct.diff_upper(&kv, &d2_v).is_some_and(|d| d <= -1);
                    let no_i64_overflow = checked_overflow
                        || match (
                            oct.upper_bound(&d0_v),
                            oct.upper_bound(&d1_v),
                            oct.upper_bound(&d2_v),
                        ) {
                            (Some(h0), Some(h1), Some(h2)) if h0 >= 0 && h1 >= 0 && h2 >= 0 => {
                                (h0 as i128) * (h1 as i128) * (h2 as i128) <= (i64::MAX as i128)
                            }
                            _ => false,
                        };
                    if i_ok && j_ok && k_ok && no_i64_overflow {
                        self.record_bounds_proof(
                            span,
                            container,
                            format!(
                                "Octagon 3D stride: 0 <= {} < {} && 0 <= {} < {} && 0 <= {} < {} => ({}*{} + {})*{} + {} < {}*{}*{} <= {}",
                                iv, d0_v, jv, d1_v, kv, d2_v, iv, d1_v, jv, d2_v, kv, d0_v, d1_v, d2_v, lv
                            ),
                        );
                        return;
                    }
                }
            }
        }
        // Any unproved occurrence of `(fn_name, span)` revokes elision across unrolled/cloned copies.
        self.unproved_bounds_spans
            .insert((self.fn_name.clone(), span.start, span.end));
    }

    fn check_slice_bounds(
        &mut self,
        container: &str,
        start: &HirExpr,
        end: &HirExpr,
        span: Span,
        oct: &Octagon,
    ) {
        self.report.total_bounds_sites += 1;
        let lv = len_var(container);

        let start_ge_0 = if let Some(sc) = eval_const_i64(start, self.const_vals) {
            if sc < 0 {
                self.errors.push(Diagnostic::error(
                    "E0501",
                    format!("statically proved negative slice start `{}` on `{}`", sc, container),
                    span,
                ));
                return;
            }
            true
        } else if let Some((sv, soff)) = as_linear_var_offset(start, self.const_vals) {
            if oct.upper_bound(&sv).is_some_and(|hi| hi.saturating_add(soff) < 0) {
                self.errors.push(Diagnostic::error(
                    "E0501",
                    format!("statically proved negative slice start on `{}`", container),
                    span,
                ));
                return;
            }
            oct.lower_bound(&sv).is_some_and(|lo| lo.saturating_add(soff) >= 0)
        } else {
            false
        };

        let start_le_end = match (
            eval_const_i64(start, self.const_vals),
            eval_const_i64(end, self.const_vals),
        ) {
            (Some(sc), Some(ec)) => {
                if sc > ec {
                    self.errors.push(Diagnostic::error(
                        "E0501",
                        format!("statically proved inverted slice range `{}..{}` on `{}`", sc, ec, container),
                        span,
                    ));
                    return;
                }
                true
            }
            (Some(sc), None) => as_linear_var_offset(end, self.const_vals)
                .is_some_and(|(ev, eoff)| oct.lower_bound(&ev).is_some_and(|lo| lo.saturating_add(eoff) >= sc)),
            (None, Some(ec)) => as_linear_var_offset(start, self.const_vals)
                .is_some_and(|(sv, soff)| oct.upper_bound(&sv).is_some_and(|hi| hi.saturating_add(soff) <= ec)),
            (None, None) => match (
                as_linear_var_offset(start, self.const_vals),
                as_linear_var_offset(end, self.const_vals),
            ) {
                (Some((sv, soff)), Some((ev, eoff))) => {
                    if sv == ev {
                        soff <= eoff
                    } else {
                        oct.diff_upper(&sv, &ev)
                            .is_some_and(|d| d.saturating_add(soff).saturating_sub(eoff) <= 0)
                    }
                }
                _ => false,
            },
        };

        let end_le_len = if let Some(ec) = eval_const_i64(end, self.const_vals) {
            if let Some(len_hi) = oct.upper_bound(&lv) {
                if ec > len_hi {
                    self.errors.push(Diagnostic::error(
                        "E0501",
                        format!(
                            "statically proved out-of-bounds slice end `{}` > max len `{}` on `{}`",
                            ec, len_hi, container
                        ),
                        span,
                    ));
                    return;
                }
            }
            oct.lower_bound(&lv).is_some_and(|ll| ec <= ll)
        } else if let Some((ev, eoff)) = as_linear_var_offset(end, self.const_vals) {
            if oct.diff_upper(&lv, &ev).is_some_and(|d| d < eoff) {
                self.errors.push(Diagnostic::error(
                    "E0501",
                    format!("statically proved out-of-bounds slice end on `{}`", container),
                    span,
                ));
                return;
            }
            oct.diff_upper(&ev, &lv).is_some_and(|d| d.saturating_add(eoff) <= 0)
                || match (oct.upper_bound(&ev), oct.lower_bound(&lv)) {
                    (Some(hi), Some(ll)) => hi.saturating_add(eoff) <= ll,
                    _ => false,
                }
        } else {
            false
        };

        if start_ge_0 && start_le_end && end_le_len {
            self.record_bounds_proof(
                span,
                container,
                format!("Octagon DBM slice: 0 <= start <= end <= len({})", container),
            );
            return;
        }
        self.unproved_bounds_spans
            .insert((self.fn_name.clone(), span.start, span.end));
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
                let mut d = Diagnostic::error(
                    "E0503",
                    format!("statically proved precondition violation calling `{}` (`requires` fails)", callee),
                    call_span,
                )
                .with_hint(format!("ensure caller satisfies `requires` contract of `{}`", callee));
                let mut vars = Vec::new();
                collect_expr_vars(&subst, &mut vars);
                let mut cex_oct = oct.clone();
                self.assume_cond(&subst, false, &mut cex_oct);
                if let Some(cex) = cex_oct.extract_counterexample(&vars).or_else(|| oct.extract_counterexample(&vars)) {
                    d = d.with_counterexample(cex);
                }
                self.errors.push(d);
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
            let key = (self.fn_name.clone(), ens.span.start, ens.span.end);
            if self.oct_disproves_cond(ens, &ret_oct) {
                let mut d = Diagnostic::error(
                    "E0504",
                    format!("statically proved postcondition violation in `{}` (`ensures` fails)", self.fn_name),
                    ret_span,
                );
                let mut vars = vec!["result".to_string()];
                collect_expr_vars(ens, &mut vars);
                let mut cex_oct = ret_oct.clone();
                self.assume_cond(ens, false, &mut cex_oct);
                if let Some(cex) = cex_oct.extract_counterexample(&vars).or_else(|| ret_oct.extract_counterexample(&vars)) {
                    d = d.with_counterexample(cex);
                }
                self.errors.push(d);
            } else if self.oct_proves_cond(ens, &ret_oct) {
                self.report.proved_ensures_spans.insert(key);
                self.report.certificates.push(ProofCertificate {
                    fn_name: self.fn_name.clone(),
                    kind: ProofKind::ContractProved,
                    span: ens.span,
                    target: "ensures".into(),
                    witness: "Octagon DBM proved postcondition on return".into(),
                });
            } else {
                let mut vars = vec!["result".to_string()];
                collect_expr_vars(ens, &mut vars);
                let mut cex_oct = ret_oct.clone();
                self.assume_cond(ens, false, &mut cex_oct);
                self.report.unproved.push(UnprovedSite {
                    fn_name: self.fn_name.clone(),
                    kind: "ensures",
                    span: ens.span,
                    target: "ensures".into(),
                    counterexample: cex_oct.extract_counterexample(&vars),
                });
                self.unproved_ensures_spans.insert(key);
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
        self.report
            .proved_bounds_spans
            .insert((self.fn_name.clone(), span.start, span.end));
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
        let key = (self.fn_name.clone(), span.start, span.end);
        if let Some(c) = eval_const_i64(divisor, self.const_vals) {
            if c == 0 {
                self.errors.push(Diagnostic::error(
                    "E0502",
                    "statically proved integer division by zero",
                    span,
                ));
            } else {
                self.report.proved_div0_spans.insert(key);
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
                    let mut d = Diagnostic::error(
                        "E0502",
                        format!("statically proved division by zero (`{}` == 0)", v),
                        span,
                    );
                    if let Some(cex) = oct.extract_counterexample(&[v.clone()]) {
                        d = d.with_counterexample(cex);
                    }
                    self.errors.push(d);
                    return;
                }
                if let Some(witness) = oct.is_nonzero(&v) {
                    self.report.proved_div0_spans.insert(key);
                    self.report.certificates.push(ProofCertificate {
                        fn_name: self.fn_name.clone(),
                        kind: ProofKind::DivZeroElided,
                        span,
                        target: v,
                        witness,
                    });
                    return;
                }
            } else {
                if let Some(lo) = oct.lower_bound(&v) {
                    if lo.saturating_add(off) > 0 {
                        self.report.proved_div0_spans.insert(key);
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
                        self.report.proved_div0_spans.insert(key);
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
        // Any unproved occurrence of `(fn_name, span)` revokes elision across unrolled/cloned copies.
        self.unproved_div0_spans.insert(key);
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
        HirExprKind::Field { base, field, field_idx } => HirExprKind::Field {
            base: Box::new(subst_hir_expr(base, map)),
            field: field.clone(),
            field_idx: *field_idx,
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

fn expr_root_var_name(expr: &HirExpr) -> Option<&str> {
    match &expr.kind {
        HirExprKind::Var(n) => Some(n.as_str()),
        HirExprKind::Field { base, .. } => expr_root_var_name(base),
        _ => None,
    }
}

fn len_var(container: &str) -> String {
    format!("$len({})", container)
}

fn cap_var(container: &str) -> String {
    format!("$cap({})", container)
}

fn eval_expr_lower_bound(expr: &HirExpr, oct: &Octagon, consts: &HashMap<String, i64>) -> Option<i64> {
    if let Some(c) = eval_const_i64(expr, consts) {
        return Some(c);
    }
    if let Some((v, off)) = as_linear_var_offset(expr, consts) {
        return oct.lower_bound(&v).map(|lo| lo.saturating_add(off));
    }
    None
}

fn find_clean_single_push_loop(body: &HirBlock) -> Option<(String, Span, &HirExpr)> {
    let mut found: Option<(String, Span, &HirExpr)> = None;
    for stmt in &body.stmts {
        if let HirStmt::Expr(e) = stmt {
            if let HirExprKind::VecPush { vec, value } = &e.kind {
                if let HirExprKind::Var(vname) = &vec.kind {
                    if found.is_some() {
                        return None;
                    }
                    found = Some((vname.clone(), e.span, value.as_ref()));
                } else {
                    return None;
                }
            }
        }
    }
    if let Some(tail) = &body.tail_expr {
        if let HirExprKind::VecPush { vec, value } = &tail.kind {
            if let HirExprKind::Var(vname) = &vec.kind {
                if found.is_some() {
                    return None;
                }
                found = Some((vname.clone(), tail.span, value.as_ref()));
            } else {
                return None;
            }
        }
    }
    found
}

fn count_vec_pushes_in_block(blk: &HirBlock, target: &str) -> usize {
    let mut count = 0;
    for s in &blk.stmts {
        match s {
            HirStmt::Let { value, .. } | HirStmt::Assign { value, .. } | HirStmt::Expr(value) => {
                count += count_vec_pushes_in_expr(value, target);
            }
            HirStmt::If { then_block, else_block, cond, .. } => {
                count += count_vec_pushes_in_expr(cond, target);
                count += count_vec_pushes_in_block(then_block, target);
                if let Some(eb) = else_block {
                    count += count_vec_pushes_in_block(eb, target);
                }
            }
            HirStmt::While { cond, body, .. } => {
                count += count_vec_pushes_in_expr(cond, target);
                count += count_vec_pushes_in_block(body, target);
            }
            HirStmt::ForRange { start, end, body, .. } => {
                count += count_vec_pushes_in_expr(start, target);
                count += count_vec_pushes_in_expr(end, target);
                count += count_vec_pushes_in_block(body, target);
            }
            HirStmt::Return { value: Some(v), .. } => {
                count += count_vec_pushes_in_expr(v, target);
            }
            _ => {}
        }
    }
    if let Some(t) = &blk.tail_expr {
        count += count_vec_pushes_in_expr(t, target);
    }
    count
}

fn count_vec_pushes_in_expr(expr: &HirExpr, target: &str) -> usize {
    match &expr.kind {
        HirExprKind::VecPush { vec, value } => {
            let hit = matches!(&vec.kind, HirExprKind::Var(v) if v == target) as usize;
            hit + count_vec_pushes_in_expr(vec, target) + count_vec_pushes_in_expr(value, target)
        }
        HirExprKind::Binary { lhs, rhs, .. } => {
            count_vec_pushes_in_expr(lhs, target) + count_vec_pushes_in_expr(rhs, target)
        }
        HirExprKind::Unary { operand, .. } | HirExprKind::Cast { expr: operand, .. } => {
            count_vec_pushes_in_expr(operand, target)
        }
        HirExprKind::Call { args, .. } => {
            args.iter().map(|(_, a)| count_vec_pushes_in_expr(a, target)).sum()
        }
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            count_vec_pushes_in_expr(cond, target)
                + count_vec_pushes_in_block(then_block, target)
                + count_vec_pushes_in_block(else_block, target)
        }
        HirExprKind::Match { scrutinee, arms } => {
            count_vec_pushes_in_expr(scrutinee, target)
                + arms.iter().map(|a| count_vec_pushes_in_block(&a.body, target)).sum::<usize>()
        }
        _ => 0,
    }
}

fn block_has_early_exit(blk: &HirBlock) -> bool {
    for s in &blk.stmts {
        match s {
            HirStmt::Break(_) | HirStmt::Continue(_) | HirStmt::Return { .. } => return true,
            HirStmt::If { then_block, else_block, .. } => {
                if block_has_early_exit(then_block)
                    || else_block.as_ref().is_some_and(block_has_early_exit)
                {
                    return true;
                }
            }
            HirStmt::While { body, .. } | HirStmt::ForRange { body, .. } => {
                if block_has_return(body) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn block_has_return(blk: &HirBlock) -> bool {
    for s in &blk.stmts {
        match s {
            HirStmt::Return { .. } => return true,
            HirStmt::If { then_block, else_block, .. } => {
                if block_has_return(then_block)
                    || else_block.as_ref().is_some_and(block_has_return)
                {
                    return true;
                }
            }
            HirStmt::While { body, .. } | HirStmt::ForRange { body, .. } => {
                if block_has_return(body) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn expr_references_any(expr: &HirExpr, vars: &HashSet<String>) -> bool {
    match &expr.kind {
        HirExprKind::Var(n) => vars.contains(n),
        HirExprKind::VecLen { vec } => {
            expr_var_path(vec).is_some_and(|p| vars.contains(&len_var(&p)) || vars.contains(&p))
                || expr_references_any(vec, vars)
        }
        HirExprKind::Binary { lhs, rhs, .. } => {
            expr_references_any(lhs, vars) || expr_references_any(rhs, vars)
        }
        HirExprKind::Unary { operand, .. }
        | HirExprKind::Cast { expr: operand, .. }
        | HirExprKind::Field { base: operand, .. } => expr_references_any(operand, vars),
        HirExprKind::Call { args, .. } => args.iter().any(|(_, a)| expr_references_any(a, vars)),
        _ => false,
    }
}

fn eval_const_i64(expr: &HirExpr, consts: &HashMap<String, i64>) -> Option<i64> {
    match &expr.kind {
        HirExprKind::IntLit(v) => Some(*v),
        HirExprKind::Var(n) => consts.get(n).copied(),
        HirExprKind::VecLen { vec } => {
            if let HirExprKind::VecSlice { start, end, .. } = &vec.kind {
                let sc = eval_const_i64(start, consts)?;
                let ec = eval_const_i64(end, consts)?;
                if ec >= sc {
                    return Some(ec.saturating_sub(sc));
                }
            }
            None
        }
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

fn expr_var_path(expr: &HirExpr) -> Option<String> {
    match &expr.kind {
        HirExprKind::Var(n) => Some(n.clone()),
        HirExprKind::Field { base, field, .. } => {
            expr_var_path(base).map(|b| format!("{}.{}", b, field))
        }
        _ => None,
    }
}

fn lvalue_var_path(lv: &HirLValue) -> Option<String> {
    match lv {
        HirLValue::Var { name, .. } => Some(name.clone()),
        HirLValue::Field { base, field, .. } => {
            lvalue_var_path(base).map(|b| format!("{}.{}", b, field))
        }
        _ => None,
    }
}

fn lvalue_root_var_name(lv: &HirLValue) -> Option<&str> {
    match lv {
        HirLValue::Var { name, .. } => Some(name.as_str()),
        HirLValue::Field { base, .. } | HirLValue::VecIndex { base, .. } => {
            lvalue_root_var_name(base)
        }
        HirLValue::TableColIndex { table_var, .. } => Some(table_var.as_str()),
        HirLValue::SharedIndex { .. } => None,
    }
}

/// Extracts linear form `var + offset` where `var` can be a variable, struct field path, or `container.len()`.
fn as_linear_var_offset(expr: &HirExpr, consts: &HashMap<String, i64>) -> Option<(String, i64)> {
    match &expr.kind {
        HirExprKind::Var(n) if !consts.contains_key(n) => Some((n.clone(), 0)),
        HirExprKind::Field { .. } => expr_var_path(expr).map(|p| (p, 0)),
        HirExprKind::VecLen { vec } => {
            if let Some(p) = expr_var_path(vec) {
                Some((len_var(&p), 0))
            } else if let HirExprKind::VecSlice { start, end, .. } = &vec.kind {
                if eval_const_i64(start, consts) == Some(0) {
                    as_linear_var_offset(end, consts)
                } else {
                    None
                }
            } else {
                None
            }
        }
        HirExprKind::TableLen { table, .. } => expr_var_path(table).map(|p| (len_var(&p), 0)),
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

/// Detects affine power-of-2 shift `(v << k) + c` with `1 <= k <= 30`.
fn as_shifted_var_offset(expr: &HirExpr, consts: &HashMap<String, i64>) -> Option<(String, u32, i64)> {
    match &expr.kind {
        HirExprKind::Binary { op: BinOp::Shl, lhs, rhs } => {
            let k = eval_const_i64(rhs, consts)?;
            if !(1..=30).contains(&k) {
                return None;
            }
            let v = match &lhs.kind {
                HirExprKind::Var(n) if !consts.contains_key(n) => n.clone(),
                HirExprKind::Field { .. } => expr_var_path(lhs)?,
                _ => return None,
            };
            Some((v, k as u32, 0))
        }
        HirExprKind::Binary { op: BinOp::Add, lhs, rhs } => {
            if let (Some((v, k, c1)), Some(c2)) =
                (as_shifted_var_offset(lhs, consts), eval_const_i64(rhs, consts))
            {
                Some((v, k, c1.saturating_add(c2)))
            } else if let (Some(c1), Some((v, k, c2))) =
                (eval_const_i64(lhs, consts), as_shifted_var_offset(rhs, consts))
            {
                Some((v, k, c1.saturating_add(c2)))
            } else {
                None
            }
        }
        HirExprKind::Binary { op: BinOp::Sub, lhs, rhs } => {
            if let (Some((v, k, c1)), Some(c2)) =
                (as_shifted_var_offset(lhs, consts), eval_const_i64(rhs, consts))
            {
                Some((v, k, c1.saturating_sub(c2)))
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

/// Detects `rows * cols` where operands may be variables or struct field paths.
fn detect_2d_product(expr: &HirExpr) -> Option<(String, String)> {
    if let HirExprKind::Binary { op: BinOp::Mul, lhs, rhs } = &expr.kind {
        if let (Some(a), Some(b)) = (expr_var_path(lhs), expr_var_path(rhs)) {
            return Some((a, b));
        }
    }
    None
}

/// Detects `(d0 * d1) * d2` or `d0 * (d1 * d2)`.
fn detect_3d_product(expr: &HirExpr) -> Option<(String, String, String)> {
    if let HirExprKind::Binary { op: BinOp::Mul, lhs, rhs } = &expr.kind {
        if let (Some((d0, d1)), Some(d2)) = (detect_2d_product(lhs), expr_var_path(rhs)) {
            return Some((d0, d1, d2));
        }
        if let (Some(d0), Some((d1, d2))) = (expr_var_path(lhs), detect_2d_product(rhs)) {
            return Some((d0, d1, d2));
        }
    }
    None
}

/// Detects `r * cols + c` or `c + r * cols` (supporting variables and struct field paths like `self.cols`).
fn detect_2d_index(expr: &HirExpr) -> Option<(String, String, String)> {
    if let HirExprKind::Binary { op: BinOp::Add, lhs, rhs } = &expr.kind {
        if let (Some((r, cols)), Some(c)) = (detect_2d_product(lhs), expr_var_path(rhs)) {
            return Some((r, cols, c));
        }
        if let (Some(c), Some((r, cols))) = (expr_var_path(lhs), detect_2d_product(rhs)) {
            return Some((r, cols, c));
        }
    }
    None
}

/// Detects 3D row-major index `(i * d1 + j) * d2 + k` or `i * d1 * d2 + j * d2 + k`.
fn detect_3d_index(expr: &HirExpr) -> Option<(String, String, String, String, String)> {
    if let HirExprKind::Binary { op: BinOp::Add, lhs, rhs } = &expr.kind {
        // Form 1: `((i * d1 + j) * d2) + k`
        if let (
            HirExprKind::Binary { op: BinOp::Mul, lhs: inner_2d, rhs: d2_e },
            Some(k),
        ) = (&lhs.kind, expr_var_path(rhs))
        {
            if let (Some((i, d1, j)), Some(d2)) = (detect_2d_index(inner_2d), expr_var_path(d2_e)) {
                return Some((i, d1, j, d2, k));
            }
        }
        // Form 2: `(i * d1 * d2 + j * d2) + k`
        if let (
            HirExprKind::Binary { op: BinOp::Add, lhs: term0, rhs: term1 },
            Some(k),
        ) = (&lhs.kind, expr_var_path(rhs))
        {
            if let (Some((i, d1, d2)), Some((j, d2_b))) = (detect_3d_product(term0), detect_2d_product(term1)) {
                if d2 == d2_b {
                    return Some((i, d1, j, d2, k));
                }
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

fn join_reachable_oct(a: Octagon, b: Octagon) -> Octagon {
    match (a.bottom, b.bottom) {
        (true, true) => {
            let mut r = Octagon::new();
            r.bottom = true;
            r
        }
        (true, false) => b,
        (false, true) => a,
        (false, false) => a.join(&b),
    }
}

fn collect_lvalue_index_expr_mutations(
    lv: &HirLValue,
    fn_param_modes: &HashMap<String, Vec<ParamMode>>,
    out: &mut HashSet<String>,
) {
    match lv {
        HirLValue::Var { .. } => {}
        HirLValue::Field { base, .. } => {
            collect_lvalue_index_expr_mutations(base, fn_param_modes, out);
        }
        HirLValue::VecIndex { base, index, .. } => {
            collect_mutated_vars_expr(index, fn_param_modes, out);
            collect_lvalue_index_expr_mutations(base, fn_param_modes, out);
        }
        HirLValue::TableColIndex { index, .. } => {
            collect_mutated_vars_expr(index, fn_param_modes, out);
        }
        HirLValue::SharedIndex { row, col, .. } => {
            collect_mutated_vars_expr(row, fn_param_modes, out);
            if let Some(c) = col {
                collect_mutated_vars_expr(c, fn_param_modes, out);
            }
        }
    }
}

fn collect_mutated_vars_lvalue(
    lv: &HirLValue,
    fn_param_modes: &HashMap<String, Vec<ParamMode>>,
    out: &mut HashSet<String>,
) {
    match lv {
        HirLValue::Var { name, .. } => {
            out.insert(name.clone());
            out.insert(len_var(name));
            out.insert(cap_var(name));
        }
        HirLValue::Field { .. } => {
            if let Some(fpath) = lvalue_var_path(lv) {
                out.insert(fpath.clone());
                out.insert(len_var(&fpath));
                out.insert(cap_var(&fpath));
            } else {
                collect_lvalue_index_expr_mutations(lv, fn_param_modes, out);
            }
        }
        HirLValue::VecIndex { .. } => {
            collect_lvalue_index_expr_mutations(lv, fn_param_modes, out);
        }
        HirLValue::TableColIndex { index, .. } => {
            collect_mutated_vars_expr(index, fn_param_modes, out);
        }
        HirLValue::SharedIndex { row, col, .. } => {
            collect_mutated_vars_expr(row, fn_param_modes, out);
            if let Some(c) = col {
                collect_mutated_vars_expr(c, fn_param_modes, out);
            }
        }
    }
}

fn collect_mutated_vars(
    blk: &HirBlock,
    fn_param_modes: &HashMap<String, Vec<ParamMode>>,
    out: &mut HashSet<String>,
) {
    for s in &blk.stmts {
        match s {
            HirStmt::Let { value, .. } => {
                collect_mutated_vars_expr(value, fn_param_modes, out);
            }
            HirStmt::Assign { target, value, .. } => {
                collect_mutated_vars_lvalue(target, fn_param_modes, out);
                collect_mutated_vars_expr(value, fn_param_modes, out);
            }
            HirStmt::If { cond, then_block, else_block, .. } => {
                collect_mutated_vars_expr(cond, fn_param_modes, out);
                collect_mutated_vars(then_block, fn_param_modes, out);
                if let Some(eb) = else_block {
                    collect_mutated_vars(eb, fn_param_modes, out);
                }
            }
            HirStmt::While { cond, body, .. } => {
                collect_mutated_vars_expr(cond, fn_param_modes, out);
                collect_mutated_vars(body, fn_param_modes, out);
            }
            HirStmt::ForRange { start, end, body, .. } => {
                collect_mutated_vars_expr(start, fn_param_modes, out);
                collect_mutated_vars_expr(end, fn_param_modes, out);
                collect_mutated_vars(body, fn_param_modes, out);
            }
            HirStmt::GpuFor2D { r_start, r_end, c_start, c_end, body, .. } => {
                collect_mutated_vars_expr(r_start, fn_param_modes, out);
                collect_mutated_vars_expr(r_end, fn_param_modes, out);
                collect_mutated_vars_expr(c_start, fn_param_modes, out);
                collect_mutated_vars_expr(c_end, fn_param_modes, out);
                collect_mutated_vars(body, fn_param_modes, out);
            }
            HirStmt::Return { value, .. } => {
                if let Some(v) = value {
                    collect_mutated_vars_expr(v, fn_param_modes, out);
                }
            }
            HirStmt::Become { args, .. } => {
                for (_, a) in args {
                    collect_mutated_vars_expr(a, fn_param_modes, out);
                }
            }
            HirStmt::Assert { cond, .. } => {
                collect_mutated_vars_expr(cond, fn_param_modes, out);
            }
            HirStmt::Expr(e) => {
                collect_mutated_vars_expr(e, fn_param_modes, out);
            }
            HirStmt::SharedTile { .. } | HirStmt::Break(_) | HirStmt::Continue(_) => {}
        }
    }
    if let Some(t) = &blk.tail_expr {
        collect_mutated_vars_expr(t, fn_param_modes, out);
    }
}

fn collect_mutated_vars_expr(
    expr: &HirExpr,
    fn_param_modes: &HashMap<String, Vec<ParamMode>>,
    out: &mut HashSet<String>,
) {
    match &expr.kind {
        HirExprKind::IntLit(_)
        | HirExprKind::FloatLit(_)
        | HirExprKind::BoolLit(_)
        | HirExprKind::StrLit(_)
        | HirExprKind::Var(_) => {}
        HirExprKind::Binary { lhs, rhs, .. } => {
            collect_mutated_vars_expr(lhs, fn_param_modes, out);
            collect_mutated_vars_expr(rhs, fn_param_modes, out);
        }
        HirExprKind::Unary { operand, .. }
        | HirExprKind::Cast { expr: operand, .. }
        | HirExprKind::Field { base: operand, .. }
        | HirExprKind::VecLen { vec: operand }
        | HirExprKind::TableLen { table: operand, .. }
        | HirExprKind::StrLen { str_expr: operand } => {
            collect_mutated_vars_expr(operand, fn_param_modes, out);
        }
        HirExprKind::VecNew { capacity, .. } => {
            if let Some(c) = capacity {
                collect_mutated_vars_expr(c, fn_param_modes, out);
            }
        }
        HirExprKind::TableNew { capacity, .. } => {
            collect_mutated_vars_expr(capacity, fn_param_modes, out);
        }
        HirExprKind::Call { callee, args } => {
            let callee_modes = fn_param_modes.get(callee);
            for (idx, (mode, a)) in args.iter().enumerate() {
                collect_mutated_vars_expr(a, fn_param_modes, out);
                let is_mut = matches!(mode, ParamMode::Mut)
                    || callee_modes
                        .and_then(|ms| ms.get(idx))
                        .is_some_and(|m| matches!(m, ParamMode::Mut));
                if is_mut {
                    if let Some(root) = expr_root_var_name(a) {
                        out.insert(root.to_string());
                        out.insert(len_var(root));
                        out.insert(cap_var(root));
                    }
                }
            }
        }
        HirExprKind::VecPush { vec, value } => {
            if let Some(vpath) = expr_var_path(vec) {
                out.insert(len_var(&vpath));
            }
            collect_mutated_vars_expr(vec, fn_param_modes, out);
            collect_mutated_vars_expr(value, fn_param_modes, out);
        }
        HirExprKind::TablePush { table, values, .. } => {
            if let Some(tpath) = expr_var_path(table) {
                out.insert(len_var(&tpath));
            }
            collect_mutated_vars_expr(table, fn_param_modes, out);
            for v in values {
                collect_mutated_vars_expr(v, fn_param_modes, out);
            }
        }
        HirExprKind::VecIndex { vec, index } => {
            collect_mutated_vars_expr(vec, fn_param_modes, out);
            collect_mutated_vars_expr(index, fn_param_modes, out);
        }
        HirExprKind::TableColIndex { table, index, .. } => {
            collect_mutated_vars_expr(table, fn_param_modes, out);
            collect_mutated_vars_expr(index, fn_param_modes, out);
        }
        HirExprKind::SharedIndex { row, col, .. } => {
            collect_mutated_vars_expr(row, fn_param_modes, out);
            if let Some(c) = col {
                collect_mutated_vars_expr(c, fn_param_modes, out);
            }
        }
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            collect_mutated_vars_expr(cond, fn_param_modes, out);
            collect_mutated_vars(then_block, fn_param_modes, out);
            collect_mutated_vars(else_block, fn_param_modes, out);
        }
        HirExprKind::Match { scrutinee, arms } => {
            collect_mutated_vars_expr(scrutinee, fn_param_modes, out);
            for arm in arms {
                collect_mutated_vars(&arm.body, fn_param_modes, out);
            }
        }
        HirExprKind::StructLit { fields, .. } => {
            for (_, v) in fields {
                collect_mutated_vars_expr(v, fn_param_modes, out);
            }
        }
        HirExprKind::EnumLit { payload, .. } => {
            for a in payload {
                collect_mutated_vars_expr(a, fn_param_modes, out);
            }
        }
        HirExprKind::StrSlice { base, start, end }
        | HirExprKind::VecSlice { base, start, end } => {
            collect_mutated_vars_expr(base, fn_param_modes, out);
            collect_mutated_vars_expr(start, fn_param_modes, out);
            collect_mutated_vars_expr(end, fn_param_modes, out);
        }
        HirExprKind::StrInterp { parts } => {
            for p in parts {
                if let zelo_syntax::hir::HirInterpPart::Expr(e) = p {
                    collect_mutated_vars_expr(e, fn_param_modes, out);
                }
            }
        }
        HirExprKind::ParReduce { start, end, init, body, .. } => {
            collect_mutated_vars_expr(start, fn_param_modes, out);
            collect_mutated_vars_expr(end, fn_param_modes, out);
            collect_mutated_vars_expr(init, fn_param_modes, out);
            collect_mutated_vars(body, fn_param_modes, out);
        }
    }
}

fn collect_expr_vars(e: &HirExpr, out: &mut Vec<String>) {
    match &e.kind {
        HirExprKind::Var(n) => {
            if !out.contains(n) {
                out.push(n.clone());
            }
        }
        HirExprKind::VecLen { vec } | HirExprKind::TableLen { table: vec, .. } => {
            if let HirExprKind::Var(n) = &vec.kind {
                let lv = len_var(n);
                if !out.contains(&lv) {
                    out.push(lv);
                }
            }
        }
        HirExprKind::Binary { lhs, rhs, .. } => {
            collect_expr_vars(lhs, out);
            collect_expr_vars(rhs, out);
        }
        HirExprKind::Unary { operand, .. } | HirExprKind::Cast { expr: operand, .. } => {
            collect_expr_vars(operand, out);
        }
        HirExprKind::Call { args, .. } => {
            for (_, a) in args {
                collect_expr_vars(a, out);
            }
        }
        HirExprKind::Field { base, field, .. } => {
            if let HirExprKind::Var(n) = &base.kind {
                let fv = format!("{}.{}", n, field);
                if !out.contains(&fv) {
                    out.push(fv);
                }
            }
        }
        _ => {}
    }
}

fn isqrt_i64(n: i64) -> i64 {
    if n <= 0 {
        return 0;
    }
    let u = n as u64;
    let mut r = (u as f64).sqrt() as u64;
    while r.saturating_add(1).saturating_mul(r.saturating_add(1)) <= u {
        r += 1;
    }
    while r.saturating_mul(r) > u {
        r -= 1;
    }
    r as i64
}

fn block_monotone_add_step(
    blk: &HirBlock,
    var: &str,
    const_vals: &HashMap<String, i64>,
) -> Option<i64> {
    let mut max_step: i64 = 0;
    let mut found = false;
    fn visit(
        blk: &HirBlock,
        var: &str,
        const_vals: &HashMap<String, i64>,
        max_step: &mut i64,
        found: &mut bool,
    ) -> bool {
        for stmt in &blk.stmts {
            match stmt {
                HirStmt::Assign { target: HirLValue::Var { name, .. }, op, value, .. }
                    if name == var =>
                {
                    let step = match op {
                        AssignOp::AddAssign => eval_const_i64(value, const_vals),
                        AssignOp::Assign => {
                            if let HirExprKind::Binary { op: BinOp::Add, lhs, rhs } = &value.kind {
                                if matches!(&lhs.kind, HirExprKind::Var(n) if n == var) {
                                    eval_const_i64(rhs, const_vals)
                                } else if matches!(&rhs.kind, HirExprKind::Var(n) if n == var) {
                                    eval_const_i64(lhs, const_vals)
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        }
                        _ => None,
                    };
                    let Some(c) = step else {
                        return false;
                    };
                    if !(1..=1_000_000).contains(&c) {
                        return false;
                    }
                    *found = true;
                    if c > *max_step {
                        *max_step = c;
                    }
                }
                HirStmt::If { then_block, else_block, .. } => {
                    if !visit(then_block, var, const_vals, max_step, found) {
                        return false;
                    }
                    if let Some(eb) = else_block {
                        if !visit(eb, var, const_vals, max_step, found) {
                            return false;
                        }
                    }
                }
                HirStmt::While { body, .. }
                | HirStmt::ForRange { body, .. }
                | HirStmt::GpuFor2D { body, .. } => {
                    if !visit(body, var, const_vals, max_step, found) {
                        return false;
                    }
                }
                _ => {}
            }
        }
        true
    }
    if visit(blk, var, const_vals, &mut max_step, &mut found) && found {
        Some(max_step)
    } else {
        None
    }
}
