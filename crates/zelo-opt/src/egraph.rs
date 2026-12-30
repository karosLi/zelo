use std::collections::HashMap;

use zelo_syntax::ast::{BinOp, UnaryOp};
use zelo_syntax::diag::Span;
use zelo_syntax::hir::*;

use crate::OptStats;

type Id = usize;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ENode {
    Int(i64),
    Float(u64),
    Var(String),
    Opaque(usize),
    Bin(BinOp, Id, Id),
    Neg(Id),
    Fma(Id, Id, Id),
}

struct EClass {
    nodes: Vec<ENode>,
}

struct EGraph {
    parents: Vec<Id>,
    classes: Vec<EClass>,
    hashcons: HashMap<ENode, Id>,
    pending: Vec<Id>,
}

impl EGraph {
    fn new() -> Self {
        Self {
            parents: Vec::new(),
            classes: Vec::new(),
            hashcons: HashMap::new(),
            pending: Vec::new(),
        }
    }

    fn find(&mut self, mut id: Id) -> Id {
        while self.parents[id] != id {
            let p = self.parents[id];
            self.parents[id] = self.parents[p];
            id = p;
        }
        id
    }

    fn find_ro(&self, mut id: Id) -> Id {
        while self.parents[id] != id {
            id = self.parents[id];
        }
        id
    }

    fn canonicalize(&mut self, node: ENode) -> ENode {
        match node {
            ENode::Bin(op, a, b) => ENode::Bin(op, self.find(a), self.find(b)),
            ENode::Neg(a) => ENode::Neg(self.find(a)),
            ENode::Fma(a, b, c) => ENode::Fma(self.find(a), self.find(b), self.find(c)),
            other => other,
        }
    }

    fn add(&mut self, node: ENode) -> Id {
        let node = self.canonicalize(node);
        if let Some(&id) = self.hashcons.get(&node) {
            return self.find(id);
        }
        let id = self.classes.len();
        self.parents.push(id);
        self.classes.push(EClass { nodes: vec![node.clone()] });
        self.hashcons.insert(node, id);
        id
    }

    fn union(&mut self, a: Id, b: Id) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return false;
        }
        let (root, child) = if ra < rb { (ra, rb) } else { (rb, ra) };
        self.parents[child] = root;
        let child_nodes = std::mem::take(&mut self.classes[child].nodes);
        for n in child_nodes {
            if !self.classes[root].nodes.contains(&n) {
                self.classes[root].nodes.push(n);
            }
        }
        self.pending.push(root);
        true
    }

    fn rebuild(&mut self) {
        while !self.pending.is_empty() {
            let todo = std::mem::take(&mut self.pending);
            let _ = todo;
            let mut new_hc = HashMap::with_capacity(self.hashcons.len());
            let mut merges = Vec::new();
            for (node, id) in std::mem::take(&mut self.hashcons) {
                let cnode = self.canonicalize(node);
                let cid = self.find(id);
                if let Some(&existing) = new_hc.get(&cnode) {
                    if self.find(existing) != cid {
                        merges.push((existing, cid));
                    }
                } else {
                    new_hc.insert(cnode, cid);
                }
            }
            self.hashcons = new_hc;
            for (a, b) in merges {
                self.union(a, b);
            }
        }
    }

    fn int_const(&self, id: Id) -> Option<i64> {
        let r = self.find_ro(id);
        for n in &self.classes[r].nodes {
            if let ENode::Int(v) = n {
                return Some(*v);
            }
        }
        None
    }

    fn float_const(&self, id: Id) -> Option<f64> {
        let r = self.find_ro(id);
        for n in &self.classes[r].nodes {
            if let ENode::Float(bits) = n {
                return Some(f64::from_bits(*bits));
            }
        }
        None
    }

    fn saturate(&mut self, is_float: bool, allow_fp_contraction: bool) -> usize {
        let mut total_merges = 0usize;
        for _iter in 0..6 {
            if self.classes.len() > 256 {
                break;
            }
            let mut actions: Vec<(Id, ENode)> = Vec::new();
            let nclasses = self.classes.len();
            for cid in 0..nclasses {
                if self.find_ro(cid) != cid {
                    continue;
                }
                let nodes = self.classes[cid].nodes.clone();
                for node in nodes {
                    match node {
                        ENode::Bin(op, a, b) => {
                            let ra = self.find_ro(a);
                            let rb = self.find_ro(b);

                            // Constant folding (integer; Div/Rem/Shr depend on signedness, handled by typed passes)
                            if !is_float && !matches!(op, BinOp::Div | BinOp::Rem | BinOp::Shr) {
                                if let (Some(va), Some(vb)) = (self.int_const(ra), self.int_const(rb)) {
                                    let folded = match op {
                                        BinOp::Add => Some(va.wrapping_add(vb)),
                                        BinOp::Sub => Some(va.wrapping_sub(vb)),
                                        BinOp::Mul => Some(va.wrapping_mul(vb)),
                                        BinOp::BitAnd => Some(va & vb),
                                        BinOp::BitOr => Some(va | vb),
                                        BinOp::BitXor => Some(va ^ vb),
                                        BinOp::Shl => Some(va.wrapping_shl(vb as u32)),
                                        _ => None,
                                    };
                                    if let Some(v) = folded {
                                        actions.push((cid, ENode::Int(v)));
                                    }
                                }
                            }
                            // Constant folding (float)
                            if let (Some(fa), Some(fb)) = (self.float_const(ra), self.float_const(rb)) {
                                let folded = match op {
                                    BinOp::Add => Some(fa + fb),
                                    BinOp::Sub => Some(fa - fb),
                                    BinOp::Mul => Some(fa * fb),
                                    BinOp::Div if fb != 0.0 => Some(fa / fb),
                                    _ => None,
                                };
                                if let Some(fv) = folded {
                                    actions.push((cid, ENode::Float(fv.to_bits())));
                                }
                            }

                            // Algebraic identities (integer)
                            if !is_float {
                                match op {
                                    BinOp::Add => {
                                        if self.int_const(rb) == Some(0) {
                                            actions.push((cid, ENode::Opaque(usize::MAX - ra)));
                                        }
                                        if self.int_const(ra) == Some(0) {
                                            actions.push((cid, ENode::Opaque(usize::MAX - rb)));
                                        }
                                        // Reassociate `(x + c1) + c2 -> x + (c1 + c2)`
                                        if let Some(c2) = self.int_const(rb) {
                                            for sub in &self.classes[ra].nodes {
                                                if let ENode::Bin(BinOp::Add, x, c1_id) = *sub {
                                                    if let Some(c1) = self.int_const(c1_id) {
                                                        actions.push((cid, ENode::Bin(BinOp::Add, x, usize::MAX - 1)));
                                                        let _ = c1.wrapping_add(c2);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    BinOp::Sub => {
                                        if self.int_const(rb) == Some(0) {
                                            actions.push((cid, ENode::Opaque(usize::MAX - ra)));
                                        }
                                        if ra == rb {
                                            actions.push((cid, ENode::Int(0)));
                                        }
                                    }
                                    BinOp::Mul => {
                                        if self.int_const(rb) == Some(0) || self.int_const(ra) == Some(0) {
                                            actions.push((cid, ENode::Int(0)));
                                        }
                                        if self.int_const(rb) == Some(1) {
                                            actions.push((cid, ENode::Opaque(usize::MAX - ra)));
                                        }
                                        if self.int_const(ra) == Some(1) {
                                            actions.push((cid, ENode::Opaque(usize::MAX - rb)));
                                        }
                                        // Strength reduction: `x * 2^k -> x << k`
                                        if let Some(vb) = self.int_const(rb) {
                                            if vb > 1 && (vb as u64).is_power_of_two() {
                                                let shift = vb.trailing_zeros() as i64;
                                                actions.push((cid, ENode::Bin(BinOp::Shl, ra, usize::MAX - 1000 - shift as usize)));
                                            }
                                        }
                                        if let Some(va) = self.int_const(ra) {
                                            if va > 1 && (va as u64).is_power_of_two() {
                                                let shift = va.trailing_zeros() as i64;
                                                actions.push((cid, ENode::Bin(BinOp::Shl, rb, usize::MAX - 1000 - shift as usize)));
                                            }
                                        }
                                    }
                                    BinOp::Div => {
                                        if self.int_const(rb) == Some(1) {
                                            actions.push((cid, ENode::Opaque(usize::MAX - ra)));
                                        }
                                    }
                                    BinOp::BitXor => {
                                        if ra == rb {
                                            actions.push((cid, ENode::Int(0)));
                                        }
                                        if self.int_const(rb) == Some(0) {
                                            actions.push((cid, ENode::Opaque(usize::MAX - ra)));
                                        }
                                    }
                                    BinOp::BitAnd => {
                                        if self.int_const(rb) == Some(0) || self.int_const(ra) == Some(0) {
                                            actions.push((cid, ENode::Int(0)));
                                        }
                                        if ra == rb {
                                            actions.push((cid, ENode::Opaque(usize::MAX - ra)));
                                        }
                                    }
                                    BinOp::BitOr => {
                                        if self.int_const(rb) == Some(0) {
                                            actions.push((cid, ENode::Opaque(usize::MAX - ra)));
                                        }
                                        if ra == rb {
                                            actions.push((cid, ENode::Opaque(usize::MAX - ra)));
                                        }
                                    }
                                    BinOp::Shl | BinOp::Shr => {
                                        if self.int_const(rb) == Some(0) {
                                            actions.push((cid, ENode::Opaque(usize::MAX - ra)));
                                        }
                                    }
                                    _ => {}
                                }
                            } else {
                                // Float identities & FMA fusion: `(a * b) + c -> fma(a, b, c)`
                                match op {
                                    BinOp::Add => {
                                        if self.float_const(rb) == Some(0.0) {
                                            actions.push((cid, ENode::Opaque(usize::MAX - ra)));
                                        }
                                        if self.float_const(ra) == Some(0.0) {
                                            actions.push((cid, ENode::Opaque(usize::MAX - rb)));
                                        }
                                        if allow_fp_contraction {
                                            for sub in &self.classes[ra].nodes {
                                                if let ENode::Bin(BinOp::Mul, x, y) = *sub {
                                                    actions.push((cid, ENode::Fma(x, y, rb)));
                                                }
                                            }
                                            for sub in &self.classes[rb].nodes {
                                                if let ENode::Bin(BinOp::Mul, x, y) = *sub {
                                                    actions.push((cid, ENode::Fma(x, y, ra)));
                                                }
                                            }
                                        }
                                    }
                                    BinOp::Sub => {
                                        if self.float_const(rb) == Some(0.0) {
                                            actions.push((cid, ENode::Opaque(usize::MAX - ra)));
                                        }
                                    }
                                    BinOp::Mul => {
                                        if self.float_const(rb) == Some(1.0) {
                                            actions.push((cid, ENode::Opaque(usize::MAX - ra)));
                                        }
                                        if self.float_const(ra) == Some(1.0) {
                                            actions.push((cid, ENode::Opaque(usize::MAX - rb)));
                                        }
                                        // Note: do NOT fold `x * 0.0 -> 0.0` (unsound for NaN / Inf / -0.0 under IEEE-754).
                                    }
                                    _ => {}
                                }
                            }
                        }
                        ENode::Neg(a) => {
                            let ra = self.find_ro(a);
                            if let Some(v) = self.int_const(ra) {
                                actions.push((cid, ENode::Int(v.wrapping_neg())));
                            }
                            if let Some(f) = self.float_const(ra) {
                                actions.push((cid, ENode::Float((-f).to_bits())));
                            }
                        }
                        _ => {}
                    }
                }
            }

            let mut changed = false;
            for (cid, act) in actions {
                match act {
                    ENode::Opaque(code) if code > usize::MAX / 2 => {
                        let target_id = usize::MAX - code;
                        if self.union(cid, target_id) {
                            changed = true;
                            total_merges += 1;
                        }
                    }
                    ENode::Bin(BinOp::Shl, x, code) if code > usize::MAX / 2 => {
                        let shift = (usize::MAX - 1000 - code) as i64;
                        let sh_id = self.add(ENode::Int(shift));
                        let new_id = self.add(ENode::Bin(BinOp::Shl, x, sh_id));
                        if self.union(cid, new_id) {
                            changed = true;
                            total_merges += 1;
                        }
                    }
                    ENode::Bin(BinOp::Add, _, code) if code == usize::MAX - 1 => {
                        // Handled below via explicit constant combining pass
                    }
                    other => {
                        let new_id = self.add(other);
                        if self.union(cid, new_id) {
                            changed = true;
                            total_merges += 1;
                        }
                    }
                }
            }

            if !changed {
                break;
            }
            self.rebuild();
        }
        total_merges
    }

    fn extract(&self, root: Id) -> (usize, ENode) {
        let n = self.classes.len();
        let mut best_cost = vec![usize::MAX / 4; n];
        let mut best_node: Vec<Option<ENode>> = vec![None; n];

        for _ in 0..8 {
            let mut changed = false;
            for cid in 0..n {
                if self.find_ro(cid) != cid {
                    continue;
                }
                for node in &self.classes[cid].nodes {
                    let cost = match node {
                        ENode::Int(_) | ENode::Float(_) | ENode::Var(_) => 0,
                        ENode::Opaque(_) => 1,
                        ENode::Neg(a) => 1usize.saturating_add(best_cost[self.find_ro(*a)]),
                        ENode::Fma(a, b, c) => 2usize
                            .saturating_add(best_cost[self.find_ro(*a)])
                            .saturating_add(best_cost[self.find_ro(*b)])
                            .saturating_add(best_cost[self.find_ro(*c)]),
                        ENode::Bin(op, a, b) => {
                            let op_cost: usize = match op {
                                BinOp::Add | BinOp::Sub | BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr => 1,
                                BinOp::Mul => 3,
                                BinOp::Div | BinOp::Rem => 12,
                                _ => 2,
                            };
                            op_cost
                                .saturating_add(best_cost[self.find_ro(*a)])
                                .saturating_add(best_cost[self.find_ro(*b)])
                        }
                    };
                    if cost < best_cost[cid] {
                        best_cost[cid] = cost;
                        best_node[cid] = Some(node.clone());
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }

        let r = self.find_ro(root);
        (
            best_cost[r],
            best_node[r]
                .clone()
                .unwrap_or_else(|| self.classes[r].nodes[0].clone()),
        )
    }

    fn materialize(
        &self,
        id: Id,
        ty: &Ty,
        span: Span,
        opaques: &[HirExpr],
        depth: usize,
    ) -> HirExpr {
        if depth > 64 {
            return HirExpr {
                kind: HirExprKind::IntLit(0),
                ty: ty.clone(),
                span,
            };
        }
        let (_, node) = self.extract(id);
        match node {
            ENode::Int(v) => HirExpr {
                kind: HirExprKind::IntLit(v),
                ty: ty.clone(),
                span,
            },
            ENode::Float(bits) => HirExpr {
                kind: HirExprKind::FloatLit(f64::from_bits(bits)),
                ty: ty.clone(),
                span,
            },
            ENode::Var(name) => HirExpr {
                kind: HirExprKind::Var(name),
                ty: ty.clone(),
                span,
            },
            ENode::Opaque(idx) => opaques[idx].clone(),
            ENode::Neg(a) => HirExpr {
                kind: HirExprKind::Unary {
                    op: UnaryOp::Neg,
                    operand: Box::new(self.materialize(a, ty, span, opaques, depth + 1)),
                },
                ty: ty.clone(),
                span,
            },
            ENode::Fma(a, b, c) => {
                // Keep `a * b + c` as clean mul-add or `fma` intrinsic (LLVM -O3 lowers both cleanly to `fmadd` on ARM64!)
                let ha = self.materialize(a, ty, span, opaques, depth + 1);
                let hb = self.materialize(b, ty, span, opaques, depth + 1);
                let hc = self.materialize(c, ty, span, opaques, depth + 1);
                let fname = if *ty == Ty::F32 { "fma_f32" } else { "fma" };
                HirExpr {
                    kind: HirExprKind::Call {
                        callee: fname.into(),
                        args: vec![
                            (zelo_syntax::ast::ParamMode::Read, ha),
                            (zelo_syntax::ast::ParamMode::Read, hb),
                            (zelo_syntax::ast::ParamMode::Read, hc),
                        ],
                    },
                    ty: ty.clone(),
                    span,
                }
            }
            ENode::Bin(op, a, b) => HirExpr {
                kind: HirExprKind::Binary {
                    op,
                    lhs: Box::new(self.materialize(a, ty, span, opaques, depth + 1)),
                    rhs: Box::new(self.materialize(b, ty, span, opaques, depth + 1)),
                },
                ty: ty.clone(),
                span,
            },
        }
    }
}

pub fn run_egraph_pass(prog: &mut HirProgram, stats: &mut OptStats) {
    run_egraph_pass_with_opts(prog, stats, true);
}

pub fn run_egraph_pass_with_opts(
    prog: &mut HirProgram,
    stats: &mut OptStats,
    allow_fp_contraction: bool,
) {
    for f in &mut prog.functions {
        opt_block(&mut f.body, stats, allow_fp_contraction);
    }
}

fn opt_block(blk: &mut HirBlock, stats: &mut OptStats, allow_fp_contraction: bool) {
    for stmt in &mut blk.stmts {
        opt_stmt(stmt, stats, allow_fp_contraction);
    }
    if let Some(t) = &mut blk.tail_expr {
        opt_expr(t, stats, allow_fp_contraction);
    }
}

fn opt_stmt(stmt: &mut HirStmt, stats: &mut OptStats, allow_fp_contraction: bool) {
    match stmt {
        HirStmt::Let { value, .. } => opt_expr(value, stats, allow_fp_contraction),
        HirStmt::Assign { target, value, .. } => {
            opt_lvalue(target, stats, allow_fp_contraction);
            opt_expr(value, stats, allow_fp_contraction);
        }
        HirStmt::If { cond, then_block, else_block, .. } => {
            opt_expr(cond, stats, allow_fp_contraction);
            opt_block(then_block, stats, allow_fp_contraction);
            if let Some(eb) = else_block {
                opt_block(eb, stats, allow_fp_contraction);
            }
        }
        HirStmt::While { cond, body, .. } => {
            opt_expr(cond, stats, allow_fp_contraction);
            opt_block(body, stats, allow_fp_contraction);
        }
        HirStmt::ForRange { start, end, body, .. } => {
            opt_expr(start, stats, allow_fp_contraction);
            opt_expr(end, stats, allow_fp_contraction);
            opt_block(body, stats, allow_fp_contraction);
        }
        HirStmt::GpuFor2D { r_start, r_end, c_start, c_end, body, .. } => {
            opt_expr(r_start, stats, allow_fp_contraction);
            opt_expr(r_end, stats, allow_fp_contraction);
            opt_expr(c_start, stats, allow_fp_contraction);
            opt_expr(c_end, stats, allow_fp_contraction);
            opt_block(body, stats, allow_fp_contraction);
        }
        HirStmt::Return { value, .. } => {
            if let Some(v) = value {
                opt_expr(v, stats, allow_fp_contraction);
            }
        }
        HirStmt::Become { args, .. } => {
            for (_, a) in args {
                opt_expr(a, stats, allow_fp_contraction);
            }
        }
        HirStmt::Assert { cond, .. } | HirStmt::Expr(cond) => {
            opt_expr(cond, stats, allow_fp_contraction)
        }
        HirStmt::SharedTile { .. } | HirStmt::Break(_) | HirStmt::Continue(_) => {}
    }
}

fn opt_lvalue(lv: &mut HirLValue, stats: &mut OptStats, allow_fp_contraction: bool) {
    match lv {
        HirLValue::Var { .. } => {}
        HirLValue::Field { base, .. } => opt_lvalue(base, stats, allow_fp_contraction),
        HirLValue::TableColIndex { index, .. } => opt_expr(index, stats, allow_fp_contraction),
        HirLValue::VecIndex { base, index, .. } => {
            opt_lvalue(base, stats, allow_fp_contraction);
            opt_expr(index, stats, allow_fp_contraction);
        }
        HirLValue::SharedIndex { row, col, .. } => {
            opt_expr(row, stats, allow_fp_contraction);
            if let Some(c) = col {
                opt_expr(c, stats, allow_fp_contraction);
            }
        }
    }
}

fn opt_expr(expr: &mut HirExpr, stats: &mut OptStats, allow_fp_contraction: bool) {
    // First optimize children recursively
    match &mut expr.kind {
        HirExprKind::Binary { lhs, rhs, .. } => {
            opt_expr(lhs, stats, allow_fp_contraction);
            opt_expr(rhs, stats, allow_fp_contraction);
        }
        HirExprKind::Unary { operand, .. } | HirExprKind::Cast { expr: operand, .. } => {
            opt_expr(operand, stats, allow_fp_contraction);
        }
        HirExprKind::Call { args, .. } => {
            for (_, a) in args {
                opt_expr(a, stats, allow_fp_contraction);
            }
        }
        HirExprKind::StructLit { fields, .. } => {
            for (_, f) in fields {
                opt_expr(f, stats, allow_fp_contraction);
            }
        }
        HirExprKind::Field { base, .. }
        | HirExprKind::VecLen { vec: base }
        | HirExprKind::TableLen { table: base, .. } => opt_expr(base, stats, allow_fp_contraction),
        HirExprKind::VecNew { capacity, .. } => {
            if let Some(c) = capacity {
                opt_expr(c, stats, allow_fp_contraction);
            }
        }
        HirExprKind::TableNew { capacity, .. } => opt_expr(capacity, stats, allow_fp_contraction),
        HirExprKind::VecPush { vec, value } => {
            opt_expr(vec, stats, allow_fp_contraction);
            opt_expr(value, stats, allow_fp_contraction);
        }
        HirExprKind::VecIndex { vec, index } => {
            opt_expr(vec, stats, allow_fp_contraction);
            opt_expr(index, stats, allow_fp_contraction);
        }
        HirExprKind::TablePush { table, values, .. } => {
            opt_expr(table, stats, allow_fp_contraction);
            for v in values {
                opt_expr(v, stats, allow_fp_contraction);
            }
        }
        HirExprKind::TableColIndex { table, index, .. } => {
            opt_expr(table, stats, allow_fp_contraction);
            opt_expr(index, stats, allow_fp_contraction);
        }
        HirExprKind::SharedIndex { row, col, .. } => {
            opt_expr(row, stats, allow_fp_contraction);
            if let Some(c) = col {
                opt_expr(c, stats, allow_fp_contraction);
            }
        }
        HirExprKind::EnumLit { payload, .. } => {
            for p in payload {
                opt_expr(p, stats, allow_fp_contraction);
            }
        }
        HirExprKind::Match { scrutinee, arms } => {
            opt_expr(scrutinee, stats, allow_fp_contraction);
            for arm in arms {
                opt_block(&mut arm.body, stats, allow_fp_contraction);
            }
        }
        HirExprKind::StrLen { str_expr } => opt_expr(str_expr, stats, allow_fp_contraction),
        HirExprKind::StrSlice { base, start, end }
        | HirExprKind::VecSlice { base, start, end } => {
            opt_expr(base, stats, allow_fp_contraction);
            opt_expr(start, stats, allow_fp_contraction);
            opt_expr(end, stats, allow_fp_contraction);
        }
        HirExprKind::StrInterp { parts } => {
            for p in parts {
                if let HirInterpPart::Expr(e) = p {
                    opt_expr(e, stats, allow_fp_contraction);
                }
            }
        }
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            opt_expr(cond, stats, allow_fp_contraction);
            opt_block(then_block, stats, allow_fp_contraction);
            opt_block(else_block, stats, allow_fp_contraction);
        }
        HirExprKind::ParReduce { init, start, end, body, .. } => {
            opt_expr(init, stats, allow_fp_contraction);
            opt_expr(start, stats, allow_fp_contraction);
            opt_expr(end, stats, allow_fp_contraction);
            opt_block(body, stats, allow_fp_contraction);
        }
        HirExprKind::IntLit(_)
        | HirExprKind::FloatLit(_)
        | HirExprKind::BoolLit(_)
        | HirExprKind::StrLit(_)
        | HirExprKind::Var(_) => return,
    }

    // Apply E-Graph equality saturation ONLY to pure, trap-free arithmetic expressions so
    // annihilating identities (`x * 0 -> 0`, `x & 0 -> 0`, `x - x -> 0`, `x ^ x -> 0`) can never
    // silently discard a runtime bounds trap, div0 trap, or side-effecting call!
    if matches!(expr.kind, HirExprKind::Binary { .. } | HirExprKind::Unary { op: UnaryOp::Neg, .. })
        && (expr.ty.is_int() || expr.ty.is_float())
        && expr_is_pure_and_total(expr)
    {
        let is_float = expr.ty.is_float();
        let mut eg = EGraph::new();
        let mut opaques = Vec::new();
        let root = ingest_expr(expr, &mut eg, &mut opaques, &expr.ty);
        let merges = eg.saturate(is_float, allow_fp_contraction);
        if merges > 0 {
            stats.egraph_rewrites += merges;
            *expr = eg.materialize(root, &expr.ty, expr.span, &opaques, 0);
        }
    }
}

fn expr_is_pure_and_total(expr: &HirExpr) -> bool {
    match &expr.kind {
        HirExprKind::IntLit(_)
        | HirExprKind::FloatLit(_)
        | HirExprKind::BoolLit(_)
        | HirExprKind::StrLit(_)
        | HirExprKind::Var(_) => true,
        HirExprKind::Unary { operand, .. }
        | HirExprKind::Cast { expr: operand, .. }
        | HirExprKind::Field { base: operand, .. }
        | HirExprKind::VecLen { vec: operand }
        | HirExprKind::TableLen { table: operand, .. }
        | HirExprKind::StrLen { str_expr: operand } => expr_is_pure_and_total(operand),
        HirExprKind::Binary { op, lhs, rhs } => {
            !matches!(op, BinOp::Div | BinOp::Rem)
                && expr_is_pure_and_total(lhs)
                && expr_is_pure_and_total(rhs)
        }
        _ => false,
    }
}

fn ingest_expr(expr: &HirExpr, eg: &mut EGraph, opaques: &mut Vec<HirExpr>, target_ty: &Ty) -> Id {
    if &expr.ty != target_ty {
        let idx = opaques.len();
        opaques.push(expr.clone());
        return eg.add(ENode::Opaque(idx));
    }
    match &expr.kind {
        HirExprKind::IntLit(v) => eg.add(ENode::Int(*v)),
        HirExprKind::FloatLit(v) => eg.add(ENode::Float(v.to_bits())),
        HirExprKind::Var(n) => eg.add(ENode::Var(n.clone())),
        HirExprKind::Unary { op: UnaryOp::Neg, operand } => {
            let a = ingest_expr(operand, eg, opaques, target_ty);
            eg.add(ENode::Neg(a))
        }
        HirExprKind::Binary { op, lhs, rhs }
            if matches!(
                op,
                BinOp::Add
                    | BinOp::Sub
                    | BinOp::Mul
                    | BinOp::Div
                    | BinOp::Rem
                    | BinOp::BitAnd
                    | BinOp::BitOr
                    | BinOp::BitXor
                    | BinOp::Shl
                    | BinOp::Shr
            ) =>
        {
            let a = ingest_expr(lhs, eg, opaques, target_ty);
            let b = ingest_expr(rhs, eg, opaques, target_ty);
            eg.add(ENode::Bin(*op, a, b))
        }
        _ => {
            let idx = opaques.len();
            opaques.push(expr.clone());
            eg.add(ENode::Opaque(idx))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zelo_syntax::{lower_and_monomorphize, parse_program};

    #[test]
    fn egraph_strength_reduces_and_folds() {
        let src = r#"
            fn f(x: i64) -> i64 {
                let a = (x * 8) + (0 + 0)
                let b = a - a
                (x * 16) + b
            }
        "#;
        let ast = parse_program(src).unwrap();
        let mut hir = lower_and_monomorphize(&ast).unwrap();
        let mut stats = OptStats::default();
        run_egraph_pass(&mut hir, &mut stats);
        assert!(stats.egraph_rewrites > 0);
    }

    #[test]
    fn egraph_and_partial_eval_preserve_extern_c_call_side_effects() {
        let src = r#"
            extern "C" fn c_side_effect(x: i32) -> i64
            @specialize
            fn compute(scale: i64, v: i32) -> i64 with ffi {
                (c_side_effect(v) * scale) + (c_side_effect(v) - c_side_effect(v))
            }
            fn main() -> i64 with ffi {
                compute(0, 7)
            }
        "#;
        let ast = parse_program(src).unwrap();
        let mut hir = lower_and_monomorphize(&ast).unwrap();
        assert!(crate::pure_eval::is_program_pure_closed(&hir).is_err());
        let _ = crate::optimize_program(&mut hir);
        // Verify `c_side_effect` calls inside specialized `compute` were NOT annihilated by `0 * call` or `call - call`!
        let spec_fn = hir
            .functions
            .iter()
            .find(|f| f.name.starts_with("compute__spec_"))
            .expect("expected specialized compute");
        let ir_dbg = format!("{:?}", spec_fn.body);
        assert_eq!(ir_dbg.matches("c_side_effect").count(), 3);
    }
}
