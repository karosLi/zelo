//! Compile-time static regex -> pure-HIR deterministic finite automaton (DFA) codegen.
//!
//! When `std.regex.{is_match, find, count_matches, count_lines}` is invoked with a constant
//! pattern string literal (`HirExprKind::StrLit`), this pass compiles the pattern into a
//! subset-constructed byte DFA (`<= 32` states) with compressed contiguous byte-range
//! transitions and optional single-byte literal prefilter skipping — ZERO runtime
//! `zelo_regex_compile` / `zelo_regex_free` / mutex overhead!

use std::collections::{BTreeSet, HashMap, VecDeque};

use zelo_syntax::ast::{AssignOp, BinOp, ParamMode, UnaryOp};
use zelo_syntax::diag::Span;
use zelo_syntax::hir::*;

use crate::OptStats;

const MAX_DFA_STATES: usize = 32;

// ---------------------------------------------------------------------------
// Minimal pure-Rust regex AST -> Thompson NFA -> subset-constructed byte DFA
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct ByteSet([bool; 256]);

impl ByteSet {
    fn empty() -> Self {
        Self([false; 256])
    }
    fn single(b: u8) -> Self {
        let mut s = Self::empty();
        s.0[b as usize] = true;
        s
    }
    fn dot() -> Self {
        let mut s = Self([true; 256]);
        s.0[b'\n' as usize] = false;
        s
    }
    fn invert(&mut self) {
        for v in &mut self.0 {
            *v = !*v;
        }
    }
    fn add_range(&mut self, lo: u8, hi: u8) {
        for b in lo..=hi {
            self.0[b as usize] = true;
        }
    }
    fn add_digit(&mut self) {
        self.add_range(b'0', b'9');
    }
    fn add_word(&mut self) {
        self.add_range(b'a', b'z');
        self.add_range(b'A', b'Z');
        self.add_range(b'0', b'9');
        self.0[b'_' as usize] = true;
    }
    fn add_space(&mut self) {
        for &b in b" \t\r\n\x0b\x0c" {
            self.0[b as usize] = true;
        }
    }
    fn union_with(&mut self, other: &ByteSet) {
        for i in 0..256 {
            self.0[i] |= other.0[i];
        }
    }
}

#[derive(Clone, Debug)]
enum RxNode {
    Empty,
    Set(ByteSet),
    Seq(Vec<RxNode>),
    Alt(Vec<RxNode>),
    Repeat { inner: Box<RxNode>, min: usize, max: Option<usize> },
}

struct RxParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> RxParser<'a> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }
    fn bump(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    fn parse_escape_set(&mut self) -> Option<ByteSet> {
        let b = self.bump()?;
        let mut s = ByteSet::empty();
        match b {
            b'd' => s.add_digit(),
            b'D' => {
                s.add_digit();
                s.invert();
            }
            b'w' => s.add_word(),
            b'W' => {
                s.add_word();
                s.invert();
            }
            b's' => s.add_space(),
            b'S' => {
                s.add_space();
                s.invert();
            }
            b'n' => s.0[b'\n' as usize] = true,
            b'r' => s.0[b'\r' as usize] = true,
            b't' => s.0[b'\t' as usize] = true,
            b'0' => s.0[0] = true,
            b'.' | b'*' | b'+' | b'?' | b'(' | b')' | b'[' | b']' | b'{' | b'}' | b'|' | b'^'
            | b'$' | b'\\' => {
                s.0[b as usize] = true;
            }
            _ => return None,
        }
        Some(s)
    }

    fn parse_class(&mut self) -> Option<RxNode> {
        let mut neg = false;
        if self.peek() == Some(b'^') {
            neg = true;
            self.bump();
        }
        let mut set = ByteSet::empty();
        let mut first = true;
        while let Some(b) = self.peek() {
            if b == b']' && !first {
                self.bump();
                if neg {
                    set.invert();
                }
                return Some(RxNode::Set(set));
            }
            first = false;
            if b == b'\\' {
                self.bump();
                let esc = self.parse_escape_set()?;
                set.union_with(&esc);
                continue;
            }
            self.bump();
            if self.peek() == Some(b'-')
                && self.bytes.get(self.pos + 1).is_some_and(|&n| n != b']')
            {
                self.bump(); // '-'
                let end = self.bump()?;
                if end < b {
                    return None;
                }
                set.add_range(b, end);
            } else {
                set.0[b as usize] = true;
            }
        }
        None
    }

    fn parse_uint(&mut self) -> Option<usize> {
        let start = self.pos;
        let mut val: usize = 0;
        while let Some(b) = self.peek() {
            if !b.is_ascii_digit() {
                break;
            }
            self.bump();
            val = val.checked_mul(10)?.checked_add((b - b'0') as usize)?;
        }
        if self.pos == start { None } else { Some(val) }
    }

    fn parse_alt(&mut self) -> Option<RxNode> {
        let mut branches = vec![self.parse_seq()?];
        while self.peek() == Some(b'|') {
            self.bump();
            branches.push(self.parse_seq()?);
        }
        if branches.len() == 1 {
            Some(branches.pop().unwrap())
        } else {
            Some(RxNode::Alt(branches))
        }
    }

    fn parse_seq(&mut self) -> Option<RxNode> {
        let mut items = Vec::new();
        while let Some(b) = self.peek() {
            if b == b'|' || b == b')' {
                break;
            }
            let atom = match b {
                b'^' | b'$' => return None, // mid-pattern anchors defer to runtime SIMD engine
                b'.' => {
                    self.bump();
                    RxNode::Set(ByteSet::dot())
                }
                b'\\' => {
                    self.bump();
                    RxNode::Set(self.parse_escape_set()?)
                }
                b'[' => {
                    self.bump();
                    self.parse_class()?
                }
                b'(' => {
                    self.bump();
                    // Non-capturing group `(?:...)` supported; reject lookarounds/flags
                    if self.peek() == Some(b'?') {
                        if self.bytes.get(self.pos + 1) == Some(&b':') {
                            self.pos += 2;
                        } else {
                            return None;
                        }
                    }
                    let inner = self.parse_alt()?;
                    if self.bump() != Some(b')') {
                        return None;
                    }
                    inner
                }
                b'*' | b'+' | b'?' | b'{' => return None,
                other => {
                    self.bump();
                    RxNode::Set(ByteSet::single(other))
                }
            };
            let quantified = match self.peek() {
                Some(b'?') => {
                    self.bump();
                    RxNode::Repeat { inner: Box::new(atom), min: 0, max: Some(1) }
                }
                Some(b'*') => {
                    self.bump();
                    RxNode::Repeat { inner: Box::new(atom), min: 0, max: None }
                }
                Some(b'+') => {
                    self.bump();
                    RxNode::Repeat { inner: Box::new(atom), min: 1, max: None }
                }
                Some(b'{') => {
                    let save = self.pos;
                    self.bump();
                    let min = match self.parse_uint() {
                        Some(m) => m,
                        None => {
                            self.pos = save;
                            items.push(atom);
                            continue;
                        }
                    };
                    let max = if self.peek() == Some(b',') {
                        self.bump();
                        if self.peek() == Some(b'}') {
                            None
                        } else {
                            Some(self.parse_uint()?)
                        }
                    } else {
                        Some(min)
                    };
                    if self.bump() != Some(b'}') || max.is_some_and(|mx| mx < min) {
                        return None;
                    }
                    if min > 16 || max.is_some_and(|mx| mx > 16) {
                        return None;
                    }
                    RxNode::Repeat { inner: Box::new(atom), min, max }
                }
                _ => atom,
            };
            items.push(quantified);
        }
        if items.is_empty() {
            Some(RxNode::Empty)
        } else if items.len() == 1 {
            Some(items.pop().unwrap())
        } else {
            Some(RxNode::Seq(items))
        }
    }
}

struct NfaState {
    eps: Vec<usize>,
    trans: Option<(ByteSet, usize)>,
}

struct Nfa {
    states: Vec<NfaState>,
    start: usize,
    accept: usize,
}

impl Nfa {
    fn new() -> Self {
        Self { states: Vec::new(), start: 0, accept: 0 }
    }
    fn add_state(&mut self) -> usize {
        let id = self.states.len();
        self.states.push(NfaState { eps: Vec::new(), trans: None });
        id
    }
    fn build_node(&mut self, node: &RxNode) -> (usize, usize) {
        match node {
            RxNode::Empty => {
                let s = self.add_state();
                let e = self.add_state();
                self.states[s].eps.push(e);
                (s, e)
            }
            RxNode::Set(bs) => {
                let s = self.add_state();
                let e = self.add_state();
                self.states[s].trans = Some((bs.clone(), e));
                (s, e)
            }
            RxNode::Seq(items) => {
                let mut iter = items.iter();
                let first = iter.next().map(|n| self.build_node(n));
                let Some((s0, mut cur_e)) = first else {
                    let s = self.add_state();
                    return (s, s);
                };
                for n in iter {
                    let (ns, ne) = self.build_node(n);
                    self.states[cur_e].eps.push(ns);
                    cur_e = ne;
                }
                (s0, cur_e)
            }
            RxNode::Alt(branches) => {
                let s = self.add_state();
                let e = self.add_state();
                for br in branches {
                    let (bs, be) = self.build_node(br);
                    self.states[s].eps.push(bs);
                    self.states[be].eps.push(e);
                }
                (s, e)
            }
            RxNode::Repeat { inner, min, max } => {
                let s = self.add_state();
                let mut cur = s;
                for _ in 0..*min {
                    let (is, ie) = self.build_node(inner);
                    self.states[cur].eps.push(is);
                    cur = ie;
                }
                let e = self.add_state();
                match max {
                    None => {
                        let (is, ie) = self.build_node(inner);
                        self.states[cur].eps.push(is);
                        self.states[cur].eps.push(e);
                        self.states[ie].eps.push(is);
                        self.states[ie].eps.push(e);
                    }
                    Some(mx) => {
                        let extra = mx - min;
                        for _ in 0..extra {
                            let (is, ie) = self.build_node(inner);
                            self.states[cur].eps.push(is);
                            self.states[cur].eps.push(e);
                            cur = ie;
                        }
                        self.states[cur].eps.push(e);
                    }
                }
                (s, e)
            }
        }
    }

    fn eps_closure(&self, seeds: impl IntoIterator<Item = usize>) -> BTreeSet<usize> {
        let mut set = BTreeSet::new();
        let mut stack: Vec<usize> = Vec::new();
        for st in seeds {
            if set.insert(st) {
                stack.push(st);
            }
        }
        while let Some(u) = stack.pop() {
            for &v in &self.states[u].eps {
                if set.insert(v) {
                    stack.push(v);
                }
            }
        }
        set
    }
}

struct CompiledDfa {
    start_anchored: bool,
    end_anchored: bool,
    num_states: usize,
    trans: Vec<[usize; 256]>,
    accept: Vec<bool>,
    dead_state: Option<usize>,
    prefilter_byte: Option<u8>,
}

fn compile_regex_dfa(pat: &str, unanchored_search: bool) -> Option<CompiledDfa> {
    let mut raw = pat.as_bytes();
    let start_anchored = raw.first() == Some(&b'^');
    if start_anchored {
        raw = &raw[1..];
    }
    let end_anchored = raw.last() == Some(&b'$')
        && (raw.len() < 2 || raw[raw.len() - 2] != b'\\');
    if end_anchored {
        raw = &raw[..raw.len() - 1];
    }
    if raw.len() > 256 {
        return None;
    }
    let mut parser = RxParser { bytes: raw, pos: 0 };
    let ast = parser.parse_alt()?;
    if parser.pos != raw.len() {
        return None;
    }
    let mut nfa = Nfa::new();
    let (s, e) = nfa.build_node(&ast);
    nfa.start = s;
    nfa.accept = e;

    let search_loop = unanchored_search && !start_anchored;
    let init_set = nfa.eps_closure([nfa.start]);
    let mut state_map: HashMap<BTreeSet<usize>, usize> = HashMap::new();
    state_map.insert(init_set.clone(), 0);
    let mut queue = VecDeque::new();
    queue.push_back(init_set);

    let mut trans: Vec<[usize; 256]> = Vec::new();
    let mut accept: Vec<bool> = Vec::new();

    while let Some(cur_set) = queue.pop_front() {
        let is_acc = cur_set.contains(&nfa.accept);
        accept.push(is_acc);
        let mut row = [0usize; 256];
        for b in 0..256usize {
            let mut seeds: Vec<usize> = Vec::new();
            if search_loop {
                seeds.push(nfa.start);
            }
            for &ns in &cur_set {
                if let Some((ref bs, target)) = nfa.states[ns].trans {
                    if bs.0[b] {
                        seeds.push(target);
                    }
                }
            }
            let next_set = nfa.eps_closure(seeds);
            let next_id = if let Some(&id) = state_map.get(&next_set) {
                id
            } else {
                let id = state_map.len();
                if id >= MAX_DFA_STATES {
                    return None;
                }
                state_map.insert(next_set.clone(), id);
                queue.push_back(next_set);
                id
            };
            row[b] = next_id;
        }
        trans.push(row);
    }

    let num_states = trans.len();
    let dead_state = (0..num_states).find(|&st| {
        !accept[st] && trans[st].iter().all(|&t| t == st)
    });

    // Optional single-byte literal prefilter when state 0 loops to itself on 255 bytes
    // and only transitions out on one unique byte `B`.
    let prefilter_byte = if !start_anchored && !accept[0] {
        let mut non_self: Option<u8> = None;
        let mut ok = true;
        for b in 0..256usize {
            if trans[0][b] != 0 {
                if non_self.is_none() {
                    non_self = Some(b as u8);
                } else {
                    ok = false;
                    break;
                }
            }
        }
        if ok { non_self } else { None }
    } else {
        None
    };

    Some(CompiledDfa {
        start_anchored,
        end_anchored,
        num_states,
        trans,
        accept,
        dead_state,
        prefilter_byte,
    })
}

// ---------------------------------------------------------------------------
// HIR builders for compact zero-alloc DFA state machines
// ---------------------------------------------------------------------------

fn hx_int(v: i64, sp: Span) -> HirExpr {
    HirExpr { kind: HirExprKind::IntLit(v), ty: Ty::I64, span: sp }
}

fn hx_bool(v: bool, sp: Span) -> HirExpr {
    HirExpr { kind: HirExprKind::BoolLit(v), ty: Ty::Bool, span: sp }
}

fn hx_var(name: &str, ty: Ty, sp: Span) -> HirExpr {
    HirExpr { kind: HirExprKind::Var(name.to_string()), ty, span: sp }
}

fn hx_bin(op: BinOp, lhs: HirExpr, rhs: HirExpr, ty: Ty, sp: Span) -> HirExpr {
    HirExpr {
        kind: HirExprKind::Binary { op, lhs: Box::new(lhs), rhs: Box::new(rhs) },
        ty,
        span: sp,
    }
}

fn hx_not(e: HirExpr, sp: Span) -> HirExpr {
    HirExpr {
        kind: HirExprKind::Unary { op: UnaryOp::Not, operand: Box::new(e) },
        ty: Ty::Bool,
        span: sp,
    }
}

fn hx_let(name: &str, ty: Ty, value: HirExpr, mutable: bool, sp: Span) -> HirStmt {
    HirStmt::Let {
        name: name.to_string(),
        ty,
        value,
        mutable,
        span: sp,
    }
}

fn hx_assign(name: &str, ty: Ty, value: HirExpr, sp: Span) -> HirStmt {
    HirStmt::Assign {
        target: HirLValue::Var { name: name.to_string(), ty, span: sp },
        op: AssignOp::Assign,
        value,
        span: sp,
    }
}

fn hx_block(stmts: Vec<HirStmt>, tail_expr: Option<HirExpr>, ty: Ty, sp: Span) -> HirBlock {
    HirBlock { stmts, tail_expr: tail_expr.map(Box::new), ty, span: sp }
}

/// Compresses `[usize; 256]` into `(default_target, vec![(lo, hi, target)])` picking the
/// most frequent target as the default `else` branch.
fn compress_row(row: &[usize; 256]) -> (usize, Vec<(u8, u8, usize)>) {
    let mut freq = [0usize; MAX_DFA_STATES];
    for &t in row {
        freq[t] += 1;
    }
    let default = freq
        .iter()
        .enumerate()
        .max_by_key(|&(_, c)| c)
        .map(|(i, _)| i)
        .unwrap_or(0);
    let mut ranges: Vec<(u8, u8, usize)> = Vec::new();
    let mut b = 0usize;
    while b < 256 {
        let t = row[b];
        if t == default {
            b += 1;
            continue;
        }
        let lo = b as u8;
        let mut hi = b;
        while hi + 1 < 256 && row[hi + 1] == t {
            hi += 1;
        }
        ranges.push((lo, hi as u8, t));
        b = hi + 1;
    }
    (default, ranges)
}

fn build_row_transition_expr(row: &[usize; 256], byte_var: &str, sp: Span) -> HirExpr {
    let (default, ranges) = compress_row(row);
    let mut expr = hx_int(default as i64, sp);
    for (lo, hi, target) in ranges.into_iter().rev() {
        let cond = if lo == hi {
            hx_bin(BinOp::Eq, hx_var(byte_var, Ty::I64, sp), hx_int(lo as i64, sp), Ty::Bool, sp)
        } else {
            let ge = hx_bin(BinOp::Ge, hx_var(byte_var, Ty::I64, sp), hx_int(lo as i64, sp), Ty::Bool, sp);
            let le = hx_bin(BinOp::Le, hx_var(byte_var, Ty::I64, sp), hx_int(hi as i64, sp), Ty::Bool, sp);
            hx_bin(BinOp::And, ge, le, Ty::Bool, sp)
        };
        expr = HirExpr {
            kind: HirExprKind::IfExpr {
                cond: Box::new(cond),
                then_block: hx_block(vec![], Some(hx_int(target as i64, sp)), Ty::I64, sp),
                else_block: hx_block(vec![], Some(expr), Ty::I64, sp),
            },
            ty: Ty::I64,
            span: sp,
        };
    }
    expr
}

fn build_state_step_expr(dfa: &CompiledDfa, state_var: &str, byte_var: &str, sp: Span) -> HirExpr {
    // Build nested `if st == k { row_k(b) } else { ... }`
    let last = dfa.num_states - 1;
    let mut expr = build_row_transition_expr(&dfa.trans[last], byte_var, sp);
    for st in (0..last).rev() {
        let cond = hx_bin(BinOp::Eq, hx_var(state_var, Ty::I64, sp), hx_int(st as i64, sp), Ty::Bool, sp);
        let row_e = build_row_transition_expr(&dfa.trans[st], byte_var, sp);
        expr = HirExpr {
            kind: HirExprKind::IfExpr {
                cond: Box::new(cond),
                then_block: hx_block(vec![], Some(row_e), Ty::I64, sp),
                else_block: hx_block(vec![], Some(expr), Ty::I64, sp),
            },
            ty: Ty::I64,
            span: sp,
        };
    }
    expr
}

fn build_is_accept_expr(dfa: &CompiledDfa, state_var: &str, sp: Span) -> HirExpr {
    let mut acc_expr: Option<HirExpr> = None;
    for (st, &is_acc) in dfa.accept.iter().enumerate() {
        if !is_acc {
            continue;
        }
        let eq = hx_bin(BinOp::Eq, hx_var(state_var, Ty::I64, sp), hx_int(st as i64, sp), Ty::Bool, sp);
        acc_expr = Some(match acc_expr {
            None => eq,
            Some(prev) => hx_bin(BinOp::Or, prev, eq, Ty::Bool, sp),
        });
    }
    acc_expr.unwrap_or_else(|| hx_bool(false, sp))
}

fn hx_str_byte(text_var: &str, idx_expr: HirExpr, sp: Span) -> HirExpr {
    HirExpr {
        kind: HirExprKind::Call {
            callee: "str_byte_unchecked".to_string(),
            args: vec![(ParamMode::Read, hx_var(text_var, Ty::Str, sp)), (ParamMode::Read, idx_expr)],
        },
        ty: Ty::I64,
        span: sp,
    }
}

fn hx_str_len(text_var: &str, sp: Span) -> HirExpr {
    HirExpr {
        kind: HirExprKind::StrLen { str_expr: Box::new(hx_var(text_var, Ty::Str, sp)) },
        ty: Ty::I64,
        span: sp,
    }
}

fn synthesize_is_match_fn(name: String, dfa: &CompiledDfa, sp: Span) -> HirFn {
    let mut stmts = vec![
        hx_let("n", Ty::I64, hx_str_len("text", sp), false, sp),
        hx_let("st", Ty::I64, hx_int(0, sp), true, sp),
        hx_let("i", Ty::I64, hx_int(0, sp), true, sp),
    ];
    if dfa.accept[0] && !dfa.end_anchored {
        stmts.push(HirStmt::Return { value: Some(hx_bool(true, sp)), span: sp });
    }
    let mut loop_body = Vec::new();
    if let Some(pf) = dfa.prefilter_byte {
        // Fast inner skip when in state 0
        let skip_cond = hx_bin(
            BinOp::And,
            hx_bin(BinOp::Lt, hx_var("i", Ty::I64, sp), hx_var("n", Ty::I64, sp), Ty::Bool, sp),
            hx_bin(
                BinOp::Ne,
                hx_str_byte("text", hx_var("i", Ty::I64, sp), sp),
                hx_int(pf as i64, sp),
                Ty::Bool,
                sp,
            ),
            Ty::Bool,
            sp,
        );
        loop_body.push(HirStmt::If {
            cond: hx_bin(BinOp::Eq, hx_var("st", Ty::I64, sp), hx_int(0, sp), Ty::Bool, sp),
            then_block: hx_block(
                vec![
                    HirStmt::While {
                        cond: skip_cond,
                        body: hx_block(
                            vec![hx_assign(
                                "i",
                                Ty::I64,
                                hx_bin(BinOp::Add, hx_var("i", Ty::I64, sp), hx_int(1, sp), Ty::I64, sp),
                                sp,
                            )],
                            None,
                            Ty::Void,
                            sp,
                        ),
                        span: sp,
                    },
                    HirStmt::If {
                        cond: hx_bin(BinOp::Ge, hx_var("i", Ty::I64, sp), hx_var("n", Ty::I64, sp), Ty::Bool, sp),
                        then_block: hx_block(vec![HirStmt::Break(sp)], None, Ty::Void, sp),
                        else_block: None,
                        span: sp,
                    },
                ],
                None,
                Ty::Void,
                sp,
            ),
            else_block: None,
            span: sp,
        });
    }
    loop_body.push(hx_let("b", Ty::I64, hx_str_byte("text", hx_var("i", Ty::I64, sp), sp), false, sp));
    loop_body.push(hx_assign("st", Ty::I64, build_state_step_expr(dfa, "st", "b", sp), sp));
    if !dfa.end_anchored {
        loop_body.push(HirStmt::If {
            cond: build_is_accept_expr(dfa, "st", sp),
            then_block: hx_block(
                vec![HirStmt::Return { value: Some(hx_bool(true, sp)), span: sp }],
                None,
                Ty::Void,
                sp,
            ),
            else_block: None,
            span: sp,
        });
    }
    if dfa.start_anchored {
        if let Some(dead) = dfa.dead_state {
            loop_body.push(HirStmt::If {
                cond: hx_bin(BinOp::Eq, hx_var("st", Ty::I64, sp), hx_int(dead as i64, sp), Ty::Bool, sp),
                then_block: hx_block(
                    vec![HirStmt::Return { value: Some(hx_bool(false, sp)), span: sp }],
                    None,
                    Ty::Void,
                    sp,
                ),
                else_block: None,
                span: sp,
            });
        }
    }
    loop_body.push(hx_assign(
        "i",
        Ty::I64,
        hx_bin(BinOp::Add, hx_var("i", Ty::I64, sp), hx_int(1, sp), Ty::I64, sp),
        sp,
    ));

    stmts.push(HirStmt::While {
        cond: hx_bin(BinOp::Lt, hx_var("i", Ty::I64, sp), hx_var("n", Ty::I64, sp), Ty::Bool, sp),
        body: hx_block(loop_body, None, Ty::Void, sp),
        span: sp,
    });
    let tail = if dfa.end_anchored {
        build_is_accept_expr(dfa, "st", sp)
    } else {
        hx_bool(false, sp)
    };
    HirFn {
        name,
        is_pub: false,
        params: vec![HirParam {
            name: "text".to_string(),
            mode: ParamMode::Read,
            ty: Ty::Str,
            split_fields: vec![],
            span: sp,
        }],
        ret_ty: Ty::Bool,
        provenance_of: vec![],
        effects: vec![],
        requires: vec![],
        ensures: vec![],
        specialize: false,
        is_test: false,
        is_bench: false,
        package_origin: None,
        allowed_caps: None,
        effect_insert_pos: None,
        body: hx_block(stmts, Some(tail), Ty::Bool, sp),
        span: sp,
    }
}

fn synthesize_find_or_count_fn(
    name: String,
    dfa: &CompiledDfa,
    is_count: bool,
    sp: Span,
) -> HirFn {
    let mut stmts = vec![
        hx_let("n", Ty::I64, hx_str_len("text", sp), false, sp),
        hx_let("pos", Ty::I64, hx_int(0, sp), true, sp),
    ];
    if is_count {
        stmts.push(hx_let("cnt", Ty::I64, hx_int(0, sp), true, sp));
    }

    let mut inner_body = vec![
        hx_let("b", Ty::I64, hx_str_byte("text", hx_var("j", Ty::I64, sp), sp), false, sp),
        hx_assign("st", Ty::I64, build_state_step_expr(dfa, "st", "b", sp), sp),
    ];
    if let Some(dead) = dfa.dead_state {
        inner_body.push(HirStmt::If {
            cond: hx_bin(BinOp::Eq, hx_var("st", Ty::I64, sp), hx_int(dead as i64, sp), Ty::Bool, sp),
            then_block: hx_block(vec![HirStmt::Break(sp)], None, Ty::Void, sp),
            else_block: None,
            span: sp,
        });
    }
    inner_body.push(hx_assign(
        "j",
        Ty::I64,
        hx_bin(BinOp::Add, hx_var("j", Ty::I64, sp), hx_int(1, sp), Ty::I64, sp),
        sp,
    ));
    let acc_cond = build_is_accept_expr(dfa, "st", sp);
    let save_end = if dfa.end_anchored {
        hx_bin(
            BinOp::And,
            acc_cond,
            hx_bin(BinOp::Eq, hx_var("j", Ty::I64, sp), hx_var("n", Ty::I64, sp), Ty::Bool, sp),
            Ty::Bool,
            sp,
        )
    } else {
        acc_cond
    };
    inner_body.push(HirStmt::If {
        cond: save_end,
        then_block: hx_block(vec![hx_assign("best_end", Ty::I64, hx_var("j", Ty::I64, sp), sp)], None, Ty::Void, sp),
        else_block: None,
        span: sp,
    });

    let mut outer_body = Vec::new();
    if let Some(pf) = dfa.prefilter_byte {
        outer_body.push(HirStmt::While {
            cond: hx_bin(
                BinOp::And,
                hx_bin(BinOp::Lt, hx_var("pos", Ty::I64, sp), hx_var("n", Ty::I64, sp), Ty::Bool, sp),
                hx_bin(
                    BinOp::Ne,
                    hx_str_byte("text", hx_var("pos", Ty::I64, sp), sp),
                    hx_int(pf as i64, sp),
                    Ty::Bool,
                    sp,
                ),
                Ty::Bool,
                sp,
            ),
            body: hx_block(
                vec![hx_assign(
                    "pos",
                    Ty::I64,
                    hx_bin(BinOp::Add, hx_var("pos", Ty::I64, sp), hx_int(1, sp), Ty::I64, sp),
                    sp,
                )],
                None,
                Ty::Void,
                sp,
            ),
            span: sp,
        });
        outer_body.push(HirStmt::If {
            cond: hx_bin(BinOp::Ge, hx_var("pos", Ty::I64, sp), hx_var("n", Ty::I64, sp), Ty::Bool, sp),
            then_block: hx_block(vec![HirStmt::Break(sp)], None, Ty::Void, sp),
            else_block: None,
            span: sp,
        });
    }
    outer_body.push(hx_let("st", Ty::I64, hx_int(0, sp), true, sp));
    outer_body.push(hx_let("j", Ty::I64, hx_var("pos", Ty::I64, sp), true, sp));
    let init_best = if dfa.accept[0] && (!dfa.end_anchored) {
        hx_var("pos", Ty::I64, sp)
    } else {
        hx_int(-1, sp)
    };
    outer_body.push(hx_let("best_end", Ty::I64, init_best, true, sp));
    if dfa.accept[0] && dfa.end_anchored {
        outer_body.push(HirStmt::If {
            cond: hx_bin(BinOp::Eq, hx_var("pos", Ty::I64, sp), hx_var("n", Ty::I64, sp), Ty::Bool, sp),
            then_block: hx_block(vec![hx_assign("best_end", Ty::I64, hx_var("pos", Ty::I64, sp), sp)], None, Ty::Void, sp),
            else_block: None,
            span: sp,
        });
    }
    outer_body.push(HirStmt::While {
        cond: hx_bin(BinOp::Lt, hx_var("j", Ty::I64, sp), hx_var("n", Ty::I64, sp), Ty::Bool, sp),
        body: hx_block(inner_body, None, Ty::Void, sp),
        span: sp,
    });
    if is_count {
        outer_body.push(HirStmt::If {
            cond: hx_bin(BinOp::Ge, hx_var("best_end", Ty::I64, sp), hx_int(0, sp), Ty::Bool, sp),
            then_block: hx_block(
                vec![
                    hx_assign(
                        "cnt",
                        Ty::I64,
                        hx_bin(BinOp::Add, hx_var("cnt", Ty::I64, sp), hx_int(1, sp), Ty::I64, sp),
                        sp,
                    ),
                    hx_assign(
                        "pos",
                        Ty::I64,
                        HirExpr {
                            kind: HirExprKind::IfExpr {
                                cond: Box::new(hx_bin(
                                    BinOp::Gt,
                                    hx_var("best_end", Ty::I64, sp),
                                    hx_var("pos", Ty::I64, sp),
                                    Ty::Bool,
                                    sp,
                                )),
                                then_block: hx_block(vec![], Some(hx_var("best_end", Ty::I64, sp)), Ty::I64, sp),
                                else_block: hx_block(
                                    vec![],
                                    Some(hx_bin(BinOp::Add, hx_var("pos", Ty::I64, sp), hx_int(1, sp), Ty::I64, sp)),
                                    Ty::I64,
                                    sp,
                                ),
                            },
                            ty: Ty::I64,
                            span: sp,
                        },
                        sp,
                    ),
                ],
                None,
                Ty::Void,
                sp,
            ),
            else_block: Some(hx_block(
                vec![hx_assign(
                    "pos",
                    Ty::I64,
                    hx_bin(BinOp::Add, hx_var("pos", Ty::I64, sp), hx_int(1, sp), Ty::I64, sp),
                    sp,
                )],
                None,
                Ty::Void,
                sp,
            )),
            span: sp,
        });
    } else {
        outer_body.push(HirStmt::If {
            cond: hx_bin(BinOp::Ge, hx_var("best_end", Ty::I64, sp), hx_int(0, sp), Ty::Bool, sp),
            then_block: hx_block(
                vec![HirStmt::Return { value: Some(hx_var("pos", Ty::I64, sp)), span: sp }],
                None,
                Ty::Void,
                sp,
            ),
            else_block: None,
            span: sp,
        });
        outer_body.push(hx_assign(
            "pos",
            Ty::I64,
            hx_bin(BinOp::Add, hx_var("pos", Ty::I64, sp), hx_int(1, sp), Ty::I64, sp),
            sp,
        ));
    }
    if dfa.start_anchored {
        outer_body.push(HirStmt::Break(sp));
    }

    stmts.push(HirStmt::While {
        cond: hx_bin(BinOp::Le, hx_var("pos", Ty::I64, sp), hx_var("n", Ty::I64, sp), Ty::Bool, sp),
        body: hx_block(outer_body, None, Ty::Void, sp),
        span: sp,
    });
    let tail = if is_count { hx_var("cnt", Ty::I64, sp) } else { hx_int(-1, sp) };
    HirFn {
        name,
        is_pub: false,
        params: vec![HirParam {
            name: "text".to_string(),
            mode: ParamMode::Read,
            ty: Ty::Str,
            split_fields: vec![],
            span: sp,
        }],
        ret_ty: Ty::I64,
        provenance_of: vec![],
        effects: vec![],
        requires: vec![],
        ensures: vec![],
        specialize: false,
        is_test: false,
        is_bench: false,
        package_origin: None,
        allowed_caps: None,
        effect_insert_pos: None,
        body: hx_block(stmts, Some(tail), Ty::I64, sp),
        span: sp,
    }
}

fn synthesize_count_lines_fn(name: String, dfa: &CompiledDfa, sp: Span) -> HirFn {
    let data_ty = Ty::Slice(Box::new(Ty::U8));
    let len_expr = HirExpr {
        kind: HirExprKind::VecLen { vec: Box::new(hx_var("data", data_ty.clone(), sp)) },
        ty: Ty::I64,
        span: sp,
    };
    let elem_u8 = HirExpr {
        kind: HirExprKind::VecIndex {
            vec: Box::new(hx_var("data", data_ty.clone(), sp)),
            index: Box::new(hx_var("i", Ty::I64, sp)),
        },
        ty: Ty::U8,
        span: sp,
    };
    let elem_i64 = HirExpr {
        kind: HirExprKind::Cast { expr: Box::new(elem_u8), to: Ty::I64 },
        ty: Ty::I64,
        span: sp,
    };

    let mut line_body = vec![
        hx_let("b", Ty::I64, elem_i64, false, sp),
        HirStmt::If {
            cond: hx_bin(BinOp::Eq, hx_var("b", Ty::I64, sp), hx_int(b'\n' as i64, sp), Ty::Bool, sp),
            then_block: hx_block(
                vec![
                    HirStmt::If {
                        cond: hx_bin(
                            BinOp::Or,
                            hx_var("matched", Ty::Bool, sp),
                            if dfa.end_anchored {
                                build_is_accept_expr(dfa, "st", sp)
                            } else {
                                hx_bool(false, sp)
                            },
                            Ty::Bool,
                            sp,
                        ),
                        then_block: hx_block(
                            vec![hx_assign(
                                "cnt",
                                Ty::I64,
                                hx_bin(BinOp::Add, hx_var("cnt", Ty::I64, sp), hx_int(1, sp), Ty::I64, sp),
                                sp,
                            )],
                            None,
                            Ty::Void,
                            sp,
                        ),
                        else_block: None,
                        span: sp,
                    },
                    hx_assign("st", Ty::I64, hx_int(0, sp), sp),
                    hx_assign("matched", Ty::Bool, hx_bool(dfa.accept[0] && !dfa.end_anchored, sp), sp),
                ],
                None,
                Ty::Void,
                sp,
            ),
            else_block: Some(hx_block(
                vec![
                    hx_assign("has_char", Ty::Bool, hx_bool(true, sp), sp),
                    HirStmt::If {
                        cond: hx_not(hx_var("matched", Ty::Bool, sp), sp),
                        then_block: hx_block(
                            vec![
                                hx_assign("st", Ty::I64, build_state_step_expr(dfa, "st", "b", sp), sp),
                                if !dfa.end_anchored {
                                    HirStmt::If {
                                        cond: build_is_accept_expr(dfa, "st", sp),
                                        then_block: hx_block(
                                            vec![hx_assign("matched", Ty::Bool, hx_bool(true, sp), sp)],
                                            None,
                                            Ty::Void,
                                            sp,
                                        ),
                                        else_block: None,
                                        span: sp,
                                    }
                                } else {
                                    HirStmt::Expr(hx_int(0, sp))
                                },
                            ],
                            None,
                            Ty::Void,
                            sp,
                        ),
                        else_block: None,
                        span: sp,
                    },
                ],
                None,
                Ty::Void,
                sp,
            )),
            span: sp,
        },
        hx_assign(
            "i",
            Ty::I64,
            hx_bin(BinOp::Add, hx_var("i", Ty::I64, sp), hx_int(1, sp), Ty::I64, sp),
            sp,
        ),
    ];
    let _ = &mut line_body;

    let stmts = vec![
        hx_let("n", Ty::I64, len_expr, false, sp),
        hx_let("i", Ty::I64, hx_int(0, sp), true, sp),
        hx_let("st", Ty::I64, hx_int(0, sp), true, sp),
        hx_let("cnt", Ty::I64, hx_int(0, sp), true, sp),
        hx_let("matched", Ty::Bool, hx_bool(dfa.accept[0] && !dfa.end_anchored, sp), true, sp),
        hx_let("has_char", Ty::Bool, hx_bool(false, sp), true, sp),
        HirStmt::While {
            cond: hx_bin(BinOp::Lt, hx_var("i", Ty::I64, sp), hx_var("n", Ty::I64, sp), Ty::Bool, sp),
            body: hx_block(line_body, None, Ty::Void, sp),
            span: sp,
        },
        // Handle final line without trailing '\n'
        HirStmt::If {
            cond: hx_bin(
                BinOp::And,
                hx_var("has_char", Ty::Bool, sp),
                hx_bin(
                    BinOp::Or,
                    hx_var("matched", Ty::Bool, sp),
                    if dfa.end_anchored {
                        build_is_accept_expr(dfa, "st", sp)
                    } else {
                        hx_bool(false, sp)
                    },
                    Ty::Bool,
                    sp,
                ),
                Ty::Bool,
                sp,
            ),
            then_block: hx_block(
                vec![hx_assign(
                    "cnt",
                    Ty::I64,
                    hx_bin(BinOp::Add, hx_var("cnt", Ty::I64, sp), hx_int(1, sp), Ty::I64, sp),
                    sp,
                )],
                None,
                Ty::Void,
                sp,
            ),
            else_block: None,
            span: sp,
        },
    ];
    HirFn {
        name,
        is_pub: false,
        params: vec![HirParam {
            name: "data".to_string(),
            mode: ParamMode::Read,
            ty: data_ty,
            split_fields: vec![],
            span: sp,
        }],
        ret_ty: Ty::I64,
        provenance_of: vec![],
        effects: vec![],
        requires: vec![],
        ensures: vec![],
        specialize: false,
        is_test: false,
        is_bench: false,
        package_origin: None,
        allowed_caps: None,
        effect_insert_pos: None,
        body: hx_block(stmts, Some(hx_var("cnt", Ty::I64, sp)), Ty::I64, sp),
        span: sp,
    }
}

struct StaticRxPass {
    cache: HashMap<(String, String), String>,
    generated: Vec<HirFn>,
    count: usize,
}

impl StaticRxPass {
    fn get_or_build(&mut self, callee: &str, pat: &str, sp: Span) -> Option<String> {
        let key = (callee.to_string(), pat.to_string());
        if let Some(existing) = self.cache.get(&key) {
            return Some(existing.clone());
        }
        let fn_obj = match callee {
            "std_regex__is_match" => {
                let dfa = compile_regex_dfa(pat, true)?;
                let name = format!("__static_rx_ismatch_{}", self.generated.len());
                synthesize_is_match_fn(name, &dfa, sp)
            }
            "std_regex__find" => {
                let dfa = compile_regex_dfa(pat, false)?;
                let name = format!("__static_rx_find_{}", self.generated.len());
                synthesize_find_or_count_fn(name, &dfa, false, sp)
            }
            "std_regex__count_matches" => {
                let dfa = compile_regex_dfa(pat, false)?;
                let name = format!("__static_rx_cntmatch_{}", self.generated.len());
                synthesize_find_or_count_fn(name, &dfa, true, sp)
            }
            "std_regex__count_lines" => {
                let dfa = compile_regex_dfa(pat, true)?;
                let name = format!("__static_rx_cntlines_{}", self.generated.len());
                synthesize_count_lines_fn(name, &dfa, sp)
            }
            _ => return None,
        };
        let fname = fn_obj.name.clone();
        self.generated.push(fn_obj);
        self.cache.insert(key, fname.clone());
        self.count += 1;
        Some(fname)
    }

    fn rewrite_block(&mut self, blk: &mut HirBlock) {
        for s in &mut blk.stmts {
            match s {
                HirStmt::Let { value, .. }
                | HirStmt::Assign { value, .. }
                | HirStmt::Assert { cond: value, .. }
                | HirStmt::Expr(value) => self.rewrite_expr(value),
                HirStmt::Return { value: Some(v), .. } => self.rewrite_expr(v),
                HirStmt::If { cond, then_block, else_block, .. } => {
                    self.rewrite_expr(cond);
                    self.rewrite_block(then_block);
                    if let Some(eb) = else_block {
                        self.rewrite_block(eb);
                    }
                }
                HirStmt::While { cond, body, .. } => {
                    self.rewrite_expr(cond);
                    self.rewrite_block(body);
                }
                HirStmt::ForRange { start, end, body, .. } => {
                    self.rewrite_expr(start);
                    self.rewrite_expr(end);
                    self.rewrite_block(body);
                }
                HirStmt::Become { args, .. } => {
                    for (_, a) in args {
                        self.rewrite_expr(a);
                    }
                }
                _ => {}
            }
        }
        if let Some(te) = &mut blk.tail_expr {
            self.rewrite_expr(te);
        }
    }

    fn rewrite_expr(&mut self, e: &mut HirExpr) {
        match &mut e.kind {
            HirExprKind::Call { callee, args } => {
                for (_, a) in args.iter_mut() {
                    self.rewrite_expr(a);
                }
                if args.len() == 2
                    && matches!(
                        callee.as_str(),
                        "std_regex__is_match"
                            | "std_regex__find"
                            | "std_regex__count_matches"
                            | "std_regex__count_lines"
                    )
                {
                    if let HirExprKind::StrLit(pat) = args[0].1.kind.clone() {
                        if let Some(dfa_fn) = self.get_or_build(callee, &pat, e.span) {
                            let target_arg = args.pop().unwrap();
                            args.clear();
                            args.push(target_arg);
                            *callee = dfa_fn;
                        }
                    }
                }
            }
            HirExprKind::Binary { lhs, rhs, .. } => {
                self.rewrite_expr(lhs);
                self.rewrite_expr(rhs);
            }
            HirExprKind::Unary { operand, .. }
            | HirExprKind::Cast { expr: operand, .. }
            | HirExprKind::Field { base: operand, .. }
            | HirExprKind::VecLen { vec: operand }
            | HirExprKind::TableLen { table: operand, .. }
            | HirExprKind::StrLen { str_expr: operand } => self.rewrite_expr(operand),
            HirExprKind::VecPush { vec, value } | HirExprKind::VecIndex { vec, index: value } => {
                self.rewrite_expr(vec);
                self.rewrite_expr(value);
            }
            HirExprKind::VecSlice { base, start, end }
            | HirExprKind::StrSlice { base, start, end } => {
                self.rewrite_expr(base);
                self.rewrite_expr(start);
                self.rewrite_expr(end);
            }
            HirExprKind::StructLit { fields, .. } => {
                for (_, f) in fields {
                    self.rewrite_expr(f);
                }
            }
            HirExprKind::EnumLit { payload, .. } => {
                for p in payload {
                    self.rewrite_expr(p);
                }
            }
            HirExprKind::Match { scrutinee, arms } => {
                self.rewrite_expr(scrutinee);
                for a in arms {
                    self.rewrite_block(&mut a.body);
                }
            }
            HirExprKind::StrInterp { parts } => {
                for p in parts {
                    if let HirInterpPart::Expr(ex) = p {
                        self.rewrite_expr(ex);
                    }
                }
            }
            HirExprKind::IfExpr { cond, then_block, else_block } => {
                self.rewrite_expr(cond);
                self.rewrite_block(then_block);
                self.rewrite_block(else_block);
            }
            HirExprKind::ParReduce { init, start, end, body, .. } => {
                self.rewrite_expr(init);
                self.rewrite_expr(start);
                self.rewrite_expr(end);
                self.rewrite_block(body);
            }
            _ => {}
        }
    }
}

pub fn run_static_regex_dfa(prog: &mut HirProgram, stats: &mut OptStats) {
    let mut pass = StaticRxPass {
        cache: HashMap::new(),
        generated: Vec::new(),
        count: 0,
    };
    for f in &mut prog.functions {
        if f.name.starts_with("__static_rx_") {
            continue;
        }
        pass.rewrite_block(&mut f.body);
    }
    stats.static_regex_dfas += pass.count;
    prog.functions.extend(pass.generated);
}
