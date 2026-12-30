use std::collections::HashMap;

use zelo_syntax::ast::{AssignOp, BinOp, ReduceOp, UnaryOp};
use zelo_syntax::hir::*;

#[derive(Debug, Clone)]
pub struct SupercompileResult {
    pub stdout: Vec<u8>,
    pub exit_code: i64,
}

#[derive(Debug, Clone)]
enum Val {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    Void,
    Struct(Vec<Val>),
    Enum(usize, Vec<Val>),
    Vec(Vec<Val>),
    Table(Vec<Vec<Val>>),
}

impl Val {
    fn as_i64(&self) -> i64 {
        match self {
            Val::Int(v) => *v,
            Val::Float(f) => *f as i64,
            Val::Bool(b) => if *b { 1 } else { 0 },
            _ => 0,
        }
    }

    fn as_f64(&self) -> f64 {
        match self {
            Val::Float(f) => *f,
            Val::Int(v) => *v as f64,
            _ => 0.0,
        }
    }

    fn as_bool(&self) -> bool {
        match self {
            Val::Bool(b) => *b,
            Val::Int(v) => *v != 0,
            _ => false,
        }
    }
}

enum Flow {
    Next,
    Return(Val),
    Break,
    Continue,
    TailCall(String, Vec<Val>),
}

/// Checks whether the program is effect-verified pure & closed (zero external inputs:
/// no `clock`, `env`, `fs`, `net`, `rand` effects — pure computation + optional `io` stdout only).
pub fn is_program_pure_closed(prog: &HirProgram) -> Result<(), String> {
    if !prog.extern_fns.is_empty() {
        return Err("program declares impure `extern \"C\"` FFI functions".into());
    }
    for f in &prog.functions {
        for eff in &f.effects {
            match eff.as_str() {
                "io" | "io.Stdout" | "io.Write" => {}
                other => {
                    return Err(format!(
                        "function `{}` requires impure capability `{}`",
                        f.name, other
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Evaluates a verified pure closed program in-process (zero LLVM subprocess!)
/// with a strict step budget to guarantee termination.
pub fn eval_pure_closed(prog: &HirProgram, max_steps: usize) -> Result<SupercompileResult, String> {
    is_program_pure_closed(prog)?;
    let fn_map: HashMap<String, &HirFn> = prog.functions.iter().map(|f| (f.name.clone(), f)).collect();
    let table_map: HashMap<String, &HirTable> = prog.tables.iter().map(|t| (t.name.clone(), t)).collect();
    let struct_map: HashMap<String, &HirStruct> = prog.structs.iter().map(|s| (s.name.clone(), s)).collect();

    let mut evaluator = Evaluator {
        fn_map,
        table_map,
        struct_map,
        consts: HashMap::new(),
        stdout: Vec::new(),
        steps: 0,
        max_steps,
    };

    for c in &prog.consts {
        let mut empty = HashMap::new();
        let v = evaluator.eval_expr(&c.value, &mut empty)?;
        evaluator.consts.insert(c.name.clone(), v);
    }

    let ret = evaluator.call_fn("main", Vec::new())?;
    Ok(SupercompileResult {
        stdout: evaluator.stdout,
        exit_code: ret.as_i64(),
    })
}

struct Evaluator<'a> {
    fn_map: HashMap<String, &'a HirFn>,
    table_map: HashMap<String, &'a HirTable>,
    struct_map: HashMap<String, &'a HirStruct>,
    consts: HashMap<String, Val>,
    stdout: Vec<u8>,
    steps: usize,
    max_steps: usize,
}

impl<'a> Evaluator<'a> {
    fn tick(&mut self) -> Result<(), String> {
        self.steps += 1;
        if self.steps > self.max_steps {
            Err("pure evaluation step budget exceeded; falling back to native codegen".into())
        } else {
            Ok(())
        }
    }

    fn call_fn(&mut self, initial_name: &str, mut args: Vec<Val>) -> Result<Val, String> {
        let mut name = initial_name.to_string();
        loop {
            self.tick()?;
            let func = *self
                .fn_map
                .get(&name)
                .ok_or_else(|| format!("unknown function `{}`", name))?;
            let mut env = self.consts.clone();
            for (p, v) in func.params.iter().zip(args.into_iter()) {
                env.insert(p.name.clone(), v);
            }
            match self.eval_block(&func.body, &mut env)? {
                (Flow::Return(v), _) => return Ok(v),
                (Flow::TailCall(next_fn, next_args), _) => {
                    name = next_fn;
                    args = next_args;
                }
                (_, val) => return Ok(val),
            }
        }
    }

    fn eval_block(&mut self, blk: &HirBlock, env: &mut HashMap<String, Val>) -> Result<(Flow, Val), String> {
        for stmt in &blk.stmts {
            self.tick()?;
            match stmt {
                HirStmt::Let { name, value, .. } => {
                    let v = self.eval_expr(value, env)?;
                    env.insert(name.clone(), v);
                }
                HirStmt::Assign { target, op, value, .. } => {
                    let rhs = self.eval_expr(value, env)?;
                    self.assign_lvalue(target, *op, rhs, env)?;
                }
                HirStmt::If { cond, then_block, else_block, .. } => {
                    if self.eval_expr(cond, env)?.as_bool() {
                        let (fl, v) = self.eval_block(then_block, env)?;
                        if !matches!(fl, Flow::Next) {
                            return Ok((fl, v));
                        }
                    } else if let Some(eb) = else_block {
                        let (fl, v) = self.eval_block(eb, env)?;
                        if !matches!(fl, Flow::Next) {
                            return Ok((fl, v));
                        }
                    }
                }
                HirStmt::While { cond, body, .. } => {
                    while self.eval_expr(cond, env)?.as_bool() {
                        let (fl, v) = self.eval_block(body, env)?;
                        match fl {
                            Flow::Next | Flow::Continue => {}
                            Flow::Break => break,
                            other => return Ok((other, v)),
                        }
                    }
                }
                HirStmt::ForRange { var, start, end, inclusive, body, .. } => {
                    let lo = self.eval_expr(start, env)?.as_i64();
                    let hi = self.eval_expr(end, env)?.as_i64();
                    let upper = if *inclusive { hi + 1 } else { hi };
                    for idx in lo..upper {
                        env.insert(var.clone(), Val::Int(idx));
                        let (fl, v) = self.eval_block(body, env)?;
                        match fl {
                            Flow::Next | Flow::Continue => {}
                            Flow::Break => break,
                            other => return Ok((other, v)),
                        }
                    }
                }
                HirStmt::GpuFor2D { row_var, col_var, r_start, r_end, c_start, c_end, body, .. } => {
                    let r0 = self.eval_expr(r_start, env)?.as_i64();
                    let r1 = self.eval_expr(r_end, env)?.as_i64();
                    let c0 = self.eval_expr(c_start, env)?.as_i64();
                    let c1 = self.eval_expr(c_end, env)?.as_i64();
                    for r in r0..r1 {
                        env.insert(row_var.clone(), Val::Int(r));
                        for c in c0..c1 {
                            env.insert(col_var.clone(), Val::Int(c));
                            let (fl, v) = self.eval_block(body, env)?;
                            if !matches!(fl, Flow::Next | Flow::Continue) {
                                return Ok((fl, v));
                            }
                        }
                    }
                }
                HirStmt::SharedTile { .. } => {
                    return Err("GPU shared tile cannot be pure-evaluated on CPU".into());
                }
                HirStmt::Return { value, .. } => {
                    let v = match value {
                        Some(e) => self.eval_expr(e, env)?,
                        None => Val::Void,
                    };
                    return Ok((Flow::Return(v), Val::Void));
                }
                HirStmt::Become { callee, args, .. } => {
                    let mut vals = Vec::with_capacity(args.len());
                    for (_, a) in args {
                        vals.push(self.eval_expr(a, env)?);
                    }
                    return Ok((Flow::TailCall(callee.clone(), vals), Val::Void));
                }
                HirStmt::Assert { cond, .. } => {
                    if !self.eval_expr(cond, env)?.as_bool() {
                        return Err("assert failed during pure evaluation".into());
                    }
                }
                HirStmt::Break(_) => return Ok((Flow::Break, Val::Void)),
                HirStmt::Continue(_) => return Ok((Flow::Continue, Val::Void)),
                HirStmt::Expr(e) => {
                    self.eval_expr(e, env)?;
                }
            }
        }
        if let Some(t) = &blk.tail_expr {
            let v = self.eval_expr(t, env)?;
            Ok((Flow::Next, v))
        } else {
            Ok((Flow::Next, Val::Void))
        }
    }

    fn assign_lvalue(
        &mut self,
        target: &HirLValue,
        op: AssignOp,
        rhs: Val,
        env: &mut HashMap<String, Val>,
    ) -> Result<(), String> {
        match target {
            HirLValue::Var { name, .. } => {
                let new_v = match op {
                    AssignOp::Assign => rhs,
                    _ => apply_assign_op(env.get(name).unwrap_or(&Val::Int(0)), op, &rhs),
                };
                env.insert(name.clone(), new_v);
                Ok(())
            }
            HirLValue::TableColIndex { table_var, col_idx, index, .. } => {
                let idx = self.eval_expr(index, env)?.as_i64() as usize;
                if let Some(Val::Table(cols)) = env.get_mut(table_var) {
                    if let Some(col) = cols.get_mut(*col_idx) {
                        if idx < col.len() {
                            col[idx] = match op {
                                AssignOp::Assign => rhs,
                                _ => apply_assign_op(&col[idx], op, &rhs),
                            };
                            return Ok(());
                        }
                    }
                }
                Err("table index out of bounds during pure evaluation".into())
            }
            HirLValue::VecIndex { base, index, .. } => {
                let idx = self.eval_expr(index, env)?.as_i64() as usize;
                if let HirLValue::Var { name, .. } = base.as_ref() {
                    if let Some(Val::Vec(elems)) = env.get_mut(name) {
                        if idx < elems.len() {
                            elems[idx] = match op {
                                AssignOp::Assign => rhs,
                                _ => apply_assign_op(&elems[idx], op, &rhs),
                            };
                            return Ok(());
                        }
                    }
                }
                Err("vec index out of bounds during pure evaluation".into())
            }
            HirLValue::SharedIndex { .. } => Err("shared tile unsupported in pure evaluator".into()),
            HirLValue::Field { .. } => Err("nested field assignment unsupported in pure evaluator".into()),
        }
    }

    fn eval_expr(&mut self, expr: &HirExpr, env: &mut HashMap<String, Val>) -> Result<Val, String> {
        self.tick()?;
        match &expr.kind {
            HirExprKind::IntLit(v) => Ok(Val::Int(*v)),
            HirExprKind::FloatLit(v) => Ok(Val::Float(*v)),
            HirExprKind::BoolLit(b) => Ok(Val::Bool(*b)),
            HirExprKind::StrLit(s) => Ok(Val::Str(s.clone())),
            HirExprKind::Var(n) => env
                .get(n)
                .cloned()
                .ok_or_else(|| format!("undefined variable `{}`", n)),
            HirExprKind::Unary { op, operand } => {
                let v = self.eval_expr(operand, env)?;
                Ok(match (op, v) {
                    (UnaryOp::Neg, Val::Int(x)) => Val::Int(x.wrapping_neg()),
                    (UnaryOp::Neg, Val::Float(x)) => Val::Float(-x),
                    (UnaryOp::Not, Val::Bool(b)) => Val::Bool(!b),
                    (UnaryOp::BitNot, Val::Int(x)) => Val::Int(!x),
                    _ => Val::Int(0),
                })
            }
            HirExprKind::Cast { expr: inner, to } => {
                let v = self.eval_expr(inner, env)?;
                Ok(match (v, to) {
                    (Val::Int(x), Ty::F64 | Ty::F32 | Ty::F16) => {
                        if inner.ty == Ty::U8 {
                            Val::Float(((x as u8) as u64) as f64)
                        } else if inner.ty == Ty::U32 {
                            Val::Float(((x as u32) as u64) as f64)
                        } else if inner.ty == Ty::U64 {
                            Val::Float((x as u64) as f64)
                        } else {
                            Val::Float(x as f64)
                        }
                    }
                    (Val::Float(f), Ty::U8) => Val::Int((f as u8) as i64),
                    (Val::Float(f), Ty::U32) => Val::Int((f as u32) as i64),
                    (Val::Float(f), Ty::U64) => Val::Int((f as u64) as i64),
                    (Val::Float(f), t) if t.is_int() => Val::Int(f as i64),
                    (Val::Int(x), Ty::U8) => Val::Int(x & 0xff),
                    (Val::Int(x), Ty::U32) => Val::Int(x & 0xffff_ffff),
                    (Val::Int(x), Ty::I64 | Ty::U64) if inner.ty == Ty::U8 => Val::Int(x & 0xff),
                    (Val::Int(x), Ty::I64 | Ty::U64) if inner.ty == Ty::U32 => Val::Int(x & 0xffff_ffff),
                    (Val::Int(x), Ty::I32) if inner.ty == Ty::U8 => Val::Int(x & 0xff),
                    (other, Ty::F64 | Ty::F32 | Ty::F16) => Val::Float(other.as_f64()),
                    (other, t) if t.is_int() => Val::Int(other.as_i64()),
                    (other, Ty::Bool) => Val::Bool(other.as_bool()),
                    (other, _) => other,
                })
            }
            HirExprKind::Binary { op, lhs, rhs } => {
                if *op == BinOp::And {
                    let lv = self.eval_expr(lhs, env)?.as_bool();
                    if !lv {
                        return Ok(Val::Bool(false));
                    }
                    return Ok(Val::Bool(self.eval_expr(rhs, env)?.as_bool()));
                }
                if *op == BinOp::Or {
                    let lv = self.eval_expr(lhs, env)?.as_bool();
                    if lv {
                        return Ok(Val::Bool(true));
                    }
                    return Ok(Val::Bool(self.eval_expr(rhs, env)?.as_bool()));
                }
                let l = self.eval_expr(lhs, env)?;
                let r = self.eval_expr(rhs, env)?;
                eval_binop(*op, l, r, &lhs.ty)
            }
            HirExprKind::Call { callee, args } => {
                let mut vals = Vec::with_capacity(args.len());
                for (_, a) in args {
                    vals.push(self.eval_expr(a, env)?);
                }
                match callee.as_str() {
                    "println_i64" | "println" => {
                        if let Some(v) = vals.first() {
                            match v {
                                Val::Int(x) => self.stdout.extend_from_slice(format!("{}\n", x).as_bytes()),
                                Val::Float(f) => self.stdout.extend_from_slice(format!("{:.6}\n", f).as_bytes()),
                                Val::Str(s) => {
                                    self.stdout.extend_from_slice(s.as_bytes());
                                    self.stdout.push(b'\n');
                                }
                                Val::Bool(b) => self.stdout.extend_from_slice(format!("{}\n", b).as_bytes()),
                                _ => {}
                            }
                        }
                        Ok(Val::Void)
                    }
                    "print_i64" | "print" => {
                        if let Some(v) = vals.first() {
                            match v {
                                Val::Int(x) => self.stdout.extend_from_slice(format!("{}", x).as_bytes()),
                                Val::Float(f) => self.stdout.extend_from_slice(format!("{:.6}", f).as_bytes()),
                                Val::Str(s) => self.stdout.extend_from_slice(s.as_bytes()),
                                _ => {}
                            }
                        }
                        Ok(Val::Void)
                    }
                    "println_f64" => {
                        if let Some(v) = vals.first() {
                            self.stdout.extend_from_slice(format!("{:.6}\n", v.as_f64()).as_bytes());
                        }
                        Ok(Val::Void)
                    }
                    "print_str" => {
                        if let Some(Val::Str(s)) = vals.first() {
                            self.stdout.extend_from_slice(s.as_bytes());
                        }
                        Ok(Val::Void)
                    }
                    "println_str" => {
                        if let Some(Val::Str(s)) = vals.first() {
                            self.stdout.extend_from_slice(s.as_bytes());
                            self.stdout.push(b'\n');
                        }
                        Ok(Val::Void)
                    }
                    "str_len" => {
                        if let Some(Val::Str(s)) = vals.first() {
                            Ok(Val::Int(s.len() as i64))
                        } else {
                            Ok(Val::Int(0))
                        }
                    }
                    "str_eq" => match (vals.first(), vals.get(1)) {
                        (Some(Val::Str(a)), Some(Val::Str(b))) => Ok(Val::Bool(a == b)),
                        _ => Ok(Val::Bool(false)),
                    },
                    "str_byte_at" | "str_byte_unchecked" => match (vals.first(), vals.get(1)) {
                        (Some(Val::Str(s)), Some(idx)) => {
                            let i = idx.as_i64();
                            if i < 0 {
                                Ok(Val::Int(-1))
                            } else {
                                Ok(Val::Int(
                                    s.as_bytes()
                                        .get(i as usize)
                                        .copied()
                                        .map(|b| b as i64)
                                        .unwrap_or(-1),
                                ))
                            }
                        }
                        _ => Ok(Val::Int(-1)),
                    },
                    "fma" => Ok(Val::Float(vals[0].as_f64().mul_add(vals[1].as_f64(), vals[2].as_f64()))),
                    "sqrt" => Ok(Val::Float(vals[0].as_f64().sqrt())),
                    "exp" | "exp_f32" => Ok(Val::Float(vals[0].as_f64().exp())),
                    "sin" => Ok(Val::Float(vals[0].as_f64().sin())),
                    "cos" => Ok(Val::Float(vals[0].as_f64().cos())),
                    "abs_i64" => Ok(Val::Int(vals[0].as_i64().abs())),
                    "abs_f64" => Ok(Val::Float(vals[0].as_f64().abs())),
                    "min_i64" => Ok(Val::Int(vals[0].as_i64().min(vals[1].as_i64()))),
                    "max_i64" => Ok(Val::Int(vals[0].as_i64().max(vals[1].as_i64()))),
                    "splitmix64" => {
                        let mut z = (vals[0].as_i64() as u64).wrapping_add(0x9e3779b97f4a7c15);
                        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
                        z ^= z >> 31;
                        Ok(Val::Int(z as i64))
                    }
                    "__rt_prefetch_vec" => Ok(Val::Void),
                    other => {
                        if self.fn_map.contains_key(other) {
                            self.call_fn(other, vals)
                        } else {
                            Err(format!("builtin `{}` requires native execution", other))
                        }
                    }
                }
            }
            HirExprKind::StructLit { name, fields } => {
                let sdecl = *self.struct_map.get(name).ok_or_else(|| format!("unknown struct `{}`", name))?;
                let mut vals = vec![Val::Int(0); sdecl.fields.len()];
                for (fname, fexpr) in fields {
                    let v = self.eval_expr(fexpr, env)?;
                    if let Some(idx) = sdecl.fields.iter().position(|(n, _)| n == fname) {
                        vals[idx] = v;
                    }
                }
                Ok(Val::Struct(vals))
            }
            HirExprKind::Field { base, field_idx, .. } => {
                let v = self.eval_expr(base, env)?;
                if let Val::Struct(fields) = v {
                    Ok(fields[*field_idx].clone())
                } else {
                    Err("field access on non-struct".into())
                }
            }
            HirExprKind::VecNew { elem_ty, capacity, zeroed } => {
                let n = match capacity {
                    Some(c) => self.eval_expr(c, env)?.as_i64().max(0) as usize,
                    None => 0,
                };
                if *zeroed {
                    let z = if elem_ty.is_float() { Val::Float(0.0) } else { Val::Int(0) };
                    Ok(Val::Vec(vec![z; n]))
                } else {
                    Ok(Val::Vec(Vec::with_capacity(n)))
                }
            }
            HirExprKind::VecLen { vec } => {
                if let Val::Vec(v) = self.eval_expr(vec, env)? {
                    Ok(Val::Int(v.len() as i64))
                } else {
                    Err("len on non-vec".into())
                }
            }
            HirExprKind::VecPush { vec, value } => {
                let val = self.eval_expr(value, env)?;
                if let HirExprKind::Var(name) = &vec.kind {
                    if let Some(Val::Vec(v)) = env.get_mut(name) {
                        v.push(val);
                        return Ok(Val::Void);
                    }
                }
                Err("vec push error".into())
            }
            HirExprKind::VecIndex { vec, index } => {
                let idx = self.eval_expr(index, env)?.as_i64() as usize;
                if let Val::Vec(v) = self.eval_expr(vec, env)? {
                    v.get(idx).cloned().ok_or_else(|| "vec index out of bounds".into())
                } else {
                    Err("index on non-vec".into())
                }
            }
            HirExprKind::TableNew { table_name, capacity, zeroed } => {
                let n = self.eval_expr(capacity, env)?.as_i64().max(0) as usize;
                let tdecl = self.table_map.get(table_name).ok_or("unknown table")?;
                let cols = tdecl
                    .columns
                    .iter()
                    .map(|(_, ty)| {
                        if *zeroed {
                            let z = if ty.is_float() { Val::Float(0.0) } else { Val::Int(0) };
                            vec![z; n]
                        } else {
                            Vec::with_capacity(n)
                        }
                    })
                    .collect();
                Ok(Val::Table(cols))
            }
            HirExprKind::TableLen { table, .. } => {
                if let Val::Table(cols) = self.eval_expr(table, env)? {
                    Ok(Val::Int(cols.first().map(|c| c.len()).unwrap_or(0) as i64))
                } else {
                    Err("len on non-table".into())
                }
            }
            HirExprKind::TablePush { table, values, .. } => {
                let mut evals = Vec::with_capacity(values.len());
                for v in values {
                    evals.push(self.eval_expr(v, env)?);
                }
                if let HirExprKind::Var(name) = &table.kind {
                    if let Some(Val::Table(cols)) = env.get_mut(name) {
                        for (c, val) in cols.iter_mut().zip(evals.into_iter()) {
                            c.push(val);
                        }
                        return Ok(Val::Void);
                    }
                }
                Err("table push error".into())
            }
            HirExprKind::TableColIndex { table, col_idx, index, .. } => {
                let idx = self.eval_expr(index, env)?.as_i64() as usize;
                if let Val::Table(cols) = self.eval_expr(table, env)? {
                    cols[*col_idx].get(idx).cloned().ok_or_else(|| "table index oob".into())
                } else {
                    Err("table index on non-table".into())
                }
            }
            HirExprKind::SharedIndex { .. } => Err("shared tile unsupported in pure evaluator".into()),
            HirExprKind::EnumLit { tag, payload, .. } => {
                let mut vals = Vec::with_capacity(payload.len());
                for p in payload {
                    vals.push(self.eval_expr(p, env)?);
                }
                Ok(Val::Enum(*tag, vals))
            }
            HirExprKind::Match { scrutinee, arms } => {
                let sv = self.eval_expr(scrutinee, env)?;
                for arm in arms {
                    let matched = match (&arm.pattern, &sv) {
                        (HirPattern::Wildcard, _) => true,
                        (HirPattern::IntLit(v), Val::Int(s)) => *v == *s,
                        (HirPattern::BoolLit(b), Val::Bool(s)) => *b == *s,
                        (HirPattern::Variant { tag, bindings, .. }, Val::Enum(stag, spayload)) if *tag == *stag => {
                            for ((bname, _), pval) in bindings.iter().zip(spayload.iter()) {
                                if bname != "_" {
                                    env.insert(bname.clone(), pval.clone());
                                }
                            }
                            true
                        }
                        _ => false,
                    };
                    if matched {
                        return Ok(self.eval_block(&arm.body, env)?.1);
                    }
                }
                Ok(Val::Void)
            }
            HirExprKind::StrLen { str_expr } => {
                if let Val::Str(s) = self.eval_expr(str_expr, env)? {
                    Ok(Val::Int(s.len() as i64))
                } else {
                    Ok(Val::Int(0))
                }
            }
            HirExprKind::StrSlice { base, start, end } => {
                let s = match self.eval_expr(base, env)? {
                    Val::Str(s) => s,
                    _ => String::new(),
                };
                let lo = (self.eval_expr(start, env)?.as_i64().max(0) as usize).min(s.len());
                let hi = (self.eval_expr(end, env)?.as_i64().max(0) as usize).min(s.len());
                let sub = if lo <= hi { &s[lo..hi] } else { "" };
                Ok(Val::Str(sub.to_string()))
            }
            HirExprKind::VecSlice { .. } => Err("VecSlice not supported in pure evaluator".into()),
            HirExprKind::StrInterp { parts } => {
                let mut out = String::new();
                for p in parts {
                    match p {
                        HirInterpPart::Lit(s) => out.push_str(s),
                        HirInterpPart::Expr(e) => {
                            let v = self.eval_expr(e, env)?;
                            match v {
                                Val::Int(n) => out.push_str(&n.to_string()),
                                Val::Float(f) => out.push_str(&format!("{:.6}", f)),
                                Val::Bool(b) => out.push_str(if b { "true" } else { "false" }),
                                Val::Str(s) => out.push_str(&s),
                                _ => {}
                            }
                        }
                    }
                }
                Ok(Val::Str(out))
            }
            HirExprKind::IfExpr { cond, then_block, else_block } => {
                if self.eval_expr(cond, env)?.as_bool() {
                    Ok(self.eval_block(then_block, env)?.1)
                } else {
                    Ok(self.eval_block(else_block, env)?.1)
                }
            }
            HirExprKind::ParReduce { op, init, var, start, end, body, .. } => {
                let mut acc = self.eval_expr(init, env)?;
                let lo = self.eval_expr(start, env)?.as_i64();
                let hi = self.eval_expr(end, env)?.as_i64();
                for idx in lo..hi {
                    env.insert(var.clone(), Val::Int(idx));
                    let item = self.eval_block(body, env)?.1;
                    acc = reduce_combine(*op, acc, item);
                }
                Ok(acc)
            }
        }
    }
}

fn reduce_combine(op: ReduceOp, acc: Val, item: Val) -> Val {
    match (acc, item) {
        (Val::Float(a), Val::Float(b)) => Val::Float(match op {
            ReduceOp::Add => a + b,
            ReduceOp::Mul => a * b,
            ReduceOp::Min => a.min(b),
            ReduceOp::Max => a.max(b),
            ReduceOp::BitXor => a + b,
        }),
        (Val::Int(a), Val::Int(b)) => Val::Int(match op {
            ReduceOp::Add => a.wrapping_add(b),
            ReduceOp::Mul => a.wrapping_mul(b),
            ReduceOp::Min => a.min(b),
            ReduceOp::Max => a.max(b),
            ReduceOp::BitXor => a ^ b,
        }),
        (a, _) => a,
    }
}

fn apply_assign_op(cur: &Val, op: AssignOp, rhs: &Val) -> Val {
    match (cur, rhs) {
        (Val::Float(a), Val::Float(b)) => Val::Float(match op {
            AssignOp::AddAssign => a + b,
            AssignOp::SubAssign => a - b,
            AssignOp::MulAssign => a * b,
            AssignOp::DivAssign => a / b,
            AssignOp::Assign => *b,
        }),
        (Val::Int(a), Val::Int(b)) => Val::Int(match op {
            AssignOp::AddAssign => a.wrapping_add(*b),
            AssignOp::SubAssign => a.wrapping_sub(*b),
            AssignOp::MulAssign => a.wrapping_mul(*b),
            AssignOp::DivAssign if *b != 0 => a.wrapping_div(*b),
            AssignOp::Assign => *b,
            _ => *a,
        }),
        _ => rhs.clone(),
    }
}

fn eval_binop(op: BinOp, l: Val, r: Val, lty: &Ty) -> Result<Val, String> {
    match (l, r) {
        (Val::Int(a), Val::Int(b)) => {
            let is_u = lty.is_unsigned();
            let ua = match lty {
                Ty::U8 => (a as u8) as u64,
                Ty::U32 => (a as u32) as u64,
                _ => a as u64,
            };
            let ub = match lty {
                Ty::U8 => (b as u8) as u64,
                Ty::U32 => (b as u32) as u64,
                _ => b as u64,
            };
            Ok(match op {
                BinOp::Add => Val::Int(if *lty == Ty::U8 { (a.wrapping_add(b)) & 0xff } else if *lty == Ty::U32 { (a.wrapping_add(b)) & 0xffff_ffff } else { a.wrapping_add(b) }),
                BinOp::Sub => Val::Int(if *lty == Ty::U8 { (a.wrapping_sub(b)) & 0xff } else if *lty == Ty::U32 { (a.wrapping_sub(b)) & 0xffff_ffff } else { a.wrapping_sub(b) }),
                BinOp::Mul => Val::Int(if *lty == Ty::U8 { (a.wrapping_mul(b)) & 0xff } else if *lty == Ty::U32 { (a.wrapping_mul(b)) & 0xffff_ffff } else { a.wrapping_mul(b) }),
                BinOp::Div => {
                    if if is_u { ub == 0 } else { b == 0 } {
                        return Err("division by zero".into());
                    }
                    if is_u { Val::Int((ua / ub) as i64) } else { Val::Int(a.wrapping_div(b)) }
                }
                BinOp::Rem => {
                    if if is_u { ub == 0 } else { b == 0 } {
                        return Err("remainder by zero".into());
                    }
                    if is_u { Val::Int((ua % ub) as i64) } else { Val::Int(a.wrapping_rem(b)) }
                }
                BinOp::BitAnd => Val::Int(a & b),
                BinOp::BitOr => Val::Int(a | b),
                BinOp::BitXor => Val::Int(a ^ b),
                BinOp::Shl => Val::Int(if *lty == Ty::U8 { (a.wrapping_shl(b as u32)) & 0xff } else if *lty == Ty::U32 { (a.wrapping_shl(b as u32)) & 0xffff_ffff } else { a.wrapping_shl(b as u32) }),
                BinOp::Shr => Val::Int(if is_u { (ua.wrapping_shr(b as u32)) as i64 } else { a.wrapping_shr(b as u32) }),
                BinOp::Eq => Val::Bool(if is_u { ua == ub } else { a == b }),
                BinOp::Ne => Val::Bool(if is_u { ua != ub } else { a != b }),
                BinOp::Lt => Val::Bool(if is_u { ua < ub } else { a < b }),
                BinOp::Le => Val::Bool(if is_u { ua <= ub } else { a <= b }),
                BinOp::Gt => Val::Bool(if is_u { ua > ub } else { a > b }),
                BinOp::Ge => Val::Bool(if is_u { ua >= ub } else { a >= b }),
                _ => Val::Int(0),
            })
        }
        (Val::Float(a), Val::Float(b)) => Ok(match op {
            BinOp::Add => Val::Float(a + b),
            BinOp::Sub => Val::Float(a - b),
            BinOp::Mul => Val::Float(a * b),
            BinOp::Div => Val::Float(a / b),
            BinOp::Eq => Val::Bool(a == b),
            BinOp::Ne => Val::Bool(a != b),
            BinOp::Lt => Val::Bool(a < b),
            BinOp::Le => Val::Bool(a <= b),
            BinOp::Gt => Val::Bool(a > b),
            BinOp::Ge => Val::Bool(a >= b),
            _ => Val::Float(0.0),
        }),
        (Val::Bool(a), Val::Bool(b)) => Ok(match op {
            BinOp::Eq => Val::Bool(a == b),
            BinOp::Ne => Val::Bool(a != b),
            _ => Val::Bool(false),
        }),
        (Val::Str(a), Val::Str(b)) => Ok(match op {
            BinOp::Add => Val::Str(format!("{}{}", a, b)),
            BinOp::Eq => Val::Bool(a == b),
            BinOp::Ne => Val::Bool(a != b),
            _ => return Err("unsupported string binary op".into()),
        }),
        _ => Err("type mismatch in binary expression".into()),
    }
}
