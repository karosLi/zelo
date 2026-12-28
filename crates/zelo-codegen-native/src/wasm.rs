use std::collections::HashMap;
use std::fs;
use std::path::Path;

use zelo_syntax::ast::{AssignOp, BinOp, UnaryOp};
use zelo_syntax::hir::*;

/// Zero-`wasm-ld` direct WebAssembly 1.0 binary emitter (`--target wasm32`).
/// Compiles pure scalar Zelo functions directly to valid `.wasm` modules in sub-millisecond time.
pub fn emit_wasm32(prog: &HirProgram, out_path: &Path) -> Result<usize, String> {
    let mut fn_indices: HashMap<String, u32> = HashMap::new();
    for (i, f) in prog.functions.iter().enumerate() {
        fn_indices.insert(f.name.clone(), i as u32);
    }

    // Section 1: Type section
    let mut type_sec = Vec::new();
    encode_uleb128(&mut type_sec, prog.functions.len() as u64);
    for f in &prog.functions {
        type_sec.push(0x60); // func type
        encode_uleb128(&mut type_sec, f.params.len() as u64);
        for p in &f.params {
            type_sec.push(wasm_valtype(&p.ty));
        }
        if f.ret_ty == Ty::Void {
            type_sec.push(0);
        } else {
            type_sec.push(1);
            type_sec.push(wasm_valtype(&f.ret_ty));
        }
    }

    // Section 3: Function section
    let mut func_sec = Vec::new();
    encode_uleb128(&mut func_sec, prog.functions.len() as u64);
    for i in 0..prog.functions.len() {
        encode_uleb128(&mut func_sec, i as u64);
    }

    // Section 7: Export section (exports all functions)
    let mut exp_sec = Vec::new();
    encode_uleb128(&mut exp_sec, prog.functions.len() as u64);
    for (i, f) in prog.functions.iter().enumerate() {
        encode_uleb128(&mut exp_sec, f.name.len() as u64);
        exp_sec.extend_from_slice(f.name.as_bytes());
        exp_sec.push(0x00); // func export
        encode_uleb128(&mut exp_sec, i as u64);
    }

    // Section 10: Code section
    let mut code_sec = Vec::new();
    encode_uleb128(&mut code_sec, prog.functions.len() as u64);
    for f in &prog.functions {
        let body = emit_wasm_fn(f, &fn_indices)?;
        encode_uleb128(&mut code_sec, body.len() as u64);
        code_sec.extend_from_slice(&body);
    }

    let mut wasm = Vec::new();
    wasm.extend_from_slice(b"\x00asm\x01\x00\x00\x00");
    write_section(&mut wasm, 1, &type_sec);
    write_section(&mut wasm, 3, &func_sec);
    write_section(&mut wasm, 7, &exp_sec);
    write_section(&mut wasm, 10, &code_sec);

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    fs::write(out_path, &wasm).map_err(|e| e.to_string())?;
    Ok(wasm.len())
}

fn wasm_valtype(ty: &Ty) -> u8 {
    match ty {
        Ty::F64 => 0x7c,
        Ty::F32 => 0x7d,
        Ty::I32 | Ty::U32 | Ty::U8 | Ty::Bool => 0x7f,
        _ => 0x7e, // i64
    }
}

fn write_section(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
    out.push(id);
    encode_uleb128(out, payload.len() as u64);
    out.extend_from_slice(payload);
}

fn emit_wasm_fn(f: &HirFn, fn_indices: &HashMap<String, u32>) -> Result<Vec<u8>, String> {
    let mut locals: HashMap<String, (u32, Ty)> = HashMap::new();
    for (i, p) in f.params.iter().enumerate() {
        locals.insert(p.name.clone(), (i as u32, p.ty.clone()));
    }
    let mut extra_locals: Vec<u8> = Vec::new();
    collect_wasm_locals(&f.body, &mut locals, &mut extra_locals);

    let mut code = Vec::new();
    emit_wasm_block(&f.body, &locals, fn_indices, &mut code)?;
    code.push(0x0b); // end

    let mut body = Vec::new();
    encode_uleb128(&mut body, extra_locals.len() as u64);
    for vt in extra_locals {
        body.push(1);
        body.push(vt);
    }
    body.extend_from_slice(&code);
    Ok(body)
}

fn collect_wasm_locals(blk: &HirBlock, map: &mut HashMap<String, (u32, Ty)>, extra: &mut Vec<u8>) {
    for s in &blk.stmts {
        match s {
            HirStmt::Let { name, ty, .. } => {
                if !map.contains_key(name) {
                    let idx = map.len() as u32;
                    map.insert(name.clone(), (idx, ty.clone()));
                    extra.push(wasm_valtype(ty));
                }
            }
            HirStmt::ForRange { var, body, .. } => {
                if !map.contains_key(var) {
                    let idx = map.len() as u32;
                    map.insert(var.clone(), (idx, Ty::I64));
                    extra.push(0x7e);
                }
                let end_k = format!("__end_{}", var);
                if !map.contains_key(&end_k) {
                    let idx = map.len() as u32;
                    map.insert(end_k, (idx, Ty::I64));
                    extra.push(0x7e);
                }
                collect_wasm_locals(body, map, extra);
            }
            HirStmt::If { then_block, else_block, .. } => {
                collect_wasm_locals(then_block, map, extra);
                if let Some(e) = else_block {
                    collect_wasm_locals(e, map, extra);
                }
            }
            HirStmt::While { body, .. } => collect_wasm_locals(body, map, extra),
            _ => {}
        }
    }
}

fn emit_wasm_block(
    blk: &HirBlock,
    locals: &HashMap<String, (u32, Ty)>,
    fns: &HashMap<String, u32>,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    for s in &blk.stmts {
        match s {
            HirStmt::Let { name, value, .. } => {
                emit_wasm_expr(value, locals, fns, out)?;
                let idx = locals[name].0;
                out.push(0x21); // local.set
                encode_uleb128(out, idx as u64);
            }
            HirStmt::Assign { target: HirLValue::Var { name, ty, .. }, op, value, .. } => {
                let idx = locals[name].0;
                if matches!(op, AssignOp::Assign) {
                    emit_wasm_expr(value, locals, fns, out)?;
                } else {
                    out.push(0x20); // local.get
                    encode_uleb128(out, idx as u64);
                    emit_wasm_expr(value, locals, fns, out)?;
                    let bin = match op {
                        AssignOp::AddAssign => BinOp::Add,
                        AssignOp::SubAssign => BinOp::Sub,
                        AssignOp::MulAssign => BinOp::Mul,
                        AssignOp::DivAssign => BinOp::Div,
                        AssignOp::Assign => BinOp::Add,
                    };
                    emit_wasm_binop(bin, ty, out)?;
                }
                out.push(0x21);
                encode_uleb128(out, idx as u64);
            }
            HirStmt::If { cond, then_block, else_block, .. } => {
                emit_wasm_expr(cond, locals, fns, out)?;
                out.push(0x04); // if
                out.push(0x40); // empty blocktype
                emit_wasm_block(then_block, locals, fns, out)?;
                if let Some(e) = else_block {
                    out.push(0x05); // else
                    emit_wasm_block(e, locals, fns, out)?;
                }
                out.push(0x0b); // end
            }
            HirStmt::While { cond, body, .. } => {
                out.push(0x02); out.push(0x40); // block
                out.push(0x03); out.push(0x40); // loop
                emit_wasm_expr(cond, locals, fns, out)?;
                out.push(0x45); // i32.eqz
                out.push(0x0d); out.push(1); // br_if 1 (exit block)
                emit_wasm_block(body, locals, fns, out)?;
                out.push(0x0c); out.push(0); // br 0 (loop)
                out.push(0x0b); // end loop
                out.push(0x0b); // end block
            }
            HirStmt::ForRange { var, start, end, inclusive, body, .. } => {
                let v_idx = locals[var].0;
                let e_idx = locals[&format!("__end_{}", var)].0;
                emit_wasm_expr(start, locals, fns, out)?;
                out.push(0x21); encode_uleb128(out, v_idx as u64);
                emit_wasm_expr(end, locals, fns, out)?;
                out.push(0x21); encode_uleb128(out, e_idx as u64);
                out.push(0x02); out.push(0x40);
                out.push(0x03); out.push(0x40);
                out.push(0x20); encode_uleb128(out, v_idx as u64);
                out.push(0x20); encode_uleb128(out, e_idx as u64);
                out.push(if *inclusive { 0x55 } else { 0x59 }); // i64.gt_s / i64.ge_s
                out.push(0x0d); out.push(1);
                emit_wasm_block(body, locals, fns, out)?;
                out.push(0x20); encode_uleb128(out, v_idx as u64);
                out.push(0x42); encode_sleb128(out, 1);
                out.push(0x7c); // i64.add
                out.push(0x21); encode_uleb128(out, v_idx as u64);
                out.push(0x0c); out.push(0);
                out.push(0x0b);
                out.push(0x0b);
            }
            HirStmt::Return { value, .. } => {
                if let Some(v) = value {
                    emit_wasm_expr(v, locals, fns, out)?;
                }
                out.push(0x0f); // return
            }
            HirStmt::Become { callee, args, .. } => {
                for (_, a) in args {
                    emit_wasm_expr(a, locals, fns, out)?;
                }
                let fidx = *fns.get(callee).ok_or_else(|| format!("unknown wasm callee `{}`", callee))?;
                out.push(0x10);
                encode_uleb128(out, fidx as u64);
                out.push(0x0f);
            }
            HirStmt::Expr(e) => {
                emit_wasm_expr(e, locals, fns, out)?;
                if e.ty != Ty::Void {
                    out.push(0x1a); // drop
                }
            }
            _ => {}
        }
    }
    if let Some(t) = &blk.tail_expr {
        emit_wasm_expr(t, locals, fns, out)?;
    }
    Ok(())
}

fn emit_wasm_expr(
    expr: &HirExpr,
    locals: &HashMap<String, (u32, Ty)>,
    fns: &HashMap<String, u32>,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    match &expr.kind {
        HirExprKind::IntLit(v) => {
            out.push(0x42); // i64.const
            encode_sleb128(out, *v);
        }
        HirExprKind::FloatLit(v) => {
            out.push(0x44); // f64.const
            out.extend_from_slice(&v.to_le_bytes());
        }
        HirExprKind::BoolLit(b) => {
            out.push(0x41);
            encode_sleb128(out, if *b { 1 } else { 0 });
        }
        HirExprKind::Var(n) => {
            let idx = locals.get(n).ok_or_else(|| format!("unknown wasm local `{}`", n))?.0;
            out.push(0x20);
            encode_uleb128(out, idx as u64);
        }
        HirExprKind::Unary { op, operand } => match op {
            UnaryOp::Neg => {
                if operand.ty.is_float() {
                    emit_wasm_expr(operand, locals, fns, out)?;
                    out.push(0x9a); // f64.neg
                } else {
                    out.push(0x42); encode_sleb128(out, 0);
                    emit_wasm_expr(operand, locals, fns, out)?;
                    out.push(0x7d); // i64.sub
                }
            }
            UnaryOp::Not => {
                emit_wasm_expr(operand, locals, fns, out)?;
                out.push(0x45); // i32.eqz
            }
            UnaryOp::BitNot => {
                emit_wasm_expr(operand, locals, fns, out)?;
                out.push(0x42); encode_sleb128(out, -1);
                out.push(0x85); // i64.xor
            }
        },
        HirExprKind::Binary { op, lhs, rhs } => {
            emit_wasm_expr(lhs, locals, fns, out)?;
            emit_wasm_expr(rhs, locals, fns, out)?;
            emit_wasm_binop(*op, &lhs.ty, out)?;
        }
        HirExprKind::Call { callee, args } => {
            for (_, a) in args {
                emit_wasm_expr(a, locals, fns, out)?;
            }
            let fidx = *fns.get(callee).ok_or_else(|| format!("unknown wasm function `{}`", callee))?;
            out.push(0x10);
            encode_uleb128(out, fidx as u64);
        }
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            emit_wasm_expr(cond, locals, fns, out)?;
            out.push(0x04);
            out.push(wasm_valtype(&expr.ty));
            emit_wasm_block(then_block, locals, fns, out)?;
            out.push(0x05);
            emit_wasm_block(else_block, locals, fns, out)?;
            out.push(0x0b);
        }
        _ => return Err("unsupported expression in direct Wasm32 emitter".into()),
    }
    Ok(())
}

fn emit_wasm_binop(op: BinOp, lhs_ty: &Ty, out: &mut Vec<u8>) -> Result<(), String> {
    let code = if lhs_ty.is_float() {
        match op {
            BinOp::Add => 0xa0,
            BinOp::Sub => 0xa1,
            BinOp::Mul => 0xa2,
            BinOp::Div => 0xa3,
            BinOp::Eq => 0x61,
            BinOp::Ne => 0x62,
            BinOp::Lt => 0x63,
            BinOp::Gt => 0x64,
            BinOp::Le => 0x65,
            BinOp::Ge => 0x66,
            _ => return Err("unsupported wasm float op".into()),
        }
    } else {
        match op {
            BinOp::Add => 0x7c,
            BinOp::Sub => 0x7d,
            BinOp::Mul => 0x7e,
            BinOp::Div => 0x7f,
            BinOp::Rem => 0x81,
            BinOp::BitAnd => 0x83,
            BinOp::BitOr => 0x84,
            BinOp::BitXor => 0x85,
            BinOp::Shl => 0x86,
            BinOp::Shr => 0x87,
            BinOp::Eq => 0x51,
            BinOp::Ne => 0x52,
            BinOp::Lt => 0x53,
            BinOp::Gt => 0x55,
            BinOp::Le => 0x57,
            BinOp::Ge => 0x59,
            BinOp::And => 0x71,
            BinOp::Or => 0x72,
        }
    };
    out.push(code);
    Ok(())
}

fn encode_uleb128(out: &mut Vec<u8>, mut val: u64) {
    loop {
        let mut byte = (val & 0x7f) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if val == 0 {
            break;
        }
    }
}

fn encode_sleb128(out: &mut Vec<u8>, mut val: i64) {
    loop {
        let byte = (val & 0x7f) as u8;
        val >>= 7;
        let done = (val == 0 && (byte & 0x40) == 0) || (val == -1 && (byte & 0x40) != 0);
        if done {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}
