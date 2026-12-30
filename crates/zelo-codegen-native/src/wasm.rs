use std::collections::HashMap;
use std::fs;
use std::path::Path;

use zelo_syntax::ast::{AssignOp, BinOp, ParamMode, UnaryOp};
use zelo_syntax::hir::*;

const WASM_DATA_BASE: u32 = 0x100;
const WASM_INITIAL_MEM_PAGES: u64 = 16; // 1 MiB linear memory

struct WasmCtx<'a> {
    fn_indices: &'a HashMap<String, u32>,
    fn_sigs: &'a HashMap<String, (Vec<Ty>, Ty)>,
    str_table: &'a HashMap<String, (u32, u32)>,
    locals: HashMap<String, (u32, Ty)>,
    ctrl_depth: u32,
    loop_stack: Vec<(u32, u32)>, // (break_depth, continue_depth)
}

/// Zero-`wasm-ld` direct WebAssembly 1.0 binary emitter (`--target wasm32`).
/// Supports linear memory, string data segments, `extern "C" fn` host imports,
/// full scalar/bitwise/cast/control-flow ops, and `Ptr<T>` / `MutPtr<T>` memory access.
pub fn emit_wasm32(prog: &HirProgram, out_path: &Path) -> Result<usize, String> {
    // Intern all string literals into linear memory starting at WASM_DATA_BASE.
    let mut str_table: HashMap<String, (u32, u32)> = HashMap::new();
    let mut data_blob: Vec<u8> = Vec::new();
    for f in &prog.functions {
        collect_strings_block(&f.body, &mut str_table, &mut data_blob);
    }

    let mut fn_indices: HashMap<String, u32> = HashMap::new();
    let mut fn_sigs: HashMap<String, (Vec<Ty>, Ty)> = HashMap::new();
    let num_imports = prog.extern_fns.len() as u32;

    for (i, ef) in prog.extern_fns.iter().enumerate() {
        fn_indices.insert(ef.name.clone(), i as u32);
        fn_sigs.insert(
            ef.name.clone(),
            (ef.params.iter().map(|p| p.ty.clone()).collect(), ef.ret_ty.clone()),
        );
    }
    for (i, f) in prog.functions.iter().enumerate() {
        fn_indices.insert(f.name.clone(), num_imports + i as u32);
        fn_sigs.insert(
            f.name.clone(),
            (f.params.iter().map(|p| p.ty.clone()).collect(), f.ret_ty.clone()),
        );
    }

    // Section 1: Type section (imports first, then defined functions)
    let total_fns = prog.extern_fns.len() + prog.functions.len();
    let mut type_sec = Vec::new();
    encode_uleb128(&mut type_sec, total_fns as u64);
    for ef in &prog.extern_fns {
        encode_func_type(&mut type_sec, &ef.params, &ef.ret_ty);
    }
    for f in &prog.functions {
        encode_func_type(&mut type_sec, &f.params, &f.ret_ty);
    }

    // Section 2: Import section (`extern "C" fn` from `"env"`)
    let mut imp_sec = Vec::new();
    if !prog.extern_fns.is_empty() {
        encode_uleb128(&mut imp_sec, prog.extern_fns.len() as u64);
        for (i, ef) in prog.extern_fns.iter().enumerate() {
            let mod_name = b"env";
            encode_uleb128(&mut imp_sec, mod_name.len() as u64);
            imp_sec.extend_from_slice(mod_name);
            let sym = if ef.c_symbol.is_empty() { &ef.name } else { &ef.c_symbol };
            encode_uleb128(&mut imp_sec, sym.len() as u64);
            imp_sec.extend_from_slice(sym.as_bytes());
            imp_sec.push(0x00); // func import
            encode_uleb128(&mut imp_sec, i as u64);
        }
    }

    // Section 3: Function section (defined functions only)
    let mut func_sec = Vec::new();
    encode_uleb128(&mut func_sec, prog.functions.len() as u64);
    for i in 0..prog.functions.len() {
        encode_uleb128(&mut func_sec, (num_imports + i as u32) as u64);
    }

    // Section 5: Memory section (1 memory, initial 16 pages = 1 MiB)
    let mut mem_sec = Vec::new();
    encode_uleb128(&mut mem_sec, 1);
    mem_sec.push(0x00); // limits: min only
    encode_uleb128(&mut mem_sec, WASM_INITIAL_MEM_PAGES);

    // Section 7: Export section (`"memory"` + all defined functions)
    let mut exp_sec = Vec::new();
    encode_uleb128(&mut exp_sec, (1 + prog.functions.len()) as u64);
    let mem_name = b"memory";
    encode_uleb128(&mut exp_sec, mem_name.len() as u64);
    exp_sec.extend_from_slice(mem_name);
    exp_sec.push(0x02); // memory export
    encode_uleb128(&mut exp_sec, 0);
    for (i, f) in prog.functions.iter().enumerate() {
        encode_uleb128(&mut exp_sec, f.name.len() as u64);
        exp_sec.extend_from_slice(f.name.as_bytes());
        exp_sec.push(0x00); // func export
        encode_uleb128(&mut exp_sec, (num_imports + i as u32) as u64);
    }

    // Section 10: Code section
    let mut code_sec = Vec::new();
    encode_uleb128(&mut code_sec, prog.functions.len() as u64);
    for f in &prog.functions {
        let body = emit_wasm_fn(f, &fn_indices, &fn_sigs, &str_table)?;
        encode_uleb128(&mut code_sec, body.len() as u64);
        code_sec.extend_from_slice(&body);
    }

    // Section 11: Data section (interned string literals at WASM_DATA_BASE)
    let mut data_sec = Vec::new();
    if !data_blob.is_empty() {
        encode_uleb128(&mut data_sec, 1); // 1 segment
        data_sec.push(0x00); // active, memory 0
        data_sec.push(0x41); // i32.const
        encode_sleb128(&mut data_sec, WASM_DATA_BASE as i64);
        data_sec.push(0x0b); // end expr
        encode_uleb128(&mut data_sec, data_blob.len() as u64);
        data_sec.extend_from_slice(&data_blob);
    }

    let mut wasm = Vec::new();
    wasm.extend_from_slice(b"\x00asm\x01\x00\x00\x00");
    write_section(&mut wasm, 1, &type_sec);
    if !imp_sec.is_empty() {
        write_section(&mut wasm, 2, &imp_sec);
    }
    write_section(&mut wasm, 3, &func_sec);
    write_section(&mut wasm, 5, &mem_sec);
    write_section(&mut wasm, 7, &exp_sec);
    write_section(&mut wasm, 10, &code_sec);
    if !data_sec.is_empty() {
        write_section(&mut wasm, 11, &data_sec);
    }

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    fs::write(out_path, &wasm).map_err(|e| e.to_string())?;
    Ok(wasm.len())
}

fn encode_func_type(out: &mut Vec<u8>, params: &[HirParam], ret_ty: &Ty) {
    out.push(0x60);
    encode_uleb128(out, params.len() as u64);
    for p in params {
        out.push(wasm_valtype(&p.ty));
    }
    if *ret_ty == Ty::Void {
        out.push(0);
    } else {
        out.push(1);
        out.push(wasm_valtype(ret_ty));
    }
}

fn wasm_valtype(ty: &Ty) -> u8 {
    match ty {
        Ty::F64 => 0x7c,
        Ty::F32 => 0x7d,
        Ty::I32 | Ty::U32 | Ty::U8 | Ty::Bool | Ty::Ptr { .. } | Ty::Str => 0x7f,
        _ => 0x7e, // i64
    }
}

fn is_i32_like(ty: &Ty) -> bool {
    matches!(ty, Ty::I32 | Ty::U32 | Ty::U8 | Ty::Bool | Ty::Ptr { .. } | Ty::Str)
}

fn is_unsigned(ty: &Ty) -> bool {
    matches!(ty, Ty::U64 | Ty::U32 | Ty::U8 | Ty::Bool | Ty::Ptr { .. } | Ty::Str)
}

fn elem_byte_size(ty: &Ty) -> i32 {
    match ty {
        Ty::U8 | Ty::Bool => 1,
        Ty::I32 | Ty::U32 | Ty::F32 | Ty::Ptr { .. } | Ty::Str => 4,
        _ => 8,
    }
}

fn write_section(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
    out.push(id);
    encode_uleb128(out, payload.len() as u64);
    out.extend_from_slice(payload);
}

fn intern_str(s: &str, table: &mut HashMap<String, (u32, u32)>, blob: &mut Vec<u8>) {
    if table.contains_key(s) {
        return;
    }
    let off = WASM_DATA_BASE + blob.len() as u32;
    let bytes = s.as_bytes();
    blob.extend_from_slice(bytes);
    blob.push(0); // NUL terminator
    table.insert(s.to_string(), (off, bytes.len() as u32));
}

fn collect_strings_block(
    blk: &HirBlock,
    table: &mut HashMap<String, (u32, u32)>,
    blob: &mut Vec<u8>,
) {
    for s in &blk.stmts {
        match s {
            HirStmt::Let { value, .. } => collect_strings_expr(value, table, blob),
            HirStmt::Assign { value, .. } => collect_strings_expr(value, table, blob),
            HirStmt::If { cond, then_block, else_block, .. } => {
                collect_strings_expr(cond, table, blob);
                collect_strings_block(then_block, table, blob);
                if let Some(e) = else_block {
                    collect_strings_block(e, table, blob);
                }
            }
            HirStmt::While { cond, body, .. } => {
                collect_strings_expr(cond, table, blob);
                collect_strings_block(body, table, blob);
            }
            HirStmt::ForRange { start, end, body, .. } => {
                collect_strings_expr(start, table, blob);
                collect_strings_expr(end, table, blob);
                collect_strings_block(body, table, blob);
            }
            HirStmt::Return { value, .. } => {
                if let Some(v) = value {
                    collect_strings_expr(v, table, blob);
                }
            }
            HirStmt::Become { args, .. } => {
                for (_, a) in args {
                    collect_strings_expr(a, table, blob);
                }
            }
            HirStmt::Expr(e) => collect_strings_expr(e, table, blob),
            _ => {}
        }
    }
    if let Some(t) = &blk.tail_expr {
        collect_strings_expr(t, table, blob);
    }
}

fn collect_strings_expr(
    e: &HirExpr,
    table: &mut HashMap<String, (u32, u32)>,
    blob: &mut Vec<u8>,
) {
    match &e.kind {
        HirExprKind::StrLit(s) => intern_str(s, table, blob),
        HirExprKind::Unary { operand, .. } => collect_strings_expr(operand, table, blob),
        HirExprKind::Cast { expr, .. } => collect_strings_expr(expr, table, blob),
        HirExprKind::Binary { lhs, rhs, .. } => {
            collect_strings_expr(lhs, table, blob);
            collect_strings_expr(rhs, table, blob);
        }
        HirExprKind::Call { args, .. } => {
            for (_, a) in args {
                collect_strings_expr(a, table, blob);
            }
        }
        HirExprKind::StrLen { str_expr } => collect_strings_expr(str_expr, table, blob),
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            collect_strings_expr(cond, table, blob);
            collect_strings_block(then_block, table, blob);
            collect_strings_block(else_block, table, blob);
        }
        _ => {}
    }
}

fn emit_wasm_fn(
    f: &HirFn,
    fn_indices: &HashMap<String, u32>,
    fn_sigs: &HashMap<String, (Vec<Ty>, Ty)>,
    str_table: &HashMap<String, (u32, u32)>,
) -> Result<Vec<u8>, String> {
    let mut locals: HashMap<String, (u32, Ty)> = HashMap::new();
    for (i, p) in f.params.iter().enumerate() {
        locals.insert(p.name.clone(), (i as u32, p.ty.clone()));
    }
    let mut extra_locals: Vec<u8> = Vec::new();
    collect_wasm_locals(&f.body, &mut locals, &mut extra_locals);

    let mut ctx = WasmCtx {
        fn_indices,
        fn_sigs,
        str_table,
        locals,
        ctrl_depth: 0,
        loop_stack: Vec::new(),
    };

    let mut code = Vec::new();
    emit_wasm_block(&f.body, &mut ctx, &mut code)?;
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

fn ensure_local(
    name: &str,
    ty: &Ty,
    map: &mut HashMap<String, (u32, Ty)>,
    extra: &mut Vec<u8>,
) {
    if !map.contains_key(name) {
        let idx = map.len() as u32;
        map.insert(name.to_string(), (idx, ty.clone()));
        extra.push(wasm_valtype(ty));
    }
}

fn collect_wasm_locals(
    blk: &HirBlock,
    map: &mut HashMap<String, (u32, Ty)>,
    extra: &mut Vec<u8>,
) {
    for s in &blk.stmts {
        match s {
            HirStmt::Let { name, ty, value, .. } => {
                collect_expr_scratch_locals(value, map, extra);
                ensure_local(name, ty, map, extra);
            }
            HirStmt::Assign { value, .. } => collect_expr_scratch_locals(value, map, extra),
            HirStmt::ForRange { var, start, end, body, .. } => {
                collect_expr_scratch_locals(start, map, extra);
                collect_expr_scratch_locals(end, map, extra);
                ensure_local(var, &Ty::I64, map, extra);
                let end_k = format!("__end_{}", var);
                ensure_local(&end_k, &Ty::I64, map, extra);
                collect_wasm_locals(body, map, extra);
            }
            HirStmt::If { cond, then_block, else_block, .. } => {
                collect_expr_scratch_locals(cond, map, extra);
                collect_wasm_locals(then_block, map, extra);
                if let Some(e) = else_block {
                    collect_wasm_locals(e, map, extra);
                }
            }
            HirStmt::While { cond, body, .. } => {
                collect_expr_scratch_locals(cond, map, extra);
                collect_wasm_locals(body, map, extra);
            }
            HirStmt::Return { value: Some(v), .. } => collect_expr_scratch_locals(v, map, extra),
            HirStmt::Expr(e) => collect_expr_scratch_locals(e, map, extra),
            _ => {}
        }
    }
    if let Some(t) = &blk.tail_expr {
        collect_expr_scratch_locals(t, map, extra);
    }
}

fn collect_expr_scratch_locals(
    e: &HirExpr,
    map: &mut HashMap<String, (u32, Ty)>,
    extra: &mut Vec<u8>,
) {
    match &e.kind {
        HirExprKind::StrLen { str_expr } => {
            if !matches!(str_expr.kind, HirExprKind::StrLit(_)) {
                ensure_local("__str_p", &Ty::I32, map, extra);
                ensure_local("__str_n", &Ty::I32, map, extra);
            }
            collect_expr_scratch_locals(str_expr, map, extra);
        }
        HirExprKind::Call { callee, args } if callee == "str_len" => {
            if args.first().is_some_and(|(_, a)| !matches!(a.kind, HirExprKind::StrLit(_))) {
                ensure_local("__str_p", &Ty::I32, map, extra);
                ensure_local("__str_n", &Ty::I32, map, extra);
            }
            for (_, a) in args {
                collect_expr_scratch_locals(a, map, extra);
            }
        }
        HirExprKind::Call { args, .. } => {
            for (_, a) in args {
                collect_expr_scratch_locals(a, map, extra);
            }
        }
        HirExprKind::Binary { lhs, rhs, .. } => {
            collect_expr_scratch_locals(lhs, map, extra);
            collect_expr_scratch_locals(rhs, map, extra);
        }
        HirExprKind::Unary { operand, .. } | HirExprKind::Cast { expr: operand, .. } => {
            collect_expr_scratch_locals(operand, map, extra);
        }
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            collect_expr_scratch_locals(cond, map, extra);
            collect_wasm_locals(then_block, map, extra);
            collect_wasm_locals(else_block, map, extra);
        }
        _ => {}
    }
}

fn emit_wasm_block(
    blk: &HirBlock,
    ctx: &mut WasmCtx<'_>,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    for s in &blk.stmts {
        match s {
            HirStmt::Let { name, ty, value, .. } => {
                emit_wasm_expr(value, ctx, out)?;
                emit_coerce(&value.ty, ty, out);
                let idx = ctx.locals[name].0;
                out.push(0x21); // local.set
                encode_uleb128(out, idx as u64);
            }
            HirStmt::Assign { target: HirLValue::Var { name, ty, .. }, op, value, .. } => {
                let idx = ctx.locals[name].0;
                if matches!(op, AssignOp::Assign) {
                    emit_wasm_expr(value, ctx, out)?;
                    emit_coerce(&value.ty, ty, out);
                } else {
                    out.push(0x20); // local.get
                    encode_uleb128(out, idx as u64);
                    emit_wasm_expr(value, ctx, out)?;
                    emit_coerce(&value.ty, ty, out);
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
                emit_wasm_expr(cond, ctx, out)?;
                out.push(0x04); // if
                out.push(0x40); // empty blocktype
                ctx.ctrl_depth += 1;
                emit_wasm_block(then_block, ctx, out)?;
                if let Some(e) = else_block {
                    out.push(0x05); // else
                    emit_wasm_block(e, ctx, out)?;
                }
                ctx.ctrl_depth -= 1;
                out.push(0x0b); // end
            }
            HirStmt::While { cond, body, .. } => {
                out.push(0x02); out.push(0x40); // block (exit)
                let break_d = ctx.ctrl_depth + 1;
                out.push(0x03); out.push(0x40); // loop (head)
                let cont_d = ctx.ctrl_depth + 2;
                ctx.ctrl_depth = cont_d;
                ctx.loop_stack.push((break_d, cont_d));

                emit_wasm_expr(cond, ctx, out)?;
                out.push(0x45); // i32.eqz
                out.push(0x0d); // br_if exit
                encode_uleb128(out, 1);

                emit_wasm_block(body, ctx, out)?;
                out.push(0x0c); // br loop
                encode_uleb128(out, 0);

                ctx.loop_stack.pop();
                ctx.ctrl_depth -= 2;
                out.push(0x0b); // end loop
                out.push(0x0b); // end block
            }
            HirStmt::ForRange { var, start, end, inclusive, body, .. } => {
                let v_idx = ctx.locals[var].0;
                let e_idx = ctx.locals[&format!("__end_{}", var)].0;
                emit_wasm_expr(start, ctx, out)?;
                emit_coerce(&start.ty, &Ty::I64, out);
                out.push(0x21); encode_uleb128(out, v_idx as u64);
                emit_wasm_expr(end, ctx, out)?;
                emit_coerce(&end.ty, &Ty::I64, out);
                out.push(0x21); encode_uleb128(out, e_idx as u64);

                out.push(0x02); out.push(0x40); // block (exit)
                let break_d = ctx.ctrl_depth + 1;
                out.push(0x03); out.push(0x40); // loop (head)
                let head_d = ctx.ctrl_depth + 2;
                out.push(0x20); encode_uleb128(out, v_idx as u64);
                out.push(0x20); encode_uleb128(out, e_idx as u64);
                out.push(if *inclusive { 0x55 } else { 0x59 }); // i64.gt_s / i64.ge_s
                out.push(0x0d); encode_uleb128(out, 1);

                out.push(0x02); out.push(0x40); // block (continue target)
                let cont_d = ctx.ctrl_depth + 3;
                ctx.ctrl_depth = cont_d;
                ctx.loop_stack.push((break_d, cont_d));
                emit_wasm_block(body, ctx, out)?;
                ctx.loop_stack.pop();
                ctx.ctrl_depth = head_d;
                out.push(0x0b); // end continue block

                out.push(0x20); encode_uleb128(out, v_idx as u64);
                out.push(0x42); encode_sleb128(out, 1);
                out.push(0x7c); // i64.add
                out.push(0x21); encode_uleb128(out, v_idx as u64);
                out.push(0x0c); encode_uleb128(out, 0);
                out.push(0x0b); // end loop
                out.push(0x0b); // end exit block
                ctx.ctrl_depth -= 2;
            }
            HirStmt::Break(_) => {
                if let Some(&(break_d, _)) = ctx.loop_stack.last() {
                    let rel = ctx.ctrl_depth - break_d;
                    out.push(0x0c);
                    encode_uleb128(out, rel as u64);
                }
            }
            HirStmt::Continue(_) => {
                if let Some(&(_, cont_d)) = ctx.loop_stack.last() {
                    let rel = ctx.ctrl_depth - cont_d;
                    out.push(0x0c);
                    encode_uleb128(out, rel as u64);
                }
            }
            HirStmt::Return { value, .. } => {
                if let Some(v) = value {
                    emit_wasm_expr(v, ctx, out)?;
                }
                out.push(0x0f); // return
            }
            HirStmt::Become { callee, args, .. } => {
                let param_tys = ctx.fn_sigs.get(callee).map(|s| s.0.clone());
                for (i, (_, a)) in args.iter().enumerate() {
                    emit_wasm_expr(a, ctx, out)?;
                    if let Some(pt) = param_tys.as_ref().and_then(|v| v.get(i)) {
                        emit_coerce(&a.ty, pt, out);
                    }
                }
                let fidx = *ctx
                    .fn_indices
                    .get(callee)
                    .ok_or_else(|| format!("unknown wasm callee `{}`", callee))?;
                out.push(0x10);
                encode_uleb128(out, fidx as u64);
                out.push(0x0f);
            }
            HirStmt::Expr(e) => {
                emit_wasm_expr(e, ctx, out)?;
                if e.ty != Ty::Void {
                    out.push(0x1a); // drop
                }
            }
            _ => {}
        }
    }
    if let Some(t) = &blk.tail_expr {
        emit_wasm_expr(t, ctx, out)?;
    }
    Ok(())
}

fn emit_wasm_expr(
    expr: &HirExpr,
    ctx: &mut WasmCtx<'_>,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    match &expr.kind {
        HirExprKind::IntLit(v) => {
            if is_i32_like(&expr.ty) {
                out.push(0x41); // i32.const
                encode_sleb128(out, *v as i32 as i64);
            } else {
                out.push(0x42); // i64.const
                encode_sleb128(out, *v);
            }
        }
        HirExprKind::FloatLit(v) => {
            if expr.ty == Ty::F32 {
                out.push(0x43); // f32.const
                out.extend_from_slice(&(*v as f32).to_le_bytes());
            } else {
                out.push(0x44); // f64.const
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        HirExprKind::BoolLit(b) => {
            out.push(0x41);
            encode_sleb128(out, if *b { 1 } else { 0 });
        }
        HirExprKind::StrLit(s) => {
            let &(off, _) = ctx
                .str_table
                .get(s)
                .ok_or_else(|| format!("missing interned string `{}`", s))?;
            out.push(0x41); // i32.const linear memory address
            encode_sleb128(out, off as i64);
        }
        HirExprKind::Var(n) => {
            let idx = ctx
                .locals
                .get(n)
                .ok_or_else(|| format!("unknown wasm local `{}`", n))?
                .0;
            out.push(0x20);
            encode_uleb128(out, idx as u64);
        }
        HirExprKind::Cast { expr: inner, to } => {
            emit_wasm_expr(inner, ctx, out)?;
            emit_coerce(&inner.ty, to, out);
        }
        HirExprKind::Unary { op, operand } => match op {
            UnaryOp::Neg => {
                if operand.ty == Ty::F64 {
                    emit_wasm_expr(operand, ctx, out)?;
                    out.push(0x9a); // f64.neg
                } else if operand.ty == Ty::F32 {
                    emit_wasm_expr(operand, ctx, out)?;
                    out.push(0x8c); // f32.neg
                } else if is_i32_like(&operand.ty) {
                    out.push(0x41); encode_sleb128(out, 0);
                    emit_wasm_expr(operand, ctx, out)?;
                    out.push(0x6b); // i32.sub
                } else {
                    out.push(0x42); encode_sleb128(out, 0);
                    emit_wasm_expr(operand, ctx, out)?;
                    out.push(0x7d); // i64.sub
                }
            }
            UnaryOp::Not => {
                emit_wasm_expr(operand, ctx, out)?;
                if is_i32_like(&operand.ty) {
                    out.push(0x45); // i32.eqz
                } else {
                    out.push(0x50); // i64.eqz
                }
            }
            UnaryOp::BitNot => {
                emit_wasm_expr(operand, ctx, out)?;
                if is_i32_like(&operand.ty) {
                    out.push(0x41); encode_sleb128(out, -1);
                    out.push(0x73); // i32.xor
                } else {
                    out.push(0x42); encode_sleb128(out, -1);
                    out.push(0x85); // i64.xor
                }
            }
        },
        HirExprKind::Binary { op, lhs, rhs } => {
            emit_wasm_expr(lhs, ctx, out)?;
            emit_wasm_expr(rhs, ctx, out)?;
            emit_coerce(&rhs.ty, &lhs.ty, out);
            emit_wasm_binop(*op, &lhs.ty, out)?;
        }
        HirExprKind::StrLen { str_expr } => {
            emit_str_len(str_expr, &expr.ty, ctx, out)?;
        }
        HirExprKind::Call { callee, args } => {
            if emit_wasm_intrinsic(callee, args, &expr.ty, ctx, out)? {
                return Ok(());
            }
            let param_tys = ctx.fn_sigs.get(callee).map(|s| s.0.clone());
            for (i, (_, a)) in args.iter().enumerate() {
                emit_wasm_expr(a, ctx, out)?;
                if let Some(pt) = param_tys.as_ref().and_then(|v| v.get(i)) {
                    emit_coerce(&a.ty, pt, out);
                }
            }
            let fidx = *ctx
                .fn_indices
                .get(callee)
                .ok_or_else(|| format!("unknown wasm function `{}`", callee))?;
            out.push(0x10);
            encode_uleb128(out, fidx as u64);
        }
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            emit_wasm_expr(cond, ctx, out)?;
            out.push(0x04);
            out.push(wasm_valtype(&expr.ty));
            ctx.ctrl_depth += 1;
            emit_wasm_block(then_block, ctx, out)?;
            out.push(0x05);
            emit_wasm_block(else_block, ctx, out)?;
            ctx.ctrl_depth -= 1;
            out.push(0x0b);
        }
        _ => return Err("unsupported expression in direct Wasm32 emitter".into()),
    }
    Ok(())
}

fn emit_str_len(
    str_expr: &HirExpr,
    ret_ty: &Ty,
    ctx: &mut WasmCtx<'_>,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    if let HirExprKind::StrLit(s) = &str_expr.kind {
        let len = s.len() as i64;
        if is_i32_like(ret_ty) {
            out.push(0x41);
            encode_sleb128(out, len);
        } else {
            out.push(0x42);
            encode_sleb128(out, len);
        }
        return Ok(());
    }
    // Scan NUL-terminated string in linear memory
    let p_idx = ctx.locals["__str_p"].0;
    let n_idx = ctx.locals["__str_n"].0;
    emit_wasm_expr(str_expr, ctx, out)?;
    emit_coerce(&str_expr.ty, &Ty::I32, out);
    out.push(0x21); encode_uleb128(out, p_idx as u64);
    out.push(0x41); encode_sleb128(out, 0);
    out.push(0x21); encode_uleb128(out, n_idx as u64);
    out.push(0x02); out.push(0x40); // block
    out.push(0x03); out.push(0x40); // loop
    out.push(0x20); encode_uleb128(out, p_idx as u64);
    out.push(0x20); encode_uleb128(out, n_idx as u64);
    out.push(0x6a); // i32.add
    out.push(0x2d); out.push(0x00); out.push(0x00); // i32.load8_u
    out.push(0x45); // i32.eqz
    out.push(0x0d); encode_uleb128(out, 1);
    out.push(0x20); encode_uleb128(out, n_idx as u64);
    out.push(0x41); encode_sleb128(out, 1);
    out.push(0x6a); // i32.add
    out.push(0x21); encode_uleb128(out, n_idx as u64);
    out.push(0x0c); encode_uleb128(out, 0);
    out.push(0x0b); // end loop
    out.push(0x0b); // end block
    out.push(0x20); encode_uleb128(out, n_idx as u64);
    emit_coerce(&Ty::I32, ret_ty, out);
    Ok(())
}

fn emit_ptr_addr_calc(
    ptr_expr: &HirExpr,
    idx_expr: &HirExpr,
    elem_ty: &Ty,
    ctx: &mut WasmCtx<'_>,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    emit_wasm_expr(ptr_expr, ctx, out)?;
    emit_coerce(&ptr_expr.ty, &Ty::I32, out);
    emit_wasm_expr(idx_expr, ctx, out)?;
    emit_coerce(&idx_expr.ty, &Ty::I32, out);
    let sz = elem_byte_size(elem_ty);
    if sz > 1 {
        out.push(0x41);
        encode_sleb128(out, sz as i64);
        out.push(0x6c); // i32.mul
    }
    out.push(0x6a); // i32.add
    Ok(())
}

fn emit_wasm_intrinsic(
    callee: &str,
    args: &[(ParamMode, HirExpr)],
    ret_ty: &Ty,
    ctx: &mut WasmCtx<'_>,
    out: &mut Vec<u8>,
) -> Result<bool, String> {
    match callee {
        "__ptr_from_addr" | "__ptr_cast" | "__str_as_ptr" => {
            let a = &args[0].1;
            emit_wasm_expr(a, ctx, out)?;
            emit_coerce(&a.ty, &Ty::I32, out);
            Ok(true)
        }
        "__ptr_addr" => {
            let a = &args[0].1;
            emit_wasm_expr(a, ctx, out)?;
            emit_coerce(&a.ty, &Ty::I64, out);
            Ok(true)
        }
        "__ptr_is_null" => {
            let a = &args[0].1;
            emit_wasm_expr(a, ctx, out)?;
            emit_coerce(&a.ty, &Ty::I32, out);
            out.push(0x45); // i32.eqz
            Ok(true)
        }
        "__ptr_offset" => {
            let ptr = &args[0].1;
            let idx = &args[1].1;
            let elem_ty = match &ptr.ty {
                Ty::Ptr { inner, .. } => inner.as_ref(),
                _ => &Ty::U8,
            };
            emit_ptr_addr_calc(ptr, idx, elem_ty, ctx, out)?;
            Ok(true)
        }
        "__ptr_read" => {
            let ptr = &args[0].1;
            let idx = &args[1].1;
            emit_ptr_addr_calc(ptr, idx, ret_ty, ctx, out)?;
            match ret_ty {
                Ty::U8 | Ty::Bool => { out.push(0x2d); out.push(0x00); out.push(0x00); } // i32.load8_u
                Ty::I32 | Ty::U32 | Ty::Ptr { .. } | Ty::Str => { out.push(0x28); out.push(0x02); out.push(0x00); } // i32.load
                Ty::F32 => { out.push(0x2a); out.push(0x02); out.push(0x00); } // f32.load
                Ty::F64 => { out.push(0x2b); out.push(0x03); out.push(0x00); } // f64.load
                _ => { out.push(0x29); out.push(0x03); out.push(0x00); } // i64.load
            }
            Ok(true)
        }
        "__ptr_write" => {
            let ptr = &args[0].1;
            let idx = &args[1].1;
            let val = &args[2].1;
            let elem_ty = match &ptr.ty {
                Ty::Ptr { inner, .. } => inner.as_ref(),
                _ => &val.ty,
            };
            emit_ptr_addr_calc(ptr, idx, elem_ty, ctx, out)?;
            emit_wasm_expr(val, ctx, out)?;
            emit_coerce(&val.ty, elem_ty, out);
            match elem_ty {
                Ty::U8 | Ty::Bool => { out.push(0x3a); out.push(0x00); out.push(0x00); } // i32.store8
                Ty::I32 | Ty::U32 | Ty::Ptr { .. } | Ty::Str => { out.push(0x36); out.push(0x02); out.push(0x00); } // i32.store
                Ty::F32 => { out.push(0x38); out.push(0x02); out.push(0x00); } // f32.store
                Ty::F64 => { out.push(0x39); out.push(0x03); out.push(0x00); } // f64.store
                _ => { out.push(0x37); out.push(0x03); out.push(0x00); } // i64.store
            }
            Ok(true)
        }
        "str_len" => {
            emit_str_len(&args[0].1, ret_ty, ctx, out)?;
            Ok(true)
        }
        "str_byte_at" | "str_byte_unchecked" => {
            let s = &args[0].1;
            let idx = &args[1].1;
            emit_wasm_expr(s, ctx, out)?;
            emit_coerce(&s.ty, &Ty::I32, out);
            emit_wasm_expr(idx, ctx, out)?;
            emit_coerce(&idx.ty, &Ty::I32, out);
            out.push(0x6a); // i32.add
            out.push(0x2d); out.push(0x00); out.push(0x00); // i32.load8_u
            emit_coerce(&Ty::I32, ret_ty, out);
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn emit_coerce(from: &Ty, to: &Ty, out: &mut Vec<u8>) {
    let f_vt = wasm_valtype(from);
    let t_vt = wasm_valtype(to);
    if f_vt == t_vt {
        return;
    }
    match (f_vt, t_vt) {
        (0x7e, 0x7f) => out.push(0xa7), // i32.wrap_i64
        (0x7f, 0x7e) => out.push(if is_unsigned(from) { 0xad } else { 0xac }), // i64.extend_i32_u/s
        (0x7c, 0x7e) => out.push(0xb0), // i64.trunc_f64_s
        (0x7e, 0x7c) => out.push(0xb9), // f64.convert_i64_s
        (0x7c, 0x7f) => out.push(0xaa), // i32.trunc_f64_s
        (0x7f, 0x7c) => out.push(0xb7), // f64.convert_i32_s
        (0x7d, 0x7f) => out.push(0xa8), // i32.trunc_f32_s
        (0x7f, 0x7d) => out.push(0xb2), // f32.convert_i32_s
        (0x7d, 0x7e) => out.push(0xae), // i64.trunc_f32_s
        (0x7e, 0x7d) => out.push(0xb4), // f32.convert_i64_s
        (0x7c, 0x7d) => out.push(0xb6), // f32.demote_f64
        (0x7d, 0x7c) => out.push(0xbb), // f64.promote_f32
        _ => {}
    }
}

fn emit_wasm_binop(op: BinOp, lhs_ty: &Ty, out: &mut Vec<u8>) -> Result<(), String> {
    let code = if *lhs_ty == Ty::F64 {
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
            _ => return Err("unsupported wasm f64 op".into()),
        }
    } else if *lhs_ty == Ty::F32 {
        match op {
            BinOp::Add => 0x92,
            BinOp::Sub => 0x93,
            BinOp::Mul => 0x94,
            BinOp::Div => 0x95,
            BinOp::Eq => 0x5b,
            BinOp::Ne => 0x5c,
            BinOp::Lt => 0x5d,
            BinOp::Gt => 0x5e,
            BinOp::Le => 0x5f,
            BinOp::Ge => 0x60,
            _ => return Err("unsupported wasm f32 op".into()),
        }
    } else if is_i32_like(lhs_ty) {
        match op {
            BinOp::Add => 0x6a,
            BinOp::Sub => 0x6b,
            BinOp::Mul => 0x6c,
            BinOp::Div => 0x6d,
            BinOp::Rem => 0x6f,
            BinOp::BitAnd | BinOp::And => 0x71,
            BinOp::BitOr | BinOp::Or => 0x72,
            BinOp::BitXor => 0x73,
            BinOp::Shl => 0x74,
            BinOp::Shr => 0x75,
            BinOp::Eq => 0x46,
            BinOp::Ne => 0x47,
            BinOp::Lt => 0x48,
            BinOp::Gt => 0x4a,
            BinOp::Le => 0x4c,
            BinOp::Ge => 0x4e,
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
