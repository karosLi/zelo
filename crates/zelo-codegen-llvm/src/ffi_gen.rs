use std::collections::{HashMap, HashSet};
use std::fmt::Write;

use zelo_syntax::ast::ParamMode;
use zelo_syntax::hir::{HirExpr, HirExprKind, HirExternFn, HirParam, HirProgram, HirStruct, Ty};

use crate::ir_gen::{llvm_ty, zero_literal, FnGen};

/// Collects deduplicated `(-l<lib>, -framework <fw>)` flags from `extern "C"` declarations.
pub fn collect_extern_link_flags(prog: &HirProgram) -> (Vec<String>, Vec<String>) {
    let mut libs = Vec::new();
    let mut seen_libs = HashSet::new();
    let mut frameworks = Vec::new();
    let mut seen_fws = HashSet::new();
    for ef in &prog.extern_fns {
        for l in &ef.link_libs {
            if seen_libs.insert(l.clone()) {
                libs.push(l.clone());
            }
        }
        for fw in &ef.link_frameworks {
            if seen_fws.insert(fw.clone()) {
                frameworks.push(fw.clone());
            }
        }
    }
    (libs, frameworks)
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum CStructAbi {
    HfaF32(usize),
    HfaF64(usize),
    Regs1,
    Regs2,
    Indirect,
}

fn align_up(offset: usize, align: usize) -> usize {
    let a = align.max(1);
    (offset + a - 1) & !(a - 1)
}

fn c_field_size_align(
    ty: &Ty,
    struct_map: &HashMap<String, &HirStruct>,
    leaves: &mut Vec<Ty>,
) -> (usize, usize) {
    match ty {
        Ty::Bool | Ty::U8 => {
            leaves.push(ty.clone());
            (1, 1)
        }
        Ty::I32 | Ty::U32 | Ty::F32 => {
            leaves.push(ty.clone());
            (4, 4)
        }
        Ty::I64 | Ty::U64 | Ty::F64 | Ty::Str | Ty::Ptr { .. } | Ty::Ref { .. } => {
            leaves.push(ty.clone());
            (8, 8)
        }
        Ty::Struct(sname) => {
            if let Some(hs) = struct_map.get(sname) {
                let mut off = 0usize;
                let mut max_align = 1usize;
                for (_, fty) in &hs.fields {
                    let (fsz, fal) = c_field_size_align(fty, struct_map, leaves);
                    max_align = max_align.max(fal);
                    off = align_up(off, fal) + fsz;
                }
                (align_up(off, max_align).max(1), max_align)
            } else {
                leaves.push(Ty::I64);
                (8, 8)
            }
        }
        _ => {
            leaves.push(Ty::I64);
            (8, 8)
        }
    }
}

fn classify_c_struct_abi(sname: &str, struct_map: &HashMap<String, &HirStruct>) -> CStructAbi {
    let mut leaves = Vec::new();
    let (size, _) = c_field_size_align(&Ty::Struct(sname.to_string()), struct_map, &mut leaves);
    if cfg!(target_arch = "aarch64") && (1..=4).contains(&leaves.len()) {
        if leaves.iter().all(|t| *t == Ty::F32) {
            return CStructAbi::HfaF32(leaves.len());
        }
        if leaves.iter().all(|t| *t == Ty::F64) {
            return CStructAbi::HfaF64(leaves.len());
        }
    }
    if size <= 8 {
        CStructAbi::Regs1
    } else if size <= 16 {
        CStructAbi::Regs2
    } else {
        CStructAbi::Indirect
    }
}

fn format_c_symbol(sym: &str) -> String {
    if !sym.is_empty()
        && sym
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.')
    {
        format!("@{}", sym)
    } else {
        format!("@\"{}\"", sym.replace('\\', "\\\\").replace('"', "\\\""))
    }
}

fn c_param_abi_decl(p: &HirParam, struct_map: &HashMap<String, &HirStruct>) -> String {
    if matches!(p.mode, ParamMode::Mut | ParamMode::Ref) {
        return "ptr".to_string();
    }
    match &p.ty {
        Ty::Bool => "i1 zeroext".to_string(),
        Ty::U8 => "i8 zeroext".to_string(),
        Ty::I32 | Ty::U32 => "i32".to_string(),
        Ty::I64 | Ty::U64 => "i64".to_string(),
        Ty::F32 => "float".to_string(),
        Ty::F64 => "double".to_string(),
        Ty::Str | Ty::Ptr { .. } | Ty::Ref { .. } => "ptr".to_string(),
        Ty::Struct(sname) => match classify_c_struct_abi(sname, struct_map) {
            CStructAbi::HfaF32(n) => format!("[{} x float]", n),
            CStructAbi::HfaF64(n) => format!("[{} x double]", n),
            CStructAbi::Regs1 => "i64".to_string(),
            CStructAbi::Regs2 => "[2 x i64]".to_string(),
            CStructAbi::Indirect => {
                if cfg!(target_arch = "aarch64") {
                    "ptr".to_string()
                } else {
                    format!("ptr byval(%struct.{}) align 8", sname)
                }
            }
        },
        other => llvm_ty(other),
    }
}

/// Returns `(llvm_ret_ty_str, optional_sret_struct_name)`.
fn c_ret_abi_decl(
    ret_ty: &Ty,
    struct_map: &HashMap<String, &HirStruct>,
) -> (String, Option<String>) {
    match ret_ty {
        Ty::Void => ("void".to_string(), None),
        Ty::Bool => ("zeroext i1".to_string(), None),
        Ty::U8 => ("zeroext i8".to_string(), None),
        Ty::I32 | Ty::U32 => ("i32".to_string(), None),
        Ty::I64 | Ty::U64 => ("i64".to_string(), None),
        Ty::F32 => ("float".to_string(), None),
        Ty::F64 => ("double".to_string(), None),
        Ty::Str | Ty::Ptr { .. } | Ty::Ref { .. } => ("ptr".to_string(), None),
        Ty::Struct(sname) => match classify_c_struct_abi(sname, struct_map) {
            CStructAbi::HfaF32(_) | CStructAbi::HfaF64(_) => (format!("%struct.{}", sname), None),
            CStructAbi::Regs1 => ("i64".to_string(), None),
            CStructAbi::Regs2 => ("[2 x i64]".to_string(), None),
            CStructAbi::Indirect => ("void".to_string(), Some(sname.clone())),
        },
        other => (llvm_ty(other), None),
    }
}

/// Emits top-level `declare` lines for all `extern "C"` functions in `prog`.
pub(crate) fn emit_extern_decls(
    out: &mut String,
    prog: &HirProgram,
    struct_map: &HashMap<String, &HirStruct>,
) {
    if prog.extern_fns.is_empty() {
        return;
    }
    out.push_str("; Outbound `extern \"C\"` FFI declarations\n");
    out.push_str("@__zelo_ffi_empty_str = private unnamed_addr constant [1 x i8] c\"\\00\", align 1\n");
    let mut emitted_syms = HashSet::new();
    for ef in &prog.extern_fns {
        if !emitted_syms.insert(ef.c_symbol.clone()) {
            continue;
        }
        let (ret_decl, sret_opt) = c_ret_abi_decl(&ef.ret_ty, struct_map);
        let mut pdecls = Vec::with_capacity(ef.params.len() + 1);
        if let Some(sname) = sret_opt {
            pdecls.push(format!("ptr sret(%struct.{}) align 8", sname));
        }
        for p in &ef.params {
            pdecls.push(c_param_abi_decl(p, struct_map));
        }
        let _ = writeln!(
            out,
            "declare {} {}({})",
            ret_decl,
            format_c_symbol(&ef.c_symbol),
            pdecls.join(", ")
        );
    }
    out.push('\n');
}

/// Handles raw pointer extraction/manipulation intrinsics (`__as_ptr`, `__as_mut_ptr`,
/// `__str_as_ptr`, `__ptr_null`, `__ptr_is_null`, `__ptr_addr`, `__ptr_from_addr`,
/// `__ptr_cast`, `__ptr_offset`, `__ptr_read`, `__ptr_write`) and outbound `extern "C"` calls.
pub(crate) fn try_emit_ffi_or_ptr_call(
    fg: &mut FnGen<'_, '_>,
    callee: &str,
    args: &[(ParamMode, HirExpr)],
    ret_ty: &Ty,
) -> Option<String> {
    match callee {
        "__as_ptr" | "__as_mut_ptr" if args.len() == 1 => {
            fg.emit_gpu_sync_if_dirty();
            let rec = &args[0].1;
            if let HirExprKind::Var(n) = &rec.kind {
                return Some(fg.load_vec_data_ptr(n));
            }
            let vv = fg.emit_expr(rec);
            let dp = fg.fresh_tmp();
            let _ = writeln!(fg.body, "  {} = extractvalue %ZeloVec {}, 2", dp, vv);
            return Some(dp);
        }
        "__str_as_ptr" if args.len() == 1 => {
            return Some(fg.emit_expr(&args[0].1));
        }
        "__ptr_null" => {
            return Some("null".to_string());
        }
        "__ptr_is_null" if args.len() == 1 => {
            let pv = fg.emit_expr(&args[0].1);
            let r = fg.fresh_tmp();
            let _ = writeln!(fg.body, "  {} = icmp eq ptr {}, null", r, pv);
            return Some(r);
        }
        "__ptr_addr" if args.len() == 1 => {
            let pv = fg.emit_expr(&args[0].1);
            let r = fg.fresh_tmp();
            let _ = writeln!(fg.body, "  {} = ptrtoint ptr {} to i64", r, pv);
            return Some(r);
        }
        "__ptr_from_addr" if args.len() == 1 => {
            let av = fg.emit_expr(&args[0].1);
            let r = fg.fresh_tmp();
            let _ = writeln!(fg.body, "  {} = inttoptr i64 {} to ptr", r, av);
            return Some(r);
        }
        "__ptr_cast" if args.len() == 1 => {
            return Some(fg.emit_expr(&args[0].1));
        }
        "__ptr_offset" if args.len() == 2 => {
            let pv = fg.emit_expr(&args[0].1);
            let idx = fg.emit_expr(&args[1].1);
            let elem_ty = match &args[0].1.ty {
                Ty::Ptr { inner, .. } => inner.as_ref(),
                _ => &Ty::U8,
            };
            let lty = if *elem_ty == Ty::Void {
                "i8".to_string()
            } else {
                llvm_ty(elem_ty)
            };
            let r = fg.fresh_tmp();
            let _ = writeln!(fg.body, "  {} = getelementptr {}, ptr {}, i64 {}", r, lty, pv, idx);
            return Some(r);
        }
        "__ptr_read" if args.len() == 2 => {
            let pv = fg.emit_expr(&args[0].1);
            let idx = fg.emit_expr(&args[1].1);
            let lty = llvm_ty(ret_ty);
            let ep = fg.fresh_tmp();
            let r = fg.fresh_tmp();
            let _ = writeln!(fg.body, "  {} = getelementptr {}, ptr {}, i64 {}", ep, lty, pv, idx);
            let _ = writeln!(fg.body, "  {} = load {}, ptr {}", r, lty, ep);
            return Some(r);
        }
        "__ptr_write" if args.len() == 3 => {
            let pv = fg.emit_expr(&args[0].1);
            let idx = fg.emit_expr(&args[1].1);
            let val_raw = fg.emit_expr(&args[2].1);
            let elem_ty = match &args[0].1.ty {
                Ty::Ptr { inner, .. } => inner.clone(),
                _ => Box::new(args[2].1.ty.clone()),
            };
            let val = fg.coerce_val(&val_raw, &args[2].1.ty, &elem_ty);
            let lty = llvm_ty(&elem_ty);
            let ep = fg.fresh_tmp();
            let _ = writeln!(fg.body, "  {} = getelementptr {}, ptr {}, i64 {}", ep, lty, pv, idx);
            let _ = writeln!(fg.body, "  store {} {}, ptr {}", lty, val, ep);
            return Some("0".to_string());
        }
        _ => {}
    }

    let ef: HirExternFn = fg
        .mctx
        .prog
        .extern_fns
        .iter()
        .find(|e| e.name == callee)?
        .clone();

    fg.emit_gpu_sync_if_dirty();

    let (ret_decl, sret_opt) = c_ret_abi_decl(&ef.ret_ty, &fg.mctx.struct_map);
    let mut call_args = Vec::with_capacity(args.len() + 1);
    let mut sret_slot = String::new();
    if let Some(ref sname) = sret_opt {
        sret_slot = fg.alloca_raw("ffi_sret", &format!("%struct.{}", sname), 8);
        call_args.push(format!("ptr sret(%struct.{}) align 8 {}", sname, sret_slot));
    }

    for (idx, (_, a)) in args.iter().enumerate() {
        let Some(p) = ef.params.get(idx) else {
            break;
        };
        if matches!(p.mode, ParamMode::Mut | ParamMode::Ref) {
            if let HirExprKind::Var(n) = &a.kind {
                if let Some(slot) = fg.locals.get(n) {
                    call_args.push(format!("ptr {}", slot.ptr));
                    continue;
                }
            }
            if crate::ir_gen::is_place_expr(a) {
                if let Some(ptr) = fg.resolve_place_expr_ptr(a) {
                    call_args.push(format!("ptr {}", ptr));
                    continue;
                }
            }
            let v = fg.emit_expr(a);
            let tmp = fg.alloca_entry("ffi_ref", &a.ty);
            let _ = writeln!(fg.body, "  store {} {}, ptr {}", llvm_ty(&a.ty), v, tmp);
            call_args.push(format!("ptr {}", tmp));
            continue;
        }

        match &p.ty {
            Ty::Struct(sname) => {
                let abi = classify_c_struct_abi(sname, &fg.mctx.struct_map);
                let sv = fg.emit_expr(a);
                let sty = format!("%struct.{}", sname);
                match abi {
                    CStructAbi::HfaF32(n) => {
                        let arr_ty = format!("[{} x float]", n);
                        let slot = fg.alloca_raw("ffi_hfa32", &sty, 8);
                        let _ = writeln!(fg.body, "  store {} {}, ptr {}, align 8", sty, sv, slot);
                        let packed = fg.fresh_tmp();
                        let _ = writeln!(fg.body, "  {} = load {}, ptr {}, align 8", packed, arr_ty, slot);
                        call_args.push(format!("{} {}", arr_ty, packed));
                    }
                    CStructAbi::HfaF64(n) => {
                        let arr_ty = format!("[{} x double]", n);
                        let slot = fg.alloca_raw("ffi_hfa64", &sty, 8);
                        let _ = writeln!(fg.body, "  store {} {}, ptr {}, align 8", sty, sv, slot);
                        let packed = fg.fresh_tmp();
                        let _ = writeln!(fg.body, "  {} = load {}, ptr {}, align 8", packed, arr_ty, slot);
                        call_args.push(format!("{} {}", arr_ty, packed));
                    }
                    CStructAbi::Regs1 => {
                        let slot = fg.alloca_raw("ffi_r1", "i64", 8);
                        let _ = writeln!(fg.body, "  store i64 0, ptr {}, align 8", slot);
                        let _ = writeln!(fg.body, "  store {} {}, ptr {}, align 8", sty, sv, slot);
                        let packed = fg.fresh_tmp();
                        let _ = writeln!(fg.body, "  {} = load i64, ptr {}, align 8", packed, slot);
                        call_args.push(format!("i64 {}", packed));
                    }
                    CStructAbi::Regs2 => {
                        let slot = fg.alloca_raw("ffi_r2", "[2 x i64]", 8);
                        let _ = writeln!(fg.body, "  store [2 x i64] zeroinitializer, ptr {}, align 8", slot);
                        let _ = writeln!(fg.body, "  store {} {}, ptr {}, align 8", sty, sv, slot);
                        let packed = fg.fresh_tmp();
                        let _ = writeln!(fg.body, "  {} = load [2 x i64], ptr {}, align 8", packed, slot);
                        call_args.push(format!("[2 x i64] {}", packed));
                    }
                    CStructAbi::Indirect => {
                        let slot = fg.alloca_raw("ffi_ind", &sty, 8);
                        let _ = writeln!(fg.body, "  store {} {}, ptr {}, align 8", sty, sv, slot);
                        if cfg!(target_arch = "aarch64") {
                            call_args.push(format!("ptr {}", slot));
                        } else {
                            call_args.push(format!("ptr byval({}) align 8 {}", sty, slot));
                        }
                    }
                }
            }
            Ty::Bool => {
                let raw = fg.emit_expr(a);
                let cv = fg.coerce_val(&raw, &a.ty, &Ty::Bool);
                call_args.push(format!("i1 zeroext {}", cv));
            }
            Ty::U8 => {
                let raw = fg.emit_expr(a);
                let cv = fg.coerce_val(&raw, &a.ty, &Ty::U8);
                call_args.push(format!("i8 zeroext {}", cv));
            }
            other => {
                let raw = fg.emit_expr(a);
                let cv = fg.coerce_val(&raw, &a.ty, other);
                call_args.push(format!("{} {}", llvm_ty(other), cv));
            }
        }
    }

    let c_sym = format_c_symbol(&ef.c_symbol);
    let args_joined = call_args.join(", ");

    if let Some(sname) = sret_opt {
        let _ = writeln!(fg.body, "  call void {}({})", c_sym, args_joined);
        let res = fg.fresh_tmp();
        let _ = writeln!(
            fg.body,
            "  {} = load %struct.{}, ptr {}, align 8",
            res, sname, sret_slot
        );
        return Some(res);
    }

    if ef.ret_ty == Ty::Void {
        let _ = writeln!(fg.body, "  call void {}({})", c_sym, args_joined);
        return Some("0".to_string());
    }

    let raw_ret = fg.fresh_tmp();
    let _ = writeln!(
        fg.body,
        "  {} = call {} {}({})",
        raw_ret, ret_decl, c_sym, args_joined
    );

    match &ef.ret_ty {
        Ty::Struct(sname) => {
            let abi = classify_c_struct_abi(sname, &fg.mctx.struct_map);
            let sty = format!("%struct.{}", sname);
            match abi {
                CStructAbi::HfaF32(_) | CStructAbi::HfaF64(_) => Some(raw_ret),
                CStructAbi::Regs1 => {
                    let slot = fg.alloca_raw("ffi_ret1", "i64", 8);
                    let _ = writeln!(fg.body, "  store i64 {}, ptr {}, align 8", raw_ret, slot);
                    let res = fg.fresh_tmp();
                    let _ = writeln!(fg.body, "  {} = load {}, ptr {}, align 8", res, sty, slot);
                    Some(res)
                }
                CStructAbi::Regs2 => {
                    let slot = fg.alloca_raw("ffi_ret2", "[2 x i64]", 8);
                    let _ = writeln!(fg.body, "  store [2 x i64] {}, ptr {}, align 8", raw_ret, slot);
                    let res = fg.fresh_tmp();
                    let _ = writeln!(fg.body, "  {} = load {}, ptr {}, align 8", res, sty, slot);
                    Some(res)
                }
                CStructAbi::Indirect => Some(zero_literal(ret_ty)),
            }
        }
        Ty::Str => {
            // Safely coerce C `NULL` to `""` when declared as returning non-nullable Zelo `str`
            // (`Ptr<u8>` preserves raw `NULL` for `.is_null()` checks).
            let is_null = fg.fresh_tmp();
            let safe_ptr = fg.fresh_tmp();
            let _ = writeln!(fg.body, "  {} = icmp eq ptr {}, null", is_null, raw_ret);
            let _ = writeln!(
                fg.body,
                "  {} = select i1 {}, ptr @__zelo_ffi_empty_str, ptr {}",
                safe_ptr, is_null, raw_ret
            );
            Some(safe_ptr)
        }
        _ => Some(raw_ret),
    }
}
