use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt::Write;
use std::path::Path;

use zelo_syntax::ast::{AssignOp, BinOp, ExecSpace, ParamMode, ReduceOp, UnaryOp};
use zelo_syntax::diag::Span;
use zelo_syntax::hir::*;
use zelo_verify::ProofReport;

use crate::drop_gen::{
    DropGlueRegistry, enum_has_aggregate_payload, enum_max_i64_slots, ty_byte_size, ty_i64_slots,
    ty_needs_drop,
};
use crate::dwarf_gen::{DwarfBuilder, VEC_PUSH_BRANCH_PROF_ID, attach_dbg_to_new_lines, stmt_span};
use crate::msl_gen::{emit_msl_gpu_for, emit_msl_gpu_for_2d, emit_msl_gpu_reduce, GpuPtrBinding};

/// Emits high-performance LLVM 22 IR from a monomorphized `HirProgram` + `ProofReport`.
///
/// Highlights:
/// - **First-class SoA `table` layout**: 64-byte-aligned separate column arrays.
/// - **`par for` & `par reduce` outlining**: generates a dedicated inner SIMD kernel whose
///   captured column pointers are marked **`ptr noalias align 64`** so LLVM 22 emits full
///   unrolled ARM64 NEON / AVX2 vector loops with zero alias-check fallbacks, dispatched
///   across all CPU cores via `zelo_par_for` / `zelo_par_reduce_*`!
/// - **DBM-proved bounds check elision**: statically proved `Vec` & `table` indices emit
///   pure `getelementptr inbounds` with zero runtime bounds branch!
/// - **`become` O(1)-stack tail calls**: emits `musttail call fastcc`!
pub struct EmittedLlvm {
    pub ir: String,
    pub combined_msl: String,
}

pub fn emit_llvm_ir(prog: &HirProgram, proofs: &ProofReport) -> String {
    emit_llvm_ir_with_metal_and_source(prog, proofs, None, None).ir
}

pub fn emit_llvm_ir_with_source(
    prog: &HirProgram,
    proofs: &ProofReport,
    source_path: Option<&Path>,
) -> String {
    emit_llvm_ir_with_metal_and_source(prog, proofs, None, source_path).ir
}

pub fn emit_llvm_ir_with_metal(
    prog: &HirProgram,
    proofs: &ProofReport,
    aot_metallib: Option<&[u8]>,
) -> EmittedLlvm {
    emit_llvm_ir_with_metal_and_source(prog, proofs, aot_metallib, None)
}

pub fn emit_llvm_ir_with_metal_and_source(
    prog: &HirProgram,
    proofs: &ProofReport,
    aot_metallib: Option<&[u8]>,
    source_path: Option<&Path>,
) -> EmittedLlvm {
    emit_llvm_ir_with_metal_source_and_opts(prog, proofs, aot_metallib, source_path, false)
}

#[derive(Debug, Clone, Copy, Default)]
pub struct LlvmCodegenOpts {
    pub no_c_runtime: bool,
    pub strict_fp: bool,
}

pub fn emit_llvm_ir_with_metal_source_and_opts(
    prog: &HirProgram,
    proofs: &ProofReport,
    aot_metallib: Option<&[u8]>,
    source_path: Option<&Path>,
    no_c_runtime: bool,
) -> EmittedLlvm {
    emit_llvm_ir_with_codegen_opts(
        prog,
        proofs,
        aot_metallib,
        source_path,
        LlvmCodegenOpts {
            no_c_runtime,
            strict_fp: false,
        },
    )
}

pub fn emit_llvm_ir_with_codegen_opts(
    prog: &HirProgram,
    proofs: &ProofReport,
    aot_metallib: Option<&[u8]>,
    source_path: Option<&Path>,
    opts: LlvmCodegenOpts,
) -> EmittedLlvm {
    let mut ctx = ModuleCtx::new(prog, proofs, false, source_path, opts.no_c_runtime, opts.strict_fp);
    let ir = ctx.emit_module(aot_metallib);
    let combined_msl = ctx.build_combined_msl();
    EmittedLlvm { ir, combined_msl }
}

pub fn emit_llvm_ir_for_library(
    prog: &HirProgram,
    proofs: &ProofReport,
    aot_metallib: Option<&[u8]>,
) -> EmittedLlvm {
    emit_llvm_ir_for_library_with_source(prog, proofs, aot_metallib, None)
}

pub fn emit_llvm_ir_for_library_with_source(
    prog: &HirProgram,
    proofs: &ProofReport,
    aot_metallib: Option<&[u8]>,
    source_path: Option<&Path>,
) -> EmittedLlvm {
    let mut ctx = ModuleCtx::new(prog, proofs, true, source_path, false, false);
    let ir = ctx.emit_module(aot_metallib);
    let combined_msl = ctx.build_combined_msl();
    EmittedLlvm { ir, combined_msl }
}

/// Returns root-module functions exported by a C ABI library (`pub fn` if any exist, else
/// all non-`main` top-level user functions; never imported `mod_*`/`std_*` or `__`-mangled helpers).
pub fn exported_library_fns(prog: &HirProgram) -> Vec<&HirFn> {
    let is_root_user_fn = |f: &&HirFn| {
        f.name != "main"
            && !f.name.starts_with("__")
            && !f.name.starts_with("mod_")
            && !f.name.starts_with("std_")
            && !f.name.contains("__")
    };
    let has_pub = prog.functions.iter().any(|f| is_root_user_fn(&f) && f.is_pub);
    prog.functions
        .iter()
        .filter(|f| {
            if !is_root_user_fn(f) {
                return false;
            }
            if has_pub {
                f.is_pub
            } else {
                true
            }
        })
        .collect()
}

fn c_safe_ident(name: &str) -> String {
    const C_KEYWORDS: &[&str] = &[
        "auto", "break", "case", "char", "const", "continue", "default", "do", "double", "else",
        "enum", "extern", "float", "for", "goto", "if", "inline", "int", "long", "register",
        "restrict", "return", "short", "signed", "sizeof", "static", "struct", "switch", "typedef",
        "union", "unsigned", "void", "volatile", "while", "class", "namespace", "template",
        "typename", "operator", "new", "delete", "this", "public", "private", "protected",
        "virtual", "bool", "true", "false", "nullptr",
    ];
    if C_KEYWORDS.contains(&name) {
        format!("{}_p", name)
    } else {
        name.to_string()
    }
}

/// Scalar C types whose register ABI matches LLVM `ccc` identically across ARM64 AAPCS64 & x86-64 SysV.
/// `Ty::F16` is intentionally excluded from direct scalar passing (`half` in `h0` vs `uint16_t` in `w0`);
/// use `Slice<f16>` or `ZeloStruct` fields for 16-bit half storage in memory.
fn c_abi_scalar_ty(ty: &Ty) -> Option<&'static str> {
    Some(match ty {
        Ty::I64 => "int64_t",
        Ty::I32 => "int32_t",
        Ty::U64 => "uint64_t",
        Ty::U32 => "uint32_t",
        Ty::U8 => "uint8_t",
        Ty::F64 => "double",
        Ty::F32 => "float",
        Ty::Bool => "bool",
        Ty::Str => "const char*",
        Ty::Void => "void",
        _ => return None,
    })
}

/// Memory element C types (includes `Ty::F16 -> uint16_t` for 2-byte IEEE 754 binary16 storage in slices/tables/structs).
fn c_mem_scalar_ty(ty: &Ty) -> Option<&'static str> {
    if *ty == Ty::F16 {
        return Some("uint16_t");
    }
    c_abi_scalar_ty(ty)
}

fn c_slice_struct_name(elem: &Ty) -> Option<&'static str> {
    Some(match elem {
        Ty::F32 => "ZeloSlice_f32",
        Ty::F64 => "ZeloSlice_f64",
        Ty::I64 => "ZeloSlice_i64",
        Ty::I32 => "ZeloSlice_i32",
        Ty::U64 => "ZeloSlice_u64",
        Ty::U32 => "ZeloSlice_u32",
        Ty::U8 => "ZeloSlice_u8",
        Ty::F16 => "ZeloSlice_f16",
        Ty::Bool => "ZeloSlice_bool",
        _ => return None,
    })
}

fn validate_c_abi_struct(
    sname: &str,
    struct_map: &HashMap<&str, &HirStruct>,
    visiting: &mut HashSet<String>,
    valid: &mut HashSet<String>,
    order: &mut Vec<String>,
) -> Result<(), String> {
    if valid.contains(sname) {
        return Ok(());
    }
    if !visiting.insert(sname.to_string()) {
        return Err(format!("C ABI struct `{}` contains a cyclic definition", sname));
    }
    let Some(st) = struct_map.get(sname) else {
        return Err(format!("C ABI references unknown struct `{}`", sname));
    };
    for (fname, fty) in &st.fields {
        match fty {
            Ty::Struct(inner) if !inner.starts_with("__") => {
                validate_c_abi_struct(inner, struct_map, visiting, valid, order)?;
            }
            Ty::Slice(elem) | Ty::Vec(elem) if c_slice_struct_name(elem).is_some() => {}
            other if c_mem_scalar_ty(other).is_some() && *other != Ty::Void => {}
            other => {
                return Err(format!(
                    "C ABI struct `{}` field `{}` has unsupported C ABI type `{:?}`",
                    sname, fname, other
                ));
            }
        }
    }
    visiting.remove(sname);
    valid.insert(sname.to_string());
    order.push(sname.to_string());
    Ok(())
}

/// Validates that every exported function in `--lib` mode uses strictly cross-platform-safe C ABI types
/// (rejecting by-value aggregate/slice returns, by-value struct params, `mut Vec<T>` host-free risks,
/// bare `f16` scalars, and structs with unsupported fields instead of emitting broken C headers).
pub fn validate_c_abi_exports(prog: &HirProgram) -> Result<(), String> {
    let struct_map: HashMap<&str, &HirStruct> =
        prog.structs.iter().map(|s| (s.name.as_str(), s)).collect();
    let mut visiting = HashSet::new();
    let mut valid_structs = HashSet::new();
    let mut order = Vec::new();

    for f in exported_library_fns(prog) {
        if c_abi_scalar_ty(&f.ret_ty).is_none() {
            return Err(format!(
                "C ABI export `pub fn {}` cannot return `{:?}` directly across C ABI; write results into a `mut Slice<T>` or `mut Struct` parameter instead",
                f.name, f.ret_ty
            ));
        }
        for p in &f.params {
            match &p.ty {
                Ty::Vec(elem) => {
                    if matches!(p.mode, ParamMode::Mut) {
                        return Err(format!(
                            "C ABI export `pub fn {}` parameter `{}` cannot be `mut Vec<{:?}>` (resizing would free host-owned memory); use `mut Slice<{:?}>` for fixed-length in-place mutation",
                            f.name, p.name, elem, elem
                        ));
                    }
                    if c_slice_struct_name(elem).is_none() {
                        return Err(format!(
                            "C ABI export `pub fn {}` parameter `{}` has unsupported Vec element type `{:?}`",
                            f.name, p.name, elem
                        ));
                    }
                }
                Ty::Slice(elem) => {
                    if c_slice_struct_name(elem).is_none() {
                        return Err(format!(
                            "C ABI export `pub fn {}` parameter `{}` has unsupported Slice element type `{:?}`",
                            f.name, p.name, elem
                        ));
                    }
                }
                Ty::Table(_) => {}
                Ty::Struct(sname) if !sname.starts_with("__") => {
                    if !is_by_ref_param(p) {
                        return Err(format!(
                            "C ABI export `pub fn {}` must pass struct `{}` as `ref` or `mut` pointer (`ref {}` / `mut {}`) for cross-platform C ABI compatibility",
                            f.name, sname, p.name, p.name
                        ));
                    }
                    validate_c_abi_struct(
                        sname,
                        &struct_map,
                        &mut visiting,
                        &mut valid_structs,
                        &mut order,
                    )?;
                }
                other => {
                    if c_abi_scalar_ty(other).is_none() || *other == Ty::Void {
                        return Err(format!(
                            "C ABI export `pub fn {}` parameter `{}` has unsupported C ABI type `{:?}` (for `f16`, pass `Slice<f16>` or cast via `f32`)",
                            f.name, p.name, other
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

fn c_param_decl(p: &HirParam) -> Option<String> {
    let by_ref = is_by_ref_param(p);
    let is_const = !matches!(p.mode, ParamMode::Mut);
    let pname = c_safe_ident(&p.name);
    match &p.ty {
        Ty::Slice(elem) | Ty::Vec(elem) => {
            if matches!(&p.ty, Ty::Vec(_)) && !is_const {
                return None;
            }
            let sname = c_slice_struct_name(elem)?;
            let qual = if is_const { "const " } else { "" };
            Some(format!("{}{}* {}", qual, sname, pname))
        }
        Ty::Table(tname) => {
            let qual = if is_const { "const " } else { "" };
            Some(format!("{}ZeloTable_{}* {}", qual, tname, pname))
        }
        Ty::Struct(sname) if !sname.starts_with("__") => {
            if !by_ref {
                return None;
            }
            let qual = if is_const { "const " } else { "" };
            Some(format!("{}ZeloStruct_{}* {}", qual, sname, pname))
        }
        other => {
            let cty = c_abi_scalar_ty(other)?;
            if *other == Ty::Void {
                return None;
            }
            if by_ref {
                if *other == Ty::Str {
                    if is_const {
                        Some(format!("const char* const* {}", pname))
                    } else {
                        Some(format!("const char** {}", pname))
                    }
                } else {
                    let qual = if is_const { "const " } else { "" };
                    Some(format!("{}{}* {}", qual, cty, pname))
                }
            } else {
                Some(format!("{} {}", cty, pname))
            }
        }
    }
}

fn c_ret_ty(ty: &Ty) -> Option<String> {
    c_abi_scalar_ty(ty).map(|s| s.to_string())
}

/// Generates a self-contained C99/C11 + C++ header matching the exact LLVM ABI of `--lib`.
pub fn emit_c_header(prog: &HirProgram, guard: &str, uses_gpu: bool) -> String {
    let mut out = String::with_capacity(2048);
    let _ = writeln!(out, "/* Auto-generated by Zelo C ABI (`zelo build --lib`). Do not edit manually. */");
    let _ = writeln!(out, "/*");
    let _ = writeln!(out, " * ABI & Ownership Contract:");
    let _ = writeln!(out, " *  - `ZeloSlice_<T>`, `ZeloTable_<Name>`, and `ZeloStruct_<Name>` are caller-owned descriptors passed by pointer.");
    let _ = writeln!(out, " *  - Allocate buffers with `zelo_alloc_unified(bytes)` (16 KiB VM-page-aligned) for zero-copy");
    let _ = writeln!(out, " *    Apple Silicon Metal 4 GPU access without host-to-device copies, and free with `zelo_free_unified`.");
    let _ = writeln!(out, " *  - Read-only `const` host inputs (including static `.rodata`) are never written back by Metal staging.");
    let _ = writeln!(out, " *  - Call `zelo_gpu_sync()` (or sync inside the Zelo kernel) before reading GPU-written buffers on CPU.");
    let _ = writeln!(out, " */");
    let _ = writeln!(out, "#ifndef {}", guard);
    let _ = writeln!(out, "#define {}\n", guard);
    out.push_str("#include <stdbool.h>\n#include <stddef.h>\n#include <stdint.h>\n\n");
    out.push_str("#ifdef __cplusplus\nextern \"C\" {\n#endif\n\n");

    // Standard slice/vec ABI descriptors (exact match for LLVM `%ZeloVec = type { i64, i64, ptr }`)
    for (sname, c_elem) in [
        ("ZeloSlice_f32", "float"),
        ("ZeloSlice_f64", "double"),
        ("ZeloSlice_i64", "int64_t"),
        ("ZeloSlice_i32", "int32_t"),
        ("ZeloSlice_u64", "uint64_t"),
        ("ZeloSlice_u32", "uint32_t"),
        ("ZeloSlice_u8", "uint8_t"),
        ("ZeloSlice_f16", "uint16_t"),
        ("ZeloSlice_bool", "bool"),
    ] {
        let _ = writeln!(
            out,
            "typedef struct {{ int64_t len; int64_t cap; {}* data; }} {};",
            c_elem, sname
        );
    }
    out.push('\n');

    // User SoA `table` descriptors (exact match for LLVM `%table.<Name> = type { i64, i64, ptr, ... }`)
    for tbl in &prog.tables {
        let _ = writeln!(out, "typedef struct {{");
        out.push_str("    int64_t len;\n    int64_t cap;\n");
        for (cname, cty) in &tbl.columns {
            let elem = c_mem_scalar_ty(cty).unwrap_or("void");
            let _ = writeln!(out, "    {}* {};", elem, c_safe_ident(cname));
        }
        let _ = writeln!(out, "}} ZeloTable_{};\n", tbl.name);
    }

    // Valid C-ABI user structs emitted in topological dependency order (zero dropped fields!)
    let struct_map: HashMap<&str, &HirStruct> =
        prog.structs.iter().map(|s| (s.name.as_str(), s)).collect();
    let mut visiting = HashSet::new();
    let mut valid_structs = HashSet::new();
    let mut struct_order = Vec::new();
    for st in &prog.structs {
        if st.name.starts_with("__") {
            continue;
        }
        let _ = validate_c_abi_struct(
            &st.name,
            &struct_map,
            &mut visiting,
            &mut valid_structs,
            &mut struct_order,
        );
    }
    for sname in &struct_order {
        if let Some(st) = struct_map.get(sname.as_str()) {
            let _ = writeln!(out, "typedef struct {{");
            if st.fields.is_empty() {
                out.push_str("    uint8_t _empty;\n");
            } else {
                for (fname, fty) in &st.fields {
                    let safe_f = c_safe_ident(fname);
                    match fty {
                        Ty::Struct(inner) => {
                            let _ = writeln!(out, "    ZeloStruct_{} {};", inner, safe_f);
                        }
                        Ty::Slice(elem) | Ty::Vec(elem) => {
                            if let Some(sn) = c_slice_struct_name(elem) {
                                let _ = writeln!(out, "    {} {};", sn, safe_f);
                            }
                        }
                        other => {
                            if let Some(cty) = c_mem_scalar_ty(other) {
                                let _ = writeln!(out, "    {} {};", cty, safe_f);
                            }
                        }
                    }
                }
            }
            let _ = writeln!(out, "}} ZeloStruct_{};\n", st.name);
        }
    }

    // Runtime unified-memory, GPU sync, leak diagnostics, & recoverable trap helpers
    out.push_str("/* Runtime lifecycle, 16 KiB page-aligned Unified Memory, and Metal 4 synchronization */\n");
    out.push_str("void    zelo_lib_init(void);\n");
    out.push_str("void*   zelo_alloc_unified(size_t bytes);\n");
    out.push_str("void    zelo_free_unified(void* ptr);\n");
    out.push_str("int64_t zelo_live_alloc_count(void);\n");
    out.push_str("int64_t zelo_str_arena_depth(void);\n");
    if uses_gpu {
        out.push_str("void    zelo_gpu_sync(void);\n\n");
    } else {
        out.push_str("void    zelo_gpu_sync(void); /* no-op on CPU-only libraries */\n\n");
    }
    out.push_str("/* Opt-in recoverable trap boundary (`setjmp`/`longjmp`) for host embedding */\n");
    out.push_str("enum {\n");
    out.push_str("    ZELO_OK           = 0,\n");
    out.push_str("    ZELO_ERR_BOUNDS   = 1,\n");
    out.push_str("    ZELO_ERR_DIV0     = 2,\n");
    out.push_str("    ZELO_ERR_CONTRACT = 3,\n");
    out.push_str("    ZELO_ERR_ASSERT   = 4,\n");
    out.push_str("    ZELO_ERR_ALLOC    = 5,\n");
    out.push_str("    ZELO_ERR_GPU      = 6\n");
    out.push_str("};\n");
    out.push_str("typedef void (*zelo_try_fn_t)(void* ctx);\n");
    out.push_str("int32_t     zelo_try_call(zelo_try_fn_t fn, void* ctx);\n");
    out.push_str("const char* zelo_last_error(void);\n");
    out.push_str("int32_t     zelo_last_error_code(void);\n");
    out.push_str("void        zelo_clear_error(void);\n\n");

    // Exported Zelo functions
    out.push_str("/* Exported Zelo kernels */\n");
    for f in exported_library_fns(prog) {
        let Some(ret_c) = c_ret_ty(&f.ret_ty) else {
            let _ = writeln!(out, "/* skipped `zl_{}`: non-C-ABI return type `{:?}` */", f.name, f.ret_ty);
            continue;
        };
        let mut cparams = Vec::with_capacity(f.params.len());
        let mut ok = true;
        for p in &f.params {
            if let Some(decl) = c_param_decl(p) {
                cparams.push(decl);
            } else {
                ok = false;
                break;
            }
        }
        if !ok {
            let _ = writeln!(out, "/* skipped `zl_{}`: non-C-ABI parameter type */", f.name);
            continue;
        }
        let params_str = if cparams.is_empty() {
            "void".to_string()
        } else {
            cparams.join(", ")
        };
        let _ = writeln!(out, "{} zl_{}({});", ret_c, f.name, params_str);
    }

    out.push_str("\n#ifdef __cplusplus\n}\n#endif\n\n");
    let _ = writeln!(out, "#endif /* {} */", guard);
    out
}

pub(crate) struct ModuleCtx<'a> {
    pub(crate) prog: &'a HirProgram,
    proofs: &'a ProofReport,
    is_library: bool,
    no_c_runtime: bool,
    strict_fp: bool,
    exported_names: HashSet<String>,
    table_map: HashMap<String, &'a HirTable>,
    pub(crate) struct_map: HashMap<String, &'a HirStruct>,
    enum_map: HashMap<String, &'a HirEnum>,
    fn_map: HashMap<String, &'a HirFn>,
    tail_fns: BTreeSet<String>,
    str_allocating_fns: HashSet<String>,
    consts_i64: HashMap<String, i64>,
    consts_f64: HashMap<String, f64>,

    globals: String,
    outlined_fns: String,
    drop_glue: DropGlueRegistry,
    emitted_map_vts: HashSet<String>,
    dwarf: DwarfBuilder,
    file_str_globals: HashMap<String, String>,
    msl_kernels: Vec<String>,
    extra_metadata: Vec<String>,
    next_md_id: usize,
    need_assume_decl: bool,
    need_noalias_scope_decl: bool,
    str_seq: usize,
    par_seq: usize,
    gpu_seq: usize,
    uses_gpu: bool,
}

impl<'a> ModuleCtx<'a> {
    fn new(
        prog: &'a HirProgram,
        proofs: &'a ProofReport,
        is_library: bool,
        source_path: Option<&Path>,
        no_c_runtime: bool,
        strict_fp: bool,
    ) -> Self {
        let mut table_map = HashMap::new();
        for t in &prog.tables {
            table_map.insert(t.name.clone(), t);
        }
        let mut struct_map = HashMap::new();
        for s in &prog.structs {
            struct_map.insert(s.name.clone(), s);
        }
        let mut enum_map = HashMap::new();
        for e in &prog.enums {
            enum_map.insert(e.name.clone(), e);
        }
        let exported_names: HashSet<String> = if is_library {
            exported_library_fns(prog)
                .into_iter()
                .map(|f| f.name.clone())
                .collect()
        } else {
            HashSet::new()
        };
        let mut fn_map = HashMap::new();
        let mut tail_fns = BTreeSet::new();
        for f in &prog.functions {
            fn_map.insert(f.name.clone(), f);
            // Exported C ABI functions MUST stay on standard C calling convention (`ccc`), never `fastcc`!
            if block_has_become(&f.body) && !exported_names.contains(&f.name) {
                tail_fns.insert(f.name.clone());
            }
        }
        let str_allocating_fns = crate::drop_gen::compute_str_allocating_fns(prog);
        let mut consts_i64 = HashMap::new();
        let mut consts_f64 = HashMap::new();
        for c in &prog.consts {
            match c.value.kind {
                HirExprKind::IntLit(v) => {
                    consts_i64.insert(c.name.clone(), v);
                }
                HirExprKind::FloatLit(v) => {
                    consts_f64.insert(c.name.clone(), v);
                }
                _ => {}
            }
        }
        let uses_gpu = crate::program_uses_gpu(prog);
        Self {
            prog,
            proofs,
            is_library,
            no_c_runtime,
            strict_fp,
            exported_names,
            table_map,
            struct_map,
            enum_map,
            fn_map,
            tail_fns,
            str_allocating_fns,
            consts_i64,
            consts_f64,
            globals: String::new(),
            outlined_fns: String::new(),
            drop_glue: DropGlueRegistry::new(uses_gpu),
            emitted_map_vts: HashSet::new(),
            dwarf: DwarfBuilder::new(source_path),
            file_str_globals: HashMap::new(),
            msl_kernels: Vec::new(),
            extra_metadata: Vec::new(),
            next_md_id: 910000,
            need_assume_decl: false,
            need_noalias_scope_decl: false,
            str_seq: 0,
            par_seq: 0,
            gpu_seq: 0,
            uses_gpu,
        }
    }

    fn ensure_map_vtable(&mut self, k_ty: &Ty, v_ty: &Ty) -> String {
        let vt_key = format!("{}_{}", k_ty.mangle(), v_ty.mangle());
        let vt_sym = format!("@__zelo_map_vt_{}", vt_key);
        if !self.emitted_map_vts.insert(vt_key.clone()) {
            return vt_sym;
        }
        let Some((hash_mangled, eq_mangled)) = self
            .prog
            .generic_map_fns
            .get(&(k_ty.clone(), v_ty.clone()))
            .cloned()
        else {
            return vt_sym;
        };
        let k_ll = llvm_ty(k_ty);
        let v_ll = llvm_ty(v_ty);
        let hash_wrap = format!("@__zelo_map_hash_{}", vt_key);
        let eq_wrap = format!("@__zelo_map_eq_{}", vt_key);
        let clone_k = if crate::drop_gen::ty_needs_drop(k_ty, &self.struct_map, &self.enum_map) {
            self.drop_glue
                .ensure_clone_fn(k_ty, &self.struct_map, &self.enum_map, &self.table_map)
        } else {
            "null".to_string()
        };
        let drop_k = if crate::drop_gen::ty_needs_drop(k_ty, &self.struct_map, &self.enum_map) {
            self.drop_glue
                .ensure_drop_fn(k_ty, &self.struct_map, &self.enum_map, &self.table_map)
        } else {
            "null".to_string()
        };
        let clone_v = if crate::drop_gen::ty_needs_drop(v_ty, &self.struct_map, &self.enum_map) {
            self.drop_glue
                .ensure_clone_fn(v_ty, &self.struct_map, &self.enum_map, &self.table_map)
        } else {
            "null".to_string()
        };
        let drop_v = if crate::drop_gen::ty_needs_drop(v_ty, &self.struct_map, &self.enum_map) {
            self.drop_glue
                .ensure_drop_fn(v_ty, &self.struct_map, &self.enum_map, &self.table_map)
        } else {
            "null".to_string()
        };
        let _ = writeln!(
            self.drop_glue.ir,
            "define internal i64 {}(ptr %kp) {{\n  %kv = load {}, ptr %kp\n  %h = call i64 @zl_{}({} %kv)\n  ret i64 %h\n}}",
            hash_wrap, k_ll, hash_mangled, k_ll
        );
        let _ = writeln!(
            self.drop_glue.ir,
            "define internal i8 {}(ptr %ap, ptr %bp) {{\n  %ka = load {}, ptr %ap\n  %kb = load {}, ptr %bp\n  %eq = call i1 @zl_{}({} %ka, {} %kb)\n  %r = zext i1 %eq to i8\n  ret i8 %r\n}}",
            eq_wrap, k_ll, k_ll, eq_mangled, k_ll, k_ll
        );
        let _ = writeln!(
            self.drop_glue.ir,
            "{} = internal constant {{ i64, i64, i64, i64, ptr, ptr, ptr, ptr, ptr, ptr }} {{\n  i64 ptrtoint (ptr getelementptr ({}, ptr null, i32 1) to i64),\n  i64 ptrtoint (ptr getelementptr ({}, ptr null, i32 1) to i64),\n  i64 ptrtoint (ptr getelementptr ({{ {}, {} }}, ptr null, i32 0, i32 1) to i64),\n  i64 ptrtoint (ptr getelementptr ({{ {}, {} }}, ptr null, i32 1) to i64),\n  ptr {},\n  ptr {},\n  ptr {},\n  ptr {},\n  ptr {},\n  ptr {}\n}}",
            vt_sym, k_ll, v_ll, k_ll, v_ll, k_ll, v_ll,
            hash_wrap, eq_wrap, clone_k, drop_k, clone_v, drop_v
        );
        vt_sym
    }

    fn intern_file_cstr(&mut self, fname: &str) -> String {
        if let Some(existing) = self.file_str_globals.get(fname) {
            return existing.clone();
        }
        let (g, _) = self.intern_string(fname);
        self.file_str_globals.insert(fname.to_string(), g.clone());
        g
    }

    fn build_combined_msl(&self) -> String {
        if self.msl_kernels.is_empty() {
            return String::new();
        }
        let mut combined = String::from("#include <metal_stdlib>\nusing namespace metal;\n\n");
        combined.push_str(
            r#"[[maybe_unused]] static inline long zl_splitmix64(long x) {
  ulong z = (ulong)x + 0x9e3779b97f4a7c15UL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9UL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebUL;
  z = z ^ (z >> 31);
  return (long)z;
}

"#,
        );
        let mut seen_helpers = BTreeSet::new();
        for k in &self.msl_kernels {
            let marker = "// --- ZELO_MSL_BODY ---\n";
            if let Some(pos) = k.find(marker) {
                let rest = &k[pos + marker.len()..];
                if let Some(kpos) = rest.find("kernel void ") {
                    let helpers = rest[..kpos].trim();
                    if !helpers.is_empty() && seen_helpers.insert(helpers.to_string()) {
                        combined.push_str(helpers);
                        combined.push_str("\n\n");
                    }
                    combined.push_str(&rest[kpos..]);
                    combined.push('\n');
                }
            }
        }
        combined
    }

    fn intern_string(&mut self, s: &str) -> (String, usize) {
        let name = format!("@.str.{}", self.str_seq);
        self.str_seq += 1;
        let mut escaped = String::new();
        for &b in s.as_bytes() {
            if b.is_ascii_graphic() && b != b'"' && b != b'\\' {
                escaped.push(b as char);
            } else {
                let _ = write!(escaped, "\\{:02X}", b);
            }
        }
        let len = s.len() + 1;
        let _ = writeln!(
            self.globals,
            "{} = private unnamed_addr constant [{} x i8] c\"{}\\00\", align 1",
            name, len, escaped
        );
        (name, len)
    }

    fn emit_module(&mut self, aot_metallib: Option<&[u8]>) -> String {
        let mut out = String::with_capacity(16384);
        out.push_str("; Zelo LLVM 22 IR (SoA noalias align 64 + Octagon DBM Elision + Multicore + RAII + DWARF)\n");
        let _ = writeln!(out, "source_filename = {:?}\n", self.dwarf.source_filename());

        // Core container type: `%ZeloVec = { i64 len, i64 cap, ptr data }`
        out.push_str("%ZeloVec = type { i64, i64, ptr }\n");

        // User monomorphized structs
        for s in &self.prog.structs {
            let fields: Vec<String> = s.fields.iter().map(|(_, ty)| llvm_ty(ty)).collect();
            let _ = writeln!(out, "%struct.{} = type {{ {} }}", s.name, fields.join(", "));
        }

        // User monomorphized tagged-union enums: `{ i64 tag, [N x i64] payload }`
        for e in &self.prog.enums {
            let max_slots =
                enum_max_i64_slots(e, &self.struct_map, &self.enum_map, &self.table_map);
            let _ = writeln!(out, "%enum.{} = type {{ i64, [{} x i64] }}", e.name, max_slots);
        }

        // First-class SoA `table` structs: `{ i64 len, i64 cap, ptr col0, ptr col1, ... }`
        for t in &self.prog.tables {
            let mut fields = vec!["i64".to_string(), "i64".to_string()];
            for _ in &t.columns {
                fields.push("ptr".to_string());
            }
            let _ = writeln!(out, "%table.{} = type {{ {} }}", t.name, fields.join(", "));
        }
        out.push('\n');

        // Runtime & math declarations
        out.push_str(
            r#"declare void @zelo_set_args(i32, ptr)
declare i64 @zelo_arg_count()
declare i64 @zelo_arg_i64(i64)
declare ptr @zelo_arg_str(i64)
declare void @zelo_println_i64(i64)
declare void @zelo_print_i64(i64)
declare void @zelo_println_f64(double)
declare void @zelo_print_f64(double)
declare void @zelo_print_str(ptr)
declare void @zelo_println_str(ptr)
declare ptr @zelo_str_concat(ptr, ptr)
declare ptr @zelo_str_slice(ptr, i64, i64)
declare ptr @zelo_i64_to_str(i64)
declare ptr @zelo_f64_to_str(double)
declare ptr @zelo_bool_to_str(i8)
declare void @zelo_assert_fail(ptr, i64, i64) cold noreturn
declare void @zelo_bounds_trap(i64, i64, ptr, i64, i64) cold noreturn
declare void @zelo_div0_trap(ptr, i64, i64) cold noreturn
declare void @zelo_contract_trap(ptr, i64, i64) cold noreturn
declare void @zelo_alloc_trap(ptr, i64, i64) cold noreturn
declare i64 @zelo_clock_ns()
declare noalias align 64 ptr @zelo_alloc_aligned(i64) nounwind
declare noalias align 64 ptr @zelo_alloc_zeroed(i64) nounwind
declare noalias align 64 ptr @zelo_realloc_aligned(ptr, i64, i64) nounwind
declare noalias align 16 ptr @zelo_alloc_cpu(i64) nounwind
declare noalias align 16 ptr @zelo_alloc_cpu_zeroed(i64) nounwind
declare noalias align 16 ptr @zelo_vec_realloc_cpu(ptr, i64, i64, i64, i64) cold nounwind
declare noalias align 64 ptr @zelo_vec_realloc_gpu(ptr, i64, i64, i64, i64) cold nounwind
declare void @zelo_free_aligned(ptr) nounwind
declare void @zelo_map_retain(ptr) nounwind
declare void @zelo_map_free(ptr) nounwind
declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg)
declare void @llvm.prefetch.p0(ptr nocapture readonly, i32 immarg, i32 immarg, i32 immarg)
declare i64 @zelo_str_mark() nounwind
declare void @zelo_str_release(i64) nounwind
declare void @zelo_str_release_keep(i64, ptr) nounwind
declare void @zelo_par_for(i64, i64, ptr, ptr)
declare double @zelo_par_reduce_f64(i64, i64, i32, double, ptr, ptr)
declare i64 @zelo_par_reduce_i64(i64, i64, i32, i64, ptr, ptr)
declare i64 @zelo_crc32c_bench(i64, i64)
declare i64 @zelo_churn_bench(i64, i64)
declare i64 @zelo_str_len(ptr)
declare i8 @zelo_str_eq(ptr, ptr)
declare i64 @zelo_str_byte_at(ptr, i64)
declare ptr @zelo_str_from_byte(i64)
declare i64 @zelo_str_find(ptr, ptr, i64)
declare i64 @zelo_str_to_i64(ptr)
declare i64 @zelo_str_hash(ptr)
declare ptr @zelo_map_new(i64, i64)
declare ptr @zelo_map_new_generic(i64, ptr)
declare void @zelo_map_insert(ptr, i64, i64, i64)
declare void @zelo_map_insert_generic(ptr, ptr, ptr)
declare i64 @zelo_map_get_or(ptr, i64, i64, i64)
declare i8 @zelo_map_get_generic(ptr, ptr, ptr)
declare i8 @zelo_map_contains(ptr, i64, i64)
declare i8 @zelo_map_contains_generic(ptr, ptr)
declare i8 @zelo_map_remove(ptr, i64, i64)
declare i8 @zelo_map_remove_generic(ptr, ptr)
declare void @zelo_map_clear(ptr)
declare i64 @zelo_map_next_slot(ptr, i64)
declare i64 @zelo_map_slot_key_i64(ptr, i64)
declare ptr @zelo_map_slot_key_str(ptr, i64)
declare i64 @zelo_map_slot_val_i64(ptr, i64)
declare void @zelo_map_slot_key_generic(ptr, i64, ptr)
declare void @zelo_map_slot_val_generic(ptr, i64, ptr)
declare i8 @zelo_fs_exists(ptr)
declare i64 @zelo_fs_file_size(ptr)
declare ptr @zelo_fs_read_str(ptr)
declare ptr @zelo_fs_read_str_range(ptr, i64, i64)
declare i64 @zelo_fs_read_u64_le(ptr, i64)
declare void @zelo_fs_read_bytes(ptr, ptr)
declare void @zelo_fs_read_u8_slice(ptr, ptr, i64, i64)
declare i64 @zelo_fs_read_u8_into(ptr, i64, ptr, i64, i64)
declare void @zelo_fs_read_f16_slice(ptr, ptr, i64, i64)
declare void @zelo_fs_read_f32_slice(ptr, ptr, i64, i64)
declare i64 @zelo_fs_read_f16_into(ptr, i64, ptr, i64, i64)
declare i64 @zelo_fs_read_f32_into(ptr, i64, ptr, i64, i64)
declare i64 @zelo_fs_write_str(ptr, ptr)
declare i64 @zelo_fs_write_bytes(ptr, ptr)
declare i64 @zelo_fs_write_f16_vec(ptr, ptr)
declare i64 @zelo_fs_write_f32_vec(ptr, ptr)
declare i8 @zelo_json_validate(ptr)
declare i64 @zelo_json_count_keys(ptr)
declare ptr @zelo_json_get_str(ptr, ptr)
declare i64 @zelo_json_get_i64(ptr, ptr, i64)
declare ptr @zelo_json_escape(ptr)
declare i32 @zelo_crc32c_slice(ptr, i64)
declare i64 @zelo_sha256_into_slice(ptr, i64, ptr, i64)
declare ptr @zelo_sha256_hex_slice(ptr, i64)
declare void @zelo_base64_encode_slice(ptr, ptr, i64)
declare void @zelo_base64_decode_slice(ptr, ptr, i64)
declare void @zelo_sort_i64_slice(ptr, i64)
declare void @zelo_sort_u32_slice(ptr, i64)
declare void @zelo_par_sort_i64_slice(ptr, i64)
declare void @zelo_par_sort_u32_slice(ptr, i64)
declare void @zelo_json_parse_tape(ptr, ptr, i64)
declare void @zelo_str_to_u8_vec(ptr, ptr)
declare void @zelo_empty_u8_slice(ptr)
declare ptr @zelo_json_tape_unescape(ptr, i64, i64)
declare i64 @zelo_regex_compile(ptr)
declare void @zelo_regex_free(i64)
declare i8 @zelo_regex_is_match_slice(i64, ptr, i64)
declare i64 @zelo_regex_find_span_slice(i64, ptr, i64)
declare i64 @zelo_regex_count_matches_slice(i64, ptr, i64)
declare i64 @zelo_regex_count_lines_slice(i64, ptr, i64)
declare i64 @zelo_regex_par_count_lines_slice(i64, ptr, i64)
declare i64 @zelo_regex_grep_file_count(i64, ptr)
declare i64 @zelo_gguf_open(ptr)
declare void @zelo_gguf_close(i64)
declare i64 @zelo_gguf_meta_i64(i64, ptr, i64)
declare double @zelo_gguf_meta_f64(i64, ptr, double)
declare ptr @zelo_gguf_meta_str(i64, ptr)
declare i8 @zelo_gguf_has_tensor(i64, ptr)
declare i64 @zelo_gguf_tensor_dim(i64, ptr, i64)
declare i64 @zelo_gguf_tensor_type(i64, ptr)
declare i64 @zelo_gguf_tensor_bytes(i64, ptr)
declare i64 @zelo_gguf_copy_raw_into(ptr, i64, i64, ptr)
declare i64 @zelo_gguf_quant_mode(i64)
declare ptr @zelo_gguf_export_bpe_text(i64)
declare i64 @zelo_gguf_load_bpe_into(i64, ptr, ptr, ptr, ptr)
declare i64 @zelo_gguf_init_raw_arena_u8(ptr, i64)
declare i64 @zelo_gguf_load_1d_f32_into(ptr, i64, i64, ptr)
declare i64 @zelo_gguf_load_embed_f16_into(ptr, i64, i64, ptr)
declare i64 @zelo_gguf_load_mat_f16_into(ptr, i64, i64, ptr)
declare i64 @zelo_gguf_load_mat_q8_into(ptr, i64, ptr, i64, i64, ptr)
declare i64 @zelo_gguf_load_mat_q4_into(ptr, i64, ptr, i64, i64, ptr)
declare void @abort()
declare ptr @zelo_json_query_path_str(ptr, i64, ptr)
declare i64 @zelo_json_query_path_i64(ptr, i64, ptr, i64)
declare i64 @zelo_json_stream_sum_i64(ptr, i64, ptr, ptr)
declare double @zelo_json_stream_sum_f64(ptr, i64, ptr, ptr)
declare i64 @zelo_json_stream_count_eq_str(ptr, i64, ptr, ptr, ptr)
declare i64 @zelo_json_stream_filter_sum_i64(ptr, i64, ptr, ptr, ptr, ptr)
declare i64 @zelo_json_par_ndjson_filter_sum_i64(ptr, i64, ptr, ptr, ptr)
declare i8 @zelo_json_tape_key_eq(ptr, i64, i64, ptr)
declare i64 @zelo_json_tape_i64(ptr, i64, i64, i64)
declare i64 @zelo_json_lazy_obj_get_i64(ptr, i64, i64, i64, ptr, i64)
declare double @zelo_json_tape_f64(ptr, i64, i64, double)
declare ptr @zelo_json_tape_stringify(ptr, i64, ptr, i64, i64)
declare i64 @zelo_rt_affine_pow_u64(i64, i64, i64, i64) nounwind readnone
declare i64 @zelo_rt_arith_sum_i64(i64, i64, i64, i64) nounwind readnone
declare i8 @zelo_rt_can_affine_mod_sum(i64, i64, i64, i64, i64) nounwind readnone
declare i64 @zelo_rt_affine_mod_sum(i64, i64, i64, i64, i64) nounwind readnone
declare i64 @zelo_http_listen(i64)
declare i64 @zelo_http_local_port(i64)
declare i64 @zelo_http_accept(i64)
declare ptr @zelo_http_req_method(i64)
declare ptr @zelo_http_req_path(i64)
declare ptr @zelo_http_req_body(i64)
declare i64 @zelo_http_respond(i64, i64, ptr, ptr)
declare i64 @zelo_http_sse_begin(i64)
declare i64 @zelo_http_sse_send(i64, ptr)
declare i64 @zelo_http_sse_end(i64)
declare i64 @zelo_http_close(i64)
declare ptr @zelo_http_post_local(i64, ptr, ptr)
declare i64 @zelo_sort_bench(i64)
declare i64 @zelo_sha256_bench(i64, i64)
declare void @zelo_gpu_register_metallib(ptr, i64)
declare void @zelo_gpu_sync()
declare void @zelo_gpu_for(ptr, ptr, i64, i64, ptr, ptr, i32, ptr, i32, i64)
declare void @zelo_gpu_for_2d(ptr, ptr, i64, i64, i64, i64, ptr, ptr, i32, ptr, i32, i32, i64)
declare void @zelo_gpu_matmul_f32(ptr, i64, ptr, i64, ptr, i64, i64, i64, i64)
declare void @zelo_gpu_matmul_f16(ptr, i64, ptr, i64, ptr, i64, i64, i64, i64)
declare void @zelo_gpu_matmul_f16_off(ptr, i64, i64, ptr, i64, i64, ptr, i64, i64, i64, i64, i64)
declare void @zelo_gpu_matmul_q8_off(ptr, i64, i64, ptr, i64, i64, ptr, i64, i64, ptr, i64, i64, i64, i64, i64)
declare void @zelo_gpu_matmul_q4_off(ptr, i64, i64, ptr, i64, i64, ptr, i64, i64, ptr, i64, i64, i64, i64, i64)
declare void @zelo_gpu_matmul_gguf_off(ptr, i64, i64, ptr, i64, i64, ptr, i64, i64, i64, i64, i64, i64)
declare void @zelo_gpu_matmul_gguf_qkv_off(ptr, i64, i64, ptr, i64, i64, ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64)
declare void @zelo_gpu_matmul_gguf_gu_off(ptr, i64, i64, ptr, i64, i64, ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64)
declare void @zelo_gpu_rms_norm_f16(ptr, i64, i64, ptr, i64, i64, ptr, i64, i64, i64, i64, float)
declare void @zelo_gpu_residual_rms_norm_f16(ptr, i64, ptr, i64, ptr, i64, ptr, i64, i64, i64, i64, float)
declare void @zelo_gpu_qkv_rope_cache_f16(ptr, i64, ptr, i64, ptr, i64, ptr, i64, ptr, i64, ptr, i64, ptr, i64, ptr, i64, ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64)
declare void @zelo_gpu_swiglu_f16(ptr, i64, ptr, i64, i64, i64)
declare void @zelo_gpu_embed_one_f16(ptr, i64, ptr, i64, i64, i64)
declare void @zelo_gpu_argmax_f32(ptr, i64, ptr, i64, i64)
declare void @zelo_gpu_flash_attn_f16kv(ptr, i64, i64, ptr, i64, i64, ptr, i64, ptr, i64, i64, i64, i64, i64, i64, i64, i64)
declare void @zelo_gpu_flash_attn_f32kv(ptr, i64, i64, ptr, i64, i64, ptr, i64, ptr, i64, i64, i64, i64, i64, i64, i64, i64)
declare double @zelo_gpu_reduce_f64(ptr, ptr, i64, i64, i32, double, ptr, ptr, i32, ptr, i32)
declare float @zelo_gpu_reduce_f32(ptr, ptr, i64, i64, i32, float, ptr, ptr, i32, ptr, i32)
declare i64 @zelo_gpu_reduce_i64(ptr, ptr, i64, i64, i32, i64, ptr, ptr, i32, ptr, i32)
declare double @llvm.sqrt.f64(double)
declare float @llvm.sqrt.f32(float)
declare double @llvm.fabs.f64(double)
declare double @llvm.fma.f64(double, double, double)
declare float @llvm.fma.f32(float, float, float)
declare double @llvm.sin.f64(double)
declare double @llvm.cos.f64(double)
declare double @llvm.exp.f64(double)
declare float @llvm.exp.f32(float)
declare float @llvm.log.f32(float)
declare double @llvm.minnum.f64(double, double)
declare double @llvm.maxnum.f64(double, double)

"#,
        );
        crate::ffi_gen::emit_extern_decls(&mut out, self.prog, &self.struct_map);

        let mut fns_ir = String::with_capacity(8192);
        for f in &self.prog.functions {
            let fn_ir = self.emit_fn(f);
            fns_ir.push_str(&fn_ir);
            fns_ir.push('\n');
        }

        if fns_ir.contains("@zelo_map_insert_i64")
            || fns_ir.contains("@zelo_map_get_or_i64")
            || fns_ir.contains("@zelo_map_contains_i64")
            || fns_ir.contains("@zelo_map_remove_i64")
            || fns_ir.contains("@zelo_map_len")
        {
            out.push_str(INLINE_ZELO_MAP_IR);
        }

        let mut metallib_glob = String::new();
        let mut metallib_init = String::new();
        if let Some(bytes) = aot_metallib {
            if !bytes.is_empty() {
                let mut esc = String::with_capacity(bytes.len() * 3);
                for &b in bytes {
                    let _ = write!(esc, "\\{:02X}", b);
                }
                let _ = writeln!(
                    metallib_glob,
                    "@__ks_aot_metallib = private unnamed_addr constant [{} x i8] c\"{}\", align 16",
                    bytes.len(),
                    esc
                );
                let _ = writeln!(
                    metallib_init,
                    "  call void @zelo_gpu_register_metallib(ptr @__ks_aot_metallib, i64 {})",
                    bytes.len()
                );
            }
        }

        let entry_wrapper = if self.is_library {
            format!(
                r#"
define internal void @__zelo_lib_ctor() {{
entry:
{}  ret void
}}
define weak_odr void @zelo_lib_init() {{
entry:
  call void @__zelo_lib_ctor()
  ret void
}}
@llvm.global_ctors = appending global [1 x {{ i32, ptr, ptr }}] [{{ i32, ptr, ptr }} {{ i32 65535, ptr @__zelo_lib_ctor, ptr null }}]
"#,
                metallib_init
            )
        } else {
            // C entry point wrapper calling `@zelo_set_args`, registering embedded AOT `.metallib`, then `@zl_main()`
            let main_span = self
                .prog
                .functions
                .iter()
                .find(|f| f.name == "main")
                .map(|f| f.span)
                .unwrap_or_default();
            let (entry_sp, _) = self.dwarf.add_subprogram("__zelo_entry", "main", main_span);
            let entry_loc = self
                .dwarf
                .location(entry_sp, main_span, main_span.line.max(1));
            let mut m_init_dbg = metallib_init.clone();
            let mut m_cur = 0usize;
            attach_dbg_to_new_lines(&mut m_init_dbg, &mut m_cur, entry_loc);
            let set_args_line = if self.no_c_runtime {
                String::new()
            } else {
                format!("  call void @zelo_set_args(i32 %argc, ptr %argv), !dbg !{}\n", entry_loc)
            };
            format!(
                r#"
define i32 @main(i32 %argc, ptr %argv){main_attrs} !dbg !{sp} {{
entry:
{set_args}{minit}  %ret = call i64 @zl_main(), !dbg !{loc}
  %code = trunc i64 %ret to i32, !dbg !{loc}
  ret i32 %code, !dbg !{loc}
}}
"#,
                main_attrs = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
                    " #99"
                } else {
                    ""
                },
                sp = entry_sp,
                loc = entry_loc,
                set_args = set_args_line,
                minit = m_init_dbg
            )
        };

        out.push_str(&self.globals);
        if self.need_assume_decl {
            out.push_str("declare void @llvm.assume(i1 noundef)\n");
        }
        if self.need_noalias_scope_decl {
            out.push_str("declare void @llvm.experimental.noalias.scope.decl(metadata)\n");
        }
        out.push_str(&metallib_glob);
        out.push('\n');
        out.push_str(&self.drop_glue.ir);
        out.push('\n');
        out.push_str(&self.outlined_fns);
        out.push('\n');
        out.push_str(&fns_ir);
        out.push_str(&entry_wrapper);
        if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            out.push_str("\nattributes #99 = { \"target-cpu\"=\"apple-m4\" }\n");
        }
        let dwarf_md = self.dwarf.emit_module_metadata();
        out.push_str(&dwarf_md);
        if out.contains("!llvm.loop !900000") {
            out.push_str("!900000 = distinct !{!900000, !900001, !900002}\n");
            out.push_str("!900001 = !{!\"llvm.loop.vectorize.enable\", i1 false}\n");
            out.push_str("!900002 = !{!\"llvm.loop.unroll.count\", i32 4}\n");
        }
        if out.contains("!prof !900010") {
            out.push_str("!900010 = !{!\"branch_weights\", i32 1, i32 1048575}\n");
        }
        if out.contains("!prof !900011") {
            out.push_str("!900011 = !{!\"branch_weights\", i32 1048575, i32 1}\n");
        }
        for md in &self.extra_metadata {
            out.push_str(md);
            out.push('\n');
        }
        out
    }

    fn alloc_md_id(&mut self) -> usize {
        let id = self.next_md_id;
        self.next_md_id += 1;
        id
    }

    fn emit_fn(&mut self, func: &HirFn) -> String {
        let llvm_name = if func.name == "main" {
            "zl_main".to_string()
        } else {
            format!("zl_{}", func.name)
        };
        let is_tail = self.tail_fns.contains(&func.name);
        let is_internal_fn = func.name != "main" && !self.exported_names.contains(&func.name);
        let cc = if is_tail && func.name != "main" { "fastcc " } else { "" };

        let mut param_strs = Vec::new();
        for p in &func.params {
            let pty = if is_by_ref_param(p) {
                if is_internal_fn && matches!(p.mode, ParamMode::Mut) {
                    "ptr noalias nonnull align 8".to_string()
                } else {
                    "ptr".to_string()
                }
            } else {
                llvm_ty(&p.ty)
            };
            param_strs.push(format!("{} %arg_{}", pty, p.name));
        }

        let (dbg_sp_id, trap_fname) =
            self.dwarf.add_subprogram(&func.name, &llvm_name, func.span);
        let fn_entry_loc_id = self
            .dwarf
            .location(dbg_sp_id, func.span, func.span.line.max(1));
        let trap_file_glob = self.intern_file_cstr(&trap_fname);

        let dead_move_spans = crate::drop_gen::compute_dead_move_spans(func);
        let ensures_vars = crate::drop_gen::collect_ensures_vars(&func.ensures);
        let fn_has_gpu = crate::block_uses_gpu(&func.body);
        let needs_entry_sync = self.uses_gpu && !fn_has_gpu && block_touches_containers(&func.body);
        let cpu_only_vecs = if self.uses_gpu && fn_has_gpu {
            compute_cpu_only_vecs(&func.body)
        } else {
            HashSet::new()
        };
        let mut fg = FnGen {
            mctx: self,
            fn_name: func.name.clone(),
            proof_fn_name: func.name.clone(),
            ret_ty: func.ret_ty.clone(),
            entry_allocas: String::new(),
            body: String::new(),
            tmp_seq: 0,
            blk_seq: 0,
            locals: HashMap::new(),
            local_own_flags: HashMap::new(),
            pattern_origins: HashMap::new(),
            dead_move_spans,
            ensures_vars,
            loop_stack: Vec::new(),
            terminated: false,
            pinned_table_cols: HashMap::new(),
            pinned_table_lens: HashMap::new(),
            pinned_vec_ptrs: HashMap::new(),
            pinned_vec_lens: HashMap::new(),
            vec_alias_meta: HashMap::new(),
            in_outlined_kernel: false,
            pinned_scalars: HashMap::new(),
            current_ensures: func.ensures.clone(),
            drop_scopes: Vec::new(),
            gpu_dirty: fn_has_gpu,
            cpu_only_vecs,
            in_loop_depth: 0,
            trap_file_glob,
            dbg_sp_id: Some(dbg_sp_id),
            dbg_fn_line: func.span.line.max(1),
            active_dbg_loc: Some(fn_entry_loc_id),
            dbg_body_cursor: 0,
        };
        if needs_entry_sync {
            fg.body.push_str("  call void @zelo_gpu_sync()\n");
        }

        let mut take_param_drops: Vec<(String, String, Ty)> = Vec::new();
        for p in &func.params {
            let p_needs_drop = fg.needs_drop(&p.ty);
            if matches!(p.mode, ParamMode::Take) && p_needs_drop {
                let slot = fg.alloca_entry(&p.name, &p.ty);
                if is_by_ref_param(p) {
                    let pv = fg.fresh_tmp();
                    let _ = writeln!(
                        fg.body,
                        "  {} = load {}, ptr %arg_{}",
                        pv,
                        llvm_ty(&p.ty),
                        p.name
                    );
                    let _ = writeln!(fg.body, "  store {} {}, ptr {}", llvm_ty(&p.ty), pv, slot);
                } else {
                    let _ = writeln!(
                        fg.body,
                        "  store {} %arg_{}, ptr {}",
                        llvm_ty(&p.ty),
                        p.name,
                        slot
                    );
                }
                let own_slot = fg.alloca_own_flag(&p.name, true);
                fg.locals.insert(
                    p.name.clone(),
                    LocalSlot {
                        ptr: slot.clone(),
                        ty: p.ty.clone(),
                    },
                );
                fg.local_own_flags.insert(p.name.clone(), own_slot.clone());
                take_param_drops.push((slot, own_slot, p.ty.clone()));
            } else if is_by_ref_param(p) {
                // Parameter passed as pointer to caller's slot
                let arg_ptr = format!("%arg_{}", p.name);
                fg.locals.insert(
                    p.name.clone(),
                    LocalSlot {
                        ptr: arg_ptr,
                        ty: p.ty.clone(),
                    },
                );
                if matches!(p.mode, ParamMode::Mut)
                    && p_needs_drop
                    && !fg.mctx.exported_names.contains(&func.name)
                {
                    let own_slot = fg.alloca_own_flag(&p.name, true);
                    fg.local_own_flags.insert(p.name.clone(), own_slot);
                }
            } else {
                let slot = fg.alloca_entry(&p.name, &p.ty);
                let _ = writeln!(
                    fg.body,
                    "  store {} %arg_{}, ptr {}",
                    llvm_ty(&p.ty),
                    p.name,
                    slot
                );
                fg.locals.insert(
                    p.name.clone(),
                    LocalSlot {
                        ptr: slot,
                        ty: p.ty.clone(),
                    },
                );
            }
        }

        // Guaranteed O(1) runtime entry check for `requires` contracts (eliminates Octagon soundness bypass!)
        for req in &func.requires {
            let prev_dbg = fg.push_debug_span(req.span);
            let ok = fg.emit_expr(req);
            let l_ok = fg.fresh_lbl("req_ok");
            let l_fail = fg.fresh_lbl("req_fail");
            let _ = writeln!(fg.body, "  br i1 {}, label %{}, label %{}, !prof !900011", ok, l_ok, l_fail);
            let _ = writeln!(fg.body, "{}:", l_fail);
            fg.emit_contract_trap(req.span);
            let _ = writeln!(fg.body, "  unreachable");
            let _ = writeln!(fg.body, "{}:", l_ok);
            fg.pop_debug_span(prev_dbg);
        }

        // Proof-driven entry pinning & noalias scopes for header-invariant Vec params in internal CPU functions
        if !fn_has_gpu && !needs_entry_sync && is_internal_fn {
            let mut inv_mut_vecs: Vec<String> = Vec::new();
            let mut inv_read_vecs: Vec<String> = Vec::new();
            for p in &func.params {
                if matches!(p.ty, Ty::Vec(_))
                    && matches!(p.mode, ParamMode::Read | ParamMode::Mut)
                    && vec_param_is_header_invariant(&func.body, &p.name)
                {
                    if is_by_ref_param(p) {
                        let vslot = format!("%arg_{}", p.name);
                        let len_p = fg.fresh_tmp();
                        let len_v = fg.fresh_tmp();
                        let dp_p = fg.fresh_tmp();
                        let dp_v = fg.fresh_tmp();
                        let _ = writeln!(
                            fg.body,
                            "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 0",
                            len_p, vslot
                        );
                        let _ = writeln!(fg.body, "  {} = load i64, ptr {}", len_v, len_p);
                        let _ = writeln!(
                            fg.body,
                            "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 2",
                            dp_p, vslot
                        );
                        let _ = writeln!(fg.body, "  {} = load ptr, ptr {}", dp_v, dp_p);
                        let p_int = fg.fresh_tmp();
                        let rem = fg.fresh_tmp();
                        let is_al = fg.fresh_tmp();
                        let _ = writeln!(fg.body, "  {} = ptrtoint ptr {} to i64", p_int, dp_v);
                        let _ = writeln!(fg.body, "  {} = and i64 {}, 15", rem, p_int);
                        let _ = writeln!(fg.body, "  {} = icmp eq i64 {}, 0", is_al, rem);
                        let _ = writeln!(fg.body, "  call void @llvm.assume(i1 {})", is_al);
                        fg.mctx.need_assume_decl = true;
                        fg.pinned_vec_lens.insert(p.name.clone(), len_v);
                        fg.pinned_vec_ptrs.insert(p.name.clone(), dp_v);
                        if matches!(p.mode, ParamMode::Mut) {
                            inv_mut_vecs.push(p.name.clone());
                        } else {
                            inv_read_vecs.push(p.name.clone());
                        }
                    }
                }
            }
            if !inv_mut_vecs.is_empty() {
                fg.mctx.need_noalias_scope_decl = true;
                let dom_id = fg.mctx.alloc_md_id();
                fg.mctx.extra_metadata.push(format!(
                    "!{} = distinct !{{!{}, !\"zelo_vec_dom_{}\"}}",
                    dom_id, dom_id, sanitize(&func.name)
                ));
                let mut scope_ids: Vec<(String, usize, usize)> = Vec::new();
                for name in &inv_mut_vecs {
                    let sc_id = fg.mctx.alloc_md_id();
                    let set_id = fg.mctx.alloc_md_id();
                    fg.mctx.extra_metadata.push(format!(
                        "!{} = distinct !{{!{}, !{}, !\"zelo_vec_{}\"}}",
                        sc_id, sc_id, dom_id, sanitize(name)
                    ));
                    fg.mctx.extra_metadata.push(format!("!{} = !{{!{}}}", set_id, sc_id));
                    let _ = writeln!(
                        fg.body,
                        "  call void @llvm.experimental.noalias.scope.decl(metadata !{})",
                        set_id
                    );
                    scope_ids.push((name.clone(), sc_id, set_id));
                }
                let all_mut_set = if scope_ids.len() == 1 {
                    scope_ids[0].2
                } else {
                    let id = fg.mctx.alloc_md_id();
                    let elems: Vec<String> = scope_ids.iter().map(|(_, sc, _)| format!("!{}", sc)).collect();
                    fg.mctx.extra_metadata.push(format!("!{} = !{{{}}}", id, elems.join(", ")));
                    id
                };
                for (name, sc_id, self_set) in &scope_ids {
                    if scope_ids.len() >= 2 {
                        let others: Vec<String> = scope_ids
                            .iter()
                            .filter(|(_, o_sc, _)| o_sc != sc_id)
                            .map(|(_, o_sc, _)| format!("!{}", o_sc))
                            .collect();
                        let other_set = fg.mctx.alloc_md_id();
                        fg.mctx.extra_metadata.push(format!("!{} = !{{{}}}", other_set, others.join(", ")));
                        fg.vec_alias_meta.insert(
                            name.clone(),
                            format!(", !alias.scope !{}, !noalias !{}", self_set, other_set),
                        );
                    } else {
                        fg.vec_alias_meta.insert(
                            name.clone(),
                            format!(", !alias.scope !{}", self_set),
                        );
                    }
                }
                for name in &inv_read_vecs {
                    fg.vec_alias_meta.insert(
                        name.clone(),
                        format!(", !noalias !{}", all_mut_set),
                    );
                }
            }
        }

        let fn_allocs_str = crate::drop_gen::block_allocates_strings_with_fns(
            &func.body,
            &fg.mctx.str_allocating_fns,
        );
        let ret_is_plain_str = func.ret_ty == Ty::Str;
        let ret_has_other_str = !ret_is_plain_str
            && ty_may_contain_str(
                &func.ret_ty,
                &fg.mctx.struct_map,
                &fg.mctx.enum_map,
                &fg.mctx.table_map,
            );
        let param_names_set: HashSet<String> =
            func.params.iter().map(|p| p.name.clone()).collect();
        let use_fn_str_arena = fn_allocs_str
            && !ret_has_other_str
            && !block_may_escape_str(&func.body, &HashSet::new(), &param_names_set, fg.mctx);
        fg.push_drop_scope(false, use_fn_str_arena);
        if let Some(scope) = fg.drop_scopes.last_mut() {
            for (slot, own_flag, ty) in take_param_drops {
                scope.owned_drops.push((slot, Some(own_flag), ty));
            }
        }

        let consume_tail = fg.needs_drop(&func.ret_ty);
        let tail_val = fg.emit_block_raw_mode(&func.body, consume_tail, true);
        if !fg.terminated {
            if func.ret_ty == Ty::Void {
                fg.pop_and_emit_drop_scope_keeping(None);
                fg.body.push_str("  ret void\n");
            } else if let Some(v) = tail_val {
                fg.emit_ensures_check(&v);
                let keep_s = if ret_is_plain_str { Some(v.as_str()) } else { None };
                fg.pop_and_emit_drop_scope_keeping(keep_s);
                let _ = writeln!(fg.body, "  ret {} {}", llvm_ty(&func.ret_ty), v);
            } else {
                let z = zero_literal(&func.ret_ty);
                fg.emit_ensures_check(&z);
                fg.pop_and_emit_drop_scope_keeping(None);
                let _ = writeln!(fg.body, "  ret {} {}", llvm_ty(&func.ret_ty), z);
            }
        } else {
            fg.drop_scopes.pop();
        }

        fg.flush_debug_lines();
        let mut entry_cursor = 0usize;
        attach_dbg_to_new_lines(&mut fg.entry_allocas, &mut entry_cursor, fn_entry_loc_id);

        let mut res = String::new();
        let linkage = if func.name == "main" || fg.mctx.exported_names.contains(&func.name) {
            ""
        } else {
            "internal "
        };
        let attrs = if func.name.contains("__spec_") {
            if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
                " alwaysinline nounwind #99"
            } else {
                " alwaysinline nounwind"
            }
        } else if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            " nounwind #99"
        } else {
            " nounwind"
        };
        let _ = writeln!(
            res,
            "define {}{}{} @{}({}){} !dbg !{} {{",
            linkage,
            cc,
            llvm_ty(&func.ret_ty),
            llvm_name,
            param_strs.join(", "),
            attrs,
            dbg_sp_id
        );
        res.push_str("entry:\n");
        res.push_str(&fg.entry_allocas);
        res.push_str(&fg.body);
        res.push_str("}\n");
        res
    }
}

#[derive(Clone)]
pub(crate) struct LocalSlot {
    pub(crate) ptr: String,
    pub(crate) ty: Ty,
}

#[derive(Clone)]
struct PatternOrigin {
    scrut_payload_ptr: String,
    own_flag_ptr: String,
}

#[derive(Clone)]
struct DropScope {
    is_loop_scope: bool,
    owned_drops: Vec<(String, Option<String>, Ty)>,
    str_mark_slot: Option<String>,
}

pub(crate) struct FnGen<'a, 'b> {
    pub(crate) mctx: &'a mut ModuleCtx<'b>,
    fn_name: String,
    /// Enclosing user function name used to look up Octagon proof keys (preserved inside outlined `par` kernels).
    proof_fn_name: String,
    ret_ty: Ty,
    entry_allocas: String,
    pub(crate) body: String,
    tmp_seq: usize,
    blk_seq: usize,
    pub(crate) locals: HashMap<String, LocalSlot>,
    /// Maps local variable name -> `alloca i1` dynamic ownership flag (`true` while uniquely owned).
    local_own_flags: HashMap<String, String>,
    /// Maps `match` pattern binding name -> backing enum payload pointer + binding ownership flag.
    pattern_origins: HashMap<String, PatternOrigin>,
    /// Unique `Var` expression spans that are provably dead after evaluation (eligible for O(1) move).
    dead_move_spans: HashSet<Span>,
    /// Variable names referenced in `ensures` postconditions (must stay live across `emit_ensures_check`).
    ensures_vars: HashSet<String>,
    loop_stack: Vec<(String, String)>,
    terminated: bool,
    /// Used inside outlined `noalias align 64` SIMD kernels: maps `(table_var, col_idx) -> %col_ptr`
    pinned_table_cols: HashMap<(String, usize), String>,
    /// Maps captured `table_var -> %len_i64` inside outlined `par` kernels for unproved bounds checks.
    pinned_table_lens: HashMap<String, String>,
    /// Used inside outlined `noalias align 64` SIMD kernels: maps `vec_var -> %vec_data_ptr`
    pinned_vec_ptrs: HashMap<String, String>,
    /// Maps captured `vec_var -> %len_i64` inside outlined `par` kernels for unproved bounds checks.
    pinned_vec_lens: HashMap<String, String>,
    /// Proof-driven `!alias.scope` / `!noalias` metadata suffix for header-invariant Vec params.
    vec_alias_meta: HashMap<String, String>,
    /// True strictly inside outlined `par for` / `par reduce` SIMD kernels (NOT normal functions with pinned Vec params).
    in_outlined_kernel: bool,
    /// Read-only scalar captures passed directly by value into SIMD kernels!
    pinned_scalars: HashMap<String, (String, Ty)>,
    current_ensures: Vec<HirExpr>,
    /// LIFO stack of deterministic RAII drop scopes + thread-local scoped string arenas.
    drop_scopes: Vec<DropScope>,
    /// True iff async Metal GPU work may still be in flight for this function's CPU accesses.
    gpu_dirty: bool,
    /// Local `Vec` bindings created by `VecNew` that never escape into any GPU kernel, call, slice, or alias.
    cpu_only_vecs: HashSet<String>,
    in_loop_depth: usize,
    trap_file_glob: String,
    dbg_sp_id: Option<usize>,
    dbg_fn_line: u32,
    active_dbg_loc: Option<usize>,
    dbg_body_cursor: usize,
}

impl<'a, 'b> FnGen<'a, 'b> {
    pub(crate) fn emit_gpu_sync_if_dirty(&mut self) {
        if self.gpu_dirty && !self.in_outlined_kernel {
            let _ = writeln!(self.body, "  call void @zelo_gpu_sync()");
            if self.in_loop_depth == 0 {
                self.gpu_dirty = false;
            }
        }
    }

    fn is_bounds_proved(&self, span: Span) -> bool {
        self.mctx
            .proofs
            .proved_bounds_spans
            .contains(&(self.proof_fn_name.clone(), span.start, span.end))
    }

    fn is_div0_proved(&self, span: Span) -> bool {
        self.mctx
            .proofs
            .proved_div0_spans
            .contains(&(self.proof_fn_name.clone(), span.start, span.end))
    }

    fn is_nonneg_div_proved(&self, span: Span) -> bool {
        self.mctx
            .proofs
            .proved_nonneg_div_spans
            .contains(&(self.proof_fn_name.clone(), span.start, span.end))
    }

    fn is_nonneg_shr_proved(&self, span: Span) -> bool {
        self.mctx
            .proofs
            .proved_nonneg_shr_spans
            .contains(&(self.proof_fn_name.clone(), span.start, span.end))
    }

    fn is_push_proved(&self, span: Span) -> bool {
        self.mctx
            .proofs
            .proved_push_spans
            .contains(&(self.proof_fn_name.clone(), span.start, span.end))
    }

    fn expr_has_int_div_or_rem(e: &HirExpr) -> bool {
        match &e.kind {
            HirExprKind::Binary { op, lhs, rhs } => {
                (matches!(op, BinOp::Div | BinOp::Rem) && !e.ty.is_float())
                    || Self::expr_has_int_div_or_rem(lhs)
                    || Self::expr_has_int_div_or_rem(rhs)
            }
            HirExprKind::Unary { operand, .. } => Self::expr_has_int_div_or_rem(operand),
            HirExprKind::Cast { expr, .. } | HirExprKind::Field { base: expr, .. } => {
                Self::expr_has_int_div_or_rem(expr)
            }
            HirExprKind::Call { args, .. } => {
                args.iter().any(|(_, a)| Self::expr_has_int_div_or_rem(a))
            }
            HirExprKind::VecPush { vec, value } => {
                Self::expr_has_int_div_or_rem(vec) || Self::expr_has_int_div_or_rem(value)
            }
            _ => false,
        }
    }

    fn expr_has_proved_push_int_div_or_rem(&self, e: &HirExpr) -> bool {
        match &e.kind {
            HirExprKind::VecPush { vec, value } => {
                (self.is_push_proved(e.span) && Self::expr_has_int_div_or_rem(value))
                    || self.expr_has_proved_push_int_div_or_rem(vec)
                    || self.expr_has_proved_push_int_div_or_rem(value)
            }
            _ => false,
        }
    }

    fn block_has_proved_push_int_div_or_rem(&self, block: &HirBlock) -> bool {
        for stmt in &block.stmts {
            match stmt {
                HirStmt::Expr(e) => {
                    if self.expr_has_proved_push_int_div_or_rem(e) {
                        return true;
                    }
                }
                HirStmt::Let { value, .. } | HirStmt::Assign { value, .. } => {
                    if self.expr_has_proved_push_int_div_or_rem(value) {
                        return true;
                    }
                }
                HirStmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    if self.block_has_proved_push_int_div_or_rem(then_block)
                        || else_block
                            .as_ref()
                            .map_or(false, |b| self.block_has_proved_push_int_div_or_rem(b))
                    {
                        return true;
                    }
                }
                _ => {}
            }
        }
        block
            .tail_expr
            .as_ref()
            .map_or(false, |t| self.expr_has_proved_push_int_div_or_rem(t))
    }

    fn is_ensures_proved(&self, span: Span) -> bool {
        self.mctx
            .proofs
            .proved_ensures_spans
            .contains(&(self.proof_fn_name.clone(), span.start, span.end))
    }

    fn has_active_cleanups(&self) -> bool {
        self.drop_scopes
            .iter()
            .any(|s| !s.owned_drops.is_empty() || s.str_mark_slot.is_some())
    }
    fn is_in_outlined_kernel(&self) -> bool {
        self.in_outlined_kernel
    }

    fn needs_drop(&self, ty: &Ty) -> bool {
        ty_needs_drop(ty, &self.mctx.struct_map, &self.mctx.enum_map)
    }

    fn ty_abi_bytes(&self, ty: &Ty) -> i64 {
        ty_byte_size(
            ty,
            &self.mctx.struct_map,
            &self.mctx.enum_map,
            &self.mctx.table_map,
        )
        .max(1) as i64
    }

    fn flush_debug_lines(&mut self) {
        if let Some(loc_id) = self.active_dbg_loc {
            attach_dbg_to_new_lines(&mut self.body, &mut self.dbg_body_cursor, loc_id);
        } else {
            self.dbg_body_cursor = self.body.len();
        }
    }

    fn push_debug_span(&mut self, span: Span) -> Option<usize> {
        let prev = self.active_dbg_loc;
        if let Some(sp_id) = self.dbg_sp_id {
            if span.line > 0 {
                self.flush_debug_lines();
                let next_loc = self.mctx.dwarf.location(sp_id, span, self.dbg_fn_line);
                self.active_dbg_loc = Some(next_loc);
            }
        }
        prev
    }

    fn pop_debug_span(&mut self, prev: Option<usize>) {
        if self.dbg_sp_id.is_some() && prev != self.active_dbg_loc {
            self.flush_debug_lines();
            self.active_dbg_loc = prev;
        }
    }

    fn trap_loc_args(&self, span: Span) -> (String, u32, u32) {
        let line = if span.line > 0 { span.line } else { self.dbg_fn_line.max(1) };
        let col = if span.line > 0 { span.col.max(1) } else { 1 };
        (self.trap_file_glob.clone(), line, col)
    }

    fn emit_contract_trap(&mut self, span: Span) {
        let (f, l, c) = self.trap_loc_args(span);
        let _ = writeln!(
            self.body,
            "  call void @zelo_contract_trap(ptr {}, i64 {}, i64 {})",
            f, l, c
        );
    }

    fn emit_div0_trap(&mut self, span: Span) {
        let (f, l, c) = self.trap_loc_args(span);
        let _ = writeln!(
            self.body,
            "  call void @zelo_div0_trap(ptr {}, i64 {}, i64 {})",
            f, l, c
        );
    }

    fn emit_bounds_trap_call(&mut self, idx_v: &str, len_v: &str, span: Span) {
        let (f, l, c) = self.trap_loc_args(span);
        let _ = writeln!(
            self.body,
            "  call void @zelo_bounds_trap(i64 {}, i64 {}, ptr {}, i64 {}, i64 {})",
            idx_v, len_v, f, l, c
        );
    }

    fn alloca_own_flag(&mut self, hint: &str, init: bool) -> String {
        let id = self.tmp_seq;
        self.tmp_seq += 1;
        let name = format!("%own_{}_{}", sanitize(hint), id);
        let _ = writeln!(self.entry_allocas, "  {} = alloca i1", name);
        let _ = writeln!(
            self.body,
            "  store i1 {}, ptr {}",
            if init { "true" } else { "false" },
            name
        );
        name
    }

    fn push_drop_scope(&mut self, is_loop_scope: bool, enable_str_arena: bool) {
        let str_mark_slot = if enable_str_arena && !self.is_in_outlined_kernel() {
            let slot = self.alloca_entry("str_mark", &Ty::I64);
            let m = self.fresh_tmp();
            let _ = writeln!(self.body, "  {} = call i64 @zelo_str_mark()", m);
            let _ = writeln!(self.body, "  store i64 {}, ptr {}", m, slot);
            Some(slot)
        } else {
            None
        };
        self.drop_scopes.push(DropScope {
            is_loop_scope,
            owned_drops: Vec::new(),
            str_mark_slot,
        });
    }

    fn emit_single_drop(&mut self, slot_ptr: &str, ty: &Ty) {
        if !self.needs_drop(ty) {
            return;
        }
        let drop_sym = self.mctx.drop_glue.ensure_drop_fn(
            ty,
            &self.mctx.struct_map,
            &self.mctx.enum_map,
            &self.mctx.table_map,
        );
        let _ = writeln!(self.body, "  call void {}(ptr {})", drop_sym, slot_ptr);
    }

    fn emit_flagged_drop(&mut self, slot_ptr: &str, own_flag: Option<&str>, ty: &Ty) {
        if !self.needs_drop(ty) {
            return;
        }
        if let Some(flag_ptr) = own_flag {
            let is_own = self.fresh_tmp();
            let l_do = self.fresh_lbl("drop_yes");
            let l_skip = self.fresh_lbl("drop_no");
            let _ = writeln!(self.body, "  {} = load i1, ptr {}", is_own, flag_ptr);
            let _ = writeln!(
                self.body,
                "  br i1 {}, label %{}, label %{}",
                is_own, l_do, l_skip
            );
            let _ = writeln!(self.body, "{}:", l_do);
            let _ = writeln!(self.body, "  store i1 false, ptr {}", flag_ptr);
            self.emit_single_drop(slot_ptr, ty);
            let _ = writeln!(self.body, "  br label %{}", l_skip);
            let _ = writeln!(self.body, "{}:", l_skip);
        } else {
            self.emit_single_drop(slot_ptr, ty);
        }
    }

    fn emit_disarm_ptr(&mut self, slot_ptr: &str, ty: &Ty) {
        if !self.needs_drop(ty) {
            return;
        }
        let disarm_sym = self.mctx.drop_glue.ensure_disarm_fn(
            ty,
            &self.mctx.struct_map,
            &self.mctx.enum_map,
            &self.mctx.table_map,
        );
        let _ = writeln!(self.body, "  call void {}(ptr {})", disarm_sym, slot_ptr);
    }

    fn disarm_ssa_value(&mut self, val: &str, ty: &Ty) -> String {
        if !self.needs_drop(ty) {
            return val.to_string();
        }
        let tmp = self.alloca_entry("disarm_tmp", ty);
        let lty = llvm_ty(ty);
        let _ = writeln!(self.body, "  store {} {}, ptr {}", lty, val, tmp);
        self.emit_disarm_ptr(&tmp, ty);
        let out = self.fresh_tmp();
        let _ = writeln!(self.body, "  {} = load {}, ptr {}", out, lty, tmp);
        out
    }

    fn clone_ssa_value(&mut self, val: &str, ty: &Ty) -> String {
        if !self.needs_drop(ty) {
            return val.to_string();
        }
        let clone_sym = self.mctx.drop_glue.ensure_clone_fn(
            ty,
            &self.mctx.struct_map,
            &self.mctx.enum_map,
            &self.mctx.table_map,
        );
        let tmp = self.alloca_entry("clone_tmp", ty);
        let lty = llvm_ty(ty);
        let _ = writeln!(self.body, "  store {} {}, ptr {}", lty, val, tmp);
        let _ = writeln!(self.body, "  call void {}(ptr {})", clone_sym, tmp);
        let out = self.fresh_tmp();
        let _ = writeln!(self.body, "  {} = load {}, ptr {}", out, lty, tmp);
        out
    }

    /// Evaluates `expr` producing a genuinely independent, uniquely-owned value for `let`,
    /// `Assign`, `Return`, `take`, `StructLit`, `EnumLit`, and `VecPush`.
    /// - Provably dead local moves (`dead_move_spans`, explicit `take`, or direct local `return`)
    ///   transfer ownership in O(1) by zeroing the dead source slot (`store zeroinitializer`).
    /// - Live variables, borrowed parameters, and place projections (`holder.matrix[0]`) deep-clone
    ///   via `@__zelo_clone_<ty>` (retaining `Map` refcounts) so live bindings never experience UAF.
    fn emit_owned_value(&mut self, expr: &HirExpr) -> String {
        self.emit_owned_value_mode(expr, false)
    }

    fn emit_owned_value_mode(&mut self, expr: &HirExpr, force_local_move: bool) -> String {
        if !self.needs_drop(&expr.ty) || self.is_in_outlined_kernel() {
            return self.emit_expr(expr);
        }
        let prev_dbg = self.push_debug_span(expr.span);
        let res = match &expr.kind {
            HirExprKind::Var(name) => {
                let val = self.emit_expr(expr);
                let can_move_var = force_local_move || self.dead_move_spans.contains(&expr.span);
                if let Some(porig) = self.pattern_origins.get(name).cloned() {
                    if can_move_var {
                        let was_own = self.fresh_tmp();
                        let _ = writeln!(
                            self.body,
                            "  {} = load i1, ptr {}",
                            was_own, porig.own_flag_ptr
                        );
                        let _ = writeln!(
                            self.body,
                            "  store i1 false, ptr {}",
                            porig.own_flag_ptr
                        );
                        let tmp = self.alloca_entry("pat_mv", &expr.ty);
                        let lty = llvm_ty(&expr.ty);
                        let _ = writeln!(self.body, "  store {} {}, ptr {}", lty, val, tmp);
                        let l_steal = self.fresh_lbl("pat_steal");
                        let l_cln = self.fresh_lbl("pat_clone");
                        let l_end = self.fresh_lbl("pat_end");
                        let _ = writeln!(
                            self.body,
                            "  br i1 {}, label %{}, label %{}",
                            was_own, l_steal, l_cln
                        );
                        let _ = writeln!(self.body, "{}:", l_steal);
                        let _ = writeln!(
                            self.body,
                            "  store {} {}, ptr {}",
                            lty,
                            zero_literal(&expr.ty),
                            porig.scrut_payload_ptr
                        );
                        let _ = writeln!(self.body, "  br label %{}", l_end);
                        let _ = writeln!(self.body, "{}:", l_cln);
                        let clone_sym = self.mctx.drop_glue.ensure_clone_fn(
                            &expr.ty,
                            &self.mctx.struct_map,
                            &self.mctx.enum_map,
                            &self.mctx.table_map,
                        );
                        let _ = writeln!(self.body, "  call void {}(ptr {})", clone_sym, tmp);
                        let _ = writeln!(self.body, "  br label %{}", l_end);
                        let _ = writeln!(self.body, "{}:", l_end);
                        let out = self.fresh_tmp();
                        let _ = writeln!(self.body, "  {} = load {}, ptr {}", out, lty, tmp);
                        out
                    } else {
                        self.clone_ssa_value(&val, &expr.ty)
                    }
                } else if can_move_var && self.local_own_flags.contains_key(name) {
                    if let Some(slot_ptr) = self.locals.get(name).map(|s| s.ptr.clone()) {
                        if !slot_ptr.starts_with("%arg_") {
                            let _ = writeln!(
                                self.body,
                                "  store {} {}, ptr {}",
                                llvm_ty(&expr.ty),
                                zero_literal(&expr.ty),
                                slot_ptr
                            );
                            val
                        } else {
                            self.clone_ssa_value(&val, &expr.ty)
                        }
                    } else {
                        self.clone_ssa_value(&val, &expr.ty)
                    }
                } else {
                    self.clone_ssa_value(&val, &expr.ty)
                }
            }
            HirExprKind::Field { base, field_idx, .. } => {
                if let Some((root_var, root_span, steps)) = extract_field_chain(expr) {
                    if let Some(root_slot) = self.locals.get(&root_var).cloned() {
                        let mut ptr_cur = root_slot.ptr.clone();
                        for (sname, fidx) in &steps {
                            let gp = self.fresh_tmp();
                            let _ = writeln!(
                                self.body,
                                "  {} = getelementptr inbounds %struct.{}, ptr {}, i32 0, i32 {}",
                                gp, sname, ptr_cur, fidx
                            );
                            ptr_cur = gp;
                        }
                        let lty = llvm_ty(&expr.ty);
                        let val = self.fresh_tmp();
                        let _ = writeln!(self.body, "  {} = load {}, ptr {}", val, lty, ptr_cur);
                        if !root_slot.ptr.starts_with("%arg_")
                            && self.local_own_flags.contains_key(&root_var)
                            && self.dead_move_spans.contains(&root_span)
                        {
                            let _ = writeln!(
                                self.body,
                                "  store {} {}, ptr {}",
                                lty,
                                zero_literal(&expr.ty),
                                ptr_cur
                            );
                            val
                        } else {
                            self.clone_ssa_value(&val, &expr.ty)
                        }
                    } else {
                        let v = self.emit_expr(expr);
                        self.clone_ssa_value(&v, &expr.ty)
                    }
                } else if !is_place_expr(base) {
                    if let Ty::Struct(sname) = &base.ty {
                        // Rvalue struct field extraction (`make_pair().a`): steal `.a`, drop rest of `make_pair()`!
                        let bv = self.emit_owned_value(base);
                        let bslot = self.alloca_entry("rv_struct", &base.ty);
                        let _ = writeln!(
                            self.body,
                            "  store %struct.{} {}, ptr {}",
                            sname, bv, bslot
                        );
                        let fp = self.fresh_tmp();
                        let _ = writeln!(
                            self.body,
                            "  {} = getelementptr inbounds %struct.{}, ptr {}, i32 0, i32 {}",
                            fp, sname, bslot, field_idx
                        );
                        let lty = llvm_ty(&expr.ty);
                        let val = self.fresh_tmp();
                        let _ = writeln!(self.body, "  {} = load {}, ptr {}", val, lty, fp);
                        let _ = writeln!(
                            self.body,
                            "  store {} {}, ptr {}",
                            lty,
                            zero_literal(&expr.ty),
                            fp
                        );
                        self.emit_single_drop(&bslot, &base.ty);
                        val
                    } else {
                        let v = self.emit_expr(expr);
                        self.clone_ssa_value(&v, &expr.ty)
                    }
                } else {
                    let v = self.emit_expr(expr);
                    self.clone_ssa_value(&v, &expr.ty)
                }
            }
            HirExprKind::VecIndex { vec, index } => {
                if is_place_expr(vec) {
                    let v = self.emit_expr(expr);
                    self.clone_ssa_value(&v, &expr.ty)
                } else {
                    // Rvalue Vec indexing (`make_mat()[i]`): steal element `i` owned, drop outer rvalue!
                    self.emit_gpu_sync_if_dirty();
                    let idx_v = self.emit_expr(index);
                    let vv = self.emit_owned_value(vec);
                    let vslot = self.alloca_entry("rv_vec", &vec.ty);
                    let _ = writeln!(self.body, "  store %ZeloVec {}, ptr {}", vv, vslot);
                    let lv = self.fresh_tmp();
                    let dp = self.fresh_tmp();
                    let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 0", lv, vv);
                    let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 2", dp, vv);
                    if !self.is_bounds_proved(expr.span) {
                        let ok = self.fresh_tmp();
                        let l_ok = self.fresh_lbl("rvidx_ok");
                        let l_trap = self.fresh_lbl("rvidx_oob");
                        let _ = writeln!(self.body, "  {} = icmp ult i64 {}, {}", ok, idx_v, lv);
                        let _ = writeln!(
                            self.body,
                            "  br i1 {}, label %{}, label %{}, !prof !900011",
                            ok, l_ok, l_trap
                        );
                        let _ = writeln!(self.body, "{}:", l_trap);
                        self.emit_bounds_trap_call(&idx_v, &lv, expr.span);
                        let _ = writeln!(self.body, "  unreachable");
                        let _ = writeln!(self.body, "{}:", l_ok);
                    }
                    let ep = self.fresh_tmp();
                    let lty = llvm_ty(&expr.ty);
                    let res = self.fresh_tmp();
                    let _ = writeln!(
                        self.body,
                        "  {} = getelementptr inbounds {}, ptr {}, i64 {}",
                        ep, lty, dp, idx_v
                    );
                    let _ = writeln!(self.body, "  {} = load {}, ptr {}", res, lty, ep);
                    let _ = writeln!(
                        self.body,
                        "  store {} {}, ptr {}",
                        lty,
                        zero_literal(&expr.ty),
                        ep
                    );
                    self.emit_single_drop(&vslot, &vec.ty);
                    res
                }
            }
            HirExprKind::IfExpr { cond, then_block, else_block } => {
                self.emit_if_expr_mode(cond, then_block, else_block, &expr.ty, true)
            }
            HirExprKind::Match { scrutinee, arms } => {
                self.emit_match_expr_mode(scrutinee, arms, &expr.ty, true)
            }
            _ => self.emit_expr(expr),
        };
        self.pop_debug_span(prev_dbg);
        res
    }

    /// Evaluates a non-`Var` argument passed to a non-`take` borrow parameter (or discarded in
    /// `HirStmt::Expr`): keeps fresh rvalue allocations armed so a post-call temp drop reclaims them,
    /// while disarming any place projection without mutating its owner.
    fn emit_temp_rvalue_for_cleanup(&mut self, expr: &HirExpr) -> String {
        if !self.needs_drop(&expr.ty) || self.is_in_outlined_kernel() {
            return self.emit_expr(expr);
        }
        if is_place_expr(expr) {
            let v = self.emit_expr(expr);
            return self.disarm_ssa_value(&v, &expr.ty);
        }
        match &expr.kind {
            HirExprKind::IfExpr { cond, then_block, else_block } => {
                let cv = self.emit_expr(cond);
                let res_slot = self.alloca_entry("if_tmp", &expr.ty);
                let _ = writeln!(
                    self.body,
                    "  store {} {}, ptr {}",
                    llvm_ty(&expr.ty),
                    zero_literal(&expr.ty),
                    res_slot
                );
                let l_then = self.fresh_lbl("ift_then");
                let l_else = self.fresh_lbl("ift_else");
                let l_end = self.fresh_lbl("ift_end");
                let _ = writeln!(self.body, "  br i1 {}, label %{}, label %{}", cv, l_then, l_else);
                let _ = writeln!(self.body, "{}:", l_then);
                self.terminated = false;
                if let Some(tv) = self.emit_block_temp_rvalue(then_block) {
                    if !self.terminated {
                        let _ = writeln!(self.body, "  store {} {}, ptr {}", llvm_ty(&expr.ty), tv, res_slot);
                    }
                }
                let tt = self.terminated;
                if !tt {
                    let _ = writeln!(self.body, "  br label %{}", l_end);
                }
                let _ = writeln!(self.body, "{}:", l_else);
                self.terminated = false;
                if let Some(ev) = self.emit_block_temp_rvalue(else_block) {
                    if !self.terminated {
                        let _ = writeln!(self.body, "  store {} {}, ptr {}", llvm_ty(&expr.ty), ev, res_slot);
                    }
                }
                let et = self.terminated;
                if !et {
                    let _ = writeln!(self.body, "  br label %{}", l_end);
                }
                self.terminated = tt && et;
                if self.terminated {
                    return zero_literal(&expr.ty);
                }
                let _ = writeln!(self.body, "{}:", l_end);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = load {}, ptr {}", r, llvm_ty(&expr.ty), res_slot);
                r
            }
            _ => self.emit_owned_value(expr),
        }
    }

    fn emit_block_temp_rvalue(&mut self, blk: &HirBlock) -> Option<String> {
        let saved_locals = self.locals.clone();
        let saved_owns = self.local_own_flags.clone();
        self.push_drop_scope(false, false);
        for stmt in &blk.stmts {
            if self.terminated {
                break;
            }
            self.emit_stmt(stmt);
        }
        let tail = if !self.terminated {
            blk.tail_expr
                .as_ref()
                .map(|t| self.emit_temp_rvalue_for_cleanup(t))
        } else {
            None
        };
        self.pop_and_emit_drop_scope_keeping(None);
        self.locals = saved_locals;
        self.local_own_flags = saved_owns;
        tail
    }

    fn emit_scope_cleanup(&mut self, scope: &DropScope, keep_str_ptr: Option<&str>) {
        for (slot_ptr, own_flag, ty) in scope.owned_drops.iter().rev() {
            self.emit_flagged_drop(slot_ptr, own_flag.as_deref(), ty);
        }
        if let Some(ref mark_slot) = scope.str_mark_slot {
            let m = self.fresh_tmp();
            let _ = writeln!(self.body, "  {} = load i64, ptr {}", m, mark_slot);
            if let Some(keep) = keep_str_ptr {
                let _ = writeln!(
                    self.body,
                    "  call void @zelo_str_release_keep(i64 {}, ptr {})",
                    m, keep
                );
            } else {
                let _ = writeln!(self.body, "  call void @zelo_str_release(i64 {})", m);
            }
        }
    }

    fn pop_and_emit_drop_scope_keeping(&mut self, keep_str_ptr: Option<&str>) {
        if let Some(scope) = self.drop_scopes.pop() {
            if !self.terminated {
                self.emit_scope_cleanup(&scope, keep_str_ptr);
            }
        }
    }

    fn emit_all_active_drops_keeping(&mut self, keep_str_ptr: Option<&str>) {
        let scopes: Vec<DropScope> = self.drop_scopes.iter().rev().cloned().collect();
        for s in &scopes {
            self.emit_scope_cleanup(s, keep_str_ptr);
        }
    }

    fn emit_loop_break_drops(&mut self) {
        let mut to_clean = Vec::new();
        for s in self.drop_scopes.iter().rev() {
            to_clean.push(s.clone());
            if s.is_loop_scope {
                break;
            }
        }
        for s in &to_clean {
            self.emit_scope_cleanup(s, None);
        }
    }

    fn emit_block_raw_mode(
        &mut self,
        blk: &HirBlock,
        consume_tail: bool,
        fn_exit_tail: bool,
    ) -> Option<String> {
        for stmt in &blk.stmts {
            if self.terminated {
                break;
            }
            self.emit_stmt(stmt);
        }
        if !self.terminated {
            if let Some(t) = &blk.tail_expr {
                if consume_tail && self.needs_drop(&t.ty) {
                    let force_mv = match &t.kind {
                        HirExprKind::Var(n) => fn_exit_tail && !self.ensures_vars.contains(n),
                        _ => false,
                    };
                    return Some(self.emit_owned_value_mode(t, force_mv));
                }
                return Some(self.emit_expr(t));
            }
        }
        None
    }
    fn emit_ensures_check(&mut self, ret_val: &str) {
        if self.current_ensures.is_empty() || self.ret_ty == Ty::Void {
            return;
        }
        let unproved: Vec<HirExpr> = self
            .current_ensures
            .iter()
            .filter(|e| !self.is_ensures_proved(e.span))
            .cloned()
            .collect();
        if unproved.is_empty() {
            return;
        }
        let ret_ty = self.ret_ty.clone();
        let slot = self.alloca_entry("ens_result", &ret_ty);
        let _ = writeln!(self.body, "  store {} {}, ptr {}", llvm_ty(&ret_ty), ret_val, slot);
        let prev = self.locals.insert(
            "result".to_string(),
            LocalSlot {
                ptr: slot,
                ty: ret_ty,
            },
        );
        for ens in &unproved {
            let prev_dbg = self.push_debug_span(ens.span);
            let ok = self.emit_expr(ens);
            let l_ok = self.fresh_lbl("ens_ok");
            let l_fail = self.fresh_lbl("ens_fail");
            let _ = writeln!(self.body, "  br i1 {}, label %{}, label %{}", ok, l_ok, l_fail);
            let _ = writeln!(self.body, "{}:", l_fail);
            self.emit_contract_trap(ens.span);
            let _ = writeln!(self.body, "  unreachable");
            let _ = writeln!(self.body, "{}:", l_ok);
            self.pop_debug_span(prev_dbg);
        }
        if let Some(p) = prev {
            self.locals.insert("result".to_string(), p);
        } else {
            self.locals.remove("result");
        }
    }

    fn emit_safe_int_div_rem(
        &mut self,
        is_rem: bool,
        lty: &str,
        lv: &str,
        rv: &str,
        span: Span,
        check_proof: bool,
        rhs_const: Option<i64>,
        is_unsigned: bool,
    ) -> String {
        let proved_nz = check_proof && self.is_div0_proved(span);
        if !proved_nz {
            let is_zero = self.fresh_tmp();
            let l_ok = self.fresh_lbl("div_nz");
            let l_trap = self.fresh_lbl("div_zero");
            let _ = writeln!(self.body, "  {} = icmp eq {} {}, 0", is_zero, lty, rv);
            let _ = writeln!(self.body, "  br i1 {}, label %{}, label %{}, !prof !900010", is_zero, l_trap, l_ok);
            let _ = writeln!(self.body, "{}:", l_trap);
            self.emit_div0_trap(span);
            let _ = writeln!(self.body, "  unreachable");
            let _ = writeln!(self.body, "{}:", l_ok);
        }
        let need_ovf = !is_unsigned
            && matches!(lty, "i64" | "i32")
            && !matches!(rhs_const, Some(c) if c != 0 && c != -1);
        if need_ovf {
            let min_val = if lty == "i32" { "-2147483648" } else { "-9223372036854775808" };
            let is_m1 = self.fresh_tmp();
            let is_min = self.fresh_tmp();
            let ovf = self.fresh_tmp();
            let l_ok = self.fresh_lbl("div_noovf");
            let l_trap = self.fresh_lbl("div_ovf");
            let _ = writeln!(self.body, "  {} = icmp eq {} {}, -1", is_m1, lty, rv);
            let _ = writeln!(self.body, "  {} = icmp eq {} {}, {}", is_min, lty, lv, min_val);
            let _ = writeln!(self.body, "  {} = and i1 {}, {}", ovf, is_m1, is_min);
            let _ = writeln!(self.body, "  br i1 {}, label %{}, label %{}, !prof !900010", ovf, l_trap, l_ok);
            let _ = writeln!(self.body, "{}:", l_trap);
            self.emit_div0_trap(span);
            let _ = writeln!(self.body, "  unreachable");
            let _ = writeln!(self.body, "{}:", l_ok);
        }
        let res = self.fresh_tmp();
        let inst = match (is_unsigned, is_rem) {
            (true, true) => "urem",
            (true, false) => "udiv",
            (false, true) => "srem",
            (false, false) => "sdiv",
        };
        let _ = writeln!(self.body, "  {} = {} {} {}, {}", res, inst, lty, lv, rv);
        res
    }

    fn emit_alloc_cap_check(&mut self, cap_v: &str, elem_bytes: usize, span: Span) {
        let max_cap = ((i64::MAX as u64) - 65536) / (elem_bytes.max(1) as u64);
        let bad = self.fresh_tmp();
        let l_ok = self.fresh_lbl("alloc_ok");
        let l_trap = self.fresh_lbl("alloc_bad");
        // Single unsigned compare catches BOTH `cap_v < 0` and `cap_v * elem_bytes` 64-bit wrap-around!
        let _ = writeln!(self.body, "  {} = icmp ugt i64 {}, {}", bad, cap_v, max_cap);
        let _ = writeln!(self.body, "  br i1 {}, label %{}, label %{}", bad, l_trap, l_ok);
        let _ = writeln!(self.body, "{}:", l_trap);
        let (f, l, c) = self.trap_loc_args(span);
        let _ = writeln!(
            self.body,
            "  call void @zelo_alloc_trap(ptr {}, i64 {}, i64 {})",
            f, l, c
        );
        let _ = writeln!(self.body, "  unreachable");
        let _ = writeln!(self.body, "{}:", l_ok);
    }
    pub(crate) fn fresh_tmp(&mut self) -> String {
        let id = self.tmp_seq;
        self.tmp_seq += 1;
        format!("%t{}", id)
    }

    fn fresh_lbl(&mut self, prefix: &str) -> String {
        let id = self.blk_seq;
        self.blk_seq += 1;
        format!("{}_{}", prefix, id)
    }

    pub(crate) fn alloca_entry(&mut self, hint: &str, ty: &Ty) -> String {
        let id = self.tmp_seq;
        self.tmp_seq += 1;
        let name = format!("%slot_{}_{}", sanitize(hint), id);
        let _ = writeln!(self.entry_allocas, "  {} = alloca {}", name, llvm_ty(ty));
        name
    }

    pub(crate) fn alloca_raw(&mut self, hint: &str, raw_llvm_ty: &str, align: usize) -> String {
        let id = self.tmp_seq;
        self.tmp_seq += 1;
        let name = format!("%slot_{}_{}", sanitize(hint), id);
        let _ = writeln!(
            self.entry_allocas,
            "  {} = alloca {}, align {}",
            name, raw_llvm_ty, align
        );
        name
    }

    fn emit_block_mode(&mut self, blk: &HirBlock, consume_tail: bool) -> Option<String> {
        let saved_locals = self.locals.clone();
        let saved_owns = self.local_own_flags.clone();
        self.push_drop_scope(false, false);
        let tail = self.emit_block_raw_mode(blk, consume_tail, false);
        self.pop_and_emit_drop_scope_keeping(None);
        self.locals = saved_locals;
        self.local_own_flags = saved_owns;
        tail
    }

    fn emit_block(&mut self, blk: &HirBlock) -> Option<String> {
        self.emit_block_mode(blk, false)
    }

    fn emit_loop_body_scoped(&mut self, body: &HirBlock) {
        let ret_has_other_str = self.ret_ty != Ty::Str
            && ty_may_contain_str(
                &self.ret_ty,
                &self.mctx.struct_map,
                &self.mctx.enum_map,
                &self.mctx.table_map,
            );
        let outer_var_names: HashSet<String> = self.locals.keys().cloned().collect();
        let can_str_arena = !self.is_in_outlined_kernel()
            && crate::drop_gen::block_allocates_strings_with_fns(
                body,
                &self.mctx.str_allocating_fns,
            )
            && !ret_has_other_str
            && !block_may_escape_str(body, &HashSet::new(), &outer_var_names, self.mctx);
        let saved_locals = self.locals.clone();
        let saved_owns = self.local_own_flags.clone();
        self.push_drop_scope(true, can_str_arena);
        let _ = self.emit_block_raw_mode(body, false, false);
        self.pop_and_emit_drop_scope_keeping(None);
        self.locals = saved_locals;
        self.local_own_flags = saved_owns;
    }

    fn resolve_lvalue_ptr(&mut self, lv: &HirLValue) -> Option<String> {
        match lv {
            HirLValue::Var { name, .. } => self.locals.get(name).map(|s| s.ptr.clone()),
            HirLValue::Field { base, field, .. } => {
                let base_ty = lvalue_ty(base)?;
                let Ty::Struct(sname) = base_ty else {
                    return None;
                };
                let base_ptr = self.resolve_lvalue_ptr(base)?;
                let fidx = self
                    .mctx
                    .struct_map
                    .get(&sname)?
                    .fields
                    .iter()
                    .position(|(n, _)| n == field)?;
                let fptr = self.fresh_tmp();
                let _ = writeln!(
                    self.body,
                    "  {} = getelementptr inbounds %struct.{}, ptr {}, i32 0, i32 {}",
                    fptr, sname, base_ptr, fidx
                );
                Some(fptr)
            }
            HirLValue::VecIndex {
                base,
                elem_ty,
                index,
                span: lv_span,
            } => {
                self.emit_gpu_sync_if_dirty();
                if let HirLValue::Var { name, .. } = base.as_ref() {
                    let idx_v = self.emit_expr(index);
                    let data_ptr = self.load_vec_data_ptr(name);
                    if !self.is_bounds_proved(*lv_span) {
                        self.emit_vec_bounds_check(name, &idx_v, *lv_span);
                    }
                    let elem_ptr = self.fresh_tmp();
                    let _ = writeln!(
                        self.body,
                        "  {} = getelementptr inbounds {}, ptr {}, i64 {}",
                        elem_ptr,
                        llvm_ty(elem_ty),
                        data_ptr,
                        idx_v
                    );
                    return Some(elem_ptr);
                }
                let vec_slot_ptr = self.resolve_lvalue_ptr(base)?;
                let idx_v = self.emit_expr(index);
                if !self.is_bounds_proved(*lv_span) {
                    let len_p = self.fresh_tmp();
                    let len_v = self.fresh_tmp();
                    let ok = self.fresh_tmp();
                    let l_ok = self.fresh_lbl("lv_vidx_ok");
                    let l_trap = self.fresh_lbl("lv_vidx_oob");
                    let _ = writeln!(
                        self.body,
                        "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 0",
                        len_p, vec_slot_ptr
                    );
                    let _ = writeln!(self.body, "  {} = load i64, ptr {}", len_v, len_p);
                    let _ = writeln!(self.body, "  {} = icmp ult i64 {}, {}", ok, idx_v, len_v);
                    let _ = writeln!(
                        self.body,
                        "  br i1 {}, label %{}, label %{}, !prof !900011",
                        ok, l_ok, l_trap
                    );
                    let _ = writeln!(self.body, "{}:", l_trap);
                    self.emit_bounds_trap_call(&idx_v, &len_v, *lv_span);
                    let _ = writeln!(self.body, "  unreachable");
                    let _ = writeln!(self.body, "{}:", l_ok);
                }
                let dp_p = self.fresh_tmp();
                let dp = self.fresh_tmp();
                let elem_ptr = self.fresh_tmp();
                let _ = writeln!(
                    self.body,
                    "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 2",
                    dp_p, vec_slot_ptr
                );
                let _ = writeln!(self.body, "  {} = load ptr, ptr {}", dp, dp_p);
                let _ = writeln!(
                    self.body,
                    "  {} = getelementptr inbounds {}, ptr {}, i64 {}",
                    elem_ptr,
                    llvm_ty(elem_ty),
                    dp,
                    idx_v
                );
                Some(elem_ptr)
            }
            _ => None,
        }
    }

    pub(crate) fn resolve_place_expr_ptr(&mut self, expr: &HirExpr) -> Option<String> {
        match &expr.kind {
            HirExprKind::Var(name) => self.locals.get(name).map(|s| s.ptr.clone()),
            HirExprKind::Field { base, field_idx, .. } => {
                let Ty::Struct(sname) = &base.ty else {
                    return None;
                };
                let base_ptr = self.resolve_place_expr_ptr(base)?;
                let fptr = self.fresh_tmp();
                let _ = writeln!(
                    self.body,
                    "  {} = getelementptr inbounds %struct.{}, ptr {}, i32 0, i32 {}",
                    fptr, sname, base_ptr, field_idx
                );
                Some(fptr)
            }
            HirExprKind::VecIndex { vec, index } => {
                if !matches!(vec.ty, Ty::Vec(_) | Ty::Slice(_)) {
                    return None;
                }
                self.emit_gpu_sync_if_dirty();
                if let HirExprKind::Var(name) = &vec.kind {
                    let idx_v = self.emit_expr(index);
                    let dp = self.load_vec_data_ptr(name);
                    if !self.is_bounds_proved(expr.span) {
                        self.emit_vec_bounds_check(name, &idx_v, expr.span);
                    }
                    let ep = self.fresh_tmp();
                    let _ = writeln!(
                        self.body,
                        "  {} = getelementptr inbounds {}, ptr {}, i64 {}",
                        ep,
                        llvm_ty(&expr.ty),
                        dp,
                        idx_v
                    );
                    return Some(ep);
                }
                let vec_slot_ptr = self.resolve_place_expr_ptr(vec)?;
                let idx_v = self.emit_expr(index);
                if !self.is_bounds_proved(expr.span) {
                    let len_p = self.fresh_tmp();
                    let len_v = self.fresh_tmp();
                    let ok = self.fresh_tmp();
                    let l_ok = self.fresh_lbl("pl_vidx_ok");
                    let l_trap = self.fresh_lbl("pl_vidx_oob");
                    let _ = writeln!(
                        self.body,
                        "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 0",
                        len_p, vec_slot_ptr
                    );
                    let _ = writeln!(self.body, "  {} = load i64, ptr {}", len_v, len_p);
                    let _ = writeln!(self.body, "  {} = icmp ult i64 {}, {}", ok, idx_v, len_v);
                    let _ = writeln!(
                        self.body,
                        "  br i1 {}, label %{}, label %{}, !prof !900011",
                        ok, l_ok, l_trap
                    );
                    let _ = writeln!(self.body, "{}:", l_trap);
                    self.emit_bounds_trap_call(&idx_v, &len_v, expr.span);
                    let _ = writeln!(self.body, "  unreachable");
                    let _ = writeln!(self.body, "{}:", l_ok);
                }
                let dp_p = self.fresh_tmp();
                let dp = self.fresh_tmp();
                let ep = self.fresh_tmp();
                let _ = writeln!(
                    self.body,
                    "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 2",
                    dp_p, vec_slot_ptr
                );
                let _ = writeln!(self.body, "  {} = load ptr, ptr {}", dp, dp_p);
                let _ = writeln!(
                    self.body,
                    "  {} = getelementptr inbounds {}, ptr {}, i64 {}",
                    ep,
                    llvm_ty(&expr.ty),
                    dp,
                    idx_v
                );
                Some(ep)
            }
            _ => None,
        }
    }

    fn emit_stmt(&mut self, stmt: &HirStmt) {
        let prev_dbg = stmt_span(stmt).and_then(|sp| {
            let saved = self.push_debug_span(sp);
            Some((true, saved))
        });
        self.emit_stmt_inner(stmt);
        if let Some((_, saved)) = prev_dbg {
            self.pop_debug_span(saved);
        }
    }

    fn emit_stmt_inner(&mut self, stmt: &HirStmt) {
        match stmt {
            HirStmt::Let { name, ty, value, .. } => {
                let needs_d = !self.is_in_outlined_kernel() && self.needs_drop(ty);
                let v = if needs_d {
                    self.emit_owned_value(value)
                } else {
                    self.emit_expr(value)
                };
                if self.terminated {
                    return;
                }
                let slot = self.alloca_entry(name, ty);
                let _ = writeln!(self.body, "  store {} {}, ptr {}", llvm_ty(ty), v, slot);
                self.locals.insert(name.clone(), LocalSlot { ptr: slot.clone(), ty: ty.clone() });
                self.pattern_origins.remove(name);
                if needs_d {
                    let own_slot = self.alloca_own_flag(name, true);
                    self.local_own_flags.insert(name.clone(), own_slot.clone());
                    if let Some(scope) = self.drop_scopes.last_mut() {
                        scope.owned_drops.push((slot, Some(own_slot), ty.clone()));
                    }
                } else {
                    self.local_own_flags.remove(name);
                }
            }
            HirStmt::Assign { target, op, value, span } => {
                let target_ty = match target {
                    HirLValue::Var { ty, .. } | HirLValue::Field { ty, .. } => Some(ty),
                    HirLValue::TableColIndex { elem_ty, .. }
                    | HirLValue::VecIndex { elem_ty, .. }
                    | HirLValue::SharedIndex { elem_ty, .. } => Some(elem_ty),
                };
                let move_rhs = !self.is_in_outlined_kernel()
                    && matches!(op, AssignOp::Assign)
                    && target_ty.is_some_and(|t| self.needs_drop(t));
                let rhs = if move_rhs {
                    self.emit_owned_value(value)
                } else {
                    self.emit_expr(value)
                };
                if self.terminated {
                    return;
                }
                match target {
                    HirLValue::Var { name, ty, .. } => {
                        let ptr = self.locals[name].ptr.clone();
                        let final_v = if matches!(op, AssignOp::Assign) {
                            if move_rhs {
                                if let Some(own_ptr) = self.local_own_flags.get(name).cloned() {
                                    // Drop previous owned value before whole-variable reassignment!
                                    self.emit_flagged_drop(&ptr, Some(&own_ptr), ty);
                                    let _ = writeln!(self.body, "  store i1 true, ptr {}", own_ptr);
                                }
                            }
                            rhs
                        } else {
                            let cur = self.fresh_tmp();
                            let _ = writeln!(self.body, "  {} = load {}, ptr {}", cur, llvm_ty(ty), ptr);
                            self.emit_assign_arith(*op, ty, &cur, &rhs, *span)
                        };
                        let _ = writeln!(self.body, "  store {} {}, ptr {}", llvm_ty(ty), final_v, ptr);
                    }
                    HirLValue::Field { ty, .. } | HirLValue::VecIndex { elem_ty: ty, .. } => {
                        let alias_sfx = match target {
                            HirLValue::VecIndex { base, .. } => match base.as_ref() {
                                HirLValue::Var { name, .. } => {
                                    self.vec_alias_meta.get(name).cloned().unwrap_or_default()
                                }
                                _ => String::new(),
                            },
                            _ => String::new(),
                        };
                        if let Some(elem_ptr) = self.resolve_lvalue_ptr(target) {
                            let final_v = if matches!(op, AssignOp::Assign) {
                                if move_rhs {
                                    self.emit_single_drop(&elem_ptr, ty);
                                }
                                rhs
                            } else {
                                let cur = self.fresh_tmp();
                                let _ = writeln!(
                                    self.body,
                                    "  {} = load {}, ptr {}{}",
                                    cur,
                                    llvm_ty(ty),
                                    elem_ptr,
                                    alias_sfx
                                );
                                self.emit_assign_arith(*op, ty, &cur, &rhs, *span)
                            };
                            let _ = writeln!(
                                self.body,
                                "  store {} {}, ptr {}{}",
                                llvm_ty(ty),
                                final_v,
                                elem_ptr,
                                alias_sfx
                            );
                        }
                    }
                    HirLValue::TableColIndex {
                        table_var,
                        table_name,
                        col_idx,
                        elem_ty,
                        index,
                        span: lv_span,
                        ..
                    } => {
                        self.emit_gpu_sync_if_dirty();
                        let idx_v = self.emit_expr(index);
                        let col_ptr = self.load_table_col_ptr(table_var, table_name, *col_idx);
                        if !self.is_bounds_proved(*lv_span) {
                            self.emit_table_bounds_check(table_var, table_name, &idx_v, *lv_span);
                        }
                        let elem_ptr = self.fresh_tmp();
                        let _ = writeln!(
                            self.body,
                            "  {} = getelementptr inbounds {}, ptr {}, i64 {}",
                            elem_ptr,
                            llvm_ty(elem_ty),
                            col_ptr,
                            idx_v
                        );
                        let final_v = if matches!(op, AssignOp::Assign) {
                            rhs
                        } else {
                            let cur = self.fresh_tmp();
                            let _ = writeln!(self.body, "  {} = load {}, ptr {}", cur, llvm_ty(elem_ty), elem_ptr);
                            self.emit_assign_arith(*op, elem_ty, &cur, &rhs, *span)
                        };
                        let _ = writeln!(self.body, "  store {} {}, ptr {}", llvm_ty(elem_ty), final_v, elem_ptr);
                    }
                    HirLValue::SharedIndex { .. } => {}
                }
            }
            HirStmt::If { cond, then_block, else_block, .. } => {
                let cv = self.emit_expr(cond);
                let l_then = self.fresh_lbl("if_then");
                let l_else = self.fresh_lbl("if_else");
                let l_end = self.fresh_lbl("if_end");
                let target_else = if else_block.is_some() { &l_else } else { &l_end };
                let _ = writeln!(self.body, "  br i1 {}, label %{}, label %{}", cv, l_then, target_else);

                let _ = writeln!(self.body, "{}:", l_then);
                self.terminated = false;
                self.emit_block(then_block);
                let then_term = self.terminated;
                if !then_term {
                    let _ = writeln!(self.body, "  br label %{}", l_end);
                }

                let mut else_term = false;
                if let Some(eb) = else_block {
                    let _ = writeln!(self.body, "{}:", l_else);
                    self.terminated = false;
                    self.emit_block(eb);
                    else_term = self.terminated;
                    if !else_term {
                        let _ = writeln!(self.body, "  br label %{}", l_end);
                    }
                }

                if then_term && else_term && else_block.is_some() {
                    self.terminated = true;
                } else {
                    let _ = writeln!(self.body, "{}:", l_end);
                    self.terminated = false;
                }
            }
            HirStmt::While { cond, body, .. } => {
                let body_has_gpu = crate::block_uses_gpu(body);
                if !body_has_gpu && block_touches_containers(body) {
                    self.emit_gpu_sync_if_dirty();
                } else if body_has_gpu {
                    self.gpu_dirty = true;
                }
                let l_cond = self.fresh_lbl("while_cond");
                let l_body = self.fresh_lbl("while_body");
                let l_end = self.fresh_lbl("while_end");
                let _ = writeln!(self.body, "  br label %{}", l_cond);
                let _ = writeln!(self.body, "{}:", l_cond);
                self.terminated = false;
                let cv = self.emit_expr(cond);
                let _ = writeln!(self.body, "  br i1 {}, label %{}, label %{}", cv, l_body, l_end);
                let _ = writeln!(self.body, "{}:", l_body);
                self.loop_stack.push((l_cond.clone(), l_end.clone()));
                self.in_loop_depth += 1;
                self.terminated = false;
                self.emit_loop_body_scoped(body);
                self.in_loop_depth -= 1;
                if !self.terminated {
                    let _ = writeln!(self.body, "  br label %{}", l_cond);
                }
                self.loop_stack.pop();
                if body_has_gpu {
                    self.gpu_dirty = true;
                }
                let _ = writeln!(self.body, "{}:", l_end);
                self.terminated = false;
            }
            HirStmt::ForRange { var, start, end, inclusive, exec, body, .. } => {
                if matches!(exec, ExecSpace::Par) {
                    self.emit_gpu_sync_if_dirty();
                    self.emit_par_for(var, start, end, body);
                    return;
                }
                if matches!(exec, ExecSpace::Gpu) {
                    self.emit_gpu_for(var, start, end, body);
                    return;
                }
                let body_has_gpu = crate::block_uses_gpu(body);
                if !body_has_gpu && block_touches_containers(body) {
                    self.emit_gpu_sync_if_dirty();
                } else if body_has_gpu {
                    self.gpu_dirty = true;
                }
                let s_val = self.emit_expr(start);
                let e_val = self.emit_expr(end);
                let iv_slot = self.alloca_entry(var, &Ty::I64);
                let _ = writeln!(self.body, "  store i64 {}, ptr {}", s_val, iv_slot);
                let prev = self.locals.insert(
                    var.clone(),
                    LocalSlot {
                        ptr: iv_slot.clone(),
                        ty: Ty::I64,
                    },
                );

                let l_cond = self.fresh_lbl("for_cond");
                let l_body = self.fresh_lbl("for_body");
                let l_step = self.fresh_lbl("for_step");
                let l_end = self.fresh_lbl("for_end");

                let _ = writeln!(self.body, "  br label %{}", l_cond);
                let _ = writeln!(self.body, "{}:", l_cond);
                let cur_i = self.fresh_tmp();
                let cmp = self.fresh_tmp();
                let pred = if *inclusive { "sle" } else { "slt" };
                let _ = writeln!(self.body, "  {} = load i64, ptr {}", cur_i, iv_slot);
                let _ = writeln!(self.body, "  {} = icmp {} i64 {}, {}", cmp, pred, cur_i, e_val);
                let _ = writeln!(self.body, "  br i1 {}, label %{}, label %{}", cmp, l_body, l_end);

                let _ = writeln!(self.body, "{}:", l_body);
                self.loop_stack.push((l_step.clone(), l_end.clone()));
                self.in_loop_depth += 1;
                self.terminated = false;
                self.emit_loop_body_scoped(body);
                self.in_loop_depth -= 1;
                if !self.terminated {
                    let _ = writeln!(self.body, "  br label %{}", l_step);
                }
                self.loop_stack.pop();
                if body_has_gpu {
                    self.gpu_dirty = true;
                }

                let start_nonneg = matches!(start.kind, HirExprKind::IntLit(v) if v >= 0);
                let _ = writeln!(self.body, "{}:", l_step);
                let i_cur = self.fresh_tmp();
                let i_next = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = load i64, ptr {}", i_cur, iv_slot);
                let add_flags = if start_nonneg { "nuw nsw" } else { "nsw" };
                let _ = writeln!(self.body, "  {} = add {} i64 {}, 1", i_next, add_flags, i_cur);
                let _ = writeln!(self.body, "  store i64 {}, ptr {}", i_next, iv_slot);
                if self.block_has_proved_push_int_div_or_rem(body) {
                    let _ = writeln!(self.body, "  br label %{}, !llvm.loop !900000", l_cond);
                } else {
                    let _ = writeln!(self.body, "  br label %{}", l_cond);
                }

                let _ = writeln!(self.body, "{}:", l_end);
                self.terminated = false;
                if let Some(p) = prev {
                    self.locals.insert(var.clone(), p);
                } else {
                    self.locals.remove(var);
                }
            }
            HirStmt::GpuFor2D { row_var, col_var, r_start, r_end, c_start, c_end, body, .. } => {
                self.emit_gpu_for_2d(row_var, col_var, r_start, r_end, c_start, c_end, body);
            }
            HirStmt::Return { value, .. } => {
                if let Some(v) = value {
                    let rv = if self.needs_drop(&self.ret_ty) {
                        let force_mv = match &v.kind {
                            HirExprKind::Var(n) => !self.ensures_vars.contains(n),
                            _ => false,
                        };
                        self.emit_owned_value_mode(v, force_mv)
                    } else {
                        self.emit_expr(v)
                    };
                    self.emit_ensures_check(&rv);
                    let keep_s = if self.ret_ty == Ty::Str { Some(rv.as_str()) } else { None };
                    self.emit_all_active_drops_keeping(keep_s);
                    let _ = writeln!(self.body, "  ret {} {}", llvm_ty(&self.ret_ty), rv);
                } else {
                    self.emit_all_active_drops_keeping(None);
                    self.body.push_str("  ret void\n");
                }
                self.terminated = true;
            }
            HirStmt::Become { callee, args, .. } => {
                let target_params: Vec<(bool, ParamMode)> = self
                    .mctx
                    .fn_map
                    .get(callee)
                    .map(|f| f.params.iter().map(|p| (is_by_ref_param(p), p.mode)).collect())
                    .unwrap_or_default();
                let mut arg_strs = Vec::new();
                let mut uses_local_alloca = false;
                let mut temp_rval_drops: Vec<(String, Ty)> = Vec::new();
                for (idx, (mode, a)) in args.iter().enumerate() {
                    let (pass_ref, target_mode) = target_params.get(idx).copied().unwrap_or_else(|| {
                        (
                            matches!(mode, ParamMode::Mut | ParamMode::Ref)
                                || matches!(a.ty, Ty::Table(_) | Ty::Vec(_) | Ty::Slice(_)),
                            *mode,
                        )
                    });
                    let is_take = matches!(mode, ParamMode::Take) || matches!(target_mode, ParamMode::Take);
                    let is_mut = matches!(mode, ParamMode::Mut) || matches!(target_mode, ParamMode::Mut);
                    if pass_ref {
                        if !is_take {
                            if let HirExprKind::Var(n) = &a.kind {
                                let p = self.locals[n].ptr.clone();
                                if !p.starts_with("%arg_") {
                                    uses_local_alloca = true;
                                }
                                arg_strs.push(format!("ptr {}", p));
                                continue;
                            }
                            if is_mut && is_place_expr(a) {
                                if let Some(p) = self.resolve_place_expr_ptr(a) {
                                    uses_local_alloca = true;
                                    arg_strs.push(format!("ptr {}", p));
                                    continue;
                                }
                            }
                        }
                        let can_force = !matches!(
                            &a.kind,
                            HirExprKind::Var(n) if self.ensures_vars.contains(n)
                        );
                        let v = if is_take && self.needs_drop(&a.ty) {
                            self.emit_owned_value_mode(a, can_force)
                        } else if !is_take && self.needs_drop(&a.ty) {
                            self.emit_temp_rvalue_for_cleanup(a)
                        } else {
                            self.emit_expr(a)
                        };
                        let ltty = llvm_ty(&a.ty);
                        let tmp_slot = self.alloca_entry("become_ref", &a.ty);
                        let _ = writeln!(self.body, "  store {} {}, ptr {}", ltty, v, tmp_slot);
                        if !is_take && self.needs_drop(&a.ty) {
                            temp_rval_drops.push((tmp_slot.clone(), a.ty.clone()));
                        }
                        uses_local_alloca = true;
                        arg_strs.push(format!("ptr {}", tmp_slot));
                        continue;
                    }
                    let can_force = !matches!(
                        &a.kind,
                        HirExprKind::Var(n) if self.ensures_vars.contains(n)
                    );
                    let v = if is_take && self.needs_drop(&a.ty) {
                        self.emit_owned_value_mode(a, can_force)
                    } else if !is_take && self.needs_drop(&a.ty) && !is_place_expr(a) {
                        let rv = self.emit_temp_rvalue_for_cleanup(a);
                        let tmp_slot = self.alloca_entry("become_tmp", &a.ty);
                        let _ = writeln!(self.body, "  store {} {}, ptr {}", llvm_ty(&a.ty), rv, tmp_slot);
                        temp_rval_drops.push((tmp_slot, a.ty.clone()));
                        rv
                    } else {
                        self.emit_expr(a)
                    };
                    arg_strs.push(format!("{} {}", llvm_ty(&a.ty), v));
                }
                let llvm_callee = format!("zl_{}", callee);
                let cc = if self.mctx.tail_fns.contains(callee) { "fastcc " } else { "" };
                let must_check_or_drop = !self.current_ensures.is_empty()
                    || self.has_active_cleanups()
                    || !temp_rval_drops.is_empty();
                let congruent_sig = self
                    .mctx
                    .fn_map
                    .get(&self.fn_name)
                    .zip(self.mctx.fn_map.get(callee))
                    .is_some_and(|(caller_f, callee_f)| musttail_compatible(caller_f, callee_f));
                let kw = if !must_check_or_drop
                    && !uses_local_alloca
                    && congruent_sig
                    && self.mctx.tail_fns.contains(callee)
                    && self.mctx.tail_fns.contains(&self.fn_name)
                {
                    "musttail call"
                } else if !must_check_or_drop && !uses_local_alloca {
                    "tail call"
                } else {
                    "call"
                };
                if self.ret_ty == Ty::Void {
                    let _ = writeln!(self.body, "  {} {}void @{}({})", kw, cc, llvm_callee, arg_strs.join(", "));
                    for (ts, tty) in temp_rval_drops.iter().rev() {
                        self.emit_single_drop(ts, tty);
                    }
                    if must_check_or_drop {
                        self.emit_all_active_drops_keeping(None);
                    }
                    self.body.push_str("  ret void\n");
                } else {
                    let res = self.fresh_tmp();
                    let _ = writeln!(
                        self.body,
                        "  {} = {} {}{} @{}({})",
                        res,
                        kw,
                        cc,
                        llvm_ty(&self.ret_ty),
                        llvm_callee,
                        arg_strs.join(", ")
                    );
                    for (ts, tty) in temp_rval_drops.iter().rev() {
                        self.emit_single_drop(ts, tty);
                    }
                    if must_check_or_drop {
                        self.emit_ensures_check(&res);
                        let keep_s = if self.ret_ty == Ty::Str { Some(res.as_str()) } else { None };
                        self.emit_all_active_drops_keeping(keep_s);
                    }
                    let _ = writeln!(self.body, "  ret {} {}", llvm_ty(&self.ret_ty), res);
                }
                self.terminated = true;
            }
            HirStmt::Assert { cond, span } => {
                let cv = self.emit_expr(cond);
                let l_ok = self.fresh_lbl("assert_ok");
                let l_fail = self.fresh_lbl("assert_fail");
                let _ = writeln!(self.body, "  br i1 {}, label %{}, label %{}", cv, l_ok, l_fail);
                let _ = writeln!(self.body, "{}:", l_fail);
                let (f, l, c) = self.trap_loc_args(*span);
                let _ = writeln!(
                    self.body,
                    "  call void @zelo_assert_fail(ptr {}, i64 {}, i64 {})",
                    f, l, c
                );
                self.body.push_str("  unreachable\n");
                let _ = writeln!(self.body, "{}:", l_ok);
            }
            HirStmt::Break(_) => {
                if let Some((_, brk)) = self.loop_stack.last().cloned() {
                    self.emit_loop_break_drops();
                    let _ = writeln!(self.body, "  br label %{}", brk);
                    self.terminated = true;
                }
            }
            HirStmt::Continue(_) => {
                if let Some((cont, _)) = self.loop_stack.last().cloned() {
                    self.emit_loop_break_drops();
                    let _ = writeln!(self.body, "  br label %{}", cont);
                    self.terminated = true;
                }
            }
            HirStmt::SharedTile { .. } => {}
            HirStmt::Expr(e) => {
                if !self.is_in_outlined_kernel()
                    && self.needs_drop(&e.ty)
                    && !is_place_expr(e)
                {
                    let rv = self.emit_temp_rvalue_for_cleanup(e);
                    if !self.terminated {
                        let tmp = self.alloca_entry("discard_rv", &e.ty);
                        let _ = writeln!(self.body, "  store {} {}, ptr {}", llvm_ty(&e.ty), rv, tmp);
                        self.emit_single_drop(&tmp, &e.ty);
                    }
                } else {
                    let _ = self.emit_expr(e);
                }
            }
        }
    }

    /// Outlines a `par for i in start..end { body }` into:
    /// 1. Inner vectorizable kernel with EVERY captured table column & Vec data pointer marked
    ///    **`ptr noalias align 64`** so LLVM 22 emits full NEON/AVX2 vectorization with zero alias guards!
    /// 2. Outer trampoline matching `void(i64 lo, i64 hi, ptr ctx)` passed to `zelo_par_for`
    ///    across all Apple M5 Pro cores!
    fn emit_gpu_for_2d(
        &mut self,
        row_var: &str,
        col_var: &str,
        r_start: &HirExpr,
        r_end: &HirExpr,
        c_start: &HirExpr,
        c_end: &HirExpr,
        body: &HirBlock,
    ) {
        let r0 = self.emit_expr(r_start);
        let r1 = self.emit_expr(r_end);
        let c0 = self.emit_expr(c_start);
        let c1 = self.emit_expr(c_end);

        let mut cap = ParCaptures::default();
        let mut inner_defs = BTreeSet::new();
        inner_defs.insert(row_var.to_string());
        inner_defs.insert(col_var.to_string());
        scan_block_captures(body, &self.locals, &mut inner_defs, &mut cap);

        let gid = self.mctx.gpu_seq;
        self.mctx.gpu_seq += 1;

        let ptr_bindings = self.build_gpu_ptr_bindings(&cap);
        let scalar_bindings: Vec<(String, Ty)> = cap.scalars.iter().cloned().collect();
        let msl = emit_msl_gpu_for_2d(
            gid,
            row_var,
            col_var,
            body,
            ptr_bindings,
            scalar_bindings,
            &self.mctx.fn_map,
        );
        self.mctx.msl_kernels.push(msl.msl_source.clone());

        let (msl_glob, _) = self.mctx.intern_string(&msl.msl_source);
        let (kname_glob, _) = self.mctx.intern_string(&msl.kernel_name);
        let (ptrs_arg, lens_arg, n_ptrs, scalars_arg, n_scalars) =
            self.pack_gpu_args(gid, &msl.ptr_bindings, &msl.scalar_bindings);

        let use_tg = if msl.uses_shared { 1 } else { 0 };
        let write_mask = compute_gpu_write_mask(body, &msl.ptr_bindings);
        let _ = writeln!(
            self.body,
            "  call void @zelo_gpu_for_2d(ptr {}, ptr {}, i64 {}, i64 {}, i64 {}, i64 {}, ptr {}, ptr {}, i32 {}, ptr {}, i32 {}, i32 {}, i64 {})",
            msl_glob, kname_glob, r0, r1, c0, c1, ptrs_arg, lens_arg, n_ptrs, scalars_arg, n_scalars, use_tg, write_mask as i64
        );
        self.gpu_dirty = true;
    }

    fn emit_gpu_for(&mut self, var: &str, start: &HirExpr, end: &HirExpr, body: &HirBlock) {
        let s_val = self.emit_expr(start);
        let e_val = self.emit_expr(end);
        let cap = self.collect_par_captures(var, body);
        let gid = self.mctx.gpu_seq;
        self.mctx.gpu_seq += 1;

        let ptr_bindings = self.build_gpu_ptr_bindings(&cap);
        let scalar_bindings: Vec<(String, Ty)> = cap.scalars.iter().cloned().collect();
        let msl = emit_msl_gpu_for(gid, var, body, ptr_bindings, scalar_bindings, &self.mctx.fn_map);
        self.mctx.msl_kernels.push(msl.msl_source.clone());

        let (msl_glob, _) = self.mctx.intern_string(&msl.msl_source);
        let (kname_glob, _) = self.mctx.intern_string(&msl.kernel_name);
        let (ptrs_arg, lens_arg, n_ptrs, scalars_arg, n_scalars) =
            self.pack_gpu_args(gid, &msl.ptr_bindings, &msl.scalar_bindings);

        let write_mask = compute_gpu_write_mask(body, &msl.ptr_bindings);
        let _ = writeln!(
            self.body,
            "  call void @zelo_gpu_for(ptr {}, ptr {}, i64 {}, i64 {}, ptr {}, ptr {}, i32 {}, ptr {}, i32 {}, i64 {})",
            msl_glob, kname_glob, s_val, e_val, ptrs_arg, lens_arg, n_ptrs, scalars_arg, n_scalars, write_mask as i64
        );
        self.gpu_dirty = true;
    }

    fn emit_gpu_reduce(
        &mut self,
        op: ReduceOp,
        init: &HirExpr,
        var: &str,
        start: &HirExpr,
        end: &HirExpr,
        body: &HirBlock,
        ty: &Ty,
    ) -> String {
        let init_v = self.emit_expr(init);
        let s_val = self.emit_expr(start);
        let e_val = self.emit_expr(end);
        let cap = self.collect_par_captures(var, body);
        let gid = self.mctx.gpu_seq;
        self.mctx.gpu_seq += 1;

        let ptr_bindings = self.build_gpu_ptr_bindings(&cap);
        let scalar_bindings: Vec<(String, Ty)> = cap.scalars.iter().cloned().collect();
        let msl = emit_msl_gpu_reduce(gid, op, ty, var, body, ptr_bindings, scalar_bindings, &self.mctx.fn_map);
        self.mctx.msl_kernels.push(msl.msl_source.clone());

        let (msl_glob, _) = self.mctx.intern_string(&msl.msl_source);
        let (kname_glob, _) = self.mctx.intern_string(&msl.kernel_name);
        let (ptrs_arg, lens_arg, n_ptrs, scalars_arg, n_scalars) =
            self.pack_gpu_args(gid, &msl.ptr_bindings, &msl.scalar_bindings);

        let op_code = match op {
            ReduceOp::Add => 0,
            ReduceOp::Mul => 1,
            ReduceOp::Min => 2,
            ReduceOp::Max => 3,
            ReduceOp::BitXor => 4,
        };
        let res = self.fresh_tmp();
        match ty {
            Ty::F32 => {
                let _ = writeln!(
                    self.body,
                    "  {} = call float @zelo_gpu_reduce_f32(ptr {}, ptr {}, i64 {}, i64 {}, i32 {}, float {}, ptr {}, ptr {}, i32 {}, ptr {}, i32 {})",
                    res, msl_glob, kname_glob, s_val, e_val, op_code, init_v, ptrs_arg, lens_arg, n_ptrs, scalars_arg, n_scalars
                );
            }
            Ty::F64 => {
                let _ = writeln!(
                    self.body,
                    "  {} = call double @zelo_gpu_reduce_f64(ptr {}, ptr {}, i64 {}, i64 {}, i32 {}, double {}, ptr {}, ptr {}, i32 {}, ptr {}, i32 {})",
                    res, msl_glob, kname_glob, s_val, e_val, op_code, init_v, ptrs_arg, lens_arg, n_ptrs, scalars_arg, n_scalars
                );
            }
            _ => {
                let _ = writeln!(
                    self.body,
                    "  {} = call i64 @zelo_gpu_reduce_i64(ptr {}, ptr {}, i64 {}, i64 {}, i32 {}, i64 {}, ptr {}, ptr {}, i32 {}, ptr {}, i32 {})",
                    res, msl_glob, kname_glob, s_val, e_val, op_code, init_v, ptrs_arg, lens_arg, n_ptrs, scalars_arg, n_scalars
                );
            }
        }
        res
    }

    fn build_gpu_ptr_bindings(&self, cap: &ParCaptures) -> Vec<GpuPtrBinding> {
        let mut out = Vec::new();
        for (tvar, tname, col_idx) in &cap.table_cols {
            let elem_ty = self.mctx.table_map[tname].columns[*col_idx].1.clone();
            out.push(GpuPtrBinding::TableCol {
                table_var: tvar.clone(),
                table_name: tname.clone(),
                col_idx: *col_idx,
                elem_ty,
                param_name: format!("gcol_{}_{}", sanitize(tvar), col_idx),
            });
        }
        for vvar in &cap.vecs {
            let elem_ty = match &self.locals[vvar].ty {
                Ty::Vec(t) | Ty::Slice(t) => (**t).clone(),
                _ => Ty::I64,
            };
            out.push(GpuPtrBinding::VecBuf {
                vec_var: vvar.clone(),
                elem_ty,
                param_name: format!("gvec_{}", sanitize(vvar)),
            });
        }
        out
    }

    fn pack_gpu_args(
        &mut self,
        gid: usize,
        ptrs: &[GpuPtrBinding],
        scalars: &[(String, Ty)],
    ) -> (String, String, usize, String, usize) {
        let n_ptrs = ptrs.len();
        let (ptrs_arg, lens_arg) = if n_ptrs == 0 {
            ("null".to_string(), "null".to_string())
        } else {
            let pa = format!("%gpu_ptrs_{}", gid);
            let la = format!("%gpu_lens_{}", gid);
            let _ = writeln!(self.entry_allocas, "  {} = alloca [{} x ptr], align 8", pa, n_ptrs);
            let _ = writeln!(self.entry_allocas, "  {} = alloca [{} x i64], align 8", la, n_ptrs);
            for (idx, pb) in ptrs.iter().enumerate() {
                let (data_ptr, byte_len) = match pb {
                    GpuPtrBinding::TableCol { table_var, table_name, col_idx, elem_ty, .. } => {
                        let cp = self.load_table_col_ptr(table_var, table_name, *col_idx);
                        let slot = self.locals[table_var].ptr.clone();
                        let len_p = self.fresh_tmp();
                        let len_v = self.fresh_tmp();
                        let bytes_v = self.fresh_tmp();
                        // Load field 0 (`len`) rather than `cap` so host-constructed C ABI `ZeloTable_*`
                        // descriptors with `.cap = 0` work seamlessly on Metal 4 GPU too!
                        let _ = writeln!(
                            self.body,
                            "  {} = getelementptr inbounds %table.{}, ptr {}, i32 0, i32 0",
                            len_p, table_name, slot
                        );
                        let _ = writeln!(self.body, "  {} = load i64, ptr {}", len_v, len_p);
                        let _ = writeln!(
                            self.body,
                            "  {} = mul i64 {}, {}",
                            bytes_v,
                            len_v,
                            elem_ty.byte_size().max(1)
                        );
                        (cp, bytes_v)
                    }
                    GpuPtrBinding::VecBuf { vec_var, elem_ty, .. } => {
                        let dp = self.load_vec_data_ptr(vec_var);
                        let slot = self.locals[vec_var].ptr.clone();
                        let len_p = self.fresh_tmp();
                        let len_v = self.fresh_tmp();
                        let cap_p = self.fresh_tmp();
                        let cap_v = self.fresh_tmp();
                        let use_cap = self.fresh_tmp();
                        let eff_elems = self.fresh_tmp();
                        let bytes_v = self.fresh_tmp();
                        let _ = writeln!(
                            self.body,
                            "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 0",
                            len_p, slot
                        );
                        let _ = writeln!(self.body, "  {} = load i64, ptr {}", len_v, len_p);
                        let _ = writeln!(
                            self.body,
                            "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 1",
                            cap_p, slot
                        );
                        let _ = writeln!(self.body, "  {} = load i64, ptr {}", cap_v, cap_p);
                        let _ = writeln!(self.body, "  {} = icmp sgt i64 {}, {}", use_cap, cap_v, len_v);
                        let _ = writeln!(
                            self.body,
                            "  {} = select i1 {}, i64 {}, i64 {}",
                            eff_elems, use_cap, cap_v, len_v
                        );
                        let _ = writeln!(
                            self.body,
                            "  {} = mul i64 {}, {}",
                            bytes_v,
                            eff_elems,
                            elem_ty.byte_size().max(1)
                        );
                        (dp, bytes_v)
                    }
                };
                let pe = self.fresh_tmp();
                let le = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = getelementptr inbounds [{} x ptr], ptr {}, i64 0, i64 {}", pe, n_ptrs, pa, idx);
                let _ = writeln!(self.body, "  store ptr {}, ptr {}", data_ptr, pe);
                let _ = writeln!(self.body, "  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 {}", le, n_ptrs, la, idx);
                let _ = writeln!(self.body, "  store i64 {}, ptr {}", byte_len, le);
            }
            (pa, la)
        };

        let n_scalars = scalars.len();
        let scalars_arg = if n_scalars == 0 {
            "null".to_string()
        } else {
            let sa = format!("%gpu_sc_{}", gid);
            let _ = writeln!(self.entry_allocas, "  {} = alloca [{} x i64], align 8", sa, n_scalars);
            for (idx, (sname, sty)) in scalars.iter().enumerate() {
                let slot = self.locals[sname].ptr.clone();
                let v = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = load {}, ptr {}", v, llvm_ty(sty), slot);
                let packed = match sty {
                    Ty::F32 => {
                        let bc = self.fresh_tmp();
                        let ze = self.fresh_tmp();
                        let _ = writeln!(self.body, "  {} = bitcast float {} to i32", bc, v);
                        let _ = writeln!(self.body, "  {} = zext i32 {} to i64", ze, bc);
                        ze
                    }
                    Ty::F64 => {
                        let f32v = self.fresh_tmp();
                        let bc = self.fresh_tmp();
                        let ze = self.fresh_tmp();
                        let _ = writeln!(self.body, "  {} = fptrunc double {} to float", f32v, v);
                        let _ = writeln!(self.body, "  {} = bitcast float {} to i32", bc, f32v);
                        let _ = writeln!(self.body, "  {} = zext i32 {} to i64", ze, bc);
                        ze
                    }
                    Ty::Bool => {
                        let ze = self.fresh_tmp();
                        let _ = writeln!(self.body, "  {} = zext i1 {} to i64", ze, v);
                        ze
                    }
                    Ty::I32 | Ty::U32 => {
                        let se = self.fresh_tmp();
                        let _ = writeln!(self.body, "  {} = sext i32 {} to i64", se, v);
                        se
                    }
                    _ => v,
                };
                let se = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 {}", se, n_scalars, sa, idx);
                let _ = writeln!(self.body, "  store i64 {}, ptr {}", packed, se);
            }
            sa
        };
        (ptrs_arg, lens_arg, n_ptrs, scalars_arg, n_scalars)
    }

    fn emit_par_for(&mut self, var: &str, start: &HirExpr, end: &HirExpr, body: &HirBlock) {
        let s_val = self.emit_expr(start);
        let e_val = self.emit_expr(end);

        let cap = self.collect_par_captures(var, body);
        let pid = self.mctx.par_seq;
        self.mctx.par_seq += 1;

        let ctx_ty_name = format!("%par_ctx_{}", pid);
        let vec_kernel_name = format!("@__ks_vec_for_{}", pid);
        let tramp_name = format!("@__ks_par_for_{}", pid);

        let (
            ctx_fields,
            ctx_store_ir,
            kernel_params,
            tramp_loads_ir,
            tramp_call_args,
            pinned_t,
            pinned_t_lens,
            pinned_v,
            pinned_v_lens,
            pinned_s,
        ) = self.build_par_capture_abi(&cap, &ctx_ty_name);

        // Emit context struct definition + pack values on caller stack
        let _ = writeln!(
            self.mctx.globals,
            "{} = type {{ {} }}",
            ctx_ty_name,
            if ctx_fields.is_empty() { "i64".to_string() } else { ctx_fields.join(", ") }
        );
        let ctx_slot = format!("%pctx_{}", pid);
        let _ = writeln!(self.entry_allocas, "  {} = alloca {}, align 64", ctx_slot, ctx_ty_name);
        self.body.push_str(&ctx_store_ir.replace("$CTX", &ctx_slot));
        let _ = writeln!(
            self.body,
            "  call void @zelo_par_for(i64 {}, i64 {}, ptr {}, ptr {})",
            s_val, e_val, tramp_name, ctx_slot
        );

        // Emit the inner `noalias align 64` SIMD vector kernel!
        let parent_proof_fn = self.proof_fn_name.clone();
        let parent_trap_file = self.trap_file_glob.clone();
        let mut inner_fg = FnGen {
            mctx: self.mctx,
            fn_name: format!("__ks_vec_for_{}", pid),
            proof_fn_name: parent_proof_fn,
            ret_ty: Ty::Void,
            entry_allocas: String::new(),
            body: String::new(),
            tmp_seq: 0,
            blk_seq: 0,
            locals: HashMap::new(),
            local_own_flags: HashMap::new(),
            pattern_origins: HashMap::new(),
            dead_move_spans: HashSet::new(),
            ensures_vars: HashSet::new(),
            loop_stack: Vec::new(),
            terminated: false,
            pinned_table_cols: pinned_t,
            pinned_table_lens: pinned_t_lens,
            pinned_vec_ptrs: pinned_v,
            pinned_vec_lens: pinned_v_lens,
            vec_alias_meta: HashMap::new(),
            in_outlined_kernel: true,
            pinned_scalars: pinned_s,
            current_ensures: Vec::new(),
            drop_scopes: Vec::new(),
            gpu_dirty: false,
            cpu_only_vecs: HashSet::new(),
            in_loop_depth: 0,
            trap_file_glob: parent_trap_file,
            dbg_sp_id: None,
            dbg_fn_line: 1,
            active_dbg_loc: None,
            dbg_body_cursor: 0,
        };

        let iv_slot = inner_fg.alloca_entry(var, &Ty::I64);
        inner_fg.locals.insert(var.to_string(), LocalSlot { ptr: iv_slot.clone(), ty: Ty::I64 });
        let _ = writeln!(inner_fg.body, "  store i64 %lo, ptr {}", iv_slot);
        let _ = writeln!(inner_fg.body, "  br label %vloop_cond");
        let _ = writeln!(inner_fg.body, "vloop_cond:");
        let iv = inner_fg.fresh_tmp();
        let cmp = inner_fg.fresh_tmp();
        let _ = writeln!(inner_fg.body, "  {} = load i64, ptr {}", iv, iv_slot);
        let _ = writeln!(inner_fg.body, "  {} = icmp slt i64 {}, %hi", cmp, iv);
        let _ = writeln!(inner_fg.body, "  br i1 {}, label %vloop_body, label %vloop_exit", cmp);
        let _ = writeln!(inner_fg.body, "vloop_body:");
        inner_fg.emit_block(body);
        let iv2 = inner_fg.fresh_tmp();
        let iv_next = inner_fg.fresh_tmp();
        let _ = writeln!(inner_fg.body, "  {} = load i64, ptr {}", iv2, iv_slot);
        let _ = writeln!(inner_fg.body, "  {} = add nuw nsw i64 {}, 1", iv_next, iv2);
        let _ = writeln!(inner_fg.body, "  store i64 {}, ptr {}", iv_next, iv_slot);
        let _ = writeln!(inner_fg.body, "  br label %vloop_cond");
        let _ = writeln!(inner_fg.body, "vloop_exit:");
        let _ = writeln!(inner_fg.body, "  ret void");

        let mut kernel_ir = String::new();
        let all_kparams = if kernel_params.is_empty() {
            "i64 %lo, i64 %hi".to_string()
        } else {
            format!("i64 %lo, i64 %hi, {}", kernel_params.join(", "))
        };
        let _ = writeln!(kernel_ir, "define internal void {}({}) {{", vec_kernel_name, all_kparams);
        kernel_ir.push_str("entry:\n");
        kernel_ir.push_str(&inner_fg.entry_allocas);
        kernel_ir.push_str(&inner_fg.body);
        kernel_ir.push_str("}\n\n");

        // Trampoline unpacking ctx and calling the `noalias` inner vector kernel
        let _ = writeln!(
            kernel_ir,
            "define internal void {}(i64 %lo, i64 %hi, ptr %ctx) {{",
            tramp_name
        );
        kernel_ir.push_str("entry:\n");
        kernel_ir.push_str(&tramp_loads_ir);
        let call_args = if tramp_call_args.is_empty() {
            "i64 %lo, i64 %hi".to_string()
        } else {
            format!("i64 %lo, i64 %hi, {}", tramp_call_args.join(", "))
        };
        let _ = writeln!(kernel_ir, "  call void {}({})", vec_kernel_name, call_args);
        kernel_ir.push_str("  ret void\n}\n\n");

        self.mctx.outlined_fns.push_str(&kernel_ir);
    }

    /// Outlines `par reduce(op, init) i in start..end { body }` across all cores + NEON SIMD!
    fn emit_par_reduce(
        &mut self,
        op: ReduceOp,
        init: &HirExpr,
        var: &str,
        start: &HirExpr,
        end: &HirExpr,
        body: &HirBlock,
        ty: &Ty,
    ) -> String {
        let init_v = self.emit_expr(init);
        let s_val = self.emit_expr(start);
        let e_val = self.emit_expr(end);

        let cap = self.collect_par_captures(var, body);
        let pid = self.mctx.par_seq;
        self.mctx.par_seq += 1;

        let ctx_ty_name = format!("%par_rctx_{}", pid);
        let vec_kernel_name = format!("@__ks_vec_red_{}", pid);
        let tramp_name = format!("@__ks_par_red_{}", pid);

        let (
            ctx_fields,
            ctx_store_ir,
            kernel_params,
            tramp_loads_ir,
            tramp_call_args,
            pinned_t,
            pinned_t_lens,
            pinned_v,
            pinned_v_lens,
            pinned_s,
        ) = self.build_par_capture_abi(&cap, &ctx_ty_name);

        let _ = writeln!(
            self.mctx.globals,
            "{} = type {{ {} }}",
            ctx_ty_name,
            if ctx_fields.is_empty() { "i64".to_string() } else { ctx_fields.join(", ") }
        );
        let ctx_slot = format!("%prctx_{}", pid);
        let _ = writeln!(self.entry_allocas, "  {} = alloca {}, align 64", ctx_slot, ctx_ty_name);
        self.body.push_str(&ctx_store_ir.replace("$CTX", &ctx_slot));

        let op_code = match op {
            ReduceOp::Add => 0,
            ReduceOp::Mul => 1,
            ReduceOp::Min => 2,
            ReduceOp::Max => 3,
            ReduceOp::BitXor => 4,
        };
        let is_fp = ty.is_float();
        let ret_llvm = if is_fp { "double" } else { "i64" };
        let res = self.fresh_tmp();
        if is_fp {
            let _ = writeln!(
                self.body,
                "  {} = call double @zelo_par_reduce_f64(i64 {}, i64 {}, i32 {}, double {}, ptr {}, ptr {})",
                res, s_val, e_val, op_code, init_v, tramp_name, ctx_slot
            );
        } else {
            let _ = writeln!(
                self.body,
                "  {} = call i64 @zelo_par_reduce_i64(i64 {}, i64 {}, i32 {}, i64 {}, ptr {}, ptr {})",
                res, s_val, e_val, op_code, init_v, tramp_name, ctx_slot
            );
        }

        // Emit inner SIMD reduction kernel with `fast` FP reduction so LLVM auto-vectorizes into NEON!
        let parent_proof_fn = self.proof_fn_name.clone();
        let parent_trap_file = self.trap_file_glob.clone();
        let mut inner_fg = FnGen {
            mctx: self.mctx,
            fn_name: format!("__ks_vec_red_{}", pid),
            proof_fn_name: parent_proof_fn,
            ret_ty: ty.clone(),
            entry_allocas: String::new(),
            body: String::new(),
            tmp_seq: 0,
            blk_seq: 0,
            locals: HashMap::new(),
            local_own_flags: HashMap::new(),
            pattern_origins: HashMap::new(),
            dead_move_spans: HashSet::new(),
            ensures_vars: HashSet::new(),
            loop_stack: Vec::new(),
            terminated: false,
            pinned_table_cols: pinned_t,
            pinned_table_lens: pinned_t_lens,
            pinned_vec_ptrs: pinned_v,
            pinned_vec_lens: pinned_v_lens,
            vec_alias_meta: HashMap::new(),
            in_outlined_kernel: true,
            pinned_scalars: pinned_s,
            current_ensures: Vec::new(),
            drop_scopes: Vec::new(),
            gpu_dirty: false,
            cpu_only_vecs: HashSet::new(),
            in_loop_depth: 0,
            trap_file_glob: parent_trap_file,
            dbg_sp_id: None,
            dbg_fn_line: 1,
            active_dbg_loc: None,
            dbg_body_cursor: 0,
        };

        let neutral = if is_fp {
            match op {
                ReduceOp::Add => "0.0".to_string(),
                ReduceOp::Mul => "1.0".to_string(),
                ReduceOp::Min => "0x7FF0000000000000".to_string(),
                ReduceOp::Max => "0xFFF0000000000000".to_string(),
                ReduceOp::BitXor => "0.0".to_string(),
            }
        } else {
            match op {
                ReduceOp::Add | ReduceOp::BitXor => "0".to_string(),
                ReduceOp::Mul => "1".to_string(),
                ReduceOp::Min => "9223372036854775807".to_string(),
                ReduceOp::Max => "-9223372036854775808".to_string(),
            }
        };

        let iv_slot = inner_fg.alloca_entry(var, &Ty::I64);
        let acc_slot = inner_fg.alloca_entry("__acc", ty);
        inner_fg.locals.insert(var.to_string(), LocalSlot { ptr: iv_slot.clone(), ty: Ty::I64 });
        let _ = writeln!(inner_fg.body, "  store i64 %lo, ptr {}", iv_slot);
        let _ = writeln!(inner_fg.body, "  store {} {}, ptr {}", ret_llvm, neutral, acc_slot);
        let _ = writeln!(inner_fg.body, "  br label %rloop_cond");
        let _ = writeln!(inner_fg.body, "rloop_cond:");
        let iv = inner_fg.fresh_tmp();
        let cmp = inner_fg.fresh_tmp();
        let _ = writeln!(inner_fg.body, "  {} = load i64, ptr {}", iv, iv_slot);
        let _ = writeln!(inner_fg.body, "  {} = icmp slt i64 {}, %hi", cmp, iv);
        let _ = writeln!(inner_fg.body, "  br i1 {}, label %rloop_body, label %rloop_exit", cmp);
        let _ = writeln!(inner_fg.body, "rloop_body:");
        let item = inner_fg.emit_block(body).unwrap_or_else(|| neutral.clone());
        let acc_cur = inner_fg.fresh_tmp();
        let acc_next = inner_fg.fresh_tmp();
        let _ = writeln!(inner_fg.body, "  {} = load {}, ptr {}", acc_cur, ret_llvm, acc_slot);
        if is_fp {
            let fadd = if inner_fg.mctx.strict_fp { "fadd" } else { "fadd fast" };
            let fmul = if inner_fg.mctx.strict_fp { "fmul" } else { "fmul fast" };
            let call_fp = if inner_fg.mctx.strict_fp { "call" } else { "call fast" };
            match op {
                ReduceOp::Add => {
                    let _ = writeln!(inner_fg.body, "  {} = {} double {}, {}", acc_next, fadd, acc_cur, item);
                }
                ReduceOp::Mul => {
                    let _ = writeln!(inner_fg.body, "  {} = {} double {}, {}", acc_next, fmul, acc_cur, item);
                }
                ReduceOp::Min => {
                    let _ = writeln!(inner_fg.body, "  {} = {} double @llvm.minnum.f64(double {}, double {})", acc_next, call_fp, acc_cur, item);
                }
                ReduceOp::Max => {
                    let _ = writeln!(inner_fg.body, "  {} = {} double @llvm.maxnum.f64(double {}, double {})", acc_next, call_fp, acc_cur, item);
                }
                ReduceOp::BitXor => {
                    let _ = writeln!(inner_fg.body, "  {} = {} double {}, {}", acc_next, fadd, acc_cur, item);
                }
            }
        } else {
            match op {
                ReduceOp::Add => {
                    let _ = writeln!(inner_fg.body, "  {} = add i64 {}, {}", acc_next, acc_cur, item);
                }
                ReduceOp::Mul => {
                    let _ = writeln!(inner_fg.body, "  {} = mul i64 {}, {}", acc_next, acc_cur, item);
                }
                ReduceOp::BitXor => {
                    let _ = writeln!(inner_fg.body, "  {} = xor i64 {}, {}", acc_next, acc_cur, item);
                }
                ReduceOp::Min => {
                    let c = inner_fg.fresh_tmp();
                    let _ = writeln!(inner_fg.body, "  {} = icmp slt i64 {}, {}", c, item, acc_cur);
                    let _ = writeln!(inner_fg.body, "  {} = select i1 {}, i64 {}, i64 {}", acc_next, c, item, acc_cur);
                }
                ReduceOp::Max => {
                    let c = inner_fg.fresh_tmp();
                    let _ = writeln!(inner_fg.body, "  {} = icmp sgt i64 {}, {}", c, item, acc_cur);
                    let _ = writeln!(inner_fg.body, "  {} = select i1 {}, i64 {}, i64 {}", acc_next, c, item, acc_cur);
                }
            }
        }
        let _ = writeln!(inner_fg.body, "  store {} {}, ptr {}", ret_llvm, acc_next, acc_slot);
        let iv2 = inner_fg.fresh_tmp();
        let iv_next = inner_fg.fresh_tmp();
        let _ = writeln!(inner_fg.body, "  {} = load i64, ptr {}", iv2, iv_slot);
        let _ = writeln!(inner_fg.body, "  {} = add nuw nsw i64 {}, 1", iv_next, iv2);
        let _ = writeln!(inner_fg.body, "  store i64 {}, ptr {}", iv_next, iv_slot);
        let _ = writeln!(inner_fg.body, "  br label %rloop_cond");
        let _ = writeln!(inner_fg.body, "rloop_exit:");
        let final_acc = inner_fg.fresh_tmp();
        let _ = writeln!(inner_fg.body, "  {} = load {}, ptr {}", final_acc, ret_llvm, acc_slot);
        let _ = writeln!(inner_fg.body, "  ret {} {}", ret_llvm, final_acc);

        let mut kernel_ir = String::new();
        let all_kparams = if kernel_params.is_empty() {
            "i64 %lo, i64 %hi".to_string()
        } else {
            format!("i64 %lo, i64 %hi, {}", kernel_params.join(", "))
        };
        let _ = writeln!(
            kernel_ir,
            "define internal {} {}({}) {{",
            ret_llvm, vec_kernel_name, all_kparams
        );
        kernel_ir.push_str("entry:\n");
        kernel_ir.push_str(&inner_fg.entry_allocas);
        kernel_ir.push_str(&inner_fg.body);
        kernel_ir.push_str("}\n\n");

        let _ = writeln!(
            kernel_ir,
            "define internal {} {}(i64 %lo, i64 %hi, ptr %ctx) {{",
            ret_llvm, tramp_name
        );
        kernel_ir.push_str("entry:\n");
        kernel_ir.push_str(&tramp_loads_ir);
        let call_args = if tramp_call_args.is_empty() {
            "i64 %lo, i64 %hi".to_string()
        } else {
            format!("i64 %lo, i64 %hi, {}", tramp_call_args.join(", "))
        };
        let _ = writeln!(kernel_ir, "  %rv = call {} {}({})", ret_llvm, vec_kernel_name, call_args);
        let _ = writeln!(kernel_ir, "  ret {} %rv\n}}\n", ret_llvm);

        self.mctx.outlined_fns.push_str(&kernel_ir);
        res
    }

    fn collect_par_captures(&self, loop_var: &str, body: &HirBlock) -> ParCaptures {
        let mut cap = ParCaptures::default();
        let mut local_defs = BTreeSet::new();
        local_defs.insert(loop_var.to_string());
        scan_block_captures(body, &self.locals, &mut local_defs, &mut cap);
        cap
    }

    #[allow(clippy::type_complexity)]
    fn build_par_capture_abi(
        &mut self,
        cap: &ParCaptures,
        ctx_ty: &str,
    ) -> (
        Vec<String>,
        String,
        Vec<String>,
        String,
        Vec<String>,
        HashMap<(String, usize), String>,
        HashMap<String, String>,
        HashMap<String, String>,
        HashMap<String, String>,
        HashMap<String, (String, Ty)>,
    ) {
        let mut ctx_fields = Vec::new();
        let mut store_ir = String::new();
        let mut kernel_params = Vec::new();
        let mut tramp_loads = String::new();
        let mut tramp_args = Vec::new();
        let mut pinned_t = HashMap::new();
        let mut pinned_t_lens = HashMap::new();
        let mut pinned_v = HashMap::new();
        let mut pinned_v_lens = HashMap::new();
        let mut pinned_s = HashMap::new();
        let mut fidx = 0usize;

        // 1. Captured SoA table columns -> each gets its own `ptr noalias align 64` parameter,
        //    plus one `i64` length per table for unproved runtime bounds checks!
        for (tvar, tname, col_idx) in &cap.table_cols {
            let col_ptr = self.load_table_col_ptr(tvar, tname, *col_idx);
            let gep = self.fresh_tmp();
            let _ = writeln!(
                store_ir,
                "  {} = getelementptr inbounds {}, ptr $CTX, i32 0, i32 {}",
                gep, ctx_ty, fidx
            );
            let _ = writeln!(store_ir, "  store ptr {}, ptr {}", col_ptr, gep);
            ctx_fields.push("ptr".to_string());

            let pname = format!("%pcol_{}_{}", sanitize(tvar), col_idx);
            kernel_params.push(format!("ptr noalias align 64 {}", pname));
            let _ = writeln!(
                tramp_loads,
                "  %cg_{} = getelementptr inbounds {}, ptr %ctx, i32 0, i32 {}",
                fidx, ctx_ty, fidx
            );
            let _ = writeln!(tramp_loads, "  %cv_{} = load ptr, ptr %cg_{}", fidx, fidx);
            tramp_args.push(format!("ptr %cv_{}", fidx));
            pinned_t.insert((tvar.clone(), *col_idx), pname);
            fidx += 1;

            if !pinned_t_lens.contains_key(tvar) {
                let lv = if let Some(pl) = self.pinned_table_lens.get(tvar).cloned() {
                    pl
                } else {
                    let tslot = self.locals[tvar].ptr.clone();
                    let lp = self.fresh_tmp();
                    let lv = self.fresh_tmp();
                    let _ = writeln!(
                        self.body,
                        "  {} = getelementptr inbounds %table.{}, ptr {}, i32 0, i32 0",
                        lp, tname, tslot
                    );
                    let _ = writeln!(self.body, "  {} = load i64, ptr {}", lv, lp);
                    lv
                };
                let lgep = self.fresh_tmp();
                let _ = writeln!(
                    store_ir,
                    "  {} = getelementptr inbounds {}, ptr $CTX, i32 0, i32 {}",
                    lgep, ctx_ty, fidx
                );
                let _ = writeln!(store_ir, "  store i64 {}, ptr {}", lv, lgep);
                ctx_fields.push("i64".to_string());
                let lname = format!("%ptlen_{}", sanitize(tvar));
                kernel_params.push(format!("i64 {}", lname));
                let _ = writeln!(
                    tramp_loads,
                    "  %cg_{} = getelementptr inbounds {}, ptr %ctx, i32 0, i32 {}",
                    fidx, ctx_ty, fidx
                );
                let _ = writeln!(tramp_loads, "  %cv_{} = load i64, ptr %cg_{}", fidx, fidx);
                tramp_args.push(format!("i64 %cv_{}", fidx));
                pinned_t_lens.insert(tvar.clone(), lname);
                fidx += 1;
            }
        }

        // 2. Captured Vec/Slice data buffers:
        //    - Owned `Vec<T>` gets `ptr noalias align 64` when no `Slice<T>` is captured (disjoint allocations).
        //    - `Slice<T>` views may have unaligned element offsets or alias another captured Vec/Slice,
        //      so omit `align 64` on `Slice<T>` and omit `noalias` across Vec/Slice captures if any slice is present.
        let has_slice_capture = cap
            .vecs
            .iter()
            .any(|v| matches!(self.locals.get(v).map(|s| &s.ty), Some(Ty::Slice(_))));
        for vvar in &cap.vecs {
            let data_ptr = self.load_vec_data_ptr(vvar);
            let gep = self.fresh_tmp();
            let _ = writeln!(
                store_ir,
                "  {} = getelementptr inbounds {}, ptr $CTX, i32 0, i32 {}",
                gep, ctx_ty, fidx
            );
            let _ = writeln!(store_ir, "  store ptr {}, ptr {}", data_ptr, gep);
            ctx_fields.push("ptr".to_string());

            let pname = format!("%pvec_{}", sanitize(vvar));
            let is_slice = matches!(self.locals.get(vvar).map(|s| &s.ty), Some(Ty::Slice(_)));
            let vec_align = if self.mctx.uses_gpu { 64 } else { 16 };
            if is_slice {
                kernel_params.push(format!("ptr {}", pname));
            } else if has_slice_capture {
                kernel_params.push(format!("ptr align {} {}", vec_align, pname));
            } else {
                kernel_params.push(format!("ptr noalias align {} {}", vec_align, pname));
            }
            let _ = writeln!(
                tramp_loads,
                "  %cg_{} = getelementptr inbounds {}, ptr %ctx, i32 0, i32 {}",
                fidx, ctx_ty, fidx
            );
            let _ = writeln!(tramp_loads, "  %cv_{} = load ptr, ptr %cg_{}", fidx, fidx);
            tramp_args.push(format!("ptr %cv_{}", fidx));
            pinned_v.insert(vvar.clone(), pname);
            fidx += 1;

            let lv = if let Some(pl) = self.pinned_vec_lens.get(vvar).cloned() {
                pl
            } else {
                let vslot = self.locals[vvar].ptr.clone();
                let lp = self.fresh_tmp();
                let lv = self.fresh_tmp();
                let _ = writeln!(
                    self.body,
                    "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 0",
                    lp, vslot
                );
                let _ = writeln!(self.body, "  {} = load i64, ptr {}", lv, lp);
                lv
            };
            let lgep = self.fresh_tmp();
            let _ = writeln!(
                store_ir,
                "  {} = getelementptr inbounds {}, ptr $CTX, i32 0, i32 {}",
                lgep, ctx_ty, fidx
            );
            let _ = writeln!(store_ir, "  store i64 {}, ptr {}", lv, lgep);
            ctx_fields.push("i64".to_string());
            let lname = format!("%pvlen_{}", sanitize(vvar));
            kernel_params.push(format!("i64 {}", lname));
            let _ = writeln!(
                tramp_loads,
                "  %cg_{} = getelementptr inbounds {}, ptr %ctx, i32 0, i32 {}",
                fidx, ctx_ty, fidx
            );
            let _ = writeln!(tramp_loads, "  %cv_{} = load i64, ptr %cg_{}", fidx, fidx);
            tramp_args.push(format!("i64 %cv_{}", fidx));
            pinned_v_lens.insert(vvar.clone(), lname);
            fidx += 1;
        }

        // 3. Captured read-only scalars -> passed by value directly in registers!
        for (svar, sty) in &cap.scalars {
            let slot_ptr = self.locals[svar].ptr.clone();
            let val = self.fresh_tmp();
            let lty = llvm_ty(sty);
            let _ = writeln!(store_ir, "  {} = load {}, ptr {}", val, lty, slot_ptr);
            let gep = self.fresh_tmp();
            let _ = writeln!(
                store_ir,
                "  {} = getelementptr inbounds {}, ptr $CTX, i32 0, i32 {}",
                gep, ctx_ty, fidx
            );
            let _ = writeln!(store_ir, "  store {} {}, ptr {}", lty, val, gep);
            ctx_fields.push(lty.clone());

            let pname = format!("%ps_{}", sanitize(svar));
            kernel_params.push(format!("{} {}", lty, pname));
            let _ = writeln!(
                tramp_loads,
                "  %cg_{} = getelementptr inbounds {}, ptr %ctx, i32 0, i32 {}",
                fidx, ctx_ty, fidx
            );
            let _ = writeln!(tramp_loads, "  %cv_{} = load {}, ptr %cg_{}", fidx, lty, fidx);
            tramp_args.push(format!("{} %cv_{}", lty, fidx));
            pinned_s.insert(svar.clone(), (pname, sty.clone()));
            fidx += 1;
        }

        (
            ctx_fields,
            store_ir,
            kernel_params,
            tramp_loads,
            tramp_args,
            pinned_t,
            pinned_t_lens,
            pinned_v,
            pinned_v_lens,
            pinned_s,
        )
    }

    fn load_table_col_ptr(&mut self, table_var: &str, table_name: &str, col_idx: usize) -> String {
        if let Some(pinned) = self.pinned_table_cols.get(&(table_var.to_string(), col_idx)) {
            return pinned.clone();
        }
        let tbl_slot = self.locals[table_var].ptr.clone();
        let gep = self.fresh_tmp();
        let ptr_v = self.fresh_tmp();
        let _ = writeln!(
            self.body,
            "  {} = getelementptr inbounds %table.{}, ptr {}, i32 0, i32 {}",
            gep,
            table_name,
            tbl_slot,
            col_idx + 2
        );
        let _ = writeln!(self.body, "  {} = load ptr, ptr {}, align 8", ptr_v, gep);
        ptr_v
    }

    pub(crate) fn load_vec_data_ptr(&mut self, vec_var: &str) -> String {
        if let Some(pinned) = self.pinned_vec_ptrs.get(vec_var) {
            return pinned.clone();
        }
        let vslot = self.locals[vec_var].ptr.clone();
        let gep = self.fresh_tmp();
        let ptr_v = self.fresh_tmp();
        let _ = writeln!(
            self.body,
            "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 2",
            gep, vslot
        );
        let _ = writeln!(self.body, "  {} = load ptr, ptr {}, align 8", ptr_v, gep);
        ptr_v
    }

    fn emit_table_bounds_check(&mut self, table_var: &str, table_name: &str, idx_v: &str, span: Span) {
        let len_v = if let Some(plen) = self.pinned_table_lens.get(table_var).cloned() {
            plen
        } else {
            let tbl_slot = self.locals[table_var].ptr.clone();
            let len_ptr = self.fresh_tmp();
            let lv = self.fresh_tmp();
            let _ = writeln!(
                self.body,
                "  {} = getelementptr inbounds %table.{}, ptr {}, i32 0, i32 0",
                len_ptr, table_name, tbl_slot
            );
            let _ = writeln!(self.body, "  {} = load i64, ptr {}", lv, len_ptr);
            lv
        };
        let ok = self.fresh_tmp();
        let l_ok = self.fresh_lbl("bnd_ok");
        let l_trap = self.fresh_lbl("bnd_trap");
        let _ = writeln!(self.body, "  {} = icmp ult i64 {}, {}", ok, idx_v, len_v);
        let _ = writeln!(self.body, "  br i1 {}, label %{}, label %{}, !prof !900011", ok, l_ok, l_trap);
        let _ = writeln!(self.body, "{}:", l_trap);
        self.emit_bounds_trap_call(idx_v, &len_v, span);
        self.body.push_str("  unreachable\n");
        let _ = writeln!(self.body, "{}:", l_ok);
    }

    fn emit_vec_bounds_check(&mut self, vec_var: &str, idx_v: &str, span: Span) {
        let len_v = if let Some(plen) = self.pinned_vec_lens.get(vec_var).cloned() {
            plen
        } else {
            let vslot = self.locals[vec_var].ptr.clone();
            let len_ptr = self.fresh_tmp();
            let lv = self.fresh_tmp();
            let _ = writeln!(
                self.body,
                "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 0",
                len_ptr, vslot
            );
            let _ = writeln!(self.body, "  {} = load i64, ptr {}", lv, len_ptr);
            lv
        };
        let ok = self.fresh_tmp();
        let l_ok = self.fresh_lbl("vbnd_ok");
        let l_trap = self.fresh_lbl("vbnd_trap");
        let _ = writeln!(self.body, "  {} = icmp ult i64 {}, {}", ok, idx_v, len_v);
        let _ = writeln!(self.body, "  br i1 {}, label %{}, label %{}, !prof !900011", ok, l_ok, l_trap);
        let _ = writeln!(self.body, "{}:", l_trap);
        self.emit_bounds_trap_call(idx_v, &len_v, span);
        self.body.push_str("  unreachable\n");
        let _ = writeln!(self.body, "{}:", l_ok);
    }

    fn emit_assign_arith(&mut self, op: AssignOp, ty: &Ty, lhs: &str, rhs: &str, span: Span) -> String {
        let is_fp = ty.is_float();
        let lty = llvm_ty(ty);
        if !is_fp && matches!(op, AssignOp::DivAssign) {
            return self.emit_safe_int_div_rem(false, &lty, lhs, rhs, span, false, None, ty.is_unsigned());
        }
        let res = self.fresh_tmp();
        let inst = if is_fp {
            if self.mctx.strict_fp {
                match op {
                    AssignOp::AddAssign => "fadd",
                    AssignOp::SubAssign => "fsub",
                    AssignOp::MulAssign => "fmul",
                    AssignOp::DivAssign => "fdiv",
                    AssignOp::Assign => unreachable!(),
                }
            } else {
                match op {
                    AssignOp::AddAssign => "fadd fast",
                    AssignOp::SubAssign => "fsub fast",
                    AssignOp::MulAssign => "fmul fast",
                    AssignOp::DivAssign => "fdiv fast",
                    AssignOp::Assign => unreachable!(),
                }
            }
        } else {
            match op {
                AssignOp::AddAssign => "add",
                AssignOp::SubAssign => "sub",
                AssignOp::MulAssign => "mul",
                AssignOp::DivAssign => unreachable!(),
                AssignOp::Assign => unreachable!(),
            }
        };
        let _ = writeln!(self.body, "  {} = {} {} {}, {}", res, inst, lty, lhs, rhs);
        res
    }

    pub(crate) fn emit_expr(&mut self, expr: &HirExpr) -> String {
        let prev_dbg = self.push_debug_span(expr.span);
        let res = self.emit_expr_inner(expr);
        self.pop_debug_span(prev_dbg);
        res
    }

    fn emit_expr_inner(&mut self, expr: &HirExpr) -> String {
        match &expr.kind {
            HirExprKind::IntLit(v) => format!("{}", v),
            HirExprKind::FloatLit(v) => {
                if expr.ty == Ty::F16 {
                    format!("0xH{:04X}", f32_to_f16_bits(*v as f32))
                } else if expr.ty == Ty::F32 {
                    format_llvm_f64((*v as f32) as f64)
                } else {
                    format_llvm_f64(*v)
                }
            }
            HirExprKind::BoolLit(b) => if *b { "true" } else { "false" }.to_string(),
            HirExprKind::StrLit(s) => {
                let (gname, _len) = self.mctx.intern_string(s);
                gname
            }
            HirExprKind::Var(name) => {
                if let Some((pname, _)) = self.pinned_scalars.get(name) {
                    return pname.clone();
                }
                if let Some(slot) = self.locals.get(name).cloned() {
                    let t = self.fresh_tmp();
                    let _ = writeln!(self.body, "  {} = load {}, ptr {}", t, llvm_ty(&slot.ty), slot.ptr);
                    t
                } else if let Some(&ci) = self.mctx.consts_i64.get(name) {
                    format!("{}", ci)
                } else if let Some(&cf) = self.mctx.consts_f64.get(name) {
                    format_llvm_f64(cf)
                } else {
                    zero_literal(&expr.ty)
                }
            }
            HirExprKind::Unary { op, operand } => {
                let v = self.emit_expr(operand);
                let r = self.fresh_tmp();
                let lty = llvm_ty(&operand.ty);
                match op {
                    UnaryOp::Neg => {
                        if operand.ty.is_float() {
                            let _ = writeln!(self.body, "  {} = fneg fast {} {}", r, lty, v);
                        } else {
                            let _ = writeln!(self.body, "  {} = sub {} 0, {}", r, lty, v);
                        }
                    }
                    UnaryOp::Not => {
                        let _ = writeln!(self.body, "  {} = xor i1 {}, true", r, v);
                    }
                    UnaryOp::BitNot => {
                        let _ = writeln!(self.body, "  {} = xor {} {}, -1", r, lty, v);
                    }
                }
                r
            }
            HirExprKind::Cast { expr: inner, to } => {
                let v = self.emit_expr(inner);
                if &inner.ty == to {
                    return v;
                }
                let from_l = llvm_ty(&inner.ty);
                let to_l = llvm_ty(to);
                if from_l == to_l {
                    return v;
                }
                let r = self.fresh_tmp();
                let op = if inner.ty.is_int() && to.is_float() {
                    if inner.ty.is_unsigned() { "uitofp" } else { "sitofp" }
                } else if inner.ty.is_float() && to.is_int() {
                    if to.is_unsigned() { "fptoui" } else { "fptosi" }
                } else if inner.ty.is_float() && to.is_float() {
                    if inner.ty.byte_size() < to.byte_size() {
                        "fpext"
                    } else {
                        "fptrunc"
                    }
                } else if inner.ty.byte_size() < to.byte_size() {
                    if inner.ty.is_unsigned() { "zext" } else { "sext" }
                } else {
                    "trunc"
                };
                let _ = writeln!(self.body, "  {} = {} {} {} to {}", r, op, from_l, v, to_l);
                r
            }
            HirExprKind::Binary { op, lhs, rhs } => {
                // Short-circuit boolean `&&` and `||` so guarded indexing/div (`i < n && a[i] == k`) is 100% sound!
                if matches!(op, BinOp::And | BinOp::Or) {
                    let slot = self.alloca_entry("sc_bool", &Ty::Bool);
                    let lv = self.emit_expr(lhs);
                    let _ = writeln!(self.body, "  store i1 {}, ptr {}", lv, slot);
                    let l_rhs = self.fresh_lbl("sc_rhs");
                    let l_end = self.fresh_lbl("sc_end");
                    if *op == BinOp::And {
                        let _ = writeln!(self.body, "  br i1 {}, label %{}, label %{}", lv, l_rhs, l_end);
                    } else {
                        let _ = writeln!(self.body, "  br i1 {}, label %{}, label %{}", lv, l_end, l_rhs);
                    }
                    let _ = writeln!(self.body, "{}:", l_rhs);
                    let rv = self.emit_expr(rhs);
                    let _ = writeln!(self.body, "  store i1 {}, ptr {}", rv, slot);
                    let _ = writeln!(self.body, "  br label %{}", l_end);
                    let _ = writeln!(self.body, "{}:", l_end);
                    let res = self.fresh_tmp();
                    let _ = writeln!(self.body, "  {} = load i1, ptr {}", res, slot);
                    return res;
                }
                let lv = self.emit_expr(lhs);
                let rv = self.emit_expr(rhs);
                // First-class string concatenation & equality
                if lhs.ty == Ty::Str && rhs.ty == Ty::Str {
                    let res = self.fresh_tmp();
                    match op {
                        BinOp::Add => {
                            let _ = writeln!(self.body, "  {} = call ptr @zelo_str_concat(ptr {}, ptr {})", res, lv, rv);
                            return res;
                        }
                        BinOp::Eq => {
                            let eq8 = self.fresh_tmp();
                            let _ = writeln!(self.body, "  {} = call i8 @zelo_str_eq(ptr {}, ptr {})", eq8, lv, rv);
                            let _ = writeln!(self.body, "  {} = icmp ne i8 {}, 0", res, eq8);
                            return res;
                        }
                        BinOp::Ne => {
                            let eq8 = self.fresh_tmp();
                            let _ = writeln!(self.body, "  {} = call i8 @zelo_str_eq(ptr {}, ptr {})", eq8, lv, rv);
                            let _ = writeln!(self.body, "  {} = icmp eq i8 {}, 0", res, eq8);
                            return res;
                        }
                        _ => {}
                    }
                }
                let res = self.fresh_tmp();
                let is_fp = lhs.ty.is_float() || rhs.ty.is_float();
                let lty = if is_fp {
                    if lhs.ty == Ty::F16 && rhs.ty == Ty::F16 {
                        "half"
                    } else if lhs.ty == Ty::F32 && rhs.ty == Ty::F32 {
                        "float"
                    } else {
                        "double"
                    }
                } else {
                    match lhs.ty {
                        Ty::Bool => "i1",
                        Ty::I32 | Ty::U32 => "i32",
                        Ty::U8 => "i8",
                        _ => "i64",
                    }
                };
                if is_fp {
                    let fadd = if self.mctx.strict_fp { "fadd" } else { "fadd fast" };
                    let fsub = if self.mctx.strict_fp { "fsub" } else { "fsub fast" };
                    let fmul = if self.mctx.strict_fp { "fmul" } else { "fmul fast" };
                    let fdiv = if self.mctx.strict_fp { "fdiv" } else { "fdiv fast" };
                    match op {
                        BinOp::Add => writeln!(self.body, "  {} = {} {} {}, {}", res, fadd, lty, lv, rv).unwrap(),
                        BinOp::Sub => writeln!(self.body, "  {} = {} {} {}, {}", res, fsub, lty, lv, rv).unwrap(),
                        BinOp::Mul => writeln!(self.body, "  {} = {} {} {}, {}", res, fmul, lty, lv, rv).unwrap(),
                        BinOp::Div => writeln!(self.body, "  {} = {} {} {}, {}", res, fdiv, lty, lv, rv).unwrap(),
                        BinOp::Eq => writeln!(self.body, "  {} = fcmp oeq {} {}, {}", res, lty, lv, rv).unwrap(),
                        BinOp::Ne => writeln!(self.body, "  {} = fcmp one {} {}, {}", res, lty, lv, rv).unwrap(),
                        BinOp::Lt => writeln!(self.body, "  {} = fcmp olt {} {}, {}", res, lty, lv, rv).unwrap(),
                        BinOp::Le => writeln!(self.body, "  {} = fcmp ole {} {}, {}", res, lty, lv, rv).unwrap(),
                        BinOp::Gt => writeln!(self.body, "  {} = fcmp ogt {} {}, {}", res, lty, lv, rv).unwrap(),
                        BinOp::Ge => writeln!(self.body, "  {} = fcmp oge {} {}, {}", res, lty, lv, rv).unwrap(),
                        _ => {}
                    }
                } else {
                    let is_u = lhs.ty.is_unsigned();
                    match op {
                        BinOp::Add => writeln!(self.body, "  {} = add {} {}, {}", res, lty, lv, rv).unwrap(),
                        BinOp::Sub => writeln!(self.body, "  {} = sub {} {}, {}", res, lty, lv, rv).unwrap(),
                        BinOp::Mul => writeln!(self.body, "  {} = mul {} {}, {}", res, lty, lv, rv).unwrap(),
                        BinOp::Div => {
                            let rc = if let HirExprKind::IntLit(v) = rhs.kind { Some(v) } else { None };
                            let nonneg_u = !is_u && self.is_nonneg_div_proved(expr.span);
                            return self.emit_safe_int_div_rem(false, lty, &lv, &rv, expr.span, true, rc, is_u || nonneg_u);
                        }
                        BinOp::Rem => {
                            let rc = if let HirExprKind::IntLit(v) = rhs.kind { Some(v) } else { None };
                            let nonneg_u = !is_u && self.is_nonneg_div_proved(expr.span);
                            return self.emit_safe_int_div_rem(true, lty, &lv, &rv, expr.span, true, rc, is_u || nonneg_u);
                        }
                        BinOp::BitAnd | BinOp::And => writeln!(self.body, "  {} = and {} {}, {}", res, lty, lv, rv).unwrap(),
                        BinOp::BitOr | BinOp::Or => writeln!(self.body, "  {} = or {} {}, {}", res, lty, lv, rv).unwrap(),
                        BinOp::BitXor => writeln!(self.body, "  {} = xor {} {}, {}", res, lty, lv, rv).unwrap(),
                        BinOp::Shl => writeln!(self.body, "  {} = shl {} {}, {}", res, lty, lv, rv).unwrap(),
                        BinOp::Shr => {
                            let sh = if is_u || self.is_nonneg_shr_proved(expr.span) { "lshr" } else { "ashr" };
                            writeln!(self.body, "  {} = {} {} {}, {}", res, sh, lty, lv, rv).unwrap();
                        }
                        BinOp::Eq => writeln!(self.body, "  {} = icmp eq {} {}, {}", res, lty, lv, rv).unwrap(),
                        BinOp::Ne => writeln!(self.body, "  {} = icmp ne {} {}, {}", res, lty, lv, rv).unwrap(),
                        BinOp::Lt => {
                            let p = if is_u { "ult" } else { "slt" };
                            writeln!(self.body, "  {} = icmp {} {} {}, {}", res, p, lty, lv, rv).unwrap();
                        }
                        BinOp::Le => {
                            let p = if is_u { "ule" } else { "sle" };
                            writeln!(self.body, "  {} = icmp {} {} {}, {}", res, p, lty, lv, rv).unwrap();
                        }
                        BinOp::Gt => {
                            let p = if is_u { "ugt" } else { "sgt" };
                            writeln!(self.body, "  {} = icmp {} {} {}, {}", res, p, lty, lv, rv).unwrap();
                        }
                        BinOp::Ge => {
                            let p = if is_u { "uge" } else { "sge" };
                            writeln!(self.body, "  {} = icmp {} {} {}, {}", res, p, lty, lv, rv).unwrap();
                        }
                    }
                }
                res
            }
            HirExprKind::Call { callee, args } => self.emit_call(callee, args, &expr.ty),
            HirExprKind::StructLit { name, fields } => {
                let field_defs: Vec<(String, Ty)> = self.mctx.struct_map[name].fields.clone();
                let mut cur = "undef".to_string();
                for (idx, (fname, fty)) in field_defs.iter().enumerate() {
                    if let Some((_, fexpr)) = fields.iter().find(|(n, _)| n == fname) {
                        let fv = if self.needs_drop(fty) {
                            self.emit_owned_value(fexpr)
                        } else {
                            self.emit_expr(fexpr)
                        };
                        let next = self.fresh_tmp();
                        let _ = writeln!(
                            self.body,
                            "  {} = insertvalue %struct.{} {}, {} {}, {}",
                            next,
                            name,
                            cur,
                            llvm_ty(fty),
                            fv,
                            idx
                        );
                        cur = next;
                    }
                }
                cur
            }
            HirExprKind::Field { base, field_idx, .. } => {
                if !self.is_in_outlined_kernel()
                    && !is_place_expr(base)
                    && self.needs_drop(&base.ty)
                    && !self.needs_drop(&expr.ty)
                {
                    let bv = self.emit_owned_value(base);
                    let res = if let Ty::Struct(sname) = &base.ty {
                        let r = self.fresh_tmp();
                        let _ = writeln!(
                            self.body,
                            "  {} = extractvalue %struct.{} {}, {}",
                            r, sname, bv, field_idx
                        );
                        r
                    } else {
                        zero_literal(&expr.ty)
                    };
                    let bslot = self.alloca_entry("rv_fld_drop", &base.ty);
                    let _ = writeln!(self.body, "  store {} {}, ptr {}", llvm_ty(&base.ty), bv, bslot);
                    self.emit_single_drop(&bslot, &base.ty);
                    res
                } else {
                    let bv = self.emit_expr(base);
                    if let Ty::Struct(sname) = &base.ty {
                        let r = self.fresh_tmp();
                        let _ = writeln!(
                            self.body,
                            "  {} = extractvalue %struct.{} {}, {}",
                            r, sname, bv, field_idx
                        );
                        r
                    } else {
                        zero_literal(&expr.ty)
                    }
                }
            }
            HirExprKind::VecNew { elem_ty, capacity, zeroed } => {
                let esize = self.ty_abi_bytes(elem_ty);
                let (init_len, cap_v) = match capacity {
                    Some(c) => {
                        let cv = self.emit_expr(c);
                        self.emit_alloc_cap_check(&cv, esize.max(1) as usize, expr.span);
                        let ilen = if *zeroed { cv.clone() } else { "0".to_string() };
                        // Ensure owned Vecs always have `cap >= 1` (`cap == 0` is reserved for borrowed views!)
                        let is_z = self.fresh_tmp();
                        let acap = self.fresh_tmp();
                        let _ = writeln!(self.body, "  {} = icmp eq i64 {}, 0", is_z, cv);
                        let _ = writeln!(self.body, "  {} = select i1 {}, i64 1, i64 {}", acap, is_z, cv);
                        (ilen, acap)
                    }
                    None => ("0".to_string(), "8".to_string()),
                };
                let bytes = self.fresh_tmp();
                let data = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = mul i64 {}, {}", bytes, cap_v, esize);
                let use_gpu_align = self.mctx.uses_gpu && elem_ty.is_scalar();
                let alloc_fn = match (*zeroed, use_gpu_align) {
                    (true, true) => "@zelo_alloc_zeroed",
                    (false, true) => "@zelo_alloc_aligned",
                    (true, false) => "@zelo_alloc_cpu_zeroed",
                    (false, false) => "@zelo_alloc_cpu",
                };
                let _ = writeln!(self.body, "  {} = call ptr {}(i64 {})", data, alloc_fn, bytes);
                let v1 = self.fresh_tmp();
                let v2 = self.fresh_tmp();
                let v3 = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = insertvalue %ZeloVec undef, i64 {}, 0", v1, init_len);
                let _ = writeln!(self.body, "  {} = insertvalue %ZeloVec {}, i64 {}, 1", v2, v1, cap_v);
                let _ = writeln!(self.body, "  {} = insertvalue %ZeloVec {}, ptr {}, 2", v3, v2, data);
                v3
            }
            HirExprKind::VecLen { vec } => {
                if let HirExprKind::Var(n) = &vec.kind {
                    if let Some(pl) = self.pinned_vec_lens.get(n) {
                        return pl.clone();
                    }
                    let slot = self.locals[n].ptr.clone();
                    let lp = self.fresh_tmp();
                    let lv = self.fresh_tmp();
                    let _ = writeln!(self.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 0", lp, slot);
                    let _ = writeln!(self.body, "  {} = load i64, ptr {}", lv, lp);
                    lv
                } else {
                    let cleanup_rv = !self.is_in_outlined_kernel()
                        && !is_place_expr(vec)
                        && self.needs_drop(&vec.ty);
                    let v = if cleanup_rv {
                        self.emit_temp_rvalue_for_cleanup(vec)
                    } else {
                        self.emit_expr(vec)
                    };
                    let lv = self.fresh_tmp();
                    let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 0", lv, v);
                    if cleanup_rv {
                        let tmp = self.alloca_entry("vlen_rv", &vec.ty);
                        let _ = writeln!(self.body, "  store %ZeloVec {}, ptr {}", v, tmp);
                        self.emit_single_drop(&tmp, &vec.ty);
                    }
                    lv
                }
            }
            HirExprKind::VecPush { vec, value } => {
                let elem_ty = match &vec.ty {
                    Ty::Vec(t) => (**t).clone(),
                    _ => value.ty.clone(),
                };
                let val = if self.needs_drop(&elem_ty) {
                    self.emit_owned_value(value)
                } else {
                    self.emit_expr(value)
                };
                let push_target: Option<(String, Option<String>)> = match &vec.kind {
                    HirExprKind::Var(n) => Some((
                        self.locals[n].ptr.clone(),
                        self.local_own_flags.get(n).cloned(),
                    )),
                    _ if is_place_expr(vec) => self.resolve_place_expr_ptr(vec).map(|p| (p, None)),
                    _ => None,
                };
                if let Some((slot, target_own_flag)) = push_target {
                    let esize = self.ty_abi_bytes(&elem_ty);
                    let elem_lty = llvm_ty(&elem_ty);
                    let use_gpu_align = self.mctx.uses_gpu && elem_ty.is_scalar();
                    let realloc_fn = if use_gpu_align {
                        "@zelo_vec_realloc_gpu"
                    } else {
                        "@zelo_vec_realloc_cpu"
                    };

                    let len_p = self.fresh_tmp();
                    let data_p = self.fresh_tmp();
                    let len_v = self.fresh_tmp();

                    if self.is_push_proved(expr.span) {
                        // Octagon-proved `Vec::with_capacity` push: guaranteed owned with `len < cap` and `cap >= 1`.
                        let dp_fast = self.fresh_tmp();
                        let ep_fast = self.fresh_tmp();
                        let len_next_fast = self.fresh_tmp();
                        let _ = writeln!(self.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 0", len_p, slot);
                        let _ = writeln!(self.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 2", data_p, slot);
                        let _ = writeln!(self.body, "  {} = load i64, ptr {}", len_v, len_p);
                        let _ = writeln!(self.body, "  {} = load ptr, ptr {}", dp_fast, data_p);
                        let _ = writeln!(
                            self.body,
                            "  {} = getelementptr inbounds {}, ptr {}, i64 {}",
                            ep_fast, elem_lty, dp_fast, len_v
                        );
                        let _ = writeln!(self.body, "  store {} {}, ptr {}", elem_lty, val, ep_fast);
                        let _ = writeln!(self.body, "  {} = add nuw nsw i64 {}, 1", len_next_fast, len_v);
                        let _ = writeln!(self.body, "  store i64 {}, ptr {}", len_next_fast, len_p);
                        return "0".to_string();
                    }

                    let cap_p = self.fresh_tmp();
                    let cap_v = self.fresh_tmp();
                    let has_cap = self.fresh_tmp();
                    let l_fast = self.fresh_lbl("vpush_fast");
                    let l_grow = self.fresh_lbl("vpush_grow");
                    let l_done = self.fresh_lbl("vpush_done");

                    let _ = writeln!(self.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 0", len_p, slot);
                    let _ = writeln!(self.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 1", cap_p, slot);
                    let _ = writeln!(self.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 2", data_p, slot);
                    let _ = writeln!(self.body, "  {} = load i64, ptr {}", len_v, len_p);
                    let _ = writeln!(self.body, "  {} = load i64, ptr {}", cap_v, cap_p);
                    let _ = writeln!(self.body, "  {} = icmp slt i64 {}, {}", has_cap, len_v, cap_v);
                    let _ = writeln!(
                        self.body,
                        "  br i1 {}, label %{}, label %{}, !prof !{}",
                        has_cap, l_fast, l_grow, VEC_PUSH_BRANCH_PROF_ID
                    );

                    // Hot inline fast path (`len < cap`): direct register store + increment!
                    let _ = writeln!(self.body, "{}:", l_fast);
                    let dp_fast = self.fresh_tmp();
                    let ep_fast = self.fresh_tmp();
                    let len_next_fast = self.fresh_tmp();
                    let _ = writeln!(self.body, "  {} = load ptr, ptr {}", dp_fast, data_p);
                    let _ = writeln!(
                        self.body,
                        "  {} = getelementptr inbounds {}, ptr {}, i64 {}",
                        ep_fast, elem_lty, dp_fast, len_v
                    );
                    let _ = writeln!(self.body, "  store {} {}, ptr {}", elem_lty, val, ep_fast);
                    let _ = writeln!(self.body, "  {} = add nuw nsw i64 {}, 1", len_next_fast, len_v);
                    let _ = writeln!(self.body, "  store i64 {}, ptr {}", len_next_fast, len_p);
                    let _ = writeln!(self.body, "  br label %{}", l_done);

                    // Cold growth slow path (`len == cap` or CoW `cap == 0`): power-of-two growth
                    let _ = writeln!(self.body, "{}:", l_grow);
                    let cap_dbl = self.fresh_tmp();
                    let len_dbl = self.fresh_tmp();
                    let min_cap_cmp = self.fresh_tmp();
                    let cow_cap = self.fresh_tmp();
                    let is_cow = self.fresh_tmp();
                    let new_cap = self.fresh_tmp();
                    let old_ptr = self.fresh_tmp();
                    let new_ptr = self.fresh_tmp();
                    let ep_slow = self.fresh_tmp();
                    let len_next_slow = self.fresh_tmp();
                    let _ = writeln!(self.body, "  {} = shl i64 {}, 1", cap_dbl, cap_v);
                    let _ = writeln!(self.body, "  {} = shl i64 {}, 1", len_dbl, len_v);
                    let _ = writeln!(self.body, "  {} = icmp sgt i64 {}, 8", min_cap_cmp, len_dbl);
                    let _ = writeln!(
                        self.body,
                        "  {} = select i1 {}, i64 {}, i64 8",
                        cow_cap, min_cap_cmp, len_dbl
                    );
                    let _ = writeln!(self.body, "  {} = icmp sle i64 {}, 0", is_cow, cap_v);
                    let _ = writeln!(
                        self.body,
                        "  {} = select i1 {}, i64 {}, i64 {}",
                        new_cap, is_cow, cow_cap, cap_dbl
                    );
                    let _ = writeln!(self.body, "  {} = load ptr, ptr {}", old_ptr, data_p);
                    let _ = writeln!(
                        self.body,
                        "  {} = call ptr {}(ptr {}, i64 {}, i64 {}, i64 {}, i64 {})",
                        new_ptr, realloc_fn, old_ptr, len_v, cap_v, new_cap, esize
                    );
                    let _ = writeln!(self.body, "  store i64 {}, ptr {}", new_cap, cap_p);
                    let _ = writeln!(self.body, "  store ptr {}, ptr {}", new_ptr, data_p);
                    if let Some(own_ptr) = target_own_flag {
                        let _ = writeln!(self.body, "  store i1 true, ptr {}", own_ptr);
                    }
                    let _ = writeln!(
                        self.body,
                        "  {} = getelementptr inbounds {}, ptr {}, i64 {}",
                        ep_slow, elem_lty, new_ptr, len_v
                    );
                    let _ = writeln!(self.body, "  store {} {}, ptr {}", elem_lty, val, ep_slow);
                    let _ = writeln!(self.body, "  {} = add nuw nsw i64 {}, 1", len_next_slow, len_v);
                    let _ = writeln!(self.body, "  store i64 {}, ptr {}", len_next_slow, len_p);
                    let _ = writeln!(self.body, "  br label %{}", l_done);

                    let _ = writeln!(self.body, "{}:", l_done);
                }
                "0".to_string()
            }
            HirExprKind::VecIndex { vec, index } => {
                let skip_sync = matches!(&vec.kind, HirExprKind::Var(n) if self.cpu_only_vecs.contains(n));
                if !skip_sync {
                    self.emit_gpu_sync_if_dirty();
                }
                let idx_v = self.emit_expr(index);
                if let HirExprKind::Var(n) = &vec.kind {
                    let dp = self.load_vec_data_ptr(n);
                    if !self.is_bounds_proved(expr.span) {
                        self.emit_vec_bounds_check(n, &idx_v, expr.span);
                    }
                    let ep = self.fresh_tmp();
                    let res = self.fresh_tmp();
                    let _ = writeln!(
                        self.body,
                        "  {} = getelementptr inbounds {}, ptr {}, i64 {}",
                        ep,
                        llvm_ty(&expr.ty),
                        dp,
                        idx_v
                    );
                    let alias_sfx = self.vec_alias_meta.get(n).cloned().unwrap_or_default();
                    let _ = writeln!(
                        self.body,
                        "  {} = load {}, ptr {}{}",
                        res,
                        llvm_ty(&expr.ty),
                        ep,
                        alias_sfx
                    );
                    res
                } else {
                    let cleanup_rv = !self.is_in_outlined_kernel()
                        && !is_place_expr(vec)
                        && self.needs_drop(&vec.ty)
                        && !self.needs_drop(&expr.ty);
                    let vv = if cleanup_rv {
                        self.emit_temp_rvalue_for_cleanup(vec)
                    } else {
                        self.emit_expr(vec)
                    };
                    let lv = self.fresh_tmp();
                    let dp = self.fresh_tmp();
                    let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 0", lv, vv);
                    let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 2", dp, vv);
                    if !self.is_bounds_proved(expr.span) {
                        let lt0 = self.fresh_tmp();
                        let ge_len = self.fresh_tmp();
                        let oob = self.fresh_tmp();
                        let l_ok = self.fresh_lbl("vidx_ok");
                        let l_trap = self.fresh_lbl("vidx_oob");
                        let _ = writeln!(self.body, "  {} = icmp slt i64 {}, 0", lt0, idx_v);
                        let _ = writeln!(self.body, "  {} = icmp sge i64 {}, {}", ge_len, idx_v, lv);
                        let _ = writeln!(self.body, "  {} = or i1 {}, {}", oob, lt0, ge_len);
                        let _ = writeln!(self.body, "  br i1 {}, label %{}, label %{}, !prof !900010", oob, l_trap, l_ok);
                        let _ = writeln!(self.body, "{}:", l_trap);
                        self.emit_bounds_trap_call(&idx_v, &lv, expr.span);
                        let _ = writeln!(self.body, "  unreachable");
                        let _ = writeln!(self.body, "{}:", l_ok);
                    }
                    let ep = self.fresh_tmp();
                    let res = self.fresh_tmp();
                    let _ = writeln!(
                        self.body,
                        "  {} = getelementptr inbounds {}, ptr {}, i64 {}",
                        ep,
                        llvm_ty(&expr.ty),
                        dp,
                        idx_v
                    );
                    let _ = writeln!(self.body, "  {} = load {}, ptr {}", res, llvm_ty(&expr.ty), ep);
                    if cleanup_rv {
                        let tmp = self.alloca_entry("vidx_rv", &vec.ty);
                        let _ = writeln!(self.body, "  store %ZeloVec {}, ptr {}", vv, tmp);
                        self.emit_single_drop(&tmp, &vec.ty);
                    }
                    res
                }
            }
            HirExprKind::TableNew { table_name, capacity, zeroed } => {
                let cap_v = self.emit_expr(capacity);
                let cols: Vec<Ty> = self.mctx.table_map[table_name]
                    .columns
                    .iter()
                    .map(|(_, t)| t.clone())
                    .collect();
                let max_col_bytes = cols.iter().map(|t| t.byte_size().max(1)).max().unwrap_or(8);
                self.emit_alloc_cap_check(&cap_v, max_col_bytes, expr.span);
                let alloc_fn = if *zeroed { "@zelo_alloc_zeroed" } else { "@zelo_alloc_aligned" };
                let init_len = if *zeroed { cap_v.clone() } else { "0".to_string() };
                let res_slot = self.alloca_entry("tbl_new", &expr.ty);
                let _ = writeln!(
                    self.body,
                    "  store %table.{} zeroinitializer, ptr {}",
                    table_name, res_slot
                );
                let pos_cap = self.fresh_tmp();
                let l_alloc = self.fresh_lbl("tbl_alloc");
                let l_done = self.fresh_lbl("tbl_done");
                let _ = writeln!(self.body, "  {} = icmp sgt i64 {}, 0", pos_cap, cap_v);
                let _ = writeln!(
                    self.body,
                    "  br i1 {}, label %{}, label %{}",
                    pos_cap, l_alloc, l_done
                );
                let _ = writeln!(self.body, "{}:", l_alloc);
                let mut cur = self.fresh_tmp();
                let _ = writeln!(
                    self.body,
                    "  {} = insertvalue %table.{} undef, i64 {}, 0",
                    cur, table_name, init_len
                );
                let next = self.fresh_tmp();
                let _ = writeln!(
                    self.body,
                    "  {} = insertvalue %table.{} {}, i64 {}, 1",
                    next, table_name, cur, cap_v
                );
                cur = next;
                for (i, cty) in cols.iter().enumerate() {
                    let bytes = self.fresh_tmp();
                    let col_ptr = self.fresh_tmp();
                    let _ = writeln!(self.body, "  {} = mul i64 {}, {}", bytes, cap_v, cty.byte_size().max(1));
                    let _ = writeln!(self.body, "  {} = call ptr {}(i64 {})", col_ptr, alloc_fn, bytes);
                    let ins = self.fresh_tmp();
                    let _ = writeln!(
                        self.body,
                        "  {} = insertvalue %table.{} {}, ptr {}, {}",
                        ins,
                        table_name,
                        cur,
                        col_ptr,
                        i + 2
                    );
                    cur = ins;
                }
                let _ = writeln!(
                    self.body,
                    "  store %table.{} {}, ptr {}",
                    table_name, cur, res_slot
                );
                let _ = writeln!(self.body, "  br label %{}", l_done);
                let _ = writeln!(self.body, "{}:", l_done);
                let out = self.fresh_tmp();
                let _ = writeln!(
                    self.body,
                    "  {} = load %table.{}, ptr {}",
                    out, table_name, res_slot
                );
                out
            }
            HirExprKind::TableLen { table, table_name } => {
                if let HirExprKind::Var(n) = &table.kind {
                    if let Some(pl) = self.pinned_table_lens.get(n) {
                        return pl.clone();
                    }
                    let slot = self.locals[n].ptr.clone();
                    let lp = self.fresh_tmp();
                    let lv = self.fresh_tmp();
                    let _ = writeln!(
                        self.body,
                        "  {} = getelementptr inbounds %table.{}, ptr {}, i32 0, i32 0",
                        lp, table_name, slot
                    );
                    let _ = writeln!(self.body, "  {} = load i64, ptr {}", lv, lp);
                    lv
                } else {
                    "0".to_string()
                }
            }
            HirExprKind::TablePush { table, table_name, values } => {
                let evals: Vec<(String, Ty)> = values.iter().map(|v| (self.emit_expr(v), v.ty.clone())).collect();
                if let HirExprKind::Var(n) = &table.kind {
                    let slot = self.locals[n].ptr.clone();
                    let len_p = self.fresh_tmp();
                    let cap_p = self.fresh_tmp();
                    let len_v = self.fresh_tmp();
                    let cap_v = self.fresh_tmp();
                    let oob = self.fresh_tmp();
                    let l_ok = self.fresh_lbl("tpush_ok");
                    let l_trap = self.fresh_lbl("tpush_oob");
                    let _ = writeln!(
                        self.body,
                        "  {} = getelementptr inbounds %table.{}, ptr {}, i32 0, i32 0",
                        len_p, table_name, slot
                    );
                    let _ = writeln!(
                        self.body,
                        "  {} = getelementptr inbounds %table.{}, ptr {}, i32 0, i32 1",
                        cap_p, table_name, slot
                    );
                    let _ = writeln!(self.body, "  {} = load i64, ptr {}", len_v, len_p);
                    let _ = writeln!(self.body, "  {} = load i64, ptr {}", cap_v, cap_p);
                    let _ = writeln!(self.body, "  {} = icmp sge i64 {}, {}", oob, len_v, cap_v);
                    let _ = writeln!(self.body, "  br i1 {}, label %{}, label %{}, !prof !900010", oob, l_trap, l_ok);
                    let _ = writeln!(self.body, "{}:", l_trap);
                    self.emit_bounds_trap_call(&len_v, &cap_v, expr.span);
                    let _ = writeln!(self.body, "  unreachable");
                    let _ = writeln!(self.body, "{}:", l_ok);
                    let col_tys: Vec<Ty> = self.mctx.table_map[table_name]
                        .columns
                        .iter()
                        .map(|(_, t)| t.clone())
                        .collect();
                    for (ci, ((v, val_ty), col_ty)) in evals.into_iter().zip(col_tys.iter()).enumerate() {
                        let store_v = self.coerce_val(&v, &val_ty, col_ty);
                        let cp = self.load_table_col_ptr(n, table_name, ci);
                        let ep = self.fresh_tmp();
                        let _ = writeln!(
                            self.body,
                            "  {} = getelementptr inbounds {}, ptr {}, i64 {}",
                            ep,
                            llvm_ty(col_ty),
                            cp,
                            len_v
                        );
                        let _ = writeln!(self.body, "  store {} {}, ptr {}", llvm_ty(col_ty), store_v, ep);
                    }
                    let next_l = self.fresh_tmp();
                    let _ = writeln!(self.body, "  {} = add i64 {}, 1", next_l, len_v);
                    let _ = writeln!(self.body, "  store i64 {}, ptr {}", next_l, len_p);
                }
                "0".to_string()
            }
            HirExprKind::TableColIndex { table, table_name, col_idx, index, .. } => {
                self.emit_gpu_sync_if_dirty();
                let idx_v = self.emit_expr(index);
                if let HirExprKind::Var(n) = &table.kind {
                    let cp = self.load_table_col_ptr(n, table_name, *col_idx);
                    if !self.is_bounds_proved(expr.span) {
                        self.emit_table_bounds_check(n, table_name, &idx_v, expr.span);
                    }
                    let ep = self.fresh_tmp();
                    let res = self.fresh_tmp();
                    let _ = writeln!(
                        self.body,
                        "  {} = getelementptr inbounds {}, ptr {}, i64 {}",
                        ep,
                        llvm_ty(&expr.ty),
                        cp,
                        idx_v
                    );
                    let _ = writeln!(self.body, "  {} = load {}, ptr {}", res, llvm_ty(&expr.ty), ep);
                    res
                } else {
                    zero_literal(&expr.ty)
                }
            }
            HirExprKind::SharedIndex { .. } => zero_literal(&expr.ty),
            HirExprKind::EnumLit { enum_name, tag, payload } => {
                let ety = format!("%enum.{}", enum_name);
                let has_agg = self
                    .mctx
                    .enum_map
                    .get(enum_name)
                    .is_some_and(|e| enum_has_aggregate_payload(e));
                if !has_agg && payload.iter().all(|p| !self.needs_drop(&p.ty)) {
                    let mut cur = self.fresh_tmp();
                    let _ = writeln!(
                        self.body,
                        "  {} = insertvalue {} zeroinitializer, i64 {}, 0",
                        cur, ety, tag
                    );
                    for (idx, pexpr) in payload.iter().enumerate() {
                        let pv = self.emit_expr(pexpr);
                        let packed = self.pack_val_to_i64(&pv, &pexpr.ty);
                        let next = self.fresh_tmp();
                        let _ = writeln!(
                            self.body,
                            "  {} = insertvalue {} {}, i64 {}, 1, {}",
                            next, ety, cur, packed, idx
                        );
                        cur = next;
                    }
                    cur
                } else {
                    let eslot = self.alloca_entry("enum_lit", &expr.ty);
                    let _ = writeln!(self.body, "  store {} zeroinitializer, ptr {}", ety, eslot);
                    let tag_p = self.fresh_tmp();
                    let _ = writeln!(
                        self.body,
                        "  {} = getelementptr inbounds {}, ptr {}, i32 0, i32 0",
                        tag_p, ety, eslot
                    );
                    let _ = writeln!(self.body, "  store i64 {}, ptr {}", tag, tag_p);
                    let mut slot_off = 0usize;
                    for pexpr in payload {
                        let pv = if self.needs_drop(&pexpr.ty) {
                            self.emit_owned_value(pexpr)
                        } else {
                            self.emit_expr(pexpr)
                        };
                        let slots = ty_i64_slots(
                            &pexpr.ty,
                            &self.mctx.struct_map,
                            &self.mctx.enum_map,
                            &self.mctx.table_map,
                        );
                        let fp = self.fresh_tmp();
                        let _ = writeln!(
                            self.body,
                            "  {} = getelementptr inbounds {}, ptr {}, i32 0, i32 1, i64 {}",
                            fp, ety, eslot, slot_off
                        );
                        let _ = writeln!(
                            self.body,
                            "  store {} {}, ptr {}",
                            llvm_ty(&pexpr.ty),
                            pv,
                            fp
                        );
                        slot_off += slots;
                    }
                    let out = self.fresh_tmp();
                    let _ = writeln!(self.body, "  {} = load {}, ptr {}", out, ety, eslot);
                    out
                }
            }
            HirExprKind::Match { scrutinee, arms } => {
                self.emit_match_expr_mode(scrutinee, arms, &expr.ty, false)
            }
            HirExprKind::StrLen { str_expr } => {
                let s = self.emit_expr(str_expr);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_str_len(ptr {})", r, s);
                r
            }
            HirExprKind::StrSlice { base, start, end } => {
                let s = self.emit_expr(base);
                let lo = self.emit_expr(start);
                let hi = self.emit_expr(end);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call ptr @zelo_str_slice(ptr {}, i64 {}, i64 {})", r, s, lo, hi);
                r
            }
            HirExprKind::VecSlice { base, start, end } => {
                let lo = self.emit_expr(start);
                let hi = self.emit_expr(end);
                let elem_ty = match &base.ty {
                    Ty::Vec(t) | Ty::Slice(t) => (**t).clone(),
                    _ => Ty::I64,
                };
                let (base_len, base_ptr) = if let HirExprKind::Var(n) = &base.kind {
                    let len_v = if let Some(pl) = self.pinned_vec_lens.get(n) {
                        pl.clone()
                    } else {
                        let slot = self.locals[n].ptr.clone();
                        let lp = self.fresh_tmp();
                        let lv = self.fresh_tmp();
                        let _ = writeln!(self.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 0", lp, slot);
                        let _ = writeln!(self.body, "  {} = load i64, ptr {}", lv, lp);
                        lv
                    };
                    (len_v, self.load_vec_data_ptr(n))
                } else {
                    let bv = self.emit_expr(base);
                    let lv = self.fresh_tmp();
                    let dp = self.fresh_tmp();
                    let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 0", lv, bv);
                    let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 2", dp, bv);
                    (lv, dp)
                };
                if !self.is_bounds_proved(expr.span) {
                    let c1 = self.fresh_tmp();
                    let c2 = self.fresh_tmp();
                    let c3 = self.fresh_tmp();
                    let o12 = self.fresh_tmp();
                    let bad = self.fresh_tmp();
                    let l_ok = self.fresh_lbl("vslice_ok");
                    let l_trap = self.fresh_lbl("vslice_oob");
                    let _ = writeln!(self.body, "  {} = icmp slt i64 {}, 0", c1, lo);
                    let _ = writeln!(self.body, "  {} = icmp slt i64 {}, {}", c2, hi, lo);
                    let _ = writeln!(self.body, "  {} = icmp sgt i64 {}, {}", c3, hi, base_len);
                    let _ = writeln!(self.body, "  {} = or i1 {}, {}", o12, c1, c2);
                    let _ = writeln!(self.body, "  {} = or i1 {}, {}", bad, o12, c3);
                    let _ = writeln!(self.body, "  br i1 {}, label %{}, label %{}, !prof !900010", bad, l_trap, l_ok);
                    let _ = writeln!(self.body, "{}:", l_trap);
                    self.emit_bounds_trap_call(&hi, &base_len, expr.span);
                    let _ = writeln!(self.body, "  unreachable");
                    let _ = writeln!(self.body, "{}:", l_ok);
                }
                let slen = self.fresh_tmp();
                let sptr = self.fresh_tmp();
                let v0 = self.fresh_tmp();
                let v1 = self.fresh_tmp();
                let v2 = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = sub i64 {}, {}", slen, hi, lo);
                let _ = writeln!(
                    self.body,
                    "  {} = getelementptr inbounds {}, ptr {}, i64 {}",
                    sptr,
                    llvm_ty(&elem_ty),
                    base_ptr,
                    lo
                );
                let _ = writeln!(self.body, "  {} = insertvalue %ZeloVec undef, i64 {}, 0", v0, slen);
                let _ = writeln!(self.body, "  {} = insertvalue %ZeloVec {}, i64 0, 1", v1, v0);
                let _ = writeln!(self.body, "  {} = insertvalue %ZeloVec {}, ptr {}, 2", v2, v1, sptr);
                v2
            }
            HirExprKind::StrInterp { parts } => {
                let mut acc: Option<String> = None;
                for part in parts {
                    let seg = match part {
                        HirInterpPart::Lit(s) => self.mctx.intern_string(s).0,
                        HirInterpPart::Expr(e) => {
                            let ev = self.emit_expr(e);
                            match &e.ty {
                                Ty::Str => ev,
                                Ty::Bool => {
                                    let b8 = self.fresh_tmp();
                                    let r = self.fresh_tmp();
                                    let _ = writeln!(self.body, "  {} = zext i1 {} to i8", b8, ev);
                                    let _ = writeln!(self.body, "  {} = call ptr @zelo_bool_to_str(i8 {})", r, b8);
                                    r
                                }
                                Ty::F64 => {
                                    let r = self.fresh_tmp();
                                    let _ = writeln!(self.body, "  {} = call ptr @zelo_f64_to_str(double {})", r, ev);
                                    r
                                }
                                Ty::F32 | Ty::F16 => {
                                    let d = self.fresh_tmp();
                                    let r = self.fresh_tmp();
                                    let _ = writeln!(self.body, "  {} = fpext {} {} to double", d, llvm_ty(&e.ty), ev);
                                    let _ = writeln!(self.body, "  {} = call ptr @zelo_f64_to_str(double {})", r, d);
                                    r
                                }
                                _ => {
                                    let iv = if e.ty.byte_size() < 8 {
                                        let se = self.fresh_tmp();
                                        let _ = writeln!(self.body, "  {} = sext {} {} to i64", se, llvm_ty(&e.ty), ev);
                                        se
                                    } else {
                                        ev
                                    };
                                    let r = self.fresh_tmp();
                                    let _ = writeln!(self.body, "  {} = call ptr @zelo_i64_to_str(i64 {})", r, iv);
                                    r
                                }
                            }
                        }
                    };
                    acc = Some(match acc {
                        None => seg,
                        Some(prev) => {
                            let c = self.fresh_tmp();
                            let _ = writeln!(self.body, "  {} = call ptr @zelo_str_concat(ptr {}, ptr {})", c, prev, seg);
                            c
                        }
                    });
                }
                acc.unwrap_or_else(|| self.mctx.intern_string("").0)
            }
            HirExprKind::IfExpr { cond, then_block, else_block } => {
                self.emit_if_expr_mode(cond, then_block, else_block, &expr.ty, false)
            }
            HirExprKind::ParReduce { op, init, var, start, end, exec, body } => {
                if matches!(exec, ExecSpace::Gpu) {
                    self.emit_gpu_reduce(*op, init, var, start, end, body, &expr.ty)
                } else {
                    self.emit_par_reduce(*op, init, var, start, end, body, &expr.ty)
                }
            }
        }
    }

    fn emit_if_expr_mode(
        &mut self,
        cond: &HirExpr,
        then_block: &HirBlock,
        else_block: &HirBlock,
        expr_ty: &Ty,
        consume_owned: bool,
    ) -> String {
        let cv = self.emit_expr(cond);
        let is_void = *expr_ty == Ty::Void;
        let res_slot = if !is_void {
            let s = self.alloca_entry("if_res", expr_ty);
            let _ = writeln!(
                self.body,
                "  store {} {}, ptr {}",
                llvm_ty(expr_ty),
                zero_literal(expr_ty),
                s
            );
            Some(s)
        } else {
            None
        };
        let l_then = self.fresh_lbl("ifx_then");
        let l_else = self.fresh_lbl("ifx_else");
        let l_end = self.fresh_lbl("ifx_end");
        let _ = writeln!(self.body, "  br i1 {}, label %{}, label %{}", cv, l_then, l_else);

        let _ = writeln!(self.body, "{}:", l_then);
        self.terminated = false;
        if let Some(tv) = self.emit_block_mode(then_block, consume_owned) {
            if !self.terminated {
                if let Some(ref rs) = res_slot {
                    let ctv = self.coerce_val(&tv, &then_block.ty, expr_ty);
                    let _ = writeln!(self.body, "  store {} {}, ptr {}", llvm_ty(expr_ty), ctv, rs);
                }
            }
        }
        let then_term = self.terminated;
        if !then_term {
            let _ = writeln!(self.body, "  br label %{}", l_end);
        }

        let _ = writeln!(self.body, "{}:", l_else);
        self.terminated = false;
        if let Some(ev) = self.emit_block_mode(else_block, consume_owned) {
            if !self.terminated {
                if let Some(ref rs) = res_slot {
                    let cev = self.coerce_val(&ev, &else_block.ty, expr_ty);
                    let _ = writeln!(self.body, "  store {} {}, ptr {}", llvm_ty(expr_ty), cev, rs);
                }
            }
        }
        let else_term = self.terminated;
        if !else_term {
            let _ = writeln!(self.body, "  br label %{}", l_end);
        }

        self.terminated = then_term && else_term;
        if self.terminated {
            return zero_literal(expr_ty);
        }
        let _ = writeln!(self.body, "{}:", l_end);
        if let Some(rs) = res_slot {
            let r = self.fresh_tmp();
            let _ = writeln!(self.body, "  {} = load {}, ptr {}", r, llvm_ty(expr_ty), rs);
            r
        } else {
            "0".to_string()
        }
    }

    fn emit_match_expr_mode(
        &mut self,
        scrutinee: &HirExpr,
        arms: &[HirMatchArm],
        expr_ty: &Ty,
        consume_owned: bool,
    ) -> String {
        let scrut_needs_drop = !self.is_in_outlined_kernel() && self.needs_drop(&scrutinee.ty);
        let (sv, scrut_backing_slot, scrut_own_ptr, pushed_rval_scope) =
            if let HirExprKind::Var(sname) = &scrutinee.kind {
                let v = self.emit_expr(scrutinee);
                let slot = self.locals.get(sname).map(|s| s.ptr.clone());
                let is_local_slot = slot.as_ref().is_some_and(|p| !p.starts_with("%arg_"));
                let own = if is_local_slot && self.dead_move_spans.contains(&scrutinee.span) {
                    self.local_own_flags.get(sname).cloned()
                } else {
                    None
                };
                (v, slot, own, false)
            } else if scrut_needs_drop {
                let v = self.emit_owned_value(scrutinee);
                let sslot = self.alloca_entry("match_scrut", &scrutinee.ty);
                let _ = writeln!(
                    self.body,
                    "  store {} {}, ptr {}",
                    llvm_ty(&scrutinee.ty),
                    v,
                    sslot
                );
                let sown = self.alloca_own_flag("match_scrut", true);
                self.push_drop_scope(false, false);
                if let Some(sc) = self.drop_scopes.last_mut() {
                    sc.owned_drops
                        .push((sslot.clone(), Some(sown.clone()), scrutinee.ty.clone()));
                }
                (v, Some(sslot), Some(sown), true)
            } else {
                let v = self.emit_expr(scrutinee);
                let slot = if matches!(scrutinee.ty, Ty::Enum(_)) {
                    let sslot = self.alloca_entry("match_scrut_val", &scrutinee.ty);
                    let _ = writeln!(
                        self.body,
                        "  store {} {}, ptr {}",
                        llvm_ty(&scrutinee.ty),
                        v,
                        sslot
                    );
                    Some(sslot)
                } else {
                    None
                };
                (v, slot, None, false)
            };

        let is_void = *expr_ty == Ty::Void;
        let res_slot = if !is_void {
            let s = self.alloca_entry("match_res", expr_ty);
            let _ = writeln!(
                self.body,
                "  store {} {}, ptr {}",
                llvm_ty(expr_ty),
                zero_literal(expr_ty),
                s
            );
            Some(s)
        } else {
            None
        };
        let scrut_tag = if let Ty::Enum(ename) = &scrutinee.ty {
            let t = self.fresh_tmp();
            let _ = writeln!(self.body, "  {} = extractvalue %enum.{} {}, 0", t, ename, sv);
            t
        } else {
            sv.clone()
        };

        let l_end = self.fresh_lbl("match_end");
        let mut check_lbls = Vec::with_capacity(arms.len() + 1);
        for i in 0..arms.len() {
            check_lbls.push(self.fresh_lbl(&format!("match_chk_{}", i)));
        }
        check_lbls.push(l_end.clone());

        if !arms.is_empty() {
            let _ = writeln!(self.body, "  br label %{}", check_lbls[0]);
        } else {
            let _ = writeln!(self.body, "  br label %{}", l_end);
        }

        let mut all_arms_terminated = !arms.is_empty();
        for (i, arm) in arms.iter().enumerate() {
            let l_body = self.fresh_lbl(&format!("match_arm_{}", i));
            let l_next = &check_lbls[i + 1];
            let _ = writeln!(self.body, "{}:", check_lbls[i]);
            self.terminated = false;
            match &arm.pattern {
                HirPattern::Wildcard => {
                    let _ = writeln!(self.body, "  br label %{}", l_body);
                }
                HirPattern::Variant { tag, .. } => {
                    let cmp = self.fresh_tmp();
                    let _ = writeln!(self.body, "  {} = icmp eq i64 {}, {}", cmp, scrut_tag, tag);
                    let _ = writeln!(self.body, "  br i1 {}, label %{}, label %{}", cmp, l_body, l_next);
                }
                HirPattern::IntLit(v) => {
                    let cmp = self.fresh_tmp();
                    let _ = writeln!(self.body, "  {} = icmp eq i64 {}, {}", cmp, scrut_tag, v);
                    let _ = writeln!(self.body, "  br i1 {}, label %{}, label %{}", cmp, l_body, l_next);
                }
                HirPattern::BoolLit(b) => {
                    let cmp = self.fresh_tmp();
                    let _ = writeln!(
                        self.body,
                        "  {} = icmp eq i1 {}, {}",
                        cmp,
                        scrut_tag,
                        if *b { "true" } else { "false" }
                    );
                    let _ = writeln!(self.body, "  br i1 {}, label %{}, label %{}", cmp, l_body, l_next);
                }
            }

            let _ = writeln!(self.body, "{}:", l_body);
            self.terminated = false;
            let saved_locals = self.locals.clone();
            let saved_owns = self.local_own_flags.clone();
            let saved_pats = self.pattern_origins.clone();

            if let HirPattern::Variant { enum_name, bindings, .. } = &arm.pattern {
                let backing = if let Some(ref bptr) = scrut_backing_slot {
                    bptr.clone()
                } else {
                    let sslot = self.alloca_entry("match_enum_tmp", &scrutinee.ty);
                    let _ = writeln!(
                        self.body,
                        "  store %enum.{} {}, ptr {}",
                        enum_name, sv, sslot
                    );
                    sslot
                };
                let mut slot_off = 0usize;
                for (bname, bty) in bindings {
                    let slots = ty_i64_slots(
                        bty,
                        &self.mctx.struct_map,
                        &self.mctx.enum_map,
                        &self.mctx.table_map,
                    );
                    if bname != "_" {
                        let pp = self.fresh_tmp();
                        let _ = writeln!(
                            self.body,
                            "  {} = getelementptr inbounds %enum.{}, ptr {}, i32 0, i32 1, i64 {}",
                            pp, enum_name, backing, slot_off
                        );
                        let unpacked = self.fresh_tmp();
                        let _ = writeln!(
                            self.body,
                            "  {} = load {}, ptr {}",
                            unpacked,
                            llvm_ty(bty),
                            pp
                        );
                        let bslot = self.alloca_entry(bname, bty);
                        let _ = writeln!(
                            self.body,
                            "  store {} {}, ptr {}",
                            llvm_ty(bty),
                            unpacked,
                            bslot
                        );
                        self.locals
                            .insert(bname.clone(), LocalSlot { ptr: bslot, ty: bty.clone() });
                        self.local_own_flags.remove(bname);
                        if !self.is_in_outlined_kernel() && self.needs_drop(bty) {
                            let b_own = self.alloca_own_flag(bname, false);
                            if let Some(ref s_own) = scrut_own_ptr {
                                let cur_own = self.fresh_tmp();
                                let _ = writeln!(self.body, "  {} = load i1, ptr {}", cur_own, s_own);
                                let _ = writeln!(self.body, "  store i1 {}, ptr {}", cur_own, b_own);
                            }
                            self.pattern_origins.insert(
                                bname.clone(),
                                PatternOrigin {
                                    scrut_payload_ptr: pp,
                                    own_flag_ptr: b_own,
                                },
                            );
                        } else {
                            self.pattern_origins.remove(bname);
                        }
                    }
                    slot_off += slots;
                }
            }

            if let Some(av) = self.emit_block_mode(&arm.body, consume_owned) {
                if !self.terminated {
                    if let Some(ref rs) = res_slot {
                        let cav = self.coerce_val(&av, &arm.body.ty, expr_ty);
                        let _ = writeln!(self.body, "  store {} {}, ptr {}", llvm_ty(expr_ty), cav, rs);
                    }
                }
            }

            self.locals = saved_locals;
            self.local_own_flags = saved_owns;
            self.pattern_origins = saved_pats;

            if !self.terminated {
                all_arms_terminated = false;
                let _ = writeln!(self.body, "  br label %{}", l_end);
            }
        }

        let has_catchall = arms.iter().any(|a| matches!(a.pattern, HirPattern::Wildcard));
        let all_variants_covered = if let Ty::Enum(ename) = &scrutinee.ty {
            self.mctx.enum_map.get(ename).is_some_and(|ed| {
                (0..ed.variants.len()).all(|vt| {
                    arms.iter().any(|a| match &a.pattern {
                        HirPattern::Wildcard => true,
                        HirPattern::Variant { tag, .. } => *tag == vt,
                        _ => false,
                    })
                })
            })
        } else {
            false
        };

        let _ = writeln!(self.body, "{}:", l_end);
        self.terminated = all_arms_terminated && (has_catchall || all_variants_covered);
        if self.terminated {
            if pushed_rval_scope {
                self.drop_scopes.pop();
            }
            let _ = writeln!(self.body, "  unreachable");
            return zero_literal(expr_ty);
        }
        if pushed_rval_scope {
            self.pop_and_emit_drop_scope_keeping(None);
        }
        if let Some(rs) = res_slot {
            let r = self.fresh_tmp();
            let _ = writeln!(self.body, "  {} = load {}, ptr {}", r, llvm_ty(expr_ty), rs);
            r
        } else {
            "0".to_string()
        }
    }

    pub(crate) fn coerce_val(&mut self, val: &str, from: &Ty, to: &Ty) -> String {
        if from == to {
            return val.to_string();
        }
        let from_l = llvm_ty(from);
        let to_l = llvm_ty(to);
        if from_l == to_l {
            return val.to_string();
        }
        let r = self.fresh_tmp();
        let op = if from.is_int() && to.is_float() {
            if matches!(from, Ty::U8 | Ty::U32 | Ty::U64) { "uitofp" } else { "sitofp" }
        } else if from.is_float() && to.is_int() {
            if matches!(to, Ty::U8 | Ty::U32 | Ty::U64) { "fptoui" } else { "fptosi" }
        } else if from.is_float() && to.is_float() {
            if from.byte_size() < to.byte_size() { "fpext" } else { "fptrunc" }
        } else if from.byte_size() < to.byte_size() {
            if matches!(from, Ty::U8 | Ty::U32 | Ty::U64 | Ty::Bool) { "zext" } else { "sext" }
        } else {
            "trunc"
        };
        let _ = writeln!(self.body, "  {} = {} {} {} to {}", r, op, from_l, val, to_l);
        r
    }

    fn emit_call(&mut self, callee: &str, args: &[(ParamMode, HirExpr)], ret_ty: &Ty) -> String {
        if callee.starts_with("__eff_perform__") {
            let _ = writeln!(self.body, "  call void @abort()");
            return if *ret_ty == Ty::Void {
                "void".into()
            } else if ret_ty.is_float() {
                "0.0".into()
            } else if *ret_ty == Ty::Str {
                "null".into()
            } else {
                "0".into()
            };
        }
        match callee {
            "println_i64" | "println" if args.len() == 1 && args[0].1.ty.is_int() => {
                let raw = self.emit_expr(&args[0].1);
                let v = self.coerce_val(&raw, &args[0].1.ty, &Ty::I64);
                let _ = writeln!(self.body, "  call void @zelo_println_i64(i64 {})", v);
                return "0".to_string();
            }
            "print_i64" | "print" if args.len() == 1 && args[0].1.ty.is_int() => {
                let raw = self.emit_expr(&args[0].1);
                let v = self.coerce_val(&raw, &args[0].1.ty, &Ty::I64);
                let _ = writeln!(self.body, "  call void @zelo_print_i64(i64 {})", v);
                return "0".to_string();
            }
            "println_f64" | "println" if args.len() == 1 && args[0].1.ty.is_float() => {
                let raw = self.emit_expr(&args[0].1);
                let v = self.coerce_val(&raw, &args[0].1.ty, &Ty::F64);
                let _ = writeln!(self.body, "  call void @zelo_println_f64(double {})", v);
                return "0".to_string();
            }
            "print_f64" if args.len() == 1 => {
                let raw = self.emit_expr(&args[0].1);
                let v = self.coerce_val(&raw, &args[0].1.ty, &Ty::F64);
                let _ = writeln!(self.body, "  call void @zelo_print_f64(double {})", v);
                return "0".to_string();
            }
            "print_str" | "print" if args.len() == 1 && args[0].1.ty == Ty::Str => {
                let v = self.emit_expr(&args[0].1);
                let _ = writeln!(self.body, "  call void @zelo_print_str(ptr {})", v);
                return "0".to_string();
            }
            "println_str" | "println" if args.len() == 1 && args[0].1.ty == Ty::Str => {
                let v = self.emit_expr(&args[0].1);
                let _ = writeln!(self.body, "  call void @zelo_println_str(ptr {})", v);
                return "0".to_string();
            }
            "clock_ns" => {
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_clock_ns()", r);
                return r;
            }
            "arg_count" => {
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_arg_count()", r);
                return r;
            }
            "arg_i64" => {
                let a = self.emit_expr(&args[0].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_arg_i64(i64 {})", r, a);
                return r;
            }
            "arg_str" => {
                let a = self.emit_expr(&args[0].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call ptr @zelo_arg_str(i64 {})", r, a);
                return r;
            }
            "sqrt" => {
                let a = self.emit_expr(&args[0].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call fast double @llvm.sqrt.f64(double {})", r, a);
                return r;
            }
            "sqrt_f32" => {
                let a = self.emit_expr(&args[0].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call fast float @llvm.sqrt.f32(float {})", r, a);
                return r;
            }
            "abs_f64" => {
                let a = self.emit_expr(&args[0].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call fast double @llvm.fabs.f64(double {})", r, a);
                return r;
            }
            "fma" => {
                let a = self.emit_expr(&args[0].1);
                let b = self.emit_expr(&args[1].1);
                let c = self.emit_expr(&args[2].1);
                let r = self.fresh_tmp();
                let _ = writeln!(
                    self.body,
                    "  {} = call fast double @llvm.fma.f64(double {}, double {}, double {})",
                    r, a, b, c
                );
                return r;
            }
            "fma_f32" => {
                let a = self.emit_expr(&args[0].1);
                let b = self.emit_expr(&args[1].1);
                let c = self.emit_expr(&args[2].1);
                let r = self.fresh_tmp();
                let _ = writeln!(
                    self.body,
                    "  {} = call fast float @llvm.fma.f32(float {}, float {}, float {})",
                    r, a, b, c
                );
                return r;
            }
            "sin" => {
                let a = self.emit_expr(&args[0].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call double @llvm.sin.f64(double {})", r, a);
                return r;
            }
            "cos" => {
                let a = self.emit_expr(&args[0].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call double @llvm.cos.f64(double {})", r, a);
                return r;
            }
            "exp" => {
                let a = self.emit_expr(&args[0].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call double @llvm.exp.f64(double {})", r, a);
                return r;
            }
            "exp_f32" => {
                let a = self.emit_expr(&args[0].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call float @llvm.exp.f32(float {})", r, a);
                return r;
            }
            "ln_f32" => {
                let a = self.emit_expr(&args[0].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call float @llvm.log.f32(float {})", r, a);
                return r;
            }
            "min_f64" => {
                let a = self.emit_expr(&args[0].1);
                let b = self.emit_expr(&args[1].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call fast double @llvm.minnum.f64(double {}, double {})", r, a, b);
                return r;
            }
            "max_f64" => {
                let a = self.emit_expr(&args[0].1);
                let b = self.emit_expr(&args[1].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call fast double @llvm.maxnum.f64(double {}, double {})", r, a, b);
                return r;
            }
            "splitmix64" => {
                // Fully inlineable SplitMix64 (enables auto-vectorization inside `par reduce`!)
                let x = self.emit_expr(&args[0].1);
                let z0 = self.fresh_tmp();
                let s1 = self.fresh_tmp();
                let x1 = self.fresh_tmp();
                let m1 = self.fresh_tmp();
                let s2 = self.fresh_tmp();
                let x2 = self.fresh_tmp();
                let m2 = self.fresh_tmp();
                let s3 = self.fresh_tmp();
                let zf = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = add i64 {}, -7046029254386353131", z0, x);
                let _ = writeln!(self.body, "  {} = lshr i64 {}, 30", s1, z0);
                let _ = writeln!(self.body, "  {} = xor i64 {}, {}", x1, z0, s1);
                let _ = writeln!(self.body, "  {} = mul i64 {}, -4658895280553007687", m1, x1);
                let _ = writeln!(self.body, "  {} = lshr i64 {}, 27", s2, m1);
                let _ = writeln!(self.body, "  {} = xor i64 {}, {}", x2, m1, s2);
                let _ = writeln!(self.body, "  {} = mul i64 {}, -7723592293110705685", m2, x2);
                let _ = writeln!(self.body, "  {} = lshr i64 {}, 31", s3, m2);
                let _ = writeln!(self.body, "  {} = xor i64 {}, {}", zf, m2, s3);
                return zf;
            }
            "crc32c_bench" => {
                let a = self.emit_expr(&args[0].1);
                let b = self.emit_expr(&args[1].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_crc32c_bench(i64 {}, i64 {})", r, a, b);
                return r;
            }
            "churn_bench" => {
                let a = self.emit_expr(&args[0].1);
                let b = self.emit_expr(&args[1].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_churn_bench(i64 {}, i64 {})", r, a, b);
                return r;
            }
            "str_len" => {
                let a = self.emit_expr(&args[0].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_str_len(ptr {})", r, a);
                return r;
            }
            "str_eq" => {
                let a = self.emit_expr(&args[0].1);
                let b = self.emit_expr(&args[1].1);
                let r8 = self.fresh_tmp();
                let r1 = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i8 @zelo_str_eq(ptr {}, ptr {})", r8, a, b);
                let _ = writeln!(self.body, "  {} = icmp ne i8 {}, 0", r1, r8);
                return r1;
            }
            "str_byte_at" => {
                let s = self.emit_expr(&args[0].1);
                let idx = self.emit_expr(&args[1].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_str_byte_at(ptr {}, i64 {})", r, s, idx);
                return r;
            }
            "str_byte_unchecked" => {
                let s = self.emit_expr(&args[0].1);
                let idx = self.emit_expr(&args[1].1);
                let p = self.fresh_tmp();
                let b = self.fresh_tmp();
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = getelementptr inbounds i8, ptr {}, i64 {}", p, s, idx);
                let _ = writeln!(self.body, "  {} = load i8, ptr {}", b, p);
                let _ = writeln!(self.body, "  {} = zext i8 {} to i64", r, b);
                return r;
            }
            "str_from_byte" => {
                let b = self.emit_expr(&args[0].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call ptr @zelo_str_from_byte(i64 {})", r, b);
                return r;
            }
            "str_find" => {
                let h = self.emit_expr(&args[0].1);
                let n = self.emit_expr(&args[1].1);
                let st = self.emit_expr(&args[2].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_str_find(ptr {}, ptr {}, i64 {})", r, h, n, st);
                return r;
            }
            "str_to_i64" => {
                let s = self.emit_expr(&args[0].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_str_to_i64(ptr {})", r, s);
                return r;
            }
            "str_hash" => {
                let s = self.emit_expr(&args[0].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_str_hash(ptr {})", r, s);
                return r;
            }
            "__map_new" => {
                let cap = self.emit_expr(&args[0].1);
                let kis = self.emit_expr(&args[1].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call ptr @zelo_map_new(i64 {}, i64 {})", r, cap, kis);
                return r;
            }
            "__map_new_generic" => {
                let cap = self.emit_expr(&args[0].1);
                let (kt, vt) = match ret_ty {
                    Ty::Map(k, v) => (k.as_ref().clone(), v.as_ref().clone()),
                    _ => (Ty::I64, Ty::I64),
                };
                let vt_sym = self.mctx.ensure_map_vtable(&kt, &vt);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call ptr @zelo_map_new_generic(i64 {}, ptr {})", r, cap, vt_sym);
                return r;
            }
            "__map_clear" => {
                let m = self.emit_expr(&args[0].1);
                let _ = writeln!(self.body, "  call void @zelo_map_clear(ptr {})", m);
                return "0".to_string();
            }
            "__map_next_slot" => {
                let m = self.emit_expr(&args[0].1);
                let st = self.emit_expr(&args[1].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_map_next_slot(ptr {}, i64 {})", r, m, st);
                return r;
            }
            "__map_slot_key" => {
                let m = self.emit_expr(&args[0].1);
                let slot = self.emit_expr(&args[1].1);
                let (kt, vt) = match &args[0].1.ty {
                    Ty::Map(k, v) => (k.as_ref().clone(), v.as_ref().clone()),
                    _ => (Ty::I64, Ty::I64),
                };
                if zelo_syntax::hir::is_fast_scalar_map(&kt, &vt) {
                    if kt == Ty::Str {
                        let r = self.fresh_tmp();
                        let _ = writeln!(self.body, "  {} = call ptr @zelo_map_slot_key_str(ptr {}, i64 {})", r, m, slot);
                        return r;
                    }
                    let raw = self.fresh_tmp();
                    let _ = writeln!(self.body, "  {} = call i64 @zelo_map_slot_key_i64(ptr {}, i64 {})", raw, m, slot);
                    return self.unpack_i64_to_ty(&raw, ret_ty);
                }
                let out_slot = self.alloca_entry("map_sk", ret_ty);
                let _ = writeln!(self.body, "  call void @zelo_map_slot_key_generic(ptr {}, i64 {}, ptr {})", m, slot, out_slot);
                let v = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = load {}, ptr {}", v, llvm_ty(ret_ty), out_slot);
                return v;
            }
            "__map_slot_val" => {
                let m = self.emit_expr(&args[0].1);
                let slot = self.emit_expr(&args[1].1);
                let (kt, vt) = match &args[0].1.ty {
                    Ty::Map(k, v) => (k.as_ref().clone(), v.as_ref().clone()),
                    _ => (Ty::I64, Ty::I64),
                };
                if zelo_syntax::hir::is_fast_scalar_map(&kt, &vt) {
                    let raw = self.fresh_tmp();
                    let _ = writeln!(self.body, "  {} = call i64 @zelo_map_slot_val_i64(ptr {}, i64 {})", raw, m, slot);
                    return self.unpack_i64_to_ty(&raw, ret_ty);
                }
                let out_slot = self.alloca_entry("map_sv", ret_ty);
                let _ = writeln!(self.body, "  call void @zelo_map_slot_val_generic(ptr {}, i64 {}, ptr {})", m, slot, out_slot);
                let v = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = load {}, ptr {}", v, llvm_ty(ret_ty), out_slot);
                return v;
            }
            "__map_insert_generic" => {
                let m = self.emit_expr(&args[0].1);
                let k_val = self.emit_expr(&args[1].1);
                let v_val = self.emit_expr(&args[2].1);
                let k_slot = self.alloca_entry("map_ik", &args[1].1.ty);
                let v_slot = self.alloca_entry("map_iv", &args[2].1.ty);
                let _ = writeln!(self.body, "  store {} {}, ptr {}", llvm_ty(&args[1].1.ty), k_val, k_slot);
                let _ = writeln!(self.body, "  store {} {}, ptr {}", llvm_ty(&args[2].1.ty), v_val, v_slot);
                let _ = writeln!(self.body, "  call void @zelo_map_insert_generic(ptr {}, ptr {}, ptr {})", m, k_slot, v_slot);
                let k_is_rval = !matches!(args[1].1.kind, HirExprKind::Var(_) | HirExprKind::Field { .. } | HirExprKind::VecIndex { .. });
                if k_is_rval && crate::drop_gen::ty_needs_drop(&args[1].1.ty, &self.mctx.struct_map, &self.mctx.enum_map) {
                    let dk = self.mctx.drop_glue.ensure_drop_fn(&args[1].1.ty, &self.mctx.struct_map, &self.mctx.enum_map, &self.mctx.table_map);
                    let _ = writeln!(self.body, "  call void {}(ptr {})", dk, k_slot);
                }
                let v_is_rval = !matches!(args[2].1.kind, HirExprKind::Var(_) | HirExprKind::Field { .. } | HirExprKind::VecIndex { .. });
                if v_is_rval && crate::drop_gen::ty_needs_drop(&args[2].1.ty, &self.mctx.struct_map, &self.mctx.enum_map) {
                    let dv = self.mctx.drop_glue.ensure_drop_fn(&args[2].1.ty, &self.mctx.struct_map, &self.mctx.enum_map, &self.mctx.table_map);
                    let _ = writeln!(self.body, "  call void {}(ptr {})", dv, v_slot);
                }
                return "0".to_string();
            }
            "__map_get_or_generic" => {
                let m = self.emit_expr(&args[0].1);
                let k_val = self.emit_expr(&args[1].1);
                let k_slot = self.alloca_entry("map_gk", &args[1].1.ty);
                let out_slot = self.alloca_entry("map_gv", ret_ty);
                let _ = writeln!(self.body, "  store {} {}, ptr {}", llvm_ty(&args[1].1.ty), k_val, k_slot);
                let hit8 = self.fresh_tmp();
                let hit1 = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i8 @zelo_map_get_generic(ptr {}, ptr {}, ptr {})", hit8, m, k_slot, out_slot);
                let _ = writeln!(self.body, "  {} = icmp ne i8 {}, 0", hit1, hit8);
                let k_is_rval = !matches!(args[1].1.kind, HirExprKind::Var(_) | HirExprKind::Field { .. } | HirExprKind::VecIndex { .. });
                if k_is_rval && crate::drop_gen::ty_needs_drop(&args[1].1.ty, &self.mctx.struct_map, &self.mctx.enum_map) {
                    let dk = self.mctx.drop_glue.ensure_drop_fn(&args[1].1.ty, &self.mctx.struct_map, &self.mctx.enum_map, &self.mctx.table_map);
                    let _ = writeln!(self.body, "  call void {}(ptr {})", dk, k_slot);
                }
                let l_miss = self.fresh_lbl("mget_miss");
                let l_done = self.fresh_lbl("mget_done");
                let _ = writeln!(self.body, "  br i1 {}, label %{}, label %{}", hit1, l_done, l_miss);
                let _ = writeln!(self.body, "{}:", l_miss);
                let raw_def = self.emit_expr(&args[2].1);
                let _ = writeln!(self.body, "  store {} {}, ptr {}", llvm_ty(ret_ty), raw_def, out_slot);
                let def_is_lval = matches!(args[2].1.kind, HirExprKind::Var(_) | HirExprKind::Field { .. } | HirExprKind::VecIndex { .. });
                if def_is_lval && crate::drop_gen::ty_needs_drop(ret_ty, &self.mctx.struct_map, &self.mctx.enum_map) {
                    let cv = self.mctx.drop_glue.ensure_clone_fn(ret_ty, &self.mctx.struct_map, &self.mctx.enum_map, &self.mctx.table_map);
                    let _ = writeln!(self.body, "  call void {}(ptr {})", cv, out_slot);
                }
                let _ = writeln!(self.body, "  br label %{}", l_done);
                let _ = writeln!(self.body, "{}:", l_done);
                let res = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = load {}, ptr {}", res, llvm_ty(ret_ty), out_slot);
                return res;
            }
            "__map_get_opt" => {
                let m = self.emit_expr(&args[0].1);
                let k_val = self.emit_expr(&args[1].1);
                let (kt, vt) = match &args[0].1.ty {
                    Ty::Map(k, v) => (k.as_ref().clone(), v.as_ref().clone()),
                    _ => (Ty::I64, Ty::I64),
                };
                let opt_ll = llvm_ty(ret_ty);
                let opt_slot = self.alloca_entry("map_opt", ret_ty);
                let _ = writeln!(self.body, "  store {} zeroinitializer, ptr {}", opt_ll, opt_slot);
                let tag_p = self.fresh_tmp();
                let pay_p = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = getelementptr inbounds {}, ptr {}, i32 0, i32 0", tag_p, opt_ll, opt_slot);
                let _ = writeln!(self.body, "  {} = getelementptr inbounds {}, ptr {}, i32 0, i32 1", pay_p, opt_ll, opt_slot);
                let hit1 = if zelo_syntax::hir::is_fast_scalar_map(&kt, &vt) {
                    let k_bits = self.pack_val_to_i64(&k_val, &kt);
                    let kis_i64: i64 = if kt == Ty::Str { 1 } else { 0 };
                    let c8 = self.fresh_tmp();
                    let c1 = self.fresh_tmp();
                    let _ = writeln!(self.body, "  {} = call i8 @zelo_map_contains(ptr {}, i64 {}, i64 {})", c8, m, k_bits, kis_i64);
                    let _ = writeln!(self.body, "  {} = icmp ne i8 {}, 0", c1, c8);
                    let l_h = self.fresh_lbl("mopt_h");
                    let l_d = self.fresh_lbl("mopt_d");
                    let _ = writeln!(self.body, "  br i1 {}, label %{}, label %{}", c1, l_h, l_d);
                    let _ = writeln!(self.body, "{}:", l_h);
                    let raw = self.fresh_tmp();
                    let _ = writeln!(self.body, "  {} = call i64 @zelo_map_get_or(ptr {}, i64 {}, i64 0, i64 {})", raw, m, k_bits, kis_i64);
                    let uv = self.unpack_i64_to_ty(&raw, &vt);
                    let _ = writeln!(self.body, "  store i64 0, ptr {}", tag_p);
                    let _ = writeln!(self.body, "  store {} {}, ptr {}", llvm_ty(&vt), uv, pay_p);
                    let _ = writeln!(self.body, "  br label %{}", l_d);
                    let _ = writeln!(self.body, "{}:", l_d);
                    let _ = writeln!(self.body, "  %mopt_miss_tag_{} = select i1 {}, i64 0, i64 1", opt_slot.trim_start_matches('%'), c1);
                    let _ = writeln!(self.body, "  store i64 %mopt_miss_tag_{}, ptr {}", opt_slot.trim_start_matches('%'), tag_p);
                    "__handled__".to_string()
                } else {
                    let k_slot = self.alloca_entry("map_ok", &kt);
                    let _ = writeln!(self.body, "  store {} {}, ptr {}", llvm_ty(&kt), k_val, k_slot);
                    let h8 = self.fresh_tmp();
                    let h1 = self.fresh_tmp();
                    let _ = writeln!(self.body, "  {} = call i8 @zelo_map_get_generic(ptr {}, ptr {}, ptr {})", h8, m, k_slot, pay_p);
                    let _ = writeln!(self.body, "  {} = icmp ne i8 {}, 0", h1, h8);
                    let k_is_rval = !matches!(args[1].1.kind, HirExprKind::Var(_) | HirExprKind::Field { .. } | HirExprKind::VecIndex { .. });
                    if k_is_rval && crate::drop_gen::ty_needs_drop(&kt, &self.mctx.struct_map, &self.mctx.enum_map) {
                        let dk = self.mctx.drop_glue.ensure_drop_fn(&kt, &self.mctx.struct_map, &self.mctx.enum_map, &self.mctx.table_map);
                        let _ = writeln!(self.body, "  call void {}(ptr {})", dk, k_slot);
                    }
                    h1
                };
                if hit1 != "__handled__" {
                    let tag_v = self.fresh_tmp();
                    let _ = writeln!(self.body, "  {} = select i1 {}, i64 0, i64 1", tag_v, hit1);
                    let _ = writeln!(self.body, "  store i64 {}, ptr {}", tag_v, tag_p);
                }
                let out = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = load {}, ptr {}", out, opt_ll, opt_slot);
                return out;
            }
            "__map_contains_generic" => {
                let m = self.emit_expr(&args[0].1);
                let k_val = self.emit_expr(&args[1].1);
                let k_slot = self.alloca_entry("map_ck", &args[1].1.ty);
                let _ = writeln!(self.body, "  store {} {}, ptr {}", llvm_ty(&args[1].1.ty), k_val, k_slot);
                let r8 = self.fresh_tmp();
                let r1 = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i8 @zelo_map_contains_generic(ptr {}, ptr {})", r8, m, k_slot);
                let _ = writeln!(self.body, "  {} = icmp ne i8 {}, 0", r1, r8);
                let k_is_rval = !matches!(args[1].1.kind, HirExprKind::Var(_) | HirExprKind::Field { .. } | HirExprKind::VecIndex { .. });
                if k_is_rval && crate::drop_gen::ty_needs_drop(&args[1].1.ty, &self.mctx.struct_map, &self.mctx.enum_map) {
                    let dk = self.mctx.drop_glue.ensure_drop_fn(&args[1].1.ty, &self.mctx.struct_map, &self.mctx.enum_map, &self.mctx.table_map);
                    let _ = writeln!(self.body, "  call void {}(ptr {})", dk, k_slot);
                }
                return r1;
            }
            "__map_remove_generic" => {
                let m = self.emit_expr(&args[0].1);
                let k_val = self.emit_expr(&args[1].1);
                let k_slot = self.alloca_entry("map_rk", &args[1].1.ty);
                let _ = writeln!(self.body, "  store {} {}, ptr {}", llvm_ty(&args[1].1.ty), k_val, k_slot);
                let r8 = self.fresh_tmp();
                let r1 = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i8 @zelo_map_remove_generic(ptr {}, ptr {})", r8, m, k_slot);
                let _ = writeln!(self.body, "  {} = icmp ne i8 {}, 0", r1, r8);
                let k_is_rval = !matches!(args[1].1.kind, HirExprKind::Var(_) | HirExprKind::Field { .. } | HirExprKind::VecIndex { .. });
                if k_is_rval && crate::drop_gen::ty_needs_drop(&args[1].1.ty, &self.mctx.struct_map, &self.mctx.enum_map) {
                    let dk = self.mctx.drop_glue.ensure_drop_fn(&args[1].1.ty, &self.mctx.struct_map, &self.mctx.enum_map, &self.mctx.table_map);
                    let _ = writeln!(self.body, "  call void {}(ptr {})", dk, k_slot);
                }
                return r1;
            }
            "__map_len" => {
                let m = self.emit_expr(&args[0].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_map_len(ptr {})", r, m);
                return r;
            }
            "__map_insert" => {
                let m = self.emit_expr(&args[0].1);
                let k = self.emit_expr(&args[1].1);
                let k_bits = self.pack_val_to_i64(&k, &args[1].1.ty);
                let v = self.emit_expr(&args[2].1);
                let v_bits = self.pack_val_to_i64(&v, &args[2].1.ty);
                if matches!(args[3].1.kind, HirExprKind::IntLit(0)) {
                    let _ = writeln!(
                        self.body,
                        "  call void @zelo_map_insert_i64(ptr {}, i64 {}, i64 {})",
                        m, k_bits, v_bits
                    );
                } else {
                    let kis = self.emit_expr(&args[3].1);
                    let _ = writeln!(
                        self.body,
                        "  call void @zelo_map_insert(ptr {}, i64 {}, i64 {}, i64 {})",
                        m, k_bits, v_bits, kis
                    );
                }
                return "0".to_string();
            }
            "__map_get_or" => {
                let m = self.emit_expr(&args[0].1);
                let k = self.emit_expr(&args[1].1);
                let k_bits = self.pack_val_to_i64(&k, &args[1].1.ty);
                let def = self.emit_expr(&args[2].1);
                let def_bits = self.pack_val_to_i64(&def, &args[2].1.ty);
                let raw = self.fresh_tmp();
                if matches!(args[3].1.kind, HirExprKind::IntLit(0)) {
                    let _ = writeln!(
                        self.body,
                        "  {} = call i64 @zelo_map_get_or_i64(ptr {}, i64 {}, i64 {})",
                        raw, m, k_bits, def_bits
                    );
                } else {
                    let kis = self.emit_expr(&args[3].1);
                    let _ = writeln!(
                        self.body,
                        "  {} = call i64 @zelo_map_get_or(ptr {}, i64 {}, i64 {}, i64 {})",
                        raw, m, k_bits, def_bits, kis
                    );
                }
                return self.unpack_i64_to_ty(&raw, ret_ty);
            }
            "__map_contains" => {
                let m = self.emit_expr(&args[0].1);
                let k = self.emit_expr(&args[1].1);
                let k_bits = self.pack_val_to_i64(&k, &args[1].1.ty);
                let r8 = self.fresh_tmp();
                let r1 = self.fresh_tmp();
                if matches!(args[2].1.kind, HirExprKind::IntLit(0)) {
                    let _ = writeln!(
                        self.body,
                        "  {} = call i8 @zelo_map_contains_i64(ptr {}, i64 {})",
                        r8, m, k_bits
                    );
                } else {
                    let kis = self.emit_expr(&args[2].1);
                    let _ = writeln!(
                        self.body,
                        "  {} = call i8 @zelo_map_contains(ptr {}, i64 {}, i64 {})",
                        r8, m, k_bits, kis
                    );
                }
                let _ = writeln!(self.body, "  {} = icmp ne i8 {}, 0", r1, r8);
                return r1;
            }
            "__map_remove" => {
                let m = self.emit_expr(&args[0].1);
                let k = self.emit_expr(&args[1].1);
                let k_bits = self.pack_val_to_i64(&k, &args[1].1.ty);
                let r8 = self.fresh_tmp();
                let r1 = self.fresh_tmp();
                if matches!(args[2].1.kind, HirExprKind::IntLit(0)) {
                    let _ = writeln!(
                        self.body,
                        "  {} = call i8 @zelo_map_remove_i64(ptr {}, i64 {})",
                        r8, m, k_bits
                    );
                } else {
                    let kis = self.emit_expr(&args[2].1);
                    let _ = writeln!(
                        self.body,
                        "  {} = call i8 @zelo_map_remove(ptr {}, i64 {}, i64 {})",
                        r8, m, k_bits, kis
                    );
                }
                let _ = writeln!(self.body, "  {} = icmp ne i8 {}, 0", r1, r8);
                return r1;
            }
            "fs_exists" => {
                let p = self.emit_expr(&args[0].1);
                let r8 = self.fresh_tmp();
                let r1 = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i8 @zelo_fs_exists(ptr {})", r8, p);
                let _ = writeln!(self.body, "  {} = icmp ne i8 {}, 0", r1, r8);
                return r1;
            }
            "fs_file_size" => {
                let p = self.emit_expr(&args[0].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_fs_file_size(ptr {})", r, p);
                return r;
            }
            "fs_read_str" => {
                let p = self.emit_expr(&args[0].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call ptr @zelo_fs_read_str(ptr {})", r, p);
                return r;
            }
            "fs_read_str_range" => {
                let p = self.emit_expr(&args[0].1);
                let off = self.emit_expr(&args[1].1);
                let len = self.emit_expr(&args[2].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call ptr @zelo_fs_read_str_range(ptr {}, i64 {}, i64 {})", r, p, off, len);
                return r;
            }
            "fs_read_u64_le" => {
                let p = self.emit_expr(&args[0].1);
                let off = self.emit_expr(&args[1].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_fs_read_u64_le(ptr {}, i64 {})", r, p, off);
                return r;
            }
            "fs_read_bytes" => {
                let p = self.emit_expr(&args[0].1);
                let slot = self.alloca_entry("fs_bytes", ret_ty);
                let _ = writeln!(self.body, "  call void @zelo_fs_read_bytes(ptr {}, ptr {})", slot, p);
                let v = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = load %ZeloVec, ptr {}", v, slot);
                return v;
            }
            "__rt_crc32c_slice" => {
                let s = self.emit_expr(&args[0].1);
                let len = self.fresh_tmp();
                let ptr = self.fresh_tmp();
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 0", len, s);
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 2", ptr, s);
                let _ = writeln!(self.body, "  {} = call i32 @zelo_crc32c_slice(ptr {}, i64 {})", r, ptr, len);
                return r;
            }
            "__rt_sha256_into" => {
                let s = self.emit_expr(&args[0].1);
                let o = self.emit_expr(&args[1].1);
                let dlen = self.fresh_tmp();
                let dptr = self.fresh_tmp();
                let olen = self.fresh_tmp();
                let optr = self.fresh_tmp();
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 0", dlen, s);
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 2", dptr, s);
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 0", olen, o);
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 2", optr, o);
                let _ = writeln!(self.body, "  {} = call i64 @zelo_sha256_into_slice(ptr {}, i64 {}, ptr {}, i64 {})", r, dptr, dlen, optr, olen);
                return r;
            }
            "__rt_sha256_hex" => {
                let s = self.emit_expr(&args[0].1);
                let len = self.fresh_tmp();
                let ptr = self.fresh_tmp();
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 0", len, s);
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 2", ptr, s);
                let _ = writeln!(self.body, "  {} = call ptr @zelo_sha256_hex_slice(ptr {}, i64 {})", r, ptr, len);
                return r;
            }
            "__rt_base64_encode_slice" | "__rt_base64_decode_slice" | "__rt_json_parse_tape" => {
                let s = self.emit_expr(&args[0].1);
                let len = self.fresh_tmp();
                let ptr = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 0", len, s);
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 2", ptr, s);
                let slot = self.alloca_entry("rt_vec", ret_ty);
                let rt = match callee {
                    "__rt_base64_encode_slice" => "@zelo_base64_encode_slice",
                    "__rt_base64_decode_slice" => "@zelo_base64_decode_slice",
                    _ => "@zelo_json_parse_tape",
                };
                let _ = writeln!(self.body, "  call void {}(ptr {}, ptr {}, i64 {})", rt, slot, ptr, len);
                let v = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = load %ZeloVec, ptr {}", v, slot);
                return v;
            }
            "__rt_str_to_u8_vec" => {
                let s = self.emit_expr(&args[0].1);
                let slot = self.alloca_entry("rt_str_u8", ret_ty);
                let _ = writeln!(self.body, "  call void @zelo_str_to_u8_vec(ptr {}, ptr {})", slot, s);
                let v = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = load %ZeloVec, ptr {}", v, slot);
                return v;
            }
            "__rt_empty_u8_slice" => {
                let slot = self.alloca_entry("rt_empty_u8", ret_ty);
                let _ = writeln!(self.body, "  call void @zelo_empty_u8_slice(ptr {})", slot);
                let v = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = load %ZeloVec, ptr {}", v, slot);
                return v;
            }
            "__rt_json_tape_unescape" => {
                let raw = self.emit_expr(&args[0].1);
                let off = self.emit_expr(&args[1].1);
                let len = self.fresh_tmp();
                let ptr = self.fresh_tmp();
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 0", len, raw);
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 2", ptr, raw);
                let _ = writeln!(self.body, "  {} = call ptr @zelo_json_tape_unescape(ptr {}, i64 {}, i64 {})", r, ptr, len, off);
                return r;
            }
            "__rt_regex_compile" => {
                let pat = self.emit_expr(&args[0].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_regex_compile(ptr {})", r, pat);
                return r;
            }
            "__rt_regex_free" => {
                let h = self.emit_expr(&args[0].1);
                let _ = writeln!(self.body, "  call void @zelo_regex_free(i64 {})", h);
                return "void".into();
            }
            "__rt_regex_is_match_slice" => {
                let h = self.emit_expr(&args[0].1);
                let s = self.emit_expr(&args[1].1);
                let len = self.fresh_tmp();
                let ptr = self.fresh_tmp();
                let r8 = self.fresh_tmp();
                let r1 = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 0", len, s);
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 2", ptr, s);
                let _ = writeln!(self.body, "  {} = call i8 @zelo_regex_is_match_slice(i64 {}, ptr {}, i64 {})", r8, h, ptr, len);
                let _ = writeln!(self.body, "  {} = icmp ne i8 {}, 0", r1, r8);
                return r1;
            }
            "__rt_regex_find_span_slice" | "__rt_regex_count_matches_slice"
            | "__rt_regex_count_lines_slice" | "__rt_regex_par_count_lines_slice" => {
                let h = self.emit_expr(&args[0].1);
                let s = self.emit_expr(&args[1].1);
                let len = self.fresh_tmp();
                let ptr = self.fresh_tmp();
                let r = self.fresh_tmp();
                let rt = match callee {
                    "__rt_regex_find_span_slice" => "@zelo_regex_find_span_slice",
                    "__rt_regex_count_matches_slice" => "@zelo_regex_count_matches_slice",
                    "__rt_regex_count_lines_slice" => "@zelo_regex_count_lines_slice",
                    _ => "@zelo_regex_par_count_lines_slice",
                };
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 0", len, s);
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 2", ptr, s);
                let _ = writeln!(self.body, "  {} = call i64 {}(i64 {}, ptr {}, i64 {})", r, rt, h, ptr, len);
                return r;
            }
            "__rt_regex_grep_file_count" => {
                let h = self.emit_expr(&args[0].1);
                let p = self.emit_expr(&args[1].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_regex_grep_file_count(i64 {}, ptr {})", r, h, p);
                return r;
            }
            "gguf_open" => {
                let p = self.emit_expr(&args[0].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_gguf_open(ptr {})", r, p);
                return r;
            }
            "gguf_close" => {
                let h = self.emit_expr(&args[0].1);
                let _ = writeln!(self.body, "  call void @zelo_gguf_close(i64 {})", h);
                return "void".into();
            }
            "gguf_meta_i64" => {
                let h = self.emit_expr(&args[0].1);
                let k = self.emit_expr(&args[1].1);
                let d = self.emit_expr(&args[2].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_gguf_meta_i64(i64 {}, ptr {}, i64 {})", r, h, k, d);
                return r;
            }
            "gguf_meta_f64" => {
                let h = self.emit_expr(&args[0].1);
                let k = self.emit_expr(&args[1].1);
                let d = self.emit_expr(&args[2].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call double @zelo_gguf_meta_f64(i64 {}, ptr {}, double {})", r, h, k, d);
                return r;
            }
            "gguf_meta_str" => {
                let h = self.emit_expr(&args[0].1);
                let k = self.emit_expr(&args[1].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call ptr @zelo_gguf_meta_str(i64 {}, ptr {})", r, h, k);
                return r;
            }
            "gguf_has_tensor" => {
                let h = self.emit_expr(&args[0].1);
                let n = self.emit_expr(&args[1].1);
                let r8 = self.fresh_tmp();
                let r1 = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i8 @zelo_gguf_has_tensor(i64 {}, ptr {})", r8, h, n);
                let _ = writeln!(self.body, "  {} = icmp ne i8 {}, 0", r1, r8);
                return r1;
            }
            "gguf_tensor_dim" => {
                let h = self.emit_expr(&args[0].1);
                let n = self.emit_expr(&args[1].1);
                let a = self.emit_expr(&args[2].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_gguf_tensor_dim(i64 {}, ptr {}, i64 {})", r, h, n, a);
                return r;
            }
            "gguf_quant_mode" => {
                let h = self.emit_expr(&args[0].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_gguf_quant_mode(i64 {})", r, h);
                return r;
            }
            "gguf_export_bpe_text" => {
                let h = self.emit_expr(&args[0].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call ptr @zelo_gguf_export_bpe_text(i64 {})", r, h);
                return r;
            }
            "gguf_load_bpe_into" if args.len() == 5 => {
                let h = self.emit_expr(&args[0].1);
                let id_vec_ptr = if let HirExprKind::Var(n) = &args[1].1.kind {
                    self.locals[n].ptr.clone()
                } else {
                    let vv = self.emit_expr(&args[1].1);
                    let sl = self.alloca_entry("gguf_bpe_vec", &args[1].1.ty);
                    let _ = writeln!(self.body, "  store %ZeloVec {}, ptr {}", vv, sl);
                    sl
                };
                let tok_to_id = self.emit_expr(&args[2].1);
                let merge_rank = self.emit_expr(&args[3].1);
                let merge_to = self.emit_expr(&args[4].1);
                let r = self.fresh_tmp();
                let _ = writeln!(
                    self.body,
                    "  {} = call i64 @zelo_gguf_load_bpe_into(i64 {}, ptr {}, ptr {}, ptr {}, ptr {})",
                    r, h, id_vec_ptr, tok_to_id, merge_rank, merge_to
                );
                return r;
            }
            "gguf_init_raw_arena_u8" if args.len() == 2 => {
                let vec_ptr = if let HirExprKind::Var(n) = &args[0].1.kind {
                    self.locals[n].ptr.clone()
                } else {
                    let vv = self.emit_expr(&args[0].1);
                    let sl = self.alloca_entry("gguf_arena", &args[0].1.ty);
                    let _ = writeln!(self.body, "  store %ZeloVec {}, ptr {}", vv, sl);
                    sl
                };
                let total_bytes = self.emit_expr(&args[1].1);
                let r = self.fresh_tmp();
                let _ = writeln!(
                    self.body,
                    "  {} = call i64 @zelo_gguf_init_raw_arena_u8(ptr {}, i64 {})",
                    r, vec_ptr, total_bytes
                );
                return r;
            }
            "gguf_tensor_type" if args.len() == 2 => {
                let h = self.emit_expr(&args[0].1);
                let name = self.emit_expr(&args[1].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_gguf_tensor_type(i64 {}, ptr {})", r, h, name);
                return r;
            }
            "gguf_tensor_bytes" if args.len() == 2 => {
                let h = self.emit_expr(&args[0].1);
                let name = self.emit_expr(&args[1].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_gguf_tensor_bytes(i64 {}, ptr {})", r, h, name);
                return r;
            }
            "gguf_load_1d_f32_into"
            | "gguf_load_embed_f16_into"
            | "gguf_load_mat_f16_into"
            | "gguf_copy_raw_into"
                if args.len() == 4 =>
            {
                let vec_ptr = if let HirExprKind::Var(n) = &args[0].1.kind {
                    self.locals[n].ptr.clone()
                } else {
                    let vv = self.emit_expr(&args[0].1);
                    let sl = self.alloca_entry("gguf_vec", &args[0].1.ty);
                    let _ = writeln!(self.body, "  store %ZeloVec {}, ptr {}", vv, sl);
                    sl
                };
                let dst_off = self.emit_expr(&args[1].1);
                let h = self.emit_expr(&args[2].1);
                let name = self.emit_expr(&args[3].1);
                let rt = match callee {
                    "gguf_load_1d_f32_into" => "@zelo_gguf_load_1d_f32_into",
                    "gguf_load_embed_f16_into" => "@zelo_gguf_load_embed_f16_into",
                    "gguf_copy_raw_into" => "@zelo_gguf_copy_raw_into",
                    _ => "@zelo_gguf_load_mat_f16_into",
                };
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 {}(ptr {}, i64 {}, i64 {}, ptr {})", r, rt, vec_ptr, dst_off, h, name);
                return r;
            }
            "gguf_load_mat_q8_into" | "gguf_load_mat_q4_into" if args.len() == 6 => {
                let q_ptr = if let HirExprKind::Var(n) = &args[0].1.kind {
                    self.locals[n].ptr.clone()
                } else {
                    let vv = self.emit_expr(&args[0].1);
                    let sl = self.alloca_entry("gguf_q", &args[0].1.ty);
                    let _ = writeln!(self.body, "  store %ZeloVec {}, ptr {}", vv, sl);
                    sl
                };
                let q_off = self.emit_expr(&args[1].1);
                let sc_ptr = if let HirExprKind::Var(n) = &args[2].1.kind {
                    self.locals[n].ptr.clone()
                } else {
                    let vv = self.emit_expr(&args[2].1);
                    let sl = self.alloca_entry("gguf_sc", &args[2].1.ty);
                    let _ = writeln!(self.body, "  store %ZeloVec {}, ptr {}", vv, sl);
                    sl
                };
                let sc_off = self.emit_expr(&args[3].1);
                let h = self.emit_expr(&args[4].1);
                let name = self.emit_expr(&args[5].1);
                let rt = if callee == "gguf_load_mat_q8_into" {
                    "@zelo_gguf_load_mat_q8_into"
                } else {
                    "@zelo_gguf_load_mat_q4_into"
                };
                let r = self.fresh_tmp();
                let _ = writeln!(
                    self.body,
                    "  {} = call i64 {}(ptr {}, i64 {}, ptr {}, i64 {}, i64 {}, ptr {})",
                    r, rt, q_ptr, q_off, sc_ptr, sc_off, h, name
                );
                return r;
            }
            "__rt_json_query_path_str" => {
                let raw = self.emit_expr(&args[0].1);
                let path = self.emit_expr(&args[1].1);
                let len = self.fresh_tmp();
                let ptr = self.fresh_tmp();
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 0", len, raw);
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 2", ptr, raw);
                let _ = writeln!(self.body, "  {} = call ptr @zelo_json_query_path_str(ptr {}, i64 {}, ptr {})", r, ptr, len, path);
                return r;
            }
            "__rt_json_query_path_i64" => {
                let raw = self.emit_expr(&args[0].1);
                let path = self.emit_expr(&args[1].1);
                let def_v = self.emit_expr(&args[2].1);
                let len = self.fresh_tmp();
                let ptr = self.fresh_tmp();
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 0", len, raw);
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 2", ptr, raw);
                let _ = writeln!(self.body, "  {} = call i64 @zelo_json_query_path_i64(ptr {}, i64 {}, ptr {}, i64 {})", r, ptr, len, path, def_v);
                return r;
            }
            "__rt_json_stream_sum_i64" => {
                let raw = self.emit_expr(&args[0].1);
                let ap = self.emit_expr(&args[1].1);
                let sk = self.emit_expr(&args[2].1);
                let len = self.fresh_tmp();
                let ptr = self.fresh_tmp();
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 0", len, raw);
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 2", ptr, raw);
                let _ = writeln!(self.body, "  {} = call i64 @zelo_json_stream_sum_i64(ptr {}, i64 {}, ptr {}, ptr {})", r, ptr, len, ap, sk);
                return r;
            }
            "__rt_json_stream_sum_f64" => {
                let raw = self.emit_expr(&args[0].1);
                let ap = self.emit_expr(&args[1].1);
                let sk = self.emit_expr(&args[2].1);
                let len = self.fresh_tmp();
                let ptr = self.fresh_tmp();
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 0", len, raw);
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 2", ptr, raw);
                let _ = writeln!(self.body, "  {} = call double @zelo_json_stream_sum_f64(ptr {}, i64 {}, ptr {}, ptr {})", r, ptr, len, ap, sk);
                return r;
            }
            "__rt_json_stream_count_eq_str" | "__rt_json_par_ndjson_filter_sum_i64" => {
                let raw = self.emit_expr(&args[0].1);
                let a1 = self.emit_expr(&args[1].1);
                let a2 = self.emit_expr(&args[2].1);
                let a3 = self.emit_expr(&args[3].1);
                let len = self.fresh_tmp();
                let ptr = self.fresh_tmp();
                let r = self.fresh_tmp();
                let rt = if callee == "__rt_json_stream_count_eq_str" {
                    "@zelo_json_stream_count_eq_str"
                } else {
                    "@zelo_json_par_ndjson_filter_sum_i64"
                };
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 0", len, raw);
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 2", ptr, raw);
                let _ = writeln!(self.body, "  {} = call i64 {}(ptr {}, i64 {}, ptr {}, ptr {}, ptr {})", r, rt, ptr, len, a1, a2, a3);
                return r;
            }
            "__rt_json_stream_filter_sum_i64" => {
                let raw = self.emit_expr(&args[0].1);
                let ap = self.emit_expr(&args[1].1);
                let fk = self.emit_expr(&args[2].1);
                let fv = self.emit_expr(&args[3].1);
                let sk = self.emit_expr(&args[4].1);
                let len = self.fresh_tmp();
                let ptr = self.fresh_tmp();
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 0", len, raw);
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 2", ptr, raw);
                let _ = writeln!(self.body, "  {} = call i64 @zelo_json_stream_filter_sum_i64(ptr {}, i64 {}, ptr {}, ptr {}, ptr {}, ptr {})", r, ptr, len, ap, fk, fv, sk);
                return r;
            }
            "__rt_json_tape_key_eq" => {
                let raw = self.emit_expr(&args[0].1);
                let off = self.emit_expr(&args[1].1);
                let key = self.emit_expr(&args[2].1);
                let len = self.fresh_tmp();
                let ptr = self.fresh_tmp();
                let r8 = self.fresh_tmp();
                let r1 = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 0", len, raw);
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 2", ptr, raw);
                let _ = writeln!(self.body, "  {} = call i8 @zelo_json_tape_key_eq(ptr {}, i64 {}, i64 {}, ptr {})", r8, ptr, len, off, key);
                let _ = writeln!(self.body, "  {} = icmp ne i8 {}, 0", r1, r8);
                return r1;
            }
            "__rt_json_tape_i64" => {
                let raw = self.emit_expr(&args[0].1);
                let off = self.emit_expr(&args[1].1);
                let def = self.emit_expr(&args[2].1);
                let len = self.fresh_tmp();
                let ptr = self.fresh_tmp();
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 0", len, raw);
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 2", ptr, raw);
                let _ = writeln!(self.body, "  {} = call i64 @zelo_json_tape_i64(ptr {}, i64 {}, i64 {}, i64 {})", r, ptr, len, off, def);
                return r;
            }
            "__rt_json_lazy_obj_get_i64" => {
                let raw = self.emit_expr(&args[0].1);
                let off = self.emit_expr(&args[1].1);
                let span_len = self.emit_expr(&args[2].1);
                let key = self.emit_expr(&args[3].1);
                let def = self.emit_expr(&args[4].1);
                let len = self.fresh_tmp();
                let ptr = self.fresh_tmp();
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 0", len, raw);
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 2", ptr, raw);
                let _ = writeln!(
                    self.body,
                    "  {} = call i64 @zelo_json_lazy_obj_get_i64(ptr {}, i64 {}, i64 {}, i64 {}, ptr {}, i64 {})",
                    r, ptr, len, off, span_len, key, def
                );
                return r;
            }
            "__rt_json_tape_f64" => {
                let raw = self.emit_expr(&args[0].1);
                let off = self.emit_expr(&args[1].1);
                let def = self.emit_expr(&args[2].1);
                let len = self.fresh_tmp();
                let ptr = self.fresh_tmp();
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 0", len, raw);
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 2", ptr, raw);
                let _ = writeln!(self.body, "  {} = call double @zelo_json_tape_f64(ptr {}, i64 {}, i64 {}, double {})", r, ptr, len, off, def);
                return r;
            }
            "__rt_json_tape_stringify" => {
                let tape = self.emit_expr(&args[0].1);
                let raw = self.emit_expr(&args[1].1);
                let idx = self.emit_expr(&args[2].1);
                let tlen = self.fresh_tmp();
                let tptr = self.fresh_tmp();
                let rlen = self.fresh_tmp();
                let rptr = self.fresh_tmp();
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 0", tlen, tape);
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 2", tptr, tape);
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 0", rlen, raw);
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 2", rptr, raw);
                let _ = writeln!(self.body, "  {} = call ptr @zelo_json_tape_stringify(ptr {}, i64 {}, ptr {}, i64 {}, i64 {})", r, tptr, tlen, rptr, rlen, idx);
                return r;
            }
            "__rt_affine_pow_u64" => {
                let x0 = self.emit_expr(&args[0].1);
                let a = self.emit_expr(&args[1].1);
                let b = self.emit_expr(&args[2].1);
                let s = self.emit_expr(&args[3].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_rt_affine_pow_u64(i64 {}, i64 {}, i64 {}, i64 {})", r, x0, a, b, s);
                return r;
            }
            "__rt_arith_sum_i64" => {
                let st = self.emit_expr(&args[0].1);
                let cnt = self.emit_expr(&args[1].1);
                let a = self.emit_expr(&args[2].1);
                let b = self.emit_expr(&args[3].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_rt_arith_sum_i64(i64 {}, i64 {}, i64 {}, i64 {})", r, st, cnt, a, b);
                return r;
            }
            "__rt_can_affine_mod_sum" => {
                let st = self.emit_expr(&args[0].1);
                let cnt = self.emit_expr(&args[1].1);
                let a = self.emit_expr(&args[2].1);
                let b = self.emit_expr(&args[3].1);
                let m = self.emit_expr(&args[4].1);
                let r8 = self.fresh_tmp();
                let r1 = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i8 @zelo_rt_can_affine_mod_sum(i64 {}, i64 {}, i64 {}, i64 {}, i64 {})", r8, st, cnt, a, b, m);
                let _ = writeln!(self.body, "  {} = icmp ne i8 {}, 0", r1, r8);
                return r1;
            }
            "__rt_affine_mod_sum" => {
                let st = self.emit_expr(&args[0].1);
                let cnt = self.emit_expr(&args[1].1);
                let a = self.emit_expr(&args[2].1);
                let b = self.emit_expr(&args[3].1);
                let m = self.emit_expr(&args[4].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_rt_affine_mod_sum(i64 {}, i64 {}, i64 {}, i64 {}, i64 {})", r, st, cnt, a, b, m);
                return r;
            }
            "__rt_sort_i64_slice" | "__rt_sort_u32_slice" | "__rt_par_sort_i64_slice" | "__rt_par_sort_u32_slice" => {
                let sym = match callee {
                    "__rt_sort_u32_slice" => "@zelo_sort_u32_slice",
                    "__rt_par_sort_i64_slice" => "@zelo_par_sort_i64_slice",
                    "__rt_par_sort_u32_slice" => "@zelo_par_sort_u32_slice",
                    _ => "@zelo_sort_i64_slice",
                };
                let s = self.emit_expr(&args[0].1);
                let len = self.fresh_tmp();
                let ptr = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 0", len, s);
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 2", ptr, s);
                let _ = writeln!(self.body, "  call void {}(ptr {}, i64 {})", sym, ptr, len);
                return "0".to_string();
            }
            "__rt_prefetch_vec" => {
                let v = self.emit_expr(&args[0].1);
                let idx = self.emit_expr(&args[1].1);
                let elem_ty = match &args[0].1.ty {
                    Ty::Vec(inner) | Ty::Slice(inner) => inner.as_ref().clone(),
                    _ => Ty::I64,
                };
                let elty = llvm_ty(&elem_ty);
                let dptr = self.fresh_tmp();
                let addr = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 2", dptr, v);
                let _ = writeln!(self.body, "  {} = getelementptr {}, ptr {}, i64 {}", addr, elty, dptr, idx);
                let _ = writeln!(self.body, "  call void @llvm.prefetch.p0(ptr {}, i32 0, i32 3, i32 1)", addr);
                return "0".to_string();
            }
            "fs_read_u8_slice" => {
                let p = self.emit_expr(&args[0].1);
                let off = self.emit_expr(&args[1].1);
                let cnt = self.emit_expr(&args[2].1);
                let slot = self.alloca_entry("fs_u8", ret_ty);
                let _ = writeln!(self.body, "  call void @zelo_fs_read_u8_slice(ptr {}, ptr {}, i64 {}, i64 {})", slot, p, off, cnt);
                let v = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = load %ZeloVec, ptr {}", v, slot);
                return v;
            }
            "fs_read_f16_slice" => {
                let p = self.emit_expr(&args[0].1);
                let off = self.emit_expr(&args[1].1);
                let cnt = self.emit_expr(&args[2].1);
                let slot = self.alloca_entry("fs_f16", ret_ty);
                let _ = writeln!(self.body, "  call void @zelo_fs_read_f16_slice(ptr {}, ptr {}, i64 {}, i64 {})", slot, p, off, cnt);
                let v = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = load %ZeloVec, ptr {}", v, slot);
                return v;
            }
            "fs_read_f32_slice" => {
                let p = self.emit_expr(&args[0].1);
                let off = self.emit_expr(&args[1].1);
                let cnt = self.emit_expr(&args[2].1);
                let slot = self.alloca_entry("fs_f32", ret_ty);
                let _ = writeln!(self.body, "  call void @zelo_fs_read_f32_slice(ptr {}, ptr {}, i64 {}, i64 {})", slot, p, off, cnt);
                let v = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = load %ZeloVec, ptr {}", v, slot);
                return v;
            }
            "fs_read_u8_into" | "fs_read_f16_into" | "fs_read_f32_into" if args.len() == 5 => {
                let vec_ptr = if let HirExprKind::Var(n) = &args[0].1.kind {
                    self.locals[n].ptr.clone()
                } else {
                    "null".to_string()
                };
                let dst_off = self.emit_expr(&args[1].1);
                let p = self.emit_expr(&args[2].1);
                let boff = self.emit_expr(&args[3].1);
                let cnt = self.emit_expr(&args[4].1);
                let rt = match callee {
                    "fs_read_u8_into" => "@zelo_fs_read_u8_into",
                    "fs_read_f16_into" => "@zelo_fs_read_f16_into",
                    _ => "@zelo_fs_read_f32_into",
                };
                let r = self.fresh_tmp();
                let _ = writeln!(
                    self.body,
                    "  {} = call i64 {}(ptr {}, i64 {}, ptr {}, i64 {}, i64 {})",
                    r, rt, vec_ptr, dst_off, p, boff, cnt
                );
                return r;
            }
            "fs_write_str" => {
                let p = self.emit_expr(&args[0].1);
                let s = self.emit_expr(&args[1].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_fs_write_str(ptr {}, ptr {})", r, p, s);
                return r;
            }
            "fs_write_bytes" | "fs_write_f16_vec" | "fs_write_f32_vec" => {
                let p = self.emit_expr(&args[0].1);
                let vec_ptr = if let HirExprKind::Var(n) = &args[1].1.kind {
                    self.locals[n].ptr.clone()
                } else {
                    let vv = self.emit_expr(&args[1].1);
                    let sl = self.alloca_entry("fs_wvec", &args[1].1.ty);
                    let _ = writeln!(self.body, "  store %ZeloVec {}, ptr {}", vv, sl);
                    sl
                };
                let rt = match callee {
                    "fs_write_bytes" => "@zelo_fs_write_bytes",
                    "fs_write_f16_vec" => "@zelo_fs_write_f16_vec",
                    _ => "@zelo_fs_write_f32_vec",
                };
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 {}(ptr {}, ptr {})", r, rt, p, vec_ptr);
                return r;
            }
            "json_validate" => {
                let a = self.emit_expr(&args[0].1);
                let r8 = self.fresh_tmp();
                let r1 = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i8 @zelo_json_validate(ptr {})", r8, a);
                let _ = writeln!(self.body, "  {} = icmp ne i8 {}, 0", r1, r8);
                return r1;
            }
            "json_count_keys" => {
                let a = self.emit_expr(&args[0].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_json_count_keys(ptr {})", r, a);
                return r;
            }
            "json_get_str" => {
                let j = self.emit_expr(&args[0].1);
                let k = self.emit_expr(&args[1].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call ptr @zelo_json_get_str(ptr {}, ptr {})", r, j, k);
                return r;
            }
            "json_get_i64" => {
                let j = self.emit_expr(&args[0].1);
                let k = self.emit_expr(&args[1].1);
                let d = self.emit_expr(&args[2].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_json_get_i64(ptr {}, ptr {}, i64 {})", r, j, k, d);
                return r;
            }
            "json_escape" => {
                let s = self.emit_expr(&args[0].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call ptr @zelo_json_escape(ptr {})", r, s);
                return r;
            }
            "http_listen" => {
                let p = self.emit_expr(&args[0].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_http_listen(i64 {})", r, p);
                return r;
            }
            "http_local_port" => {
                let fd = self.emit_expr(&args[0].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_http_local_port(i64 {})", r, fd);
                return r;
            }
            "http_accept" => {
                let fd = self.emit_expr(&args[0].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_http_accept(i64 {})", r, fd);
                return r;
            }
            "http_req_method" => {
                let c = self.emit_expr(&args[0].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call ptr @zelo_http_req_method(i64 {})", r, c);
                return r;
            }
            "http_req_path" => {
                let c = self.emit_expr(&args[0].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call ptr @zelo_http_req_path(i64 {})", r, c);
                return r;
            }
            "http_req_body" => {
                let c = self.emit_expr(&args[0].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call ptr @zelo_http_req_body(i64 {})", r, c);
                return r;
            }
            "http_respond" => {
                let c = self.emit_expr(&args[0].1);
                let st = self.emit_expr(&args[1].1);
                let ct = self.emit_expr(&args[2].1);
                let bd = self.emit_expr(&args[3].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_http_respond(i64 {}, i64 {}, ptr {}, ptr {})", r, c, st, ct, bd);
                return r;
            }
            "http_sse_begin" => {
                let c = self.emit_expr(&args[0].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_http_sse_begin(i64 {})", r, c);
                return r;
            }
            "http_sse_send" => {
                let c = self.emit_expr(&args[0].1);
                let d = self.emit_expr(&args[1].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_http_sse_send(i64 {}, ptr {})", r, c, d);
                return r;
            }
            "http_sse_end" => {
                let c = self.emit_expr(&args[0].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_http_sse_end(i64 {})", r, c);
                return r;
            }
            "http_close" => {
                let fd = self.emit_expr(&args[0].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_http_close(i64 {})", r, fd);
                return r;
            }
            "http_post_local" => {
                let p = self.emit_expr(&args[0].1);
                let path = self.emit_expr(&args[1].1);
                let bd = self.emit_expr(&args[2].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call ptr @zelo_http_post_local(i64 {}, ptr {}, ptr {})", r, p, path, bd);
                return r;
            }
            "sort_bench" => {
                let a = self.emit_expr(&args[0].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_sort_bench(i64 {})", r, a);
                return r;
            }
            "gpu_sync" => {
                let _ = writeln!(self.body, "  call void @zelo_gpu_sync()");
                self.gpu_dirty = false;
                return "0".to_string();
            }
            "gpu_flash_attn_f16kv" | "gpu_flash_attn_f32kv" if args.len() == 13 => {
                let o_vec = self.emit_expr(&args[0].1);
                let o_off = self.emit_expr(&args[1].1);
                let q_vec = self.emit_expr(&args[2].1);
                let q_off = self.emit_expr(&args[3].1);
                let k_vec = self.emit_expr(&args[4].1);
                let v_vec = self.emit_expr(&args[5].1);
                let kv_layer_off = self.emit_expr(&args[6].1);
                let seq_len = self.emit_expr(&args[7].1);
                let kv_len = self.emit_expr(&args[8].1);
                let pos_off = self.emit_expr(&args[9].1);
                let n_heads = self.emit_expr(&args[10].1);
                let n_kv_heads = self.emit_expr(&args[11].1);
                let head_dim = self.emit_expr(&args[12].1);
                let o_len = self.fresh_tmp(); let o_ptr = self.fresh_tmp();
                let q_len = self.fresh_tmp(); let q_ptr = self.fresh_tmp();
                let k_len = self.fresh_tmp(); let k_ptr = self.fresh_tmp();
                let v_len = self.fresh_tmp(); let v_ptr = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 0", o_len, o_vec);
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 2", o_ptr, o_vec);
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 0", q_len, q_vec);
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 2", q_ptr, q_vec);
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 0", k_len, k_vec);
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 2", k_ptr, k_vec);
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 0", v_len, v_vec);
                let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 2", v_ptr, v_vec);
                let rt_fn = if callee == "gpu_flash_attn_f16kv" {
                    "@zelo_gpu_flash_attn_f16kv"
                } else {
                    "@zelo_gpu_flash_attn_f32kv"
                };
                let _ = writeln!(
                    self.body,
                    "  call void {}(ptr {}, i64 {}, i64 {}, ptr {}, i64 {}, i64 {}, ptr {}, i64 {}, ptr {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {})",
                    rt_fn, o_ptr, o_len, o_off, q_ptr, q_len, q_off, k_ptr, k_len, v_ptr, v_len,
                    kv_layer_off, seq_len, kv_len, pos_off, n_heads, n_kv_heads, head_dim
                );
                return "0".to_string();
            }
            "gpu_matmul_f32" | "gpu_matmul_f16" if args.len() == 6 => {
                let extract_vec = |this: &mut Self, e: &HirExpr| -> (String, String) {
                    if let HirExprKind::Var(n) = &e.kind {
                        let slot = this.locals[n].ptr.clone();
                        let lp = this.fresh_tmp();
                        let lv = this.fresh_tmp();
                        let _ = writeln!(this.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 0", lp, slot);
                        let _ = writeln!(this.body, "  {} = load i64, ptr {}", lv, lp);
                        (this.load_vec_data_ptr(n), lv)
                    } else {
                        ("null".to_string(), "0".to_string())
                    }
                };
                let (c_ptr, c_len) = extract_vec(self, &args[0].1);
                let (a_ptr, a_len) = extract_vec(self, &args[1].1);
                let (b_ptr, b_len) = extract_vec(self, &args[2].1);
                let m = self.emit_expr(&args[3].1);
                let n = self.emit_expr(&args[4].1);
                let k = self.emit_expr(&args[5].1);
                let rt_fn = if callee == "gpu_matmul_f16" {
                    "@zelo_gpu_matmul_f16"
                } else {
                    "@zelo_gpu_matmul_f32"
                };
                let _ = writeln!(
                    self.body,
                    "  call void {}(ptr {}, i64 {}, ptr {}, i64 {}, ptr {}, i64 {}, i64 {}, i64 {}, i64 {})",
                    rt_fn, c_ptr, c_len, a_ptr, a_len, b_ptr, b_len, m, n, k
                );
                self.gpu_dirty = true;
                return "0".to_string();
            }
            "gpu_matmul_f16_off" if args.len() == 9 => {
                let (c_ptr, c_len) = if let HirExprKind::Var(n) = &args[0].1.kind {
                    let slot = self.locals[n].ptr.clone();
                    let lp = self.fresh_tmp();
                    let lv = self.fresh_tmp();
                    let _ = writeln!(self.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 0", lp, slot);
                    let _ = writeln!(self.body, "  {} = load i64, ptr {}", lv, lp);
                    (self.load_vec_data_ptr(n), lv)
                } else {
                    ("null".to_string(), "0".to_string())
                };
                let c_off = self.emit_expr(&args[1].1);
                let (a_ptr, a_len) = if let HirExprKind::Var(n) = &args[2].1.kind {
                    let slot = self.locals[n].ptr.clone();
                    let lp = self.fresh_tmp();
                    let lv = self.fresh_tmp();
                    let _ = writeln!(self.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 0", lp, slot);
                    let _ = writeln!(self.body, "  {} = load i64, ptr {}", lv, lp);
                    (self.load_vec_data_ptr(n), lv)
                } else {
                    ("null".to_string(), "0".to_string())
                };
                let a_off = self.emit_expr(&args[3].1);
                let (b_ptr, b_len) = if let HirExprKind::Var(n) = &args[4].1.kind {
                    let slot = self.locals[n].ptr.clone();
                    let lp = self.fresh_tmp();
                    let lv = self.fresh_tmp();
                    let _ = writeln!(self.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 0", lp, slot);
                    let _ = writeln!(self.body, "  {} = load i64, ptr {}", lv, lp);
                    (self.load_vec_data_ptr(n), lv)
                } else {
                    ("null".to_string(), "0".to_string())
                };
                let b_off = self.emit_expr(&args[5].1);
                let m = self.emit_expr(&args[6].1);
                let n = self.emit_expr(&args[7].1);
                let k = self.emit_expr(&args[8].1);
                let _ = writeln!(
                    self.body,
                    "  call void @zelo_gpu_matmul_f16_off(ptr {}, i64 {}, i64 {}, ptr {}, i64 {}, i64 {}, ptr {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {})",
                    c_ptr, c_len, c_off, a_ptr, a_len, a_off, b_ptr, b_len, b_off, m, n, k
                );
                self.gpu_dirty = true;
                return "0".to_string();
            }
            "gpu_matmul_q8_off" | "gpu_matmul_q4_off" if args.len() == 11 => {
                let extract_vec = |this: &mut Self, e: &HirExpr| -> (String, String) {
                    if let HirExprKind::Var(n) = &e.kind {
                        let slot = this.locals[n].ptr.clone();
                        let lp = this.fresh_tmp();
                        let lv = this.fresh_tmp();
                        let _ = writeln!(this.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 0", lp, slot);
                        let _ = writeln!(this.body, "  {} = load i64, ptr {}", lv, lp);
                        (this.load_vec_data_ptr(n), lv)
                    } else {
                        ("null".to_string(), "0".to_string())
                    }
                };
                let (c_ptr, c_len) = extract_vec(self, &args[0].1);
                let c_off = self.emit_expr(&args[1].1);
                let (a_ptr, a_len) = extract_vec(self, &args[2].1);
                let a_off = self.emit_expr(&args[3].1);
                let (q_ptr, q_len) = extract_vec(self, &args[4].1);
                let q_off = self.emit_expr(&args[5].1);
                let (s_ptr, s_len) = extract_vec(self, &args[6].1);
                let s_off = self.emit_expr(&args[7].1);
                let m = self.emit_expr(&args[8].1);
                let n = self.emit_expr(&args[9].1);
                let k = self.emit_expr(&args[10].1);
                let rt_fn = if callee == "gpu_matmul_q4_off" {
                    "@zelo_gpu_matmul_q4_off"
                } else {
                    "@zelo_gpu_matmul_q8_off"
                };
                let _ = writeln!(
                    self.body,
                    "  call void {}(ptr {}, i64 {}, i64 {}, ptr {}, i64 {}, i64 {}, ptr {}, i64 {}, i64 {}, ptr {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {})",
                    rt_fn, c_ptr, c_len, c_off, a_ptr, a_len, a_off, q_ptr, q_len, q_off, s_ptr, s_len, s_off, m, n, k
                );
                self.gpu_dirty = true;
                return "0".to_string();
            }
            "gpu_matmul_gguf_off" if args.len() == 10 => {
                let extract_vec = |this: &mut Self, e: &HirExpr| -> (String, String) {
                    if let HirExprKind::Var(n) = &e.kind {
                        let slot = this.locals[n].ptr.clone();
                        let lp = this.fresh_tmp();
                        let lv = this.fresh_tmp();
                        let _ = writeln!(this.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 0", lp, slot);
                        let _ = writeln!(this.body, "  {} = load i64, ptr {}", lv, lp);
                        (this.load_vec_data_ptr(n), lv)
                    } else {
                        let vv = this.emit_expr(e);
                        let sl = this.alloca_entry("gguf_mm_vec", &e.ty);
                        let _ = writeln!(this.body, "  store %ZeloVec {}, ptr {}", vv, sl);
                        let lp = this.fresh_tmp();
                        let lv = this.fresh_tmp();
                        let dp = this.fresh_tmp();
                        let dv = this.fresh_tmp();
                        let _ = writeln!(this.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 0", lp, sl);
                        let _ = writeln!(this.body, "  {} = load i64, ptr {}", lv, lp);
                        let _ = writeln!(this.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 2", dp, sl);
                        let _ = writeln!(this.body, "  {} = load ptr, ptr {}", dv, dp);
                        (dv, lv)
                    }
                };
                let (c_ptr, c_len) = extract_vec(self, &args[0].1);
                let c_off = self.emit_expr(&args[1].1);
                let (a_ptr, a_len) = extract_vec(self, &args[2].1);
                let a_off = self.emit_expr(&args[3].1);
                let (w_ptr, w_len) = extract_vec(self, &args[4].1);
                let w_byte_off = self.emit_expr(&args[5].1);
                let ggml_type = self.emit_expr(&args[6].1);
                let m = self.emit_expr(&args[7].1);
                let n = self.emit_expr(&args[8].1);
                let k = self.emit_expr(&args[9].1);
                let _ = writeln!(
                    self.body,
                    "  call void @zelo_gpu_matmul_gguf_off(ptr {}, i64 {}, i64 {}, ptr {}, i64 {}, i64 {}, ptr {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {})",
                    c_ptr, c_len, c_off, a_ptr, a_len, a_off, w_ptr, w_len, w_byte_off, ggml_type, m, n, k
                );
                self.gpu_dirty = true;
                return "0".to_string();
            }
            "gpu_matmul_gguf_qkv_off" if args.len() == 16 => {
                let extract_vec = |this: &mut Self, e: &HirExpr| -> (String, String) {
                    if let HirExprKind::Var(n) = &e.kind {
                        let slot = this.locals[n].ptr.clone();
                        let lp = this.fresh_tmp();
                        let lv = this.fresh_tmp();
                        let _ = writeln!(this.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 0", lp, slot);
                        let _ = writeln!(this.body, "  {} = load i64, ptr {}", lv, lp);
                        (this.load_vec_data_ptr(n), lv)
                    } else {
                        let vv = this.emit_expr(e);
                        let sl = this.alloca_entry("gguf_qkv_vec", &e.ty);
                        let _ = writeln!(this.body, "  store %ZeloVec {}, ptr {}", vv, sl);
                        let lp = this.fresh_tmp();
                        let lv = this.fresh_tmp();
                        let dp = this.fresh_tmp();
                        let dv = this.fresh_tmp();
                        let _ = writeln!(this.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 0", lp, sl);
                        let _ = writeln!(this.body, "  {} = load i64, ptr {}", lv, lp);
                        let _ = writeln!(this.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 2", dp, sl);
                        let _ = writeln!(this.body, "  {} = load ptr, ptr {}", dv, dp);
                        (dv, lv)
                    }
                };
                let (c_ptr, c_len) = extract_vec(self, &args[0].1);
                let c_off = self.emit_expr(&args[1].1);
                let (a_ptr, a_len) = extract_vec(self, &args[2].1);
                let a_off = self.emit_expr(&args[3].1);
                let (w_ptr, w_len) = extract_vec(self, &args[4].1);
                let wq_off = self.emit_expr(&args[5].1);
                let tq = self.emit_expr(&args[6].1);
                let nq = self.emit_expr(&args[7].1);
                let wk_off = self.emit_expr(&args[8].1);
                let tk = self.emit_expr(&args[9].1);
                let nk = self.emit_expr(&args[10].1);
                let wv_off = self.emit_expr(&args[11].1);
                let tv = self.emit_expr(&args[12].1);
                let nv = self.emit_expr(&args[13].1);
                let m = self.emit_expr(&args[14].1);
                let k = self.emit_expr(&args[15].1);
                let _ = writeln!(
                    self.body,
                    "  call void @zelo_gpu_matmul_gguf_qkv_off(ptr {}, i64 {}, i64 {}, ptr {}, i64 {}, i64 {}, ptr {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {})",
                    c_ptr, c_len, c_off, a_ptr, a_len, a_off, w_ptr, w_len, wq_off, tq, nq, wk_off, tk, nk, wv_off, tv, nv, m, k
                );
                self.gpu_dirty = true;
                return "0".to_string();
            }
            "gpu_matmul_gguf_gu_off" if args.len() == 13 => {
                let extract_vec = |this: &mut Self, e: &HirExpr| -> (String, String) {
                    if let HirExprKind::Var(n) = &e.kind {
                        let slot = this.locals[n].ptr.clone();
                        let lp = this.fresh_tmp();
                        let lv = this.fresh_tmp();
                        let _ = writeln!(this.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 0", lp, slot);
                        let _ = writeln!(this.body, "  {} = load i64, ptr {}", lv, lp);
                        (this.load_vec_data_ptr(n), lv)
                    } else {
                        let vv = this.emit_expr(e);
                        let sl = this.alloca_entry("gguf_gu_vec", &e.ty);
                        let _ = writeln!(this.body, "  store %ZeloVec {}, ptr {}", vv, sl);
                        let lp = this.fresh_tmp();
                        let lv = this.fresh_tmp();
                        let dp = this.fresh_tmp();
                        let dv = this.fresh_tmp();
                        let _ = writeln!(this.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 0", lp, sl);
                        let _ = writeln!(this.body, "  {} = load i64, ptr {}", lv, lp);
                        let _ = writeln!(this.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 2", dp, sl);
                        let _ = writeln!(this.body, "  {} = load ptr, ptr {}", dv, dp);
                        (dv, lv)
                    }
                };
                let (c_ptr, c_len) = extract_vec(self, &args[0].1);
                let c_off = self.emit_expr(&args[1].1);
                let (a_ptr, a_len) = extract_vec(self, &args[2].1);
                let a_off = self.emit_expr(&args[3].1);
                let (w_ptr, w_len) = extract_vec(self, &args[4].1);
                let wg_off = self.emit_expr(&args[5].1);
                let tg = self.emit_expr(&args[6].1);
                let ng = self.emit_expr(&args[7].1);
                let wu_off = self.emit_expr(&args[8].1);
                let tu = self.emit_expr(&args[9].1);
                let nu = self.emit_expr(&args[10].1);
                let m = self.emit_expr(&args[11].1);
                let k = self.emit_expr(&args[12].1);
                let _ = writeln!(
                    self.body,
                    "  call void @zelo_gpu_matmul_gguf_gu_off(ptr {}, i64 {}, i64 {}, ptr {}, i64 {}, i64 {}, ptr {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {})",
                    c_ptr, c_len, c_off, a_ptr, a_len, a_off, w_ptr, w_len, wg_off, tg, ng, wu_off, tu, nu, m, k
                );
                self.gpu_dirty = true;
                return "0".to_string();
            }
            "gpu_rms_norm_f16" if args.len() == 9 => {
                let extract_vec = |this: &mut Self, e: &HirExpr| -> (String, String) {
                    if let HirExprKind::Var(n) = &e.kind {
                        let slot = this.locals[n].ptr.clone();
                        let lp = this.fresh_tmp();
                        let lv = this.fresh_tmp();
                        let _ = writeln!(this.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 0", lp, slot);
                        let _ = writeln!(this.body, "  {} = load i64, ptr {}", lv, lp);
                        (this.load_vec_data_ptr(n), lv)
                    } else {
                        let vv = this.emit_expr(e);
                        let sl = this.alloca_entry("gpu_rms_vec", &e.ty);
                        let _ = writeln!(this.body, "  store %ZeloVec {}, ptr {}", vv, sl);
                        let lp = this.fresh_tmp();
                        let lv = this.fresh_tmp();
                        let dp = this.fresh_tmp();
                        let dv = this.fresh_tmp();
                        let _ = writeln!(this.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 0", lp, sl);
                        let _ = writeln!(this.body, "  {} = load i64, ptr {}", lv, lp);
                        let _ = writeln!(this.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 2", dp, sl);
                        let _ = writeln!(this.body, "  {} = load ptr, ptr {}", dv, dp);
                        (dv, lv)
                    }
                };
                let (dst_ptr, dst_len) = extract_vec(self, &args[0].1);
                let dst_row_off = self.emit_expr(&args[1].1);
                let (src_ptr, src_len) = extract_vec(self, &args[2].1);
                let src_row_off = self.emit_expr(&args[3].1);
                let (gamma_ptr, gamma_len) = extract_vec(self, &args[4].1);
                let gamma_off = self.emit_expr(&args[5].1);
                let rows = self.emit_expr(&args[6].1);
                let d_model = self.emit_expr(&args[7].1);
                let rms_eps = self.emit_expr(&args[8].1);
                let _ = writeln!(
                    self.body,
                    "  call void @zelo_gpu_rms_norm_f16(ptr {}, i64 {}, i64 {}, ptr {}, i64 {}, i64 {}, ptr {}, i64 {}, i64 {}, i64 {}, i64 {}, float {})",
                    dst_ptr, dst_len, dst_row_off, src_ptr, src_len, src_row_off, gamma_ptr, gamma_len, gamma_off, rows, d_model, rms_eps
                );
                self.gpu_dirty = true;
                return "0".to_string();
            }
            "gpu_residual_rms_norm_f16" if args.len() == 8 => {
                let extract_vec = |this: &mut Self, e: &HirExpr| -> (String, String) {
                    if let HirExprKind::Var(n) = &e.kind {
                        let slot = this.locals[n].ptr.clone();
                        let lp = this.fresh_tmp();
                        let lv = this.fresh_tmp();
                        let _ = writeln!(this.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 0", lp, slot);
                        let _ = writeln!(this.body, "  {} = load i64, ptr {}", lv, lp);
                        (this.load_vec_data_ptr(n), lv)
                    } else {
                        let vv = this.emit_expr(e);
                        let sl = this.alloca_entry("gpu_rrms_vec", &e.ty);
                        let _ = writeln!(this.body, "  store %ZeloVec {}, ptr {}", vv, sl);
                        let lp = this.fresh_tmp();
                        let lv = this.fresh_tmp();
                        let dp = this.fresh_tmp();
                        let dv = this.fresh_tmp();
                        let _ = writeln!(this.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 0", lp, sl);
                        let _ = writeln!(this.body, "  {} = load i64, ptr {}", lv, lp);
                        let _ = writeln!(this.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 2", dp, sl);
                        let _ = writeln!(this.body, "  {} = load ptr, ptr {}", dv, dp);
                        (dv, lv)
                    }
                };
                let (dst_ptr, dst_len) = extract_vec(self, &args[0].1);
                let (x_ptr, x_len) = extract_vec(self, &args[1].1);
                let (delta_ptr, delta_len) = extract_vec(self, &args[2].1);
                let (gamma_ptr, gamma_len) = extract_vec(self, &args[3].1);
                let gamma_off = self.emit_expr(&args[4].1);
                let rows = self.emit_expr(&args[5].1);
                let d_model = self.emit_expr(&args[6].1);
                let rms_eps = self.emit_expr(&args[7].1);
                let _ = writeln!(
                    self.body,
                    "  call void @zelo_gpu_residual_rms_norm_f16(ptr {}, i64 {}, ptr {}, i64 {}, ptr {}, i64 {}, ptr {}, i64 {}, i64 {}, i64 {}, i64 {}, float {})",
                    dst_ptr, dst_len, x_ptr, x_len, delta_ptr, delta_len, gamma_ptr, gamma_len, gamma_off, rows, d_model, rms_eps
                );
                self.gpu_dirty = true;
                return "0".to_string();
            }
            "gpu_qkv_rope_cache_f16" if args.len() == 18 => {
                let extract_vec = |this: &mut Self, e: &HirExpr| -> (String, String) {
                    if let HirExprKind::Var(n) = &e.kind {
                        let slot = this.locals[n].ptr.clone();
                        let lp = this.fresh_tmp();
                        let lv = this.fresh_tmp();
                        let _ = writeln!(this.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 0", lp, slot);
                        let _ = writeln!(this.body, "  {} = load i64, ptr {}", lv, lp);
                        (this.load_vec_data_ptr(n), lv)
                    } else {
                        let vv = this.emit_expr(e);
                        let sl = this.alloca_entry("gpu_qkv_vec", &e.ty);
                        let _ = writeln!(this.body, "  store %ZeloVec {}, ptr {}", vv, sl);
                        let lp = this.fresh_tmp();
                        let lv = this.fresh_tmp();
                        let dp = this.fresh_tmp();
                        let dv = this.fresh_tmp();
                        let _ = writeln!(this.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 0", lp, sl);
                        let _ = writeln!(this.body, "  {} = load i64, ptr {}", lv, lp);
                        let _ = writeln!(this.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 2", dp, sl);
                        let _ = writeln!(this.body, "  {} = load ptr, ptr {}", dv, dp);
                        (dv, lv)
                    }
                };
                let (q_out_ptr, q_out_len) = extract_vec(self, &args[0].1);
                let (k_ptr, k_len) = extract_vec(self, &args[1].1);
                let (v_ptr, v_len) = extract_vec(self, &args[2].1);
                let (qkv_ptr, qkv_len) = extract_vec(self, &args[3].1);
                let (bq_ptr, bq_len) = extract_vec(self, &args[4].1);
                let (bk_ptr, bk_len) = extract_vec(self, &args[5].1);
                let (bv_ptr, bv_len) = extract_vec(self, &args[6].1);
                let (cos_ptr, cos_len) = extract_vec(self, &args[7].1);
                let (sin_ptr, sin_len) = extract_vec(self, &args[8].1);
                let layer = self.emit_expr(&args[9].1);
                let has_bias = self.emit_expr(&args[10].1);
                let layer_base = self.emit_expr(&args[11].1);
                let pos_offset = self.emit_expr(&args[12].1);
                let seq_len = self.emit_expr(&args[13].1);
                let d_model = self.emit_expr(&args[14].1);
                let kv_dim = self.emit_expr(&args[15].1);
                let head_dim = self.emit_expr(&args[16].1);
                let rope_neox = self.emit_expr(&args[17].1);
                let _ = writeln!(
                    self.body,
                    "  call void @zelo_gpu_qkv_rope_cache_f16(ptr {}, i64 {}, ptr {}, i64 {}, ptr {}, i64 {}, ptr {}, i64 {}, ptr {}, i64 {}, ptr {}, i64 {}, ptr {}, i64 {}, ptr {}, i64 {}, ptr {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {})",
                    q_out_ptr, q_out_len, k_ptr, k_len, v_ptr, v_len,
                    qkv_ptr, qkv_len, bq_ptr, bq_len, bk_ptr, bk_len,
                    bv_ptr, bv_len, cos_ptr, cos_len, sin_ptr, sin_len,
                    layer, has_bias, layer_base, pos_offset, seq_len, d_model, kv_dim, head_dim, rope_neox
                );
                self.gpu_dirty = true;
                return "0".to_string();
            }
            "gpu_swiglu_f16" if args.len() == 4 => {
                let extract_vec = |this: &mut Self, e: &HirExpr| -> (String, String) {
                    if let HirExprKind::Var(n) = &e.kind {
                        let slot = this.locals[n].ptr.clone();
                        let lp = this.fresh_tmp();
                        let lv = this.fresh_tmp();
                        let _ = writeln!(this.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 0", lp, slot);
                        let _ = writeln!(this.body, "  {} = load i64, ptr {}", lv, lp);
                        (this.load_vec_data_ptr(n), lv)
                    } else {
                        let vv = this.emit_expr(e);
                        let sl = this.alloca_entry("gpu_swiglu_vec", &e.ty);
                        let _ = writeln!(this.body, "  store %ZeloVec {}, ptr {}", vv, sl);
                        let lp = this.fresh_tmp();
                        let lv = this.fresh_tmp();
                        let dp = this.fresh_tmp();
                        let dv = this.fresh_tmp();
                        let _ = writeln!(this.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 0", lp, sl);
                        let _ = writeln!(this.body, "  {} = load i64, ptr {}", lv, lp);
                        let _ = writeln!(this.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 2", dp, sl);
                        let _ = writeln!(this.body, "  {} = load ptr, ptr {}", dv, dp);
                        (dv, lv)
                    }
                };
                let (dst_ptr, dst_len) = extract_vec(self, &args[0].1);
                let (gu_ptr, gu_len) = extract_vec(self, &args[1].1);
                let rows = self.emit_expr(&args[2].1);
                let d_ff = self.emit_expr(&args[3].1);
                let _ = writeln!(
                    self.body,
                    "  call void @zelo_gpu_swiglu_f16(ptr {}, i64 {}, ptr {}, i64 {}, i64 {}, i64 {})",
                    dst_ptr, dst_len, gu_ptr, gu_len, rows, d_ff
                );
                self.gpu_dirty = true;
                return "0".to_string();
            }
            "gpu_embed_one_f16" if args.len() == 4 => {
                let extract_vec = |this: &mut Self, e: &HirExpr| -> (String, String) {
                    if let HirExprKind::Var(n) = &e.kind {
                        let slot = this.locals[n].ptr.clone();
                        let lp = this.fresh_tmp();
                        let lv = this.fresh_tmp();
                        let _ = writeln!(this.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 0", lp, slot);
                        let _ = writeln!(this.body, "  {} = load i64, ptr {}", lv, lp);
                        (this.load_vec_data_ptr(n), lv)
                    } else {
                        let vv = this.emit_expr(e);
                        let sl = this.alloca_entry("gpu_emb1_vec", &e.ty);
                        let _ = writeln!(this.body, "  store %ZeloVec {}, ptr {}", vv, sl);
                        let lp = this.fresh_tmp();
                        let lv = this.fresh_tmp();
                        let dp = this.fresh_tmp();
                        let dv = this.fresh_tmp();
                        let _ = writeln!(this.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 0", lp, sl);
                        let _ = writeln!(this.body, "  {} = load i64, ptr {}", lv, lp);
                        let _ = writeln!(this.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 2", dp, sl);
                        let _ = writeln!(this.body, "  {} = load ptr, ptr {}", dv, dp);
                        (dv, lv)
                    }
                };
                let (dst_ptr, dst_len) = extract_vec(self, &args[0].1);
                let (emb_ptr, emb_len) = extract_vec(self, &args[1].1);
                let tid = self.emit_expr(&args[2].1);
                let d_model = self.emit_expr(&args[3].1);
                let _ = writeln!(
                    self.body,
                    "  call void @zelo_gpu_embed_one_f16(ptr {}, i64 {}, ptr {}, i64 {}, i64 {}, i64 {})",
                    dst_ptr, dst_len, emb_ptr, emb_len, tid, d_model
                );
                self.gpu_dirty = true;
                return "0".to_string();
            }
            "gpu_argmax_f32" if args.len() == 3 => {
                let extract_vec = |this: &mut Self, e: &HirExpr| -> (String, String) {
                    if let HirExprKind::Var(n) = &e.kind {
                        let slot = this.locals[n].ptr.clone();
                        let lp = this.fresh_tmp();
                        let lv = this.fresh_tmp();
                        let _ = writeln!(this.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 0", lp, slot);
                        let _ = writeln!(this.body, "  {} = load i64, ptr {}", lv, lp);
                        (this.load_vec_data_ptr(n), lv)
                    } else {
                        let vv = this.emit_expr(e);
                        let sl = this.alloca_entry("gpu_argm_vec", &e.ty);
                        let _ = writeln!(this.body, "  store %ZeloVec {}, ptr {}", vv, sl);
                        let lp = this.fresh_tmp();
                        let lv = this.fresh_tmp();
                        let dp = this.fresh_tmp();
                        let dv = this.fresh_tmp();
                        let _ = writeln!(this.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 0", lp, sl);
                        let _ = writeln!(this.body, "  {} = load i64, ptr {}", lv, lp);
                        let _ = writeln!(this.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 2", dp, sl);
                        let _ = writeln!(this.body, "  {} = load ptr, ptr {}", dv, dp);
                        (dv, lv)
                    }
                };
                let (out_ptr, out_len) = extract_vec(self, &args[0].1);
                let (logits_ptr, logits_len) = extract_vec(self, &args[1].1);
                let n = self.emit_expr(&args[2].1);
                let _ = writeln!(
                    self.body,
                    "  call void @zelo_gpu_argmax_f32(ptr {}, i64 {}, ptr {}, i64 {}, i64 {})",
                    out_ptr, out_len, logits_ptr, logits_len, n
                );
                self.gpu_dirty = true;
                return "0".to_string();
            }
            "sha256_bench" => {
                let a = self.emit_expr(&args[0].1);
                let b = self.emit_expr(&args[1].1);
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = call i64 @zelo_sha256_bench(i64 {}, i64 {})", r, a, b);
                return r;
            }
            _ => {}
        }

        if let Some(ffi_res) = crate::ffi_gen::try_emit_ffi_or_ptr_call(self, callee, args, ret_ty) {
            return ffi_res;
        }

        // User function call
        let target_params: Vec<(bool, ParamMode)> = self
            .mctx
            .fn_map
            .get(callee)
            .map(|f| f.params.iter().map(|p| (is_by_ref_param(p), p.mode)).collect())
            .unwrap_or_default();

        let mut arg_strs = Vec::new();
        let mut temp_rval_drops: Vec<(String, Ty)> = Vec::new();
        for (idx, (call_mode, a)) in args.iter().enumerate() {
            let (pass_ref, decl_mode) =
                target_params.get(idx).copied().unwrap_or((false, *call_mode));
            let is_take =
                matches!(call_mode, ParamMode::Take) || matches!(decl_mode, ParamMode::Take);
            let is_mut =
                matches!(call_mode, ParamMode::Mut) || matches!(decl_mode, ParamMode::Mut);
            if pass_ref {
                if !is_take {
                    if let HirExprKind::Var(n) = &a.kind {
                        arg_strs.push(format!("ptr {}", self.locals[n].ptr));
                        continue;
                    }
                    if is_mut && is_place_expr(a) {
                        if let Some(p) = self.resolve_place_expr_ptr(a) {
                            arg_strs.push(format!("ptr {}", p));
                            continue;
                        }
                    }
                }
                let v = if !self.is_in_outlined_kernel() && self.needs_drop(&a.ty) {
                    if is_take {
                        self.emit_owned_value_mode(a, true)
                    } else {
                        self.emit_temp_rvalue_for_cleanup(a)
                    }
                } else {
                    self.emit_expr(a)
                };
                let ltty = llvm_ty(&a.ty);
                let tmp_slot = self.alloca_entry("arg_ref", &a.ty);
                let _ = writeln!(self.body, "  store {} {}, ptr {}", ltty, v, tmp_slot);
                if !is_take && !self.is_in_outlined_kernel() && self.needs_drop(&a.ty) {
                    temp_rval_drops.push((tmp_slot.clone(), a.ty.clone()));
                }
                arg_strs.push(format!("ptr {}", tmp_slot));
                continue;
            }
            let v = if !self.is_in_outlined_kernel() && self.needs_drop(&a.ty) {
                if is_take {
                    self.emit_owned_value_mode(a, true)
                } else if !is_place_expr(a) {
                    let rv = self.emit_temp_rvalue_for_cleanup(a);
                    let tmp_slot = self.alloca_entry("arg_tmp", &a.ty);
                    let _ = writeln!(self.body, "  store {} {}, ptr {}", llvm_ty(&a.ty), rv, tmp_slot);
                    temp_rval_drops.push((tmp_slot, a.ty.clone()));
                    rv
                } else {
                    self.emit_expr(a)
                }
            } else {
                self.emit_expr(a)
            };
            arg_strs.push(format!("{} {}", llvm_ty(&a.ty), v));
        }

        let llvm_callee = if callee == "main" {
            "zl_main".to_string()
        } else {
            format!("zl_{}", callee)
        };
        let cc = if self.mctx.tail_fns.contains(callee) && callee != "main" {
            "fastcc "
        } else {
            ""
        };
        if *ret_ty == Ty::Void {
            let _ = writeln!(self.body, "  call {}void @{}({})", cc, llvm_callee, arg_strs.join(", "));
            for (ts, tty) in temp_rval_drops.iter().rev() {
                self.emit_single_drop(ts, tty);
            }
            if self.mctx.uses_gpu {
                self.gpu_dirty = true;
            }
            "0".to_string()
        } else {
            let r = self.fresh_tmp();
            let _ = writeln!(
                self.body,
                "  {} = call {}{} @{}({})",
                r,
                cc,
                llvm_ty(ret_ty),
                llvm_callee,
                arg_strs.join(", ")
            );
            for (ts, tty) in temp_rval_drops.iter().rev() {
                self.emit_single_drop(ts, tty);
            }
            if self.mctx.uses_gpu {
                self.gpu_dirty = true;
            }
            r
        }
    }
    fn pack_val_to_i64(&mut self, val: &str, ty: &Ty) -> String {
        match ty {
            Ty::I64 | Ty::U64 => val.to_string(),
            Ty::F64 => {
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = bitcast double {} to i64", r, val);
                r
            }
            Ty::F32 => {
                let b = self.fresh_tmp();
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = bitcast float {} to i32", b, val);
                let _ = writeln!(self.body, "  {} = zext i32 {} to i64", r, b);
                r
            }
            Ty::F16 => {
                let b = self.fresh_tmp();
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = bitcast half {} to i16", b, val);
                let _ = writeln!(self.body, "  {} = zext i16 {} to i64", r, b);
                r
            }
            Ty::Bool => {
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = zext i1 {} to i64", r, val);
                r
            }
            Ty::U8 => {
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = zext i8 {} to i64", r, val);
                r
            }
            Ty::I32 | Ty::U32 => {
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = sext i32 {} to i64", r, val);
                r
            }
            Ty::Str | Ty::Ptr { .. } | Ty::Ref { .. } | Ty::Map(_, _) => {
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = ptrtoint ptr {} to i64", r, val);
                r
            }
            _ => "0".to_string(),
        }
    }

    fn unpack_i64_to_ty(&mut self, raw: &str, ty: &Ty) -> String {
        match ty {
            Ty::I64 | Ty::U64 => raw.to_string(),
            Ty::F64 => {
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = bitcast i64 {} to double", r, raw);
                r
            }
            Ty::F32 => {
                let t = self.fresh_tmp();
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = trunc i64 {} to i32", t, raw);
                let _ = writeln!(self.body, "  {} = bitcast i32 {} to float", r, t);
                r
            }
            Ty::F16 => {
                let t = self.fresh_tmp();
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = trunc i64 {} to i16", t, raw);
                let _ = writeln!(self.body, "  {} = bitcast i16 {} to half", r, t);
                r
            }
            Ty::Bool => {
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = trunc i64 {} to i1", r, raw);
                r
            }
            Ty::U8 => {
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = trunc i64 {} to i8", r, raw);
                r
            }
            Ty::I32 | Ty::U32 => {
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = trunc i64 {} to i32", r, raw);
                r
            }
            Ty::Str | Ty::Ptr { .. } | Ty::Ref { .. } | Ty::Map(_, _) => {
                let r = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = inttoptr i64 {} to ptr", r, raw);
                r
            }
            _ => zero_literal(ty),
        }
    }
}

#[derive(Default)]
struct ParCaptures {
    table_cols: BTreeSet<(String, String, usize)>,
    vecs: BTreeSet<String>,
    scalars: BTreeSet<(String, Ty)>,
}

fn scan_block_captures(
    blk: &HirBlock,
    outer_locals: &HashMap<String, LocalSlot>,
    inner_defs: &mut BTreeSet<String>,
    cap: &mut ParCaptures,
) {
    for stmt in &blk.stmts {
        match stmt {
            HirStmt::Let { name, value, .. } => {
                scan_expr_captures(value, outer_locals, inner_defs, cap);
                inner_defs.insert(name.clone());
            }
            HirStmt::Assign { target, value, .. } => {
                scan_lvalue_captures(target, outer_locals, inner_defs, cap);
                scan_expr_captures(value, outer_locals, inner_defs, cap);
            }
            HirStmt::If { cond, then_block, else_block, .. } => {
                scan_expr_captures(cond, outer_locals, inner_defs, cap);
                scan_block_captures(then_block, outer_locals, inner_defs, cap);
                if let Some(eb) = else_block {
                    scan_block_captures(eb, outer_locals, inner_defs, cap);
                }
            }
            HirStmt::While { cond, body, .. } => {
                scan_expr_captures(cond, outer_locals, inner_defs, cap);
                scan_block_captures(body, outer_locals, inner_defs, cap);
            }
            HirStmt::ForRange { var, start, end, body, .. } => {
                scan_expr_captures(start, outer_locals, inner_defs, cap);
                scan_expr_captures(end, outer_locals, inner_defs, cap);
                inner_defs.insert(var.clone());
                scan_block_captures(body, outer_locals, inner_defs, cap);
            }
            HirStmt::GpuFor2D { row_var, col_var, r_start, r_end, c_start, c_end, body, .. } => {
                scan_expr_captures(r_start, outer_locals, inner_defs, cap);
                scan_expr_captures(r_end, outer_locals, inner_defs, cap);
                scan_expr_captures(c_start, outer_locals, inner_defs, cap);
                scan_expr_captures(c_end, outer_locals, inner_defs, cap);
                inner_defs.insert(row_var.clone());
                inner_defs.insert(col_var.clone());
                scan_block_captures(body, outer_locals, inner_defs, cap);
            }
            HirStmt::SharedTile { name, .. } => {
                inner_defs.insert(name.clone());
            }
            HirStmt::Return { value, .. } => {
                if let Some(v) = value {
                    scan_expr_captures(v, outer_locals, inner_defs, cap);
                }
            }
            HirStmt::Assert { cond, .. } | HirStmt::Expr(cond) => {
                scan_expr_captures(cond, outer_locals, inner_defs, cap);
            }
            _ => {}
        }
    }
    if let Some(t) = &blk.tail_expr {
        scan_expr_captures(t, outer_locals, inner_defs, cap);
    }
}

fn scan_lvalue_captures(
    lv: &HirLValue,
    outer_locals: &HashMap<String, LocalSlot>,
    inner_defs: &mut BTreeSet<String>,
    cap: &mut ParCaptures,
) {
    match lv {
        HirLValue::TableColIndex { table_var, table_name, col_idx, index, .. } => {
            cap.table_cols.insert((table_var.clone(), table_name.clone(), *col_idx));
            scan_expr_captures(index, outer_locals, inner_defs, cap);
        }
        HirLValue::VecIndex { base, index, .. } => {
            if let HirLValue::Var { name, .. } = base.as_ref() {
                if outer_locals.contains_key(name) {
                    cap.vecs.insert(name.clone());
                }
            }
            scan_expr_captures(index, outer_locals, inner_defs, cap);
        }
        HirLValue::SharedIndex { row, col, .. } => {
            scan_expr_captures(row, outer_locals, inner_defs, cap);
            if let Some(c) = col {
                scan_expr_captures(c, outer_locals, inner_defs, cap);
            }
        }
        _ => {}
    }
}

fn scan_expr_captures(
    expr: &HirExpr,
    outer_locals: &HashMap<String, LocalSlot>,
    inner_defs: &mut BTreeSet<String>,
    cap: &mut ParCaptures,
) {
    match &expr.kind {
        HirExprKind::Var(n) => {
            if !inner_defs.contains(n) {
                if let Some(slot) = outer_locals.get(n) {
                    if slot.ty.is_scalar() {
                        cap.scalars.insert((n.clone(), slot.ty.clone()));
                    }
                }
            }
        }
        HirExprKind::Binary { lhs, rhs, .. } => {
            scan_expr_captures(lhs, outer_locals, inner_defs, cap);
            scan_expr_captures(rhs, outer_locals, inner_defs, cap);
        }
        HirExprKind::Unary { operand, .. } | HirExprKind::Cast { expr: operand, .. } => {
            scan_expr_captures(operand, outer_locals, inner_defs, cap);
        }
        HirExprKind::Call { args, .. } => {
            for (_, a) in args {
                scan_expr_captures(a, outer_locals, inner_defs, cap);
            }
        }
        HirExprKind::TableColIndex { table, table_name, col_idx, index, .. } => {
            if let HirExprKind::Var(tvar) = &table.kind {
                cap.table_cols.insert((tvar.clone(), table_name.clone(), *col_idx));
            }
            scan_expr_captures(index, outer_locals, inner_defs, cap);
        }
        HirExprKind::VecIndex { vec, index } => {
            if let HirExprKind::Var(vvar) = &vec.kind {
                if outer_locals.contains_key(vvar) {
                    cap.vecs.insert(vvar.clone());
                }
            }
            scan_expr_captures(index, outer_locals, inner_defs, cap);
        }
        HirExprKind::SharedIndex { row, col, .. } => {
            scan_expr_captures(row, outer_locals, inner_defs, cap);
            if let Some(c) = col {
                scan_expr_captures(c, outer_locals, inner_defs, cap);
            }
        }
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            scan_expr_captures(cond, outer_locals, inner_defs, cap);
            scan_block_captures(then_block, outer_locals, inner_defs, cap);
            scan_block_captures(else_block, outer_locals, inner_defs, cap);
        }
        _ => {}
    }
}

fn lvalue_ty(lv: &HirLValue) -> Option<Ty> {
    match lv {
        HirLValue::Var { ty, .. } | HirLValue::Field { ty, .. } => Some(ty.clone()),
        HirLValue::VecIndex { elem_ty, .. }
        | HirLValue::TableColIndex { elem_ty, .. }
        | HirLValue::SharedIndex { elem_ty, .. } => Some(elem_ty.clone()),
    }
}

pub(crate) fn is_place_expr(expr: &HirExpr) -> bool {
    match &expr.kind {
        HirExprKind::Var(_) => true,
        HirExprKind::Field { base, .. } => is_place_expr(base),
        HirExprKind::VecIndex { vec, .. } => is_place_expr(vec),
        _ => false,
    }
}

fn expr_root_var(expr: &HirExpr) -> Option<&str> {
    match &expr.kind {
        HirExprKind::Var(n) => Some(n.as_str()),
        HirExprKind::Field { base, .. }
        | HirExprKind::VecIndex { vec: base, .. }
        | HirExprKind::VecSlice { base, .. } => expr_root_var(base),
        _ => None,
    }
}

fn extract_field_chain(expr: &HirExpr) -> Option<(String, Span, Vec<(String, usize)>)> {
    let mut steps = Vec::new();
    let mut cur = expr;
    while let HirExprKind::Field { base, field_idx, .. } = &cur.kind {
        let Ty::Struct(sname) = &base.ty else {
            return None;
        };
        steps.push((sname.clone(), *field_idx));
        cur = base;
    }
    if let HirExprKind::Var(root) = &cur.kind {
        if !steps.is_empty() {
            steps.reverse();
            return Some((root.clone(), cur.span, steps));
        }
    }
    None
}

fn is_by_ref_param(p: &HirParam) -> bool {
    matches!(p.mode, ParamMode::Mut | ParamMode::Ref)
        || matches!(p.ty, Ty::Table(_) | Ty::Vec(_) | Ty::Slice(_))
}

/// Conservatively returns `true` only when `var`'s `Vec` header (`len`/`cap`/`data`)
/// cannot be modified or moved anywhere inside `body`. Element stores `v[i] = x` are allowed.
fn vec_param_is_header_invariant(body: &HirBlock, var: &str) -> bool {
    vec_block_is_header_invariant(body, var)
}

fn vec_block_is_header_invariant(blk: &HirBlock, var: &str) -> bool {
    for s in &blk.stmts {
        if !vec_stmt_is_header_invariant(s, var) {
            return false;
        }
    }
    if let Some(ref e) = blk.tail_expr {
        if matches!(&e.kind, HirExprKind::Var(n) if n == var) {
            return false;
        }
        if !vec_expr_is_header_invariant(e, var) {
            return false;
        }
    }
    true
}

fn vec_stmt_is_header_invariant(stmt: &HirStmt, var: &str) -> bool {
    match stmt {
        HirStmt::Let { value, .. } => {
            if matches!(&value.kind, HirExprKind::Var(n) if n == var) {
                return false;
            }
            vec_expr_is_header_invariant(value, var)
        }
        HirStmt::Assign { target, value, .. } => {
            match target {
                HirLValue::Var { name, .. } if name == var => return false,
                HirLValue::VecIndex { index, .. } => {
                    if !vec_expr_is_header_invariant(index, var) {
                        return false;
                    }
                }
                HirLValue::Field { base, .. } => {
                    if lvalue_root_name(base) == Some(var) {
                        return false;
                    }
                }
                HirLValue::TableColIndex { index, .. } => {
                    if !vec_expr_is_header_invariant(index, var) {
                        return false;
                    }
                }
                HirLValue::SharedIndex { row, col, .. } => {
                    if !vec_expr_is_header_invariant(row, var)
                        || col.as_ref().is_some_and(|c| !vec_expr_is_header_invariant(c, var))
                    {
                        return false;
                    }
                }
                _ => {}
            }
            if matches!(&value.kind, HirExprKind::Var(n) if n == var) {
                return false;
            }
            vec_expr_is_header_invariant(value, var)
        }
        HirStmt::Expr(e) => vec_expr_is_header_invariant(e, var),
        HirStmt::Return { value: Some(v), .. } => {
            if matches!(&v.kind, HirExprKind::Var(n) if n == var) {
                return false;
            }
            vec_expr_is_header_invariant(v, var)
        }
        HirStmt::Return { value: None, .. } | HirStmt::Break(_) | HirStmt::Continue(_) => true,
        HirStmt::Become { args, .. } => {
            for (mode, a) in args {
                if matches!(mode, ParamMode::Mut | ParamMode::Take)
                    && matches!(&a.kind, HirExprKind::Var(n) if n == var)
                {
                    return false;
                }
                if matches!(&a.kind, HirExprKind::Var(n) if n == var) {
                    continue;
                }
                if !vec_expr_is_header_invariant(a, var) {
                    return false;
                }
            }
            true
        }
        HirStmt::If {
            cond,
            then_block,
            else_block,
            ..
        } => {
            vec_expr_is_header_invariant(cond, var)
                && vec_block_is_header_invariant(then_block, var)
                && else_block
                    .as_ref()
                    .is_none_or(|eb| vec_block_is_header_invariant(eb, var))
        }
        HirStmt::ForRange {
            start, end, body, ..
        } => {
            vec_expr_is_header_invariant(start, var)
                && vec_expr_is_header_invariant(end, var)
                && vec_block_is_header_invariant(body, var)
        }
        HirStmt::While { cond, body, .. } => {
            vec_expr_is_header_invariant(cond, var) && vec_block_is_header_invariant(body, var)
        }
        HirStmt::GpuFor2D {
            r_start,
            r_end,
            c_start,
            c_end,
            body,
            ..
        } => {
            vec_expr_is_header_invariant(r_start, var)
                && vec_expr_is_header_invariant(r_end, var)
                && vec_expr_is_header_invariant(c_start, var)
                && vec_expr_is_header_invariant(c_end, var)
                && vec_block_is_header_invariant(body, var)
        }
        HirStmt::SharedTile { .. } => true,
        HirStmt::Assert { cond, .. } => vec_expr_is_header_invariant(cond, var),
    }
}

fn vec_expr_is_header_invariant(e: &HirExpr, var: &str) -> bool {
    match &e.kind {
        HirExprKind::VecPush { vec, value } => {
            if matches!(&vec.kind, HirExprKind::Var(n) if n == var) {
                return false;
            }
            vec_expr_is_header_invariant(vec, var) && vec_expr_is_header_invariant(value, var)
        }
        HirExprKind::VecLen { vec } => {
            matches!(&vec.kind, HirExprKind::Var(n) if n == var)
                || vec_expr_is_header_invariant(vec, var)
        }
        HirExprKind::Call { args, .. } => {
            for (mode, a) in args {
                if matches!(mode, ParamMode::Mut | ParamMode::Take)
                    && matches!(&a.kind, HirExprKind::Var(n) if n == var)
                {
                    return false;
                }
                if matches!(&a.kind, HirExprKind::Var(n) if n == var) {
                    continue;
                }
                if !vec_expr_is_header_invariant(a, var) {
                    return false;
                }
            }
            true
        }
        HirExprKind::VecIndex { vec, index } => {
            let base_ok = matches!(&vec.kind, HirExprKind::Var(n) if n == var)
                || vec_expr_is_header_invariant(vec, var);
            base_ok && vec_expr_is_header_invariant(index, var)
        }
        HirExprKind::VecSlice { base, start, end } => {
            if matches!(&base.kind, HirExprKind::Var(n) if n == var) {
                return false;
            }
            vec_expr_is_header_invariant(base, var)
                && vec_expr_is_header_invariant(start, var)
                && vec_expr_is_header_invariant(end, var)
        }
        HirExprKind::Binary { lhs, rhs, .. } => {
            vec_expr_is_header_invariant(lhs, var) && vec_expr_is_header_invariant(rhs, var)
        }
        HirExprKind::Unary { operand, .. } | HirExprKind::Cast { expr: operand, .. } => {
            vec_expr_is_header_invariant(operand, var)
        }
        HirExprKind::Field { base, .. } => {
            if matches!(&base.kind, HirExprKind::Var(n) if n == var) {
                return false;
            }
            vec_expr_is_header_invariant(base, var)
        }
        HirExprKind::IfExpr {
            cond,
            then_block,
            else_block,
        } => {
            vec_expr_is_header_invariant(cond, var)
                && vec_block_is_header_invariant(then_block, var)
                && vec_block_is_header_invariant(else_block, var)
        }
        HirExprKind::StructLit { fields, .. } => {
            for (_, fv) in fields {
                if matches!(&fv.kind, HirExprKind::Var(n) if n == var) {
                    return false;
                }
                if !vec_expr_is_header_invariant(fv, var) {
                    return false;
                }
            }
            true
        }
        HirExprKind::EnumLit { payload, .. } => {
            for fv in payload {
                if matches!(&fv.kind, HirExprKind::Var(n) if n == var) {
                    return false;
                }
                if !vec_expr_is_header_invariant(fv, var) {
                    return false;
                }
            }
            true
        }
        HirExprKind::VecNew { capacity, .. } => capacity
            .as_ref()
            .is_none_or(|c| vec_expr_is_header_invariant(c, var)),
        HirExprKind::TableNew { capacity, .. } => vec_expr_is_header_invariant(capacity, var),
        HirExprKind::TableLen { table, .. } => vec_expr_is_header_invariant(table, var),
        HirExprKind::TableColIndex { table, index, .. } => {
            vec_expr_is_header_invariant(table, var) && vec_expr_is_header_invariant(index, var)
        }
        HirExprKind::TablePush { table, values, .. } => {
            vec_expr_is_header_invariant(table, var)
                && values.iter().all(|v| vec_expr_is_header_invariant(v, var))
        }
        HirExprKind::ParReduce {
            init,
            start,
            end,
            body,
            ..
        } => {
            vec_expr_is_header_invariant(init, var)
                && vec_expr_is_header_invariant(start, var)
                && vec_expr_is_header_invariant(end, var)
                && vec_block_is_header_invariant(body, var)
        }
        HirExprKind::Var(n) => n != var,
        HirExprKind::SharedIndex { row, col, .. } => {
            vec_expr_is_header_invariant(row, var)
                && col.as_ref().is_none_or(|c| vec_expr_is_header_invariant(c, var))
        }
        HirExprKind::Match { scrutinee, arms } => {
            if matches!(&scrutinee.kind, HirExprKind::Var(n) if n == var) {
                return false;
            }
            vec_expr_is_header_invariant(scrutinee, var)
                && arms.iter().all(|a| vec_block_is_header_invariant(&a.body, var))
        }
        HirExprKind::StrLen { str_expr } => vec_expr_is_header_invariant(str_expr, var),
        HirExprKind::StrSlice { base, start, end } => {
            vec_expr_is_header_invariant(base, var)
                && vec_expr_is_header_invariant(start, var)
                && vec_expr_is_header_invariant(end, var)
        }
        HirExprKind::StrInterp { parts } => parts.iter().all(|p| match p {
            HirInterpPart::Lit(_) => true,
            HirInterpPart::Expr(e) => vec_expr_is_header_invariant(e, var),
        }),
        HirExprKind::IntLit(_)
        | HirExprKind::FloatLit(_)
        | HirExprKind::BoolLit(_)
        | HirExprKind::StrLit(_) => true,
    }
}

fn musttail_compatible(caller: &HirFn, callee: &HirFn) -> bool {
    if caller.params.len() != callee.params.len() || llvm_ty(&caller.ret_ty) != llvm_ty(&callee.ret_ty) {
        return false;
    }
    for (cp, qp) in caller.params.iter().zip(callee.params.iter()) {
        let c_ref = is_by_ref_param(cp);
        let q_ref = is_by_ref_param(qp);
        if c_ref != q_ref {
            return false;
        }
        if !c_ref && llvm_ty(&cp.ty) != llvm_ty(&qp.ty) {
            return false;
        }
    }
    true
}

fn collect_gpu_written_targets(blk: &HirBlock, vecs: &mut HashSet<String>, tcols: &mut HashSet<(String, usize)>) {
    for stmt in &blk.stmts {
        match stmt {
            HirStmt::Assign { target, .. } => match target {
                HirLValue::VecIndex { base, .. } => {
                    if let HirLValue::Var { name, .. } = base.as_ref() {
                        vecs.insert(name.clone());
                    }
                }
                HirLValue::TableColIndex { table_var, col_idx, .. } => {
                    tcols.insert((table_var.clone(), *col_idx));
                }
                _ => {}
            },
            HirStmt::If { then_block, else_block, .. } => {
                collect_gpu_written_targets(then_block, vecs, tcols);
                if let Some(eb) = else_block {
                    collect_gpu_written_targets(eb, vecs, tcols);
                }
            }
            HirStmt::While { body, .. } | HirStmt::ForRange { body, .. } => {
                collect_gpu_written_targets(body, vecs, tcols);
            }
            _ => {}
        }
    }
}

fn compute_gpu_write_mask(body: &HirBlock, bindings: &[GpuPtrBinding]) -> u64 {
    let mut w_vecs = HashSet::new();
    let mut w_tcols = HashSet::new();
    collect_gpu_written_targets(body, &mut w_vecs, &mut w_tcols);
    let mut mask = 0u64;
    for (idx, pb) in bindings.iter().enumerate() {
        let is_written = match pb {
            GpuPtrBinding::VecBuf { vec_var, .. } => w_vecs.contains(vec_var),
            GpuPtrBinding::TableCol { table_var, col_idx, .. } => {
                w_tcols.contains(&(table_var.clone(), *col_idx))
            }
        };
        if is_written {
            if idx < 64 {
                mask |= 1u64 << idx;
            } else {
                return u64::MAX;
            }
        }
    }
    mask
}

fn compute_cpu_only_vecs(blk: &HirBlock) -> HashSet<String> {
    let mut candidates = HashSet::new();
    let mut escaped = HashSet::new();
    fn visit_lvalue(lv: &HirLValue, escaped: &mut HashSet<String>) {
        match lv {
            HirLValue::Var { name, .. } => {
                escaped.insert(name.clone());
            }
            HirLValue::VecIndex { base, index, .. } => {
                // Direct `v[i] = x` does NOT escape `v` (only nested lvalue or index might).
                if !matches!(base.as_ref(), HirLValue::Var { .. }) {
                    visit_lvalue(base, escaped);
                }
                visit_expr(index, escaped);
            }
            HirLValue::TableColIndex { index, .. } => {
                visit_expr(index, escaped);
            }
            HirLValue::Field { base, .. } => visit_lvalue(base, escaped),
            HirLValue::SharedIndex { row, col, .. } => {
                visit_expr(row, escaped);
                if let Some(c) = col {
                    visit_expr(c, escaped);
                }
            }
        }
    }
    fn visit_expr(e: &HirExpr, escaped: &mut HashSet<String>) {
        match &e.kind {
            HirExprKind::Var(n) => {
                escaped.insert(n.clone());
            }
            HirExprKind::VecIndex { vec, index } => {
                if !matches!(&vec.kind, HirExprKind::Var(_)) {
                    visit_expr(vec, escaped);
                }
                visit_expr(index, escaped);
            }
            HirExprKind::VecLen { vec } => {
                if !matches!(&vec.kind, HirExprKind::Var(_)) {
                    visit_expr(vec, escaped);
                }
            }
            HirExprKind::VecPush { vec, value } => {
                if !matches!(&vec.kind, HirExprKind::Var(_)) {
                    visit_expr(vec, escaped);
                }
                visit_expr(value, escaped);
            }
            HirExprKind::VecSlice { base, start, end, .. } => {
                visit_expr(base, escaped);
                visit_expr(start, escaped);
                visit_expr(end, escaped);
            }
            HirExprKind::Binary { lhs, rhs, .. } => {
                visit_expr(lhs, escaped);
                visit_expr(rhs, escaped);
            }
            HirExprKind::Unary { operand, .. }
            | HirExprKind::Cast { expr: operand, .. }
            | HirExprKind::Field { base: operand, .. }
            | HirExprKind::TableLen { table: operand, .. } => visit_expr(operand, escaped),
            HirExprKind::TableColIndex { table, index, .. } => {
                visit_expr(table, escaped);
                visit_expr(index, escaped);
            }
            HirExprKind::TablePush { table, values, .. } => {
                visit_expr(table, escaped);
                for v in values {
                    visit_expr(v, escaped);
                }
            }
            HirExprKind::Call { args, .. } => {
                for (_, a) in args {
                    visit_expr(a, escaped);
                }
            }
            HirExprKind::StructLit { fields, .. } => {
                for (_, v) in fields {
                    visit_expr(v, escaped);
                }
            }
            HirExprKind::EnumLit { payload, .. } => {
                for v in payload {
                    visit_expr(v, escaped);
                }
            }
            HirExprKind::IfExpr { cond, then_block, else_block } => {
                visit_expr(cond, escaped);
                visit_block_escape(then_block, escaped);
                visit_block_escape(else_block, escaped);
            }
            HirExprKind::Match { scrutinee, arms } => {
                visit_expr(scrutinee, escaped);
                for a in arms {
                    visit_block_escape(&a.body, escaped);
                }
            }
            HirExprKind::ParReduce { init, start, end, body, .. } => {
                visit_expr(init, escaped);
                visit_expr(start, escaped);
                visit_expr(end, escaped);
                visit_block_escape(body, escaped);
            }
            _ => {}
        }
    }
    fn visit_block_escape(b: &HirBlock, escaped: &mut HashSet<String>) {
        for s in &b.stmts {
            match s {
                HirStmt::Let { value, .. }
                | HirStmt::Expr(value)
                | HirStmt::Assert { cond: value, .. } => visit_expr(value, escaped),
                HirStmt::Assign { target, value, .. } => {
                    visit_lvalue(target, escaped);
                    visit_expr(value, escaped);
                }
                HirStmt::If { cond, then_block, else_block, .. } => {
                    visit_expr(cond, escaped);
                    visit_block_escape(then_block, escaped);
                    if let Some(eb) = else_block {
                        visit_block_escape(eb, escaped);
                    }
                }
                HirStmt::While { cond, body, .. } => {
                    visit_expr(cond, escaped);
                    visit_block_escape(body, escaped);
                }
                HirStmt::ForRange { start, end, exec, body, .. } => {
                    visit_expr(start, escaped);
                    visit_expr(end, escaped);
                    if matches!(exec, ExecSpace::Gpu) {
                        // Any var touched inside a GPU loop escapes unconditionally.
                        let mut gvars = HashSet::new();
                        collect_all_vars_block(body, &mut gvars);
                        escaped.extend(gvars);
                    } else {
                        visit_block_escape(body, escaped);
                    }
                }
                HirStmt::Return { value: Some(v), .. } => visit_expr(v, escaped),
                HirStmt::Become { args, .. } => {
                    for (_, a) in args {
                        visit_expr(a, escaped);
                    }
                }
                _ => {}
            }
        }
        if let Some(tail) = &b.tail_expr {
            visit_expr(tail, escaped);
        }
    }
    fn collect_candidates(b: &HirBlock, out: &mut HashSet<String>) {
        for s in &b.stmts {
            match s {
                HirStmt::Let { name, value, .. } => {
                    if matches!(value.kind, HirExprKind::VecNew { .. }) {
                        out.insert(name.clone());
                    }
                }
                HirStmt::If { then_block, else_block, .. } => {
                    collect_candidates(then_block, out);
                    if let Some(eb) = else_block {
                        collect_candidates(eb, out);
                    }
                }
                HirStmt::While { body, .. }
                | HirStmt::ForRange { body, .. } => collect_candidates(body, out),
                _ => {}
            }
        }
    }
    fn collect_all_vars_expr(e: &HirExpr, out: &mut HashSet<String>) {
        match &e.kind {
            HirExprKind::Var(n) => {
                out.insert(n.clone());
            }
            HirExprKind::VecIndex { vec, index } => {
                collect_all_vars_expr(vec, out);
                collect_all_vars_expr(index, out);
            }
            HirExprKind::VecLen { vec } => collect_all_vars_expr(vec, out),
            HirExprKind::VecPush { vec, value } => {
                collect_all_vars_expr(vec, out);
                collect_all_vars_expr(value, out);
            }
            HirExprKind::VecSlice { base, start, end, .. } => {
                collect_all_vars_expr(base, out);
                collect_all_vars_expr(start, out);
                collect_all_vars_expr(end, out);
            }
            HirExprKind::Binary { lhs, rhs, .. } => {
                collect_all_vars_expr(lhs, out);
                collect_all_vars_expr(rhs, out);
            }
            HirExprKind::Unary { operand, .. }
            | HirExprKind::Cast { expr: operand, .. }
            | HirExprKind::Field { base: operand, .. }
            | HirExprKind::TableLen { table: operand, .. } => collect_all_vars_expr(operand, out),
            HirExprKind::TableColIndex { table, index, .. } => {
                collect_all_vars_expr(table, out);
                collect_all_vars_expr(index, out);
            }
            HirExprKind::Call { args, .. } => {
                for (_, a) in args {
                    collect_all_vars_expr(a, out);
                }
            }
            HirExprKind::IfExpr { cond, then_block, else_block } => {
                collect_all_vars_expr(cond, out);
                collect_all_vars_block(then_block, out);
                collect_all_vars_block(else_block, out);
            }
            HirExprKind::Match { scrutinee, arms } => {
                collect_all_vars_expr(scrutinee, out);
                for a in arms {
                    collect_all_vars_block(&a.body, out);
                }
            }
            _ => {}
        }
    }
    fn collect_all_vars_block(b: &HirBlock, out: &mut HashSet<String>) {
        for s in &b.stmts {
            match s {
                HirStmt::Let { value, .. }
                | HirStmt::Expr(value)
                | HirStmt::Assert { cond: value, .. } => collect_all_vars_expr(value, out),
                HirStmt::Assign { target, value, .. } => {
                    let mut cur = target;
                    loop {
                        match cur {
                            HirLValue::Var { name, .. } => {
                                out.insert(name.clone());
                                break;
                            }
                            HirLValue::VecIndex { base, index, .. } => {
                                collect_all_vars_expr(index, out);
                                cur = base;
                            }
                            HirLValue::TableColIndex { index, .. } => {
                                collect_all_vars_expr(index, out);
                                break;
                            }
                            HirLValue::Field { base, .. } => cur = base,
                            HirLValue::SharedIndex { row, col, .. } => {
                                collect_all_vars_expr(row, out);
                                if let Some(c) = col {
                                    collect_all_vars_expr(c, out);
                                }
                                break;
                            }
                        }
                    }
                    collect_all_vars_expr(value, out);
                }
                HirStmt::If { cond, then_block, else_block, .. } => {
                    collect_all_vars_expr(cond, out);
                    collect_all_vars_block(then_block, out);
                    if let Some(eb) = else_block {
                        collect_all_vars_block(eb, out);
                    }
                }
                HirStmt::While { cond, body, .. } => {
                    collect_all_vars_expr(cond, out);
                    collect_all_vars_block(body, out);
                }
                HirStmt::ForRange { start, end, body, .. } => {
                    collect_all_vars_expr(start, out);
                    collect_all_vars_expr(end, out);
                    collect_all_vars_block(body, out);
                }
                HirStmt::Return { value: Some(v), .. } => collect_all_vars_expr(v, out),
                HirStmt::Become { args, .. } => {
                    for (_, a) in args {
                        collect_all_vars_expr(a, out);
                    }
                }
                _ => {}
            }
        }
        if let Some(tail) = &b.tail_expr {
            collect_all_vars_expr(tail, out);
        }
    }
    collect_candidates(blk, &mut candidates);
    visit_block_escape(blk, &mut escaped);
    candidates.retain(|name| !escaped.contains(name));
    candidates
}

fn block_touches_containers(blk: &HirBlock) -> bool {
    for s in &blk.stmts {
        match s {
            HirStmt::Let { value, .. } | HirStmt::Expr(value) | HirStmt::Assert { cond: value, .. } => {
                if expr_touches_containers(value) {
                    return true;
                }
            }
            HirStmt::Assign { target, value, .. } => {
                if matches!(target, HirLValue::VecIndex { .. } | HirLValue::TableColIndex { .. })
                    || expr_touches_containers(value)
                {
                    return true;
                }
            }
            HirStmt::If { cond, then_block, else_block, .. } => {
                if expr_touches_containers(cond)
                    || block_touches_containers(then_block)
                    || else_block.as_ref().is_some_and(block_touches_containers)
                {
                    return true;
                }
            }
            HirStmt::While { cond, body, .. } => {
                if expr_touches_containers(cond) || block_touches_containers(body) {
                    return true;
                }
            }
            HirStmt::ForRange { start, end, body, .. } => {
                if expr_touches_containers(start)
                    || expr_touches_containers(end)
                    || block_touches_containers(body)
                {
                    return true;
                }
            }
            HirStmt::Return { value: Some(v), .. } => {
                if expr_touches_containers(v) {
                    return true;
                }
            }
            HirStmt::Become { args, .. } => {
                if args.iter().any(|(_, a)| expr_touches_containers(a)) {
                    return true;
                }
            }
            _ => {}
        }
    }
    blk.tail_expr.as_deref().is_some_and(expr_touches_containers)
}

fn expr_touches_containers(e: &HirExpr) -> bool {
    match &e.kind {
        HirExprKind::VecIndex { .. } | HirExprKind::TableColIndex { .. } => true,
        HirExprKind::Binary { lhs, rhs, .. } => {
            expr_touches_containers(lhs) || expr_touches_containers(rhs)
        }
        HirExprKind::Unary { operand, .. }
        | HirExprKind::Cast { expr: operand, .. }
        | HirExprKind::Field { base: operand, .. }
        | HirExprKind::VecLen { vec: operand }
        | HirExprKind::TableLen { table: operand, .. } => expr_touches_containers(operand),
        HirExprKind::Call { args, .. } => args.iter().any(|(_, a)| expr_touches_containers(a)),
        HirExprKind::StructLit { fields, .. } => fields.iter().any(|(_, v)| expr_touches_containers(v)),
        HirExprKind::EnumLit { payload, .. } => payload.iter().any(expr_touches_containers),
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            expr_touches_containers(cond)
                || block_touches_containers(then_block)
                || block_touches_containers(else_block)
        }
        HirExprKind::Match { scrutinee, arms } => {
            expr_touches_containers(scrutinee)
                || arms.iter().any(|a| block_touches_containers(&a.body))
        }
        HirExprKind::ParReduce { init, start, end, body, .. } => {
            expr_touches_containers(init)
                || expr_touches_containers(start)
                || expr_touches_containers(end)
                || block_touches_containers(body)
        }
        _ => false,
    }
}

fn block_has_become(blk: &HirBlock) -> bool {
    for s in &blk.stmts {
        match s {
            HirStmt::Become { .. } => return true,
            HirStmt::If { then_block, else_block, .. } => {
                if block_has_become(then_block) || else_block.as_ref().is_some_and(block_has_become) {
                    return true;
                }
            }
            HirStmt::While { body, .. } | HirStmt::ForRange { body, .. } => {
                if block_has_become(body) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

pub(crate) fn llvm_ty(ty: &Ty) -> String {
    match ty {
        Ty::I64 | Ty::U64 => "i64".into(),
        Ty::I32 | Ty::U32 => "i32".into(),
        Ty::U8 => "i8".into(),
        Ty::F64 => "double".into(),
        Ty::F32 => "float".into(),
        Ty::F16 => "half".into(),
        Ty::Bool => "i1".into(),
        Ty::Str | Ty::Ptr { .. } | Ty::Ref { .. } | Ty::Map(_, _) => "ptr".into(),
        Ty::Void => "void".into(),
        Ty::Vec(_) | Ty::Slice(_) => "%ZeloVec".into(),
        Ty::Struct(s) => format!("%struct.{}", s),
        Ty::Enum(e) => format!("%enum.{}", e),
        Ty::Table(t) => format!("%table.{}", t),
        Ty::SharedTile { .. } => "ptr".into(),
    }
}

pub(crate) fn zero_literal(ty: &Ty) -> String {
    match ty {
        Ty::F16 => "0xH0000".into(),
        Ty::F64 | Ty::F32 => "0.0".into(),
        Ty::Bool => "false".into(),
        Ty::Str | Ty::Ptr { .. } | Ty::Ref { .. } | Ty::Map(_, _) => "null".into(),
        Ty::Vec(_) | Ty::Slice(_) | Ty::Struct(_) | Ty::Enum(_) | Ty::Table(_) => "zeroinitializer".into(),
        _ => "0".into(),
    }
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let hexp = exp - 127 + 15;
    if hexp >= 31 {
        return sign | 0x7c00;
    }
    if hexp <= 0 {
        return sign;
    }
    sign | ((hexp as u16) << 10) | ((mant >> 13) as u16)
}

fn format_llvm_f64(v: f64) -> String {
    if v.is_finite() {
        // Exact IEEE-754 hex double guarantees bit-exact roundtrip in LLVM IR!
        format!("0x{:016X}", v.to_bits())
    } else {
        "0.0".into()
    }
}

fn sanitize(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
        .collect()
}

// ---------------------------------------------------------------------------
// Scoped String Arena Escape Helpers
// ---------------------------------------------------------------------------

fn ty_may_contain_str(
    ty: &Ty,
    structs: &HashMap<String, &HirStruct>,
    enums: &HashMap<String, &HirEnum>,
    tables: &HashMap<String, &HirTable>,
) -> bool {
    match ty {
        Ty::Str | Ty::Ptr { .. } => true,
        Ty::Vec(t) | Ty::Slice(t) | Ty::Ref { inner: t, .. } => ty_may_contain_str(t, structs, enums, tables),
        Ty::Map(k, v) => {
            ty_may_contain_str(k, structs, enums, tables) || ty_may_contain_str(v, structs, enums, tables)
        }
        Ty::Table(tname) => tables
            .get(tname)
            .is_some_and(|td| td.columns.iter().any(|(_, ct)| ty_may_contain_str(ct, structs, enums, tables))),
        Ty::Struct(s) => structs
            .get(s)
            .is_some_and(|sd| sd.fields.iter().any(|(_, ft)| ty_may_contain_str(ft, structs, enums, tables))),
        Ty::Enum(e) => enums.get(e).is_some_and(|ed| {
            ed.variants
                .iter()
                .any(|(_, ps)| ps.iter().any(|pt| ty_may_contain_str(pt, structs, enums, tables)))
        }),
        _ => false,
    }
}

/// Returns `true` iff `expr` is guaranteed to own/reference ONLY memory allocated inside the
/// current arena scope (`scoped_locals`), never an outer/parameter `Slice<T>` view or `Map<K, V>`.
fn expr_is_purely_local_sink(
    expr: &HirExpr,
    scoped_locals: &HashSet<String>,
    mctx: &ModuleCtx<'_>,
) -> bool {
    if !ty_has_view_or_map(&expr.ty, mctx) {
        return true;
    }
    expr_backing_is_strictly_local(expr, scoped_locals, mctx)
}

fn expr_backing_is_strictly_local(
    expr: &HirExpr,
    scoped_locals: &HashSet<String>,
    mctx: &ModuleCtx<'_>,
) -> bool {
    match &expr.kind {
        HirExprKind::Var(n) => scoped_locals.contains(n),
        HirExprKind::Field { base, .. }
        | HirExprKind::VecIndex { vec: base, .. }
        | HirExprKind::VecSlice { base, .. } => {
            expr_backing_is_strictly_local(base, scoped_locals, mctx)
        }
        HirExprKind::Call { callee, .. } if callee == "__map_new" || callee == "__map_new_generic" => true,
        HirExprKind::StructLit { fields, .. } => fields
            .iter()
            .all(|(_, fe)| expr_is_purely_local_sink(fe, scoped_locals, mctx)),
        HirExprKind::EnumLit { payload, .. } => payload
            .iter()
            .all(|pe| expr_is_purely_local_sink(pe, scoped_locals, mctx)),
        _ => false,
    }
}

fn ty_has_view_or_map(ty: &Ty, mctx: &ModuleCtx<'_>) -> bool {
    crate::drop_gen::ty_contains_slice(ty, &mctx.struct_map, &mctx.enum_map)
        || crate::drop_gen::ty_contains_map(ty, &mctx.struct_map, &mctx.enum_map)
        || crate::drop_gen::ty_contains_mut_ptr(ty, &mctx.struct_map, &mctx.enum_map)
}

fn collect_declared_pure_containers_block(
    blk: &HirBlock,
    outer_excluded: &HashSet<String>,
    mctx: &ModuleCtx<'_>,
    pure_containers: &mut HashSet<String>,
    all_decl_names: &mut HashSet<String>,
) {
    for stmt in &blk.stmts {
        match stmt {
            HirStmt::Let { name, ty, .. } => {
                if !outer_excluded.contains(name) {
                    all_decl_names.insert(name.clone());
                    if !ty_has_view_or_map(ty, mctx) {
                        pure_containers.insert(name.clone());
                    }
                }
            }
            HirStmt::If { then_block, else_block, .. } => {
                collect_declared_pure_containers_block(
                    then_block,
                    outer_excluded,
                    mctx,
                    pure_containers,
                    all_decl_names,
                );
                if let Some(eb) = else_block {
                    collect_declared_pure_containers_block(
                        eb,
                        outer_excluded,
                        mctx,
                        pure_containers,
                        all_decl_names,
                    );
                }
            }
            HirStmt::While { body, .. }
            | HirStmt::ForRange { body, .. }
            | HirStmt::GpuFor2D { body, .. } => {
                collect_declared_pure_containers_block(
                    body,
                    outer_excluded,
                    mctx,
                    pure_containers,
                    all_decl_names,
                );
            }
            _ => {}
        }
    }
}

fn expr_view_is_bounded_local(
    expr: &HirExpr,
    pure_containers: &HashSet<String>,
    all_decl_names: &HashSet<String>,
    tainted_views: &HashSet<String>,
    mctx: &ModuleCtx<'_>,
) -> bool {
    if !ty_has_view_or_map(&expr.ty, mctx) {
        return true;
    }
    expr_view_backing_bounded(expr, pure_containers, all_decl_names, tainted_views, mctx)
}

fn expr_view_backing_bounded(
    expr: &HirExpr,
    pure_containers: &HashSet<String>,
    all_decl_names: &HashSet<String>,
    tainted_views: &HashSet<String>,
    mctx: &ModuleCtx<'_>,
) -> bool {
    match &expr.kind {
        HirExprKind::Var(n) => {
            (pure_containers.contains(n) || all_decl_names.contains(n)) && !tainted_views.contains(n)
        }
        HirExprKind::Field { base, .. }
        | HirExprKind::VecIndex { vec: base, .. }
        | HirExprKind::VecSlice { base, .. } => {
            expr_view_backing_bounded(base, pure_containers, all_decl_names, tainted_views, mctx)
        }
        HirExprKind::Call { callee, .. } if callee == "__map_new" || callee == "__map_new_generic" => true,
        HirExprKind::StructLit { fields, .. } => fields.iter().all(|(_, fe)| {
            expr_view_is_bounded_local(fe, pure_containers, all_decl_names, tainted_views, mctx)
        }),
        HirExprKind::EnumLit { payload, .. } => payload.iter().all(|pe| {
            expr_view_is_bounded_local(pe, pure_containers, all_decl_names, tainted_views, mctx)
        }),
        _ => false,
    }
}

fn propagate_tainted_views_block(
    blk: &HirBlock,
    pure_containers: &HashSet<String>,
    all_decl_names: &HashSet<String>,
    mctx: &ModuleCtx<'_>,
    tainted: &mut HashSet<String>,
) -> bool {
    let mut changed = false;
    for stmt in &blk.stmts {
        match stmt {
            HirStmt::Let { name, value, .. } => {
                if ty_has_view_or_map(&value.ty, mctx)
                    && !expr_view_is_bounded_local(
                        value,
                        pure_containers,
                        all_decl_names,
                        tainted,
                        mctx,
                    )
                    && tainted.insert(name.clone())
                {
                    changed = true;
                }
                if propagate_tainted_views_expr(
                    value,
                    pure_containers,
                    all_decl_names,
                    mctx,
                    tainted,
                ) {
                    changed = true;
                }
            }
            HirStmt::Assign { target, value, .. } => {
                if ty_has_view_or_map(&value.ty, mctx)
                    && !expr_view_is_bounded_local(
                        value,
                        pure_containers,
                        all_decl_names,
                        tainted,
                        mctx,
                    )
                {
                    if let Some(root) = lvalue_root_name(target) {
                        if tainted.insert(root.to_string()) {
                            changed = true;
                        }
                    }
                }
                if propagate_tainted_views_expr(
                    value,
                    pure_containers,
                    all_decl_names,
                    mctx,
                    tainted,
                ) {
                    changed = true;
                }
            }
            HirStmt::If { cond, then_block, else_block, .. } => {
                if propagate_tainted_views_expr(cond, pure_containers, all_decl_names, mctx, tainted)
                {
                    changed = true;
                }
                if propagate_tainted_views_block(
                    then_block,
                    pure_containers,
                    all_decl_names,
                    mctx,
                    tainted,
                ) {
                    changed = true;
                }
                if let Some(eb) = else_block {
                    if propagate_tainted_views_block(
                        eb,
                        pure_containers,
                        all_decl_names,
                        mctx,
                        tainted,
                    ) {
                        changed = true;
                    }
                }
            }
            HirStmt::While { cond, body, .. } => {
                if propagate_tainted_views_expr(cond, pure_containers, all_decl_names, mctx, tainted)
                    || propagate_tainted_views_block(
                        body,
                        pure_containers,
                        all_decl_names,
                        mctx,
                        tainted,
                    )
                {
                    changed = true;
                }
            }
            HirStmt::ForRange { start, end, body, .. } => {
                if propagate_tainted_views_expr(start, pure_containers, all_decl_names, mctx, tainted)
                    || propagate_tainted_views_expr(
                        end,
                        pure_containers,
                        all_decl_names,
                        mctx,
                        tainted,
                    )
                    || propagate_tainted_views_block(
                        body,
                        pure_containers,
                        all_decl_names,
                        mctx,
                        tainted,
                    )
                {
                    changed = true;
                }
            }
            HirStmt::GpuFor2D { r_start, r_end, c_start, c_end, body, .. } => {
                if propagate_tainted_views_expr(r_start, pure_containers, all_decl_names, mctx, tainted)
                    || propagate_tainted_views_expr(r_end, pure_containers, all_decl_names, mctx, tainted)
                    || propagate_tainted_views_expr(c_start, pure_containers, all_decl_names, mctx, tainted)
                    || propagate_tainted_views_expr(c_end, pure_containers, all_decl_names, mctx, tainted)
                    || propagate_tainted_views_block(body, pure_containers, all_decl_names, mctx, tainted)
                {
                    changed = true;
                }
            }
            HirStmt::Expr(value)
            | HirStmt::Assert { cond: value, .. }
            | HirStmt::Return { value: Some(value), .. } => {
                if propagate_tainted_views_expr(value, pure_containers, all_decl_names, mctx, tainted)
                {
                    changed = true;
                }
            }
            HirStmt::Become { callee, args, .. } => {
                if propagate_tainted_views_call(
                    callee,
                    args,
                    pure_containers,
                    all_decl_names,
                    mctx,
                    tainted,
                ) {
                    changed = true;
                }
            }
            _ => {}
        }
    }
    if let Some(t) = &blk.tail_expr {
        if propagate_tainted_views_expr(t, pure_containers, all_decl_names, mctx, tainted) {
            changed = true;
        }
    }
    changed
}

fn propagate_tainted_views_call(
    callee: &str,
    args: &[(ParamMode, HirExpr)],
    pure_containers: &HashSet<String>,
    all_decl_names: &HashSet<String>,
    mctx: &ModuleCtx<'_>,
    tainted: &mut HashSet<String>,
) -> bool {
    let mut changed = false;
    let fn_params = mctx.fn_map.get(callee).map(|f| f.params.as_slice());
    for (idx, (call_mode, a)) in args.iter().enumerate() {
        let decl_mode = fn_params.and_then(|ps| ps.get(idx)).map(|p| p.mode);
        let is_mut =
            matches!(call_mode, ParamMode::Mut) || matches!(decl_mode, Some(ParamMode::Mut));
        if is_mut && ty_has_view_or_map(&a.ty, mctx) {
            if let Some(root) = expr_root_var(a) {
                if tainted.insert(root.to_string()) {
                    changed = true;
                }
            }
        }
        if propagate_tainted_views_expr(a, pure_containers, all_decl_names, mctx, tainted) {
            changed = true;
        }
    }
    changed
}

fn propagate_tainted_views_expr(
    expr: &HirExpr,
    pure_containers: &HashSet<String>,
    all_decl_names: &HashSet<String>,
    mctx: &ModuleCtx<'_>,
    tainted: &mut HashSet<String>,
) -> bool {
    let mut changed = false;
    match &expr.kind {
        HirExprKind::VecPush { vec, value } => {
            if ty_has_view_or_map(&value.ty, mctx)
                && !expr_view_is_bounded_local(
                    value,
                    pure_containers,
                    all_decl_names,
                    tainted,
                    mctx,
                )
            {
                if let Some(root) = expr_root_var(vec) {
                    if tainted.insert(root.to_string()) {
                        changed = true;
                    }
                }
            }
            if propagate_tainted_views_expr(vec, pure_containers, all_decl_names, mctx, tainted)
                || propagate_tainted_views_expr(value, pure_containers, all_decl_names, mctx, tainted)
            {
                changed = true;
            }
        }
        HirExprKind::Call { callee, args } => {
            if propagate_tainted_views_call(callee, args, pure_containers, all_decl_names, mctx, tainted)
            {
                changed = true;
            }
        }
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            if propagate_tainted_views_expr(cond, pure_containers, all_decl_names, mctx, tainted)
                || propagate_tainted_views_block(then_block, pure_containers, all_decl_names, mctx, tainted)
                || propagate_tainted_views_block(else_block, pure_containers, all_decl_names, mctx, tainted)
            {
                changed = true;
            }
        }
        HirExprKind::Match { scrutinee, arms } => {
            if propagate_tainted_views_expr(scrutinee, pure_containers, all_decl_names, mctx, tainted)
            {
                changed = true;
            }
            for a in arms {
                if propagate_tainted_views_block(&a.body, pure_containers, all_decl_names, mctx, tainted)
                {
                    changed = true;
                }
            }
        }
        HirExprKind::StructLit { fields, .. } => {
            for (_, fe) in fields {
                if propagate_tainted_views_expr(fe, pure_containers, all_decl_names, mctx, tainted)
                {
                    changed = true;
                }
            }
        }
        HirExprKind::EnumLit { payload, .. } | HirExprKind::TablePush { values: payload, .. } => {
            for pe in payload {
                if propagate_tainted_views_expr(pe, pure_containers, all_decl_names, mctx, tainted)
                {
                    changed = true;
                }
            }
        }
        HirExprKind::Binary { lhs, rhs, .. }
        | HirExprKind::VecIndex { vec: lhs, index: rhs }
        | HirExprKind::TableColIndex { table: lhs, index: rhs, .. } => {
            if propagate_tainted_views_expr(lhs, pure_containers, all_decl_names, mctx, tainted)
                || propagate_tainted_views_expr(rhs, pure_containers, all_decl_names, mctx, tainted)
            {
                changed = true;
            }
        }
        HirExprKind::VecSlice { base, start, end } | HirExprKind::StrSlice { base, start, end } => {
            if propagate_tainted_views_expr(base, pure_containers, all_decl_names, mctx, tainted)
                || propagate_tainted_views_expr(start, pure_containers, all_decl_names, mctx, tainted)
                || propagate_tainted_views_expr(end, pure_containers, all_decl_names, mctx, tainted)
            {
                changed = true;
            }
        }
        HirExprKind::StrInterp { parts } => {
            for p in parts {
                if let HirInterpPart::Expr(e) = p {
                    if propagate_tainted_views_expr(e, pure_containers, all_decl_names, mctx, tainted)
                    {
                        changed = true;
                    }
                }
            }
        }
        HirExprKind::Unary { operand, .. }
        | HirExprKind::Cast { expr: operand, .. }
        | HirExprKind::Field { base: operand, .. }
        | HirExprKind::VecLen { vec: operand }
        | HirExprKind::TableLen { table: operand, .. }
        | HirExprKind::StrLen { str_expr: operand } => {
            if propagate_tainted_views_expr(operand, pure_containers, all_decl_names, mctx, tainted)
            {
                changed = true;
            }
        }
        HirExprKind::ParReduce { init, start, end, body, .. } => {
            if propagate_tainted_views_expr(init, pure_containers, all_decl_names, mctx, tainted)
                || propagate_tainted_views_expr(start, pure_containers, all_decl_names, mctx, tainted)
                || propagate_tainted_views_expr(end, pure_containers, all_decl_names, mctx, tainted)
                || propagate_tainted_views_block(body, pure_containers, all_decl_names, mctx, tainted)
            {
                changed = true;
            }
        }
        _ => {}
    }
    changed
}

/// Returns `true` if any statement inside `blk` might store a heap `str` into a binding,
/// `Slice<T>` view, or `Map` container declared outside `local_names` (so a loop/fn-scoped
/// string arena must not free it). Processes `Let` & `Assign` in execution order and runs a
/// taint fixpoint excluding any `Slice`/`Map` variable reassigned to non-local views in branches/loops!
fn block_may_escape_str(
    blk: &HirBlock,
    local_names: &HashSet<String>,
    outer_excluded: &HashSet<String>,
    mctx: &ModuleCtx<'_>,
) -> bool {
    let mut pure_containers = local_names.clone();
    let mut all_decl_names = local_names.clone();
    collect_declared_pure_containers_block(
        blk,
        outer_excluded,
        mctx,
        &mut pure_containers,
        &mut all_decl_names,
    );
    let mut tainted_view_vars = outer_excluded.clone();
    while propagate_tainted_views_block(
        blk,
        &pure_containers,
        &all_decl_names,
        mctx,
        &mut tainted_view_vars,
    ) {}
    block_may_escape_str_inner(blk, local_names, &tainted_view_vars, mctx)
}

fn block_may_escape_str_inner(
    blk: &HirBlock,
    local_names: &HashSet<String>,
    reassigned_view_vars: &HashSet<String>,
    mctx: &ModuleCtx<'_>,
) -> bool {
    let mut scoped_locals = local_names.clone();
    for stmt in &blk.stmts {
        match stmt {
            HirStmt::Let { name, value, .. } => {
                if expr_may_escape_str(value, &scoped_locals, reassigned_view_vars, mctx) {
                    return true;
                }
                if !reassigned_view_vars.contains(name)
                    && expr_is_purely_local_sink(value, &scoped_locals, mctx)
                {
                    scoped_locals.insert(name.clone());
                } else {
                    scoped_locals.remove(name);
                }
            }
            HirStmt::Assign { target, value, .. } => {
                if expr_may_escape_str(value, &scoped_locals, reassigned_view_vars, mctx) {
                    return true;
                }
                if ty_may_contain_str(
                    &value.ty,
                    &mctx.struct_map,
                    &mctx.enum_map,
                    &mctx.table_map,
                ) {
                    let root = lvalue_root_name(target);
                    if root.is_none_or(|r| !scoped_locals.contains(r)) {
                        return true;
                    }
                }
                if !expr_is_purely_local_sink(value, &scoped_locals, mctx) {
                    if let Some(root) = lvalue_root_name(target) {
                        scoped_locals.remove(root);
                    }
                }
            }
            HirStmt::If { cond, then_block, else_block, .. } => {
                if expr_may_escape_str(cond, &scoped_locals, reassigned_view_vars, mctx)
                    || block_may_escape_str_inner(then_block, &scoped_locals, reassigned_view_vars, mctx)
                    || else_block.as_ref().is_some_and(|e| {
                        block_may_escape_str_inner(e, &scoped_locals, reassigned_view_vars, mctx)
                    })
                {
                    return true;
                }
            }
            HirStmt::While { cond, body, .. } => {
                if expr_may_escape_str(cond, &scoped_locals, reassigned_view_vars, mctx)
                    || block_may_escape_str_inner(body, &scoped_locals, reassigned_view_vars, mctx)
                {
                    return true;
                }
            }
            HirStmt::ForRange { start, end, body, .. } => {
                if expr_may_escape_str(start, &scoped_locals, reassigned_view_vars, mctx)
                    || expr_may_escape_str(end, &scoped_locals, reassigned_view_vars, mctx)
                    || block_may_escape_str_inner(body, &scoped_locals, reassigned_view_vars, mctx)
                {
                    return true;
                }
            }
            HirStmt::GpuFor2D { r_start, r_end, c_start, c_end, body, .. } => {
                if expr_may_escape_str(r_start, &scoped_locals, reassigned_view_vars, mctx)
                    || expr_may_escape_str(r_end, &scoped_locals, reassigned_view_vars, mctx)
                    || expr_may_escape_str(c_start, &scoped_locals, reassigned_view_vars, mctx)
                    || expr_may_escape_str(c_end, &scoped_locals, reassigned_view_vars, mctx)
                    || block_may_escape_str_inner(body, &scoped_locals, reassigned_view_vars, mctx)
                {
                    return true;
                }
            }
            HirStmt::Expr(value)
            | HirStmt::Assert { cond: value, .. }
            | HirStmt::Return { value: Some(value), .. } => {
                if expr_may_escape_str(value, &scoped_locals, reassigned_view_vars, mctx) {
                    return true;
                }
            }
            HirStmt::Become { callee, args, .. } => {
                if call_args_may_escape_str(callee, args, &scoped_locals, reassigned_view_vars, mctx)
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    blk.tail_expr
        .as_ref()
        .is_some_and(|t| expr_may_escape_str(t, &scoped_locals, reassigned_view_vars, mctx))
}

fn call_args_may_escape_str(
    callee: &str,
    args: &[(ParamMode, HirExpr)],
    local_names: &HashSet<String>,
    reassigned_view_vars: &HashSet<String>,
    mctx: &ModuleCtx<'_>,
) -> bool {
    if (callee == "__map_insert" || callee == "__map_insert_generic") && args.len() >= 3 {
        let inserts_str = ty_may_contain_str(
            &args[1].1.ty,
            &mctx.struct_map,
            &mctx.enum_map,
            &mctx.table_map,
        ) || ty_may_contain_str(
            &args[2].1.ty,
            &mctx.struct_map,
            &mctx.enum_map,
            &mctx.table_map,
        );
        if inserts_str && !expr_is_purely_local_sink(&args[0].1, local_names, mctx) {
            return true;
        }
    }
    let fn_params = mctx.fn_map.get(callee).map(|f| f.params.as_slice());
    let has_outer_str_sink = args.iter().enumerate().any(|(idx, (call_mode, a))| {
        let decl_mode = fn_params.and_then(|ps| ps.get(idx)).map(|p| p.mode);
        let is_mut =
            matches!(call_mode, ParamMode::Mut) || matches!(decl_mode, Some(ParamMode::Mut));
        let has_interior_write_view =
            crate::drop_gen::ty_contains_map(&a.ty, &mctx.struct_map, &mctx.enum_map)
                || crate::drop_gen::ty_contains_slice(&a.ty, &mctx.struct_map, &mctx.enum_map)
                || crate::drop_gen::ty_contains_mut_ptr(&a.ty, &mctx.struct_map, &mctx.enum_map);
        let is_outer = if is_mut {
            expr_root_var(a).is_none_or(|r| !local_names.contains(r))
        } else {
            !expr_is_purely_local_sink(a, local_names, mctx)
        };
        let can_hold_str =
            ty_may_contain_str(&a.ty, &mctx.struct_map, &mctx.enum_map, &mctx.table_map);
        (is_mut || has_interior_write_view) && is_outer && can_hold_str
    });
    if has_outer_str_sink {
        let callee_produces_or_passes_str = mctx.str_allocating_fns.contains(callee)
            || args.iter().any(|(_, a)| {
                ty_may_contain_str(&a.ty, &mctx.struct_map, &mctx.enum_map, &mctx.table_map)
            });
        if callee_produces_or_passes_str {
            return true;
        }
    }
    args.iter()
        .any(|(_, a)| expr_may_escape_str(a, local_names, reassigned_view_vars, mctx))
}

fn lvalue_root_name(lv: &HirLValue) -> Option<&str> {
    match lv {
        HirLValue::Var { name, .. } => Some(name.as_str()),
        HirLValue::Field { base, .. } | HirLValue::VecIndex { base, .. } => lvalue_root_name(base),
        HirLValue::TableColIndex { table_var, .. } => Some(table_var.as_str()),
        HirLValue::SharedIndex { .. } => None,
    }
}

fn expr_may_escape_str(
    expr: &HirExpr,
    local_names: &HashSet<String>,
    reassigned_view_vars: &HashSet<String>,
    mctx: &ModuleCtx<'_>,
) -> bool {
    match &expr.kind {
        HirExprKind::VecPush { vec, value } => {
            if ty_may_contain_str(
                &value.ty,
                &mctx.struct_map,
                &mctx.enum_map,
                &mctx.table_map,
            ) && expr_root_var(vec).is_none_or(|r| !local_names.contains(r))
            {
                return true;
            }
            expr_may_escape_str(vec, local_names, reassigned_view_vars, mctx)
                || expr_may_escape_str(value, local_names, reassigned_view_vars, mctx)
        }
        HirExprKind::TablePush { table, values, .. } => {
            let pushes_str = values.iter().any(|v| {
                ty_may_contain_str(&v.ty, &mctx.struct_map, &mctx.enum_map, &mctx.table_map)
            });
            if pushes_str && expr_root_var(table).is_none_or(|r| !local_names.contains(r)) {
                return true;
            }
            values
                .iter()
                .any(|v| expr_may_escape_str(v, local_names, reassigned_view_vars, mctx))
        }
        HirExprKind::Call { callee, args } => {
            call_args_may_escape_str(callee, args, local_names, reassigned_view_vars, mctx)
        }
        HirExprKind::Match { scrutinee, arms } => {
            expr_may_escape_str(scrutinee, local_names, reassigned_view_vars, mctx)
                || arms.iter().any(|a| {
                    block_may_escape_str_inner(&a.body, local_names, reassigned_view_vars, mctx)
                })
        }
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            expr_may_escape_str(cond, local_names, reassigned_view_vars, mctx)
                || block_may_escape_str_inner(then_block, local_names, reassigned_view_vars, mctx)
                || block_may_escape_str_inner(else_block, local_names, reassigned_view_vars, mctx)
        }
        HirExprKind::StructLit { fields, .. } => fields
            .iter()
            .any(|(_, fe)| expr_may_escape_str(fe, local_names, reassigned_view_vars, mctx)),
        HirExprKind::EnumLit { payload, .. } => payload
            .iter()
            .any(|pe| expr_may_escape_str(pe, local_names, reassigned_view_vars, mctx)),
        HirExprKind::Binary { lhs, rhs, .. } | HirExprKind::VecIndex { vec: lhs, index: rhs } => {
            expr_may_escape_str(lhs, local_names, reassigned_view_vars, mctx)
                || expr_may_escape_str(rhs, local_names, reassigned_view_vars, mctx)
        }
        HirExprKind::VecSlice { base, start, end } | HirExprKind::StrSlice { base, start, end } => {
            expr_may_escape_str(base, local_names, reassigned_view_vars, mctx)
                || expr_may_escape_str(start, local_names, reassigned_view_vars, mctx)
                || expr_may_escape_str(end, local_names, reassigned_view_vars, mctx)
        }
        HirExprKind::StrInterp { parts } => parts.iter().any(|p| match p {
            HirInterpPart::Expr(e) => {
                expr_may_escape_str(e, local_names, reassigned_view_vars, mctx)
            }
            HirInterpPart::Lit(_) => false,
        }),
        HirExprKind::Unary { operand, .. }
        | HirExprKind::Cast { expr: operand, .. }
        | HirExprKind::Field { base: operand, .. }
        | HirExprKind::VecLen { vec: operand }
        | HirExprKind::TableLen { table: operand, .. }
        | HirExprKind::StrLen { str_expr: operand } => {
            expr_may_escape_str(operand, local_names, reassigned_view_vars, mctx)
        }
        _ => false,
    }
}

const INLINE_ZELO_MAP_IR: &str = r#"
%ZeloMapKV = type { i64, i64 }
%ZeloMapLayout = type { ptr, ptr, i64, i64, i64, i64, i64, i64, i64, i64, ptr }
declare void @zelo_map_grow_or_compact(ptr) cold nounwind
declare void @zelo_map_key_mismatch_abort(ptr, i64) cold noreturn nounwind
declare i64 @llvm.cttz.i64(i64, i1 immarg)

define internal i64 @__zelo_swiss_match_byte(ptr %p, i8 %b) alwaysinline nounwind {
  %g = load <16 x i8>, ptr %p, align 1
  %i = insertelement <16 x i8> poison, i8 %b, i64 0
  %s = shufflevector <16 x i8> %i, <16 x i8> poison, <16 x i32> zeroinitializer
  %c = icmp eq <16 x i8> %g, %s
  %c16 = sext <16 x i1> %c to <16 x i8>
  %u16 = bitcast <16 x i8> %c16 to <8 x i16>
  %sh = lshr <8 x i16> %u16, <i16 4, i16 4, i16 4, i16 4, i16 4, i16 4, i16 4, i16 4>
  %nb = trunc <8 x i16> %sh to <8 x i8>
  %m = bitcast <8 x i8> %nb to i64
  %r = and i64 %m, 1229782938247303441
  ret i64 %r
}

define internal i64 @__zelo_swiss_match_avail(ptr %p) alwaysinline nounwind {
  %g = load <16 x i8>, ptr %p, align 1
  %c = icmp slt <16 x i8> %g, zeroinitializer
  %c16 = sext <16 x i1> %c to <16 x i8>
  %u16 = bitcast <16 x i8> %c16 to <8 x i16>
  %sh = lshr <8 x i16> %u16, <i16 4, i16 4, i16 4, i16 4, i16 4, i16 4, i16 4, i16 4>
  %nb = trunc <8 x i16> %sh to <8 x i8>
  %m = bitcast <8 x i8> %nb to i64
  %r = and i64 %m, 1229782938247303441
  ret i64 %r
}

define internal void @__zelo_swiss_set_ctrl(ptr %ctrl, i64 %cap, i64 %idx, i8 %val) alwaysinline nounwind {
  %p0 = getelementptr inbounds i8, ptr %ctrl, i64 %idx
  store i8 %val, ptr %p0, align 1
  %mirror = icmp ult i64 %idx, 16
  br i1 %mirror, label %do_m, label %done
do_m:
  %m_idx = add i64 %idx, %cap
  %p1 = getelementptr inbounds i8, ptr %ctrl, i64 %m_idx
  store i8 %val, ptr %p1, align 1
  br label %done
done:
  ret void
}

define available_externally i64 @zelo_map_len(ptr %mp) alwaysinline nounwind {
  %null = icmp eq ptr %mp, null
  br i1 %null, label %ret0, label %ok
ret0:
  ret i64 0
ok:
  %lp = getelementptr inbounds %ZeloMapLayout, ptr %mp, i32 0, i32 2
  %l = load i64, ptr %lp, align 8
  ret i64 %l
}

define available_externally void @zelo_map_insert_i64(ptr %mp, i64 %key, i64 %val) alwaysinline nounwind {
entry:
  %null = icmp eq ptr %mp, null
  br i1 %null, label %done, label %chk_kind
chk_kind:
  %kp = getelementptr inbounds %ZeloMapLayout, ptr %mp, i32 0, i32 6
  %kis = load i64, ptr %kp, align 8
  %bad = icmp ne i64 %kis, 0
  br i1 %bad, label %mismatch, label %chk_growth
mismatch:
  call void @zelo_map_key_mismatch_abort(ptr %mp, i64 0)
  unreachable
chk_growth:
  %gp = getelementptr inbounds %ZeloMapLayout, ptr %mp, i32 0, i32 4
  %gl0 = load i64, ptr %gp, align 8
  %need_grow = icmp sle i64 %gl0, 0
  br i1 %need_grow, label %do_grow, label %hash
do_grow:
  call void @zelo_map_grow_or_compact(ptr %mp)
  br label %hash
hash:
  %ctrl_p = getelementptr inbounds %ZeloMapLayout, ptr %mp, i32 0, i32 0
  %ctrl = load ptr, ptr %ctrl_p, align 8
  %kvs_p = getelementptr inbounds %ZeloMapLayout, ptr %mp, i32 0, i32 1
  %kvs = load ptr, ptr %kvs_p, align 8
  %len_p = getelementptr inbounds %ZeloMapLayout, ptr %mp, i32 0, i32 2
  %cap_p = getelementptr inbounds %ZeloMapLayout, ptr %mp, i32 0, i32 3
  %cap = load i64, ptr %cap_p, align 8
  %tomb_p = getelementptr inbounds %ZeloMapLayout, ptr %mp, i32 0, i32 5
  %tomb = load i64, ptr %tomb_p, align 8
  %s0_p = getelementptr inbounds %ZeloMapLayout, ptr %mp, i32 0, i32 7
  %s0 = load i64, ptr %s0_p, align 8
  %x0 = xor i64 %key, %s0
  %x0_sh = lshr i64 %x0, 30
  %x1 = xor i64 %x0, %x0_sh
  %x2 = mul i64 %x1, -4658895280553007687
  %x2_sh = lshr i64 %x2, 27
  %h = xor i64 %x2, %x2_sh
  %h7 = and i64 %h, 127
  %h2 = trunc i64 %h7 to i8
  %h128 = zext i64 %h to i128
  %cap_grp = lshr i64 %cap, 4
  %c128 = zext i64 %cap_grp to i128
  %prod = mul nuw i128 %h128, %c128
  %pos128 = lshr i128 %prod, 64
  %pos_grp = trunc i128 %pos128 to i64
  %pos0 = shl i64 %pos_grp, 4
  %pf_ptr = getelementptr inbounds %ZeloMapKV, ptr %kvs, i64 %pos0
  call void @llvm.prefetch.p0(ptr %pf_ptr, i32 1, i32 3, i32 1)
  %no_tomb = icmp eq i64 %tomb, 0
  br i1 %no_tomb, label %fast_probe, label %slow_probe
fast_probe:
  %fpos = phi i64 [ %pos0, %hash ], [ %fnpos, %fast_next_grp ]
  %fcg = getelementptr inbounds i8, ptr %ctrl, i64 %fpos
  %fm0 = call i64 @__zelo_swiss_match_byte(ptr %fcg, i8 %h2)
  %fhas_m = icmp ne i64 %fm0, 0
  br i1 %fhas_m, label %fast_check_m, label %fast_after_m
fast_check_m:
  %fmask = phi i64 [ %fm0, %fast_probe ], [ %fnmask, %fast_next_m ]
  %ftz = call i64 @llvm.cttz.i64(i64 %fmask, i1 true)
  %flane = lshr i64 %ftz, 2
  %fidx = add i64 %fpos, %flane
  %fep = getelementptr inbounds %ZeloMapKV, ptr %kvs, i64 %fidx
  %fek = load i64, ptr %fep, align 8
  %feq = icmp eq i64 %fek, %key
  br i1 %feq, label %fast_update, label %fast_next_m
fast_update:
  %fvp = getelementptr inbounds %ZeloMapKV, ptr %kvs, i64 %fidx, i32 1
  store i64 %val, ptr %fvp, align 8
  br label %done
fast_next_m:
  %fm_sub = sub i64 %fmask, 1
  %fnmask = and i64 %fmask, %fm_sub
  %fmore = icmp ne i64 %fnmask, 0
  br i1 %fmore, label %fast_check_m, label %fast_after_m
fast_after_m:
  %fem = call i64 @__zelo_swiss_match_byte(ptr %fcg, i8 -128)
  %fhas_e = icmp ne i64 %fem, 0
  br i1 %fhas_e, label %fast_insert, label %fast_next_grp
fast_insert:
  %fetz = call i64 @llvm.cttz.i64(i64 %fem, i1 true)
  %felane = lshr i64 %fetz, 2
  %fdst = add i64 %fpos, %felane
  %fdcp = getelementptr inbounds i8, ptr %ctrl, i64 %fdst
  store i8 %h2, ptr %fdcp, align 1
  %fdk = getelementptr inbounds %ZeloMapKV, ptr %kvs, i64 %fdst
  store i64 %key, ptr %fdk, align 8
  %fdv = getelementptr inbounds %ZeloMapKV, ptr %kvs, i64 %fdst, i32 1
  store i64 %val, ptr %fdv, align 8
  %flen0 = load i64, ptr %len_p, align 8
  %flen1 = add i64 %flen0, 1
  store i64 %flen1, ptr %len_p, align 8
  %fgl0 = load i64, ptr %gp, align 8
  %fgl1 = sub i64 %fgl0, 1
  store i64 %fgl1, ptr %gp, align 8
  br label %done
fast_next_grp:
  %fp_add = add i64 %fpos, 16
  %fp_ov = icmp eq i64 %fp_add, %cap
  %fnpos = select i1 %fp_ov, i64 0, i64 %fp_add
  br label %fast_probe
slow_probe:
  %spos = phi i64 [ %pos0, %hash ], [ %snpos, %slow_next_grp ]
  %fa_in = phi i64 [ -1, %hash ], [ %fa_next, %slow_next_grp ]
  %scg = getelementptr inbounds i8, ptr %ctrl, i64 %spos
  %sm0 = call i64 @__zelo_swiss_match_byte(ptr %scg, i8 %h2)
  %shas_m = icmp ne i64 %sm0, 0
  br i1 %shas_m, label %slow_check_m, label %slow_after_m
slow_check_m:
  %smask = phi i64 [ %sm0, %slow_probe ], [ %snmask, %slow_next_m ]
  %stz = call i64 @llvm.cttz.i64(i64 %smask, i1 true)
  %slane = lshr i64 %stz, 2
  %sidx = add i64 %spos, %slane
  %sep = getelementptr inbounds %ZeloMapKV, ptr %kvs, i64 %sidx
  %sek = load i64, ptr %sep, align 8
  %seq = icmp eq i64 %sek, %key
  br i1 %seq, label %slow_update, label %slow_next_m
slow_update:
  %svp = getelementptr inbounds %ZeloMapKV, ptr %kvs, i64 %sidx, i32 1
  store i64 %val, ptr %svp, align 8
  br label %done
slow_next_m:
  %sm_sub = sub i64 %smask, 1
  %snmask = and i64 %smask, %sm_sub
  %smore = icmp ne i64 %snmask, 0
  br i1 %smore, label %slow_check_m, label %slow_after_m
slow_after_m:
  %fa_unset = icmp eq i64 %fa_in, -1
  br i1 %fa_unset, label %slow_find_avail, label %slow_chk_emp
slow_find_avail:
  %sam = call i64 @__zelo_swiss_match_avail(ptr %scg)
  %shas_a = icmp ne i64 %sam, 0
  br i1 %shas_a, label %slow_set_avail, label %slow_chk_emp
slow_set_avail:
  %satz = call i64 @llvm.cttz.i64(i64 %sam, i1 true)
  %salane = lshr i64 %satz, 2
  %sa_idx = add i64 %spos, %salane
  br label %slow_chk_emp
slow_chk_emp:
  %fa_next = phi i64 [ %fa_in, %slow_after_m ], [ -1, %slow_find_avail ], [ %sa_idx, %slow_set_avail ]
  %sem = call i64 @__zelo_swiss_match_byte(ptr %scg, i8 -128)
  %shas_e = icmp ne i64 %sem, 0
  br i1 %shas_e, label %slow_insert, label %slow_next_grp
slow_insert:
  %sc_ptr = getelementptr inbounds i8, ptr %ctrl, i64 %fa_next
  %sc_old = load i8, ptr %sc_ptr, align 1
  %was_emp = icmp eq i8 %sc_old, -128
  br i1 %was_emp, label %dec_gl, label %dec_tomb
dec_gl:
  %sgl0 = load i64, ptr %gp, align 8
  %sgl1 = sub i64 %sgl0, 1
  store i64 %sgl1, ptr %gp, align 8
  br label %slow_store
dec_tomb:
  %st0 = load i64, ptr %tomb_p, align 8
  %st1 = sub i64 %st0, 1
  store i64 %st1, ptr %tomb_p, align 8
  br label %slow_store
slow_store:
  %sdcp = getelementptr inbounds i8, ptr %ctrl, i64 %fa_next
  store i8 %h2, ptr %sdcp, align 1
  %sdk = getelementptr inbounds %ZeloMapKV, ptr %kvs, i64 %fa_next
  store i64 %key, ptr %sdk, align 8
  %sdv = getelementptr inbounds %ZeloMapKV, ptr %kvs, i64 %fa_next, i32 1
  store i64 %val, ptr %sdv, align 8
  %slen0 = load i64, ptr %len_p, align 8
  %slen1 = add i64 %slen0, 1
  store i64 %slen1, ptr %len_p, align 8
  br label %done
slow_next_grp:
  %sp_add = add i64 %spos, 16
  %sp_ov = icmp eq i64 %sp_add, %cap
  %snpos = select i1 %sp_ov, i64 0, i64 %sp_add
  br label %slow_probe
done:
  ret void
}

define available_externally i64 @zelo_map_get_or_i64(ptr %mp, i64 %key, i64 %def_val) alwaysinline nounwind {
entry:
  %null = icmp eq ptr %mp, null
  br i1 %null, label %ret_def, label %chk_kind
chk_kind:
  %kp = getelementptr inbounds %ZeloMapLayout, ptr %mp, i32 0, i32 6
  %kis = load i64, ptr %kp, align 8
  %bad = icmp ne i64 %kis, 0
  br i1 %bad, label %mismatch, label %chk_len
mismatch:
  call void @zelo_map_key_mismatch_abort(ptr %mp, i64 0)
  unreachable
chk_len:
  %lp = getelementptr inbounds %ZeloMapLayout, ptr %mp, i32 0, i32 2
  %len = load i64, ptr %lp, align 8
  %empty = icmp eq i64 %len, 0
  br i1 %empty, label %ret_def, label %hash
hash:
  %ctrl_p = getelementptr inbounds %ZeloMapLayout, ptr %mp, i32 0, i32 0
  %ctrl = load ptr, ptr %ctrl_p, align 8
  %kvs_p = getelementptr inbounds %ZeloMapLayout, ptr %mp, i32 0, i32 1
  %kvs = load ptr, ptr %kvs_p, align 8
  %cap_p = getelementptr inbounds %ZeloMapLayout, ptr %mp, i32 0, i32 3
  %cap = load i64, ptr %cap_p, align 8
  %s0_p = getelementptr inbounds %ZeloMapLayout, ptr %mp, i32 0, i32 7
  %s0 = load i64, ptr %s0_p, align 8
  %x0 = xor i64 %key, %s0
  %x0_sh = lshr i64 %x0, 30
  %x1 = xor i64 %x0, %x0_sh
  %x2 = mul i64 %x1, -4658895280553007687
  %x2_sh = lshr i64 %x2, 27
  %h = xor i64 %x2, %x2_sh
  %h7 = and i64 %h, 127
  %h2 = trunc i64 %h7 to i8
  %h128 = zext i64 %h to i128
  %cap_grp = lshr i64 %cap, 4
  %c128 = zext i64 %cap_grp to i128
  %prod = mul nuw i128 %h128, %c128
  %pos128 = lshr i128 %prod, 64
  %pos_grp = trunc i128 %pos128 to i64
  %pos0 = shl i64 %pos_grp, 4
  %pf_ptr = getelementptr inbounds %ZeloMapKV, ptr %kvs, i64 %pos0
  call void @llvm.prefetch.p0(ptr %pf_ptr, i32 0, i32 3, i32 1)
  br label %probe
probe:
  %pos = phi i64 [ %pos0, %hash ], [ %npos, %next_grp ]
  %cg = getelementptr inbounds i8, ptr %ctrl, i64 %pos
  %m0 = call i64 @__zelo_swiss_match_byte(ptr %cg, i8 %h2)
  %has_m = icmp ne i64 %m0, 0
  br i1 %has_m, label %check_m, label %after_m
check_m:
  %mask = phi i64 [ %m0, %probe ], [ %nmask, %next_m ]
  %tz = call i64 @llvm.cttz.i64(i64 %mask, i1 true)
  %lane = lshr i64 %tz, 2
  %idx = add i64 %pos, %lane
  %ep = getelementptr inbounds %ZeloMapKV, ptr %kvs, i64 %idx
  %ek = load i64, ptr %ep, align 8
  %eq = icmp eq i64 %ek, %key
  br i1 %eq, label %found, label %next_m
found:
  %vp = getelementptr inbounds %ZeloMapKV, ptr %kvs, i64 %idx, i32 1
  %vv = load i64, ptr %vp, align 8
  ret i64 %vv
next_m:
  %m_sub = sub i64 %mask, 1
  %nmask = and i64 %mask, %m_sub
  %more = icmp ne i64 %nmask, 0
  br i1 %more, label %check_m, label %after_m
after_m:
  %em = call i64 @__zelo_swiss_match_byte(ptr %cg, i8 -128)
  %has_e = icmp ne i64 %em, 0
  br i1 %has_e, label %ret_def, label %next_grp
next_grp:
  %p_add = add i64 %pos, 16
  %p_ov = icmp eq i64 %p_add, %cap
  %npos = select i1 %p_ov, i64 0, i64 %p_add
  br label %probe
ret_def:
  ret i64 %def_val
}

define available_externally i8 @zelo_map_contains_i64(ptr %mp, i64 %key) alwaysinline nounwind {
entry:
  %null = icmp eq ptr %mp, null
  br i1 %null, label %ret0, label %chk_kind
chk_kind:
  %kp = getelementptr inbounds %ZeloMapLayout, ptr %mp, i32 0, i32 6
  %kis = load i64, ptr %kp, align 8
  %bad = icmp ne i64 %kis, 0
  br i1 %bad, label %mismatch, label %chk_len
mismatch:
  call void @zelo_map_key_mismatch_abort(ptr %mp, i64 0)
  unreachable
chk_len:
  %lp = getelementptr inbounds %ZeloMapLayout, ptr %mp, i32 0, i32 2
  %len = load i64, ptr %lp, align 8
  %empty = icmp eq i64 %len, 0
  br i1 %empty, label %ret0, label %hash
hash:
  %ctrl_p = getelementptr inbounds %ZeloMapLayout, ptr %mp, i32 0, i32 0
  %ctrl = load ptr, ptr %ctrl_p, align 8
  %kvs_p = getelementptr inbounds %ZeloMapLayout, ptr %mp, i32 0, i32 1
  %kvs = load ptr, ptr %kvs_p, align 8
  %cap_p = getelementptr inbounds %ZeloMapLayout, ptr %mp, i32 0, i32 3
  %cap = load i64, ptr %cap_p, align 8
  %s0_p = getelementptr inbounds %ZeloMapLayout, ptr %mp, i32 0, i32 7
  %s0 = load i64, ptr %s0_p, align 8
  %x0 = xor i64 %key, %s0
  %x0_sh = lshr i64 %x0, 30
  %x1 = xor i64 %x0, %x0_sh
  %x2 = mul i64 %x1, -4658895280553007687
  %x2_sh = lshr i64 %x2, 27
  %h = xor i64 %x2, %x2_sh
  %h7 = and i64 %h, 127
  %h2 = trunc i64 %h7 to i8
  %h128 = zext i64 %h to i128
  %cap_grp = lshr i64 %cap, 4
  %c128 = zext i64 %cap_grp to i128
  %prod = mul nuw i128 %h128, %c128
  %pos128 = lshr i128 %prod, 64
  %pos_grp = trunc i128 %pos128 to i64
  %pos0 = shl i64 %pos_grp, 4
  %pf_ptr = getelementptr inbounds %ZeloMapKV, ptr %kvs, i64 %pos0
  call void @llvm.prefetch.p0(ptr %pf_ptr, i32 0, i32 3, i32 1)
  br label %probe
probe:
  %pos = phi i64 [ %pos0, %hash ], [ %npos, %next_grp ]
  %cg = getelementptr inbounds i8, ptr %ctrl, i64 %pos
  %m0 = call i64 @__zelo_swiss_match_byte(ptr %cg, i8 %h2)
  %has_m = icmp ne i64 %m0, 0
  br i1 %has_m, label %check_m, label %after_m
check_m:
  %mask = phi i64 [ %m0, %probe ], [ %nmask, %next_m ]
  %tz = call i64 @llvm.cttz.i64(i64 %mask, i1 true)
  %lane = lshr i64 %tz, 2
  %idx = add i64 %pos, %lane
  %ep = getelementptr inbounds %ZeloMapKV, ptr %kvs, i64 %idx
  %ek = load i64, ptr %ep, align 8
  %eq = icmp eq i64 %ek, %key
  br i1 %eq, label %found, label %next_m
found:
  ret i8 1
next_m:
  %m_sub = sub i64 %mask, 1
  %nmask = and i64 %mask, %m_sub
  %more = icmp ne i64 %nmask, 0
  br i1 %more, label %check_m, label %after_m
after_m:
  %em = call i64 @__zelo_swiss_match_byte(ptr %cg, i8 -128)
  %has_e = icmp ne i64 %em, 0
  br i1 %has_e, label %ret0, label %next_grp
next_grp:
  %p_add = add i64 %pos, 16
  %p_ov = icmp eq i64 %p_add, %cap
  %npos = select i1 %p_ov, i64 0, i64 %p_add
  br label %probe
ret0:
  ret i8 0
}

define available_externally i8 @zelo_map_remove_i64(ptr %mp, i64 %key) alwaysinline nounwind {
entry:
  %null = icmp eq ptr %mp, null
  br i1 %null, label %ret0, label %chk_kind
chk_kind:
  %kp = getelementptr inbounds %ZeloMapLayout, ptr %mp, i32 0, i32 6
  %kis = load i64, ptr %kp, align 8
  %bad = icmp ne i64 %kis, 0
  br i1 %bad, label %mismatch, label %chk_len
mismatch:
  call void @zelo_map_key_mismatch_abort(ptr %mp, i64 0)
  unreachable
chk_len:
  %lp = getelementptr inbounds %ZeloMapLayout, ptr %mp, i32 0, i32 2
  %len = load i64, ptr %lp, align 8
  %empty = icmp eq i64 %len, 0
  br i1 %empty, label %ret0, label %hash
hash:
  %ctrl_p = getelementptr inbounds %ZeloMapLayout, ptr %mp, i32 0, i32 0
  %ctrl = load ptr, ptr %ctrl_p, align 8
  %kvs_p = getelementptr inbounds %ZeloMapLayout, ptr %mp, i32 0, i32 1
  %kvs = load ptr, ptr %kvs_p, align 8
  %cap_p = getelementptr inbounds %ZeloMapLayout, ptr %mp, i32 0, i32 3
  %cap = load i64, ptr %cap_p, align 8
  %tomb_p = getelementptr inbounds %ZeloMapLayout, ptr %mp, i32 0, i32 5
  %s0_p = getelementptr inbounds %ZeloMapLayout, ptr %mp, i32 0, i32 7
  %s0 = load i64, ptr %s0_p, align 8
  %x0 = xor i64 %key, %s0
  %x0_sh = lshr i64 %x0, 30
  %x1 = xor i64 %x0, %x0_sh
  %x2 = mul i64 %x1, -4658895280553007687
  %x2_sh = lshr i64 %x2, 27
  %h = xor i64 %x2, %x2_sh
  %h7 = and i64 %h, 127
  %h2 = trunc i64 %h7 to i8
  %h128 = zext i64 %h to i128
  %cap_grp = lshr i64 %cap, 4
  %c128 = zext i64 %cap_grp to i128
  %prod = mul nuw i128 %h128, %c128
  %pos128 = lshr i128 %prod, 64
  %pos_grp = trunc i128 %pos128 to i64
  %pos0 = shl i64 %pos_grp, 4
  %pf_ptr = getelementptr inbounds %ZeloMapKV, ptr %kvs, i64 %pos0
  call void @llvm.prefetch.p0(ptr %pf_ptr, i32 0, i32 3, i32 1)
  br label %probe
probe:
  %pos = phi i64 [ %pos0, %hash ], [ %npos, %next_grp ]
  %cg = getelementptr inbounds i8, ptr %ctrl, i64 %pos
  %m0 = call i64 @__zelo_swiss_match_byte(ptr %cg, i8 %h2)
  %has_m = icmp ne i64 %m0, 0
  br i1 %has_m, label %check_m, label %after_m
check_m:
  %mask = phi i64 [ %m0, %probe ], [ %nmask, %next_m ]
  %tz = call i64 @llvm.cttz.i64(i64 %mask, i1 true)
  %lane = lshr i64 %tz, 2
  %idx = add i64 %pos, %lane
  %ep = getelementptr inbounds %ZeloMapKV, ptr %kvs, i64 %idx
  %ek = load i64, ptr %ep, align 8
  %eq = icmp eq i64 %ek, %key
  br i1 %eq, label %found, label %next_m
found:
  %fdp = getelementptr inbounds i8, ptr %ctrl, i64 %idx
  store i8 -2, ptr %fdp, align 1
  %t0 = load i64, ptr %tomb_p, align 8
  %t1 = add i64 %t0, 1
  store i64 %t1, ptr %tomb_p, align 8
  %l0 = load i64, ptr %lp, align 8
  %l1 = sub i64 %l0, 1
  store i64 %l1, ptr %lp, align 8
  ret i8 1
next_m:
  %m_sub = sub i64 %mask, 1
  %nmask = and i64 %mask, %m_sub
  %more = icmp ne i64 %nmask, 0
  br i1 %more, label %check_m, label %after_m
after_m:
  %em = call i64 @__zelo_swiss_match_byte(ptr %cg, i8 -128)
  %has_e = icmp ne i64 %em, 0
  br i1 %has_e, label %ret0, label %next_grp
next_grp:
  %p_add = add i64 %pos, 16
  %p_ov = icmp eq i64 %p_add, %cap
  %npos = select i1 %p_ov, i64 0, i64 %p_add
  br label %probe
ret0:
  ret i8 0
}
"#;
