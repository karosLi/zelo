use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt::Write;

use zelo_syntax::ast::{AssignOp, BinOp, ExecSpace, ParamMode, ReduceOp, UnaryOp};
use zelo_syntax::diag::Span;
use zelo_syntax::hir::*;
use zelo_verify::ProofReport;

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
    emit_llvm_ir_with_metal(prog, proofs, None).ir
}

pub fn emit_llvm_ir_with_metal(
    prog: &HirProgram,
    proofs: &ProofReport,
    aot_metallib: Option<&[u8]>,
) -> EmittedLlvm {
    let mut ctx = ModuleCtx::new(prog, proofs, false);
    let ir = ctx.emit_module(aot_metallib);
    let combined_msl = ctx.build_combined_msl();
    EmittedLlvm { ir, combined_msl }
}

pub fn emit_llvm_ir_for_library(
    prog: &HirProgram,
    proofs: &ProofReport,
    aot_metallib: Option<&[u8]>,
) -> EmittedLlvm {
    let mut ctx = ModuleCtx::new(prog, proofs, true);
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

    // Runtime unified-memory & GPU sync helpers
    out.push_str("/* Runtime lifecycle, 16 KiB page-aligned Unified Memory, and Metal 4 synchronization */\n");
    out.push_str("void  zelo_lib_init(void);\n");
    out.push_str("void* zelo_alloc_unified(size_t bytes);\n");
    out.push_str("void  zelo_free_unified(void* ptr);\n");
    if uses_gpu {
        out.push_str("void  zelo_gpu_sync(void);\n\n");
    } else {
        out.push_str("void  zelo_gpu_sync(void); /* no-op on CPU-only libraries */\n\n");
    }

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
    exported_names: HashSet<String>,
    table_map: HashMap<String, &'a HirTable>,
    pub(crate) struct_map: HashMap<String, &'a HirStruct>,
    enum_map: HashMap<String, &'a HirEnum>,
    fn_map: HashMap<String, &'a HirFn>,
    tail_fns: BTreeSet<String>,
    fresh_return_fns: HashSet<String>,
    consts_i64: HashMap<String, i64>,
    consts_f64: HashMap<String, f64>,

    globals: String,
    outlined_fns: String,
    msl_kernels: Vec<String>,
    str_seq: usize,
    par_seq: usize,
    gpu_seq: usize,
    uses_gpu: bool,
}

impl<'a> ModuleCtx<'a> {
    fn new(prog: &'a HirProgram, proofs: &'a ProofReport, is_library: bool) -> Self {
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
        let mut fresh_return_fns = HashSet::new();
        for f in &prog.functions {
            fn_map.insert(f.name.clone(), f);
            // Exported C ABI functions MUST stay on standard C calling convention (`ccc`), never `fastcc`!
            if block_has_become(&f.body) && !exported_names.contains(&f.name) {
                tail_fns.insert(f.name.clone());
            }
        }
        // Greatest fixpoint computation of functions guaranteed to return a freshly allocated
        // (unaliased) Vec/table/Map handle across EVERY return path (including recursive factories!).
        for f in &prog.functions {
            if matches!(f.ret_ty, Ty::Vec(_) | Ty::Table(_) | Ty::Map(_, _)) {
                fresh_return_fns.insert(f.name.clone());
            }
        }
        loop {
            let mut changed = false;
            for f in &prog.functions {
                if fresh_return_fns.contains(&f.name)
                    && !fn_returns_fresh_owned_handle(f, &fresh_return_fns)
                {
                    fresh_return_fns.remove(&f.name);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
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
        Self {
            prog,
            proofs,
            is_library,
            exported_names,
            table_map,
            struct_map,
            enum_map,
            fn_map,
            tail_fns,
            fresh_return_fns,
            consts_i64,
            consts_f64,
            globals: String::new(),
            outlined_fns: String::new(),
            msl_kernels: Vec::new(),
            str_seq: 0,
            par_seq: 0,
            gpu_seq: 0,
            uses_gpu: crate::program_uses_gpu(prog),
        }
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
        out.push_str("; Zelo LLVM 22 IR (SoA noalias align 64 + Octagon DBM Elision + Multicore)\n\n");

        // Core container type: `%ZeloVec = { i64 len, i64 cap, ptr data }`
        out.push_str("%ZeloVec = type { i64, i64, ptr }\n");

        // User monomorphized structs
        for s in &self.prog.structs {
            let fields: Vec<String> = s.fields.iter().map(|(_, ty)| llvm_ty(ty)).collect();
            let _ = writeln!(out, "%struct.{} = type {{ {} }}", s.name, fields.join(", "));
        }

        // User monomorphized tagged-union enums: `{ i64 tag, [N x i64] payload }`
        for e in &self.prog.enums {
            let max_slots = e.variants.iter().map(|(_, f)| f.len()).max().unwrap_or(1).max(1);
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
declare void @zelo_assert_fail(i64) noreturn
declare void @zelo_bounds_trap(i64, i64) noreturn
declare void @zelo_div0_trap(i64) noreturn
declare void @zelo_contract_trap(i64) noreturn
declare void @zelo_alloc_trap(i64) noreturn
declare i64 @zelo_clock_ns()
declare noalias align 64 ptr @zelo_alloc_aligned(i64)
declare noalias align 64 ptr @zelo_alloc_zeroed(i64)
declare noalias align 64 ptr @zelo_realloc_aligned(ptr, i64, i64)
declare void @zelo_free_aligned(ptr)
declare void @zelo_map_free(ptr)
declare i64 @zelo_str_mark()
declare void @zelo_str_release(i64)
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
declare void @zelo_map_insert(ptr, i64, i64, i64)
declare i64 @zelo_map_get_or(ptr, i64, i64, i64)
declare i8 @zelo_map_contains(ptr, i64, i64)
declare i8 @zelo_map_remove(ptr, i64, i64)
declare i64 @zelo_map_len(ptr)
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
            format!(
                r#"
define i32 @main(i32 %argc, ptr %argv) {{
entry:
  call void @zelo_set_args(i32 %argc, ptr %argv)
{}  %ret = call i64 @zl_main()
  %code = trunc i64 %ret to i32
  ret i32 %code
}}
"#,
                metallib_init
            )
        };

        out.push_str(&self.globals);
        out.push_str(&metallib_glob);
        out.push('\n');
        out.push_str(&self.outlined_fns);
        out.push('\n');
        out.push_str(&fns_ir);
        out.push_str(&entry_wrapper);
        out
    }

    fn emit_fn(&mut self, func: &HirFn) -> String {
        let llvm_name = if func.name == "main" {
            "zl_main".to_string()
        } else {
            format!("zl_{}", func.name)
        };
        let is_tail = self.tail_fns.contains(&func.name);
        let cc = if is_tail && func.name != "main" { "fastcc " } else { "" };

        let mut param_strs = Vec::new();
        for p in &func.params {
            let pty = if is_by_ref_param(p) {
                "ptr".to_string()
            } else {
                llvm_ty(&p.ty)
            };
            param_strs.push(format!("{} %arg_{}", pty, p.name));
        }

        let escaped_vars = collect_escaped_vars(func);
        let fn_has_gpu = crate::block_uses_gpu(&func.body);
        let needs_entry_sync = self.uses_gpu && !fn_has_gpu && block_touches_containers(&func.body);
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
            loop_stack: Vec::new(),
            terminated: false,
            pinned_table_cols: HashMap::new(),
            pinned_table_lens: HashMap::new(),
            pinned_vec_ptrs: HashMap::new(),
            pinned_vec_lens: HashMap::new(),
            pinned_scalars: HashMap::new(),
            current_ensures: func.ensures.clone(),
            escaped_vars,
            drop_scopes: Vec::new(),
            gpu_dirty: fn_has_gpu,
            in_loop_depth: 0,
        };
        if needs_entry_sync {
            fg.body.push_str("  call void @zelo_gpu_sync()\n");
        }

        for p in &func.params {
            if is_by_ref_param(p) {
                // Parameter passed as pointer to caller's slot
                fg.locals.insert(
                    p.name.clone(),
                    LocalSlot {
                        ptr: format!("%arg_{}", p.name),
                        ty: p.ty.clone(),
                    },
                );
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
            let ok = fg.emit_expr(req);
            let l_ok = fg.fresh_lbl("req_ok");
            let l_fail = fg.fresh_lbl("req_fail");
            let _ = writeln!(fg.body, "  br i1 {}, label %{}, label %{}", ok, l_ok, l_fail);
            let _ = writeln!(fg.body, "{}:", l_fail);
            let _ = writeln!(fg.body, "  call void @zelo_contract_trap(i64 {})", req.span.line);
            let _ = writeln!(fg.body, "  unreachable");
            let _ = writeln!(fg.body, "{}:", l_ok);
        }

        let use_fn_str_arena = block_allocates_strings(&func.body)
            && !ty_may_contain_str(
                &func.ret_ty,
                &fg.mctx.struct_map,
                &fg.mctx.enum_map,
                &fg.mctx.table_map,
            )
            && !block_may_escape_str(&func.body, &HashSet::new());
        fg.push_drop_scope(false, use_fn_str_arena);

        let tail_val = fg.emit_block_raw(&func.body);
        if !fg.terminated {
            if func.ret_ty == Ty::Void {
                fg.pop_and_emit_drop_scope();
                fg.body.push_str("  ret void\n");
            } else if let Some(v) = tail_val {
                fg.emit_ensures_check(&v);
                fg.pop_and_emit_drop_scope();
                let _ = writeln!(fg.body, "  ret {} {}", llvm_ty(&func.ret_ty), v);
            } else {
                let z = zero_literal(&func.ret_ty);
                fg.emit_ensures_check(&z);
                fg.pop_and_emit_drop_scope();
                let _ = writeln!(fg.body, "  ret {} {}", llvm_ty(&func.ret_ty), z);
            }
        } else {
            fg.drop_scopes.pop();
        }

        let mut res = String::new();
        let linkage = if func.name == "main" || fg.mctx.exported_names.contains(&func.name) {
            ""
        } else {
            "internal "
        };
        let attrs = if func.name.contains("__spec_") {
            " alwaysinline nounwind"
        } else {
            " nounwind"
        };
        let _ = writeln!(
            res,
            "define {}{}{} @{}({}){} {{",
            linkage,
            cc,
            llvm_ty(&func.ret_ty),
            llvm_name,
            param_strs.join(", "),
            attrs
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
struct DropScope {
    is_loop_scope: bool,
    owned_drops: Vec<(String, Ty)>,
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
    /// Read-only scalar captures passed directly by value into SIMD kernels!
    pinned_scalars: HashMap<String, (String, Ty)>,
    current_ensures: Vec<HirExpr>,
    /// Variables whose heap handles escape or alias and must not be deterministically dropped.
    escaped_vars: HashSet<String>,
    /// LIFO stack of deterministic RAII drop scopes + thread-local scoped string arenas.
    drop_scopes: Vec<DropScope>,
    /// True iff async Metal GPU work may still be in flight for this function's CPU accesses.
    gpu_dirty: bool,
    in_loop_depth: usize,
}

impl<'a, 'b> FnGen<'a, 'b> {
    pub(crate) fn emit_gpu_sync_if_dirty(&mut self) {
        if self.gpu_dirty && self.pinned_vec_ptrs.is_empty() && self.pinned_table_cols.is_empty() {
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
        !self.pinned_table_cols.is_empty() || !self.pinned_vec_ptrs.is_empty()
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
        match ty {
            Ty::Vec(_) => {
                let dp = self.fresh_tmp();
                let data = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 2", dp, slot_ptr);
                let _ = writeln!(self.body, "  {} = load ptr, ptr {}", data, dp);
                let _ = writeln!(self.body, "  call void @zelo_free_aligned(ptr {})", data);
            }
            Ty::Table(tname) => {
                let ncols = self.mctx.table_map.get(tname).map(|t| t.columns.len()).unwrap_or(0);
                for ci in 0..ncols {
                    let cp = self.fresh_tmp();
                    let col = self.fresh_tmp();
                    let _ = writeln!(
                        self.body,
                        "  {} = getelementptr inbounds %table.{}, ptr {}, i32 0, i32 {}",
                        cp, tname, slot_ptr, ci + 2
                    );
                    let _ = writeln!(self.body, "  {} = load ptr, ptr {}", col, cp);
                    let _ = writeln!(self.body, "  call void @zelo_free_aligned(ptr {})", col);
                }
            }
            Ty::Map(_, _) => {
                let mp = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = load ptr, ptr {}", mp, slot_ptr);
                let _ = writeln!(self.body, "  call void @zelo_map_free(ptr {})", mp);
            }
            _ => {}
        }
    }

    fn emit_scope_cleanup(&mut self, scope: &DropScope) {
        for (slot_ptr, ty) in scope.owned_drops.iter().rev() {
            self.emit_single_drop(slot_ptr, ty);
        }
        if let Some(ref mark_slot) = scope.str_mark_slot {
            let m = self.fresh_tmp();
            let _ = writeln!(self.body, "  {} = load i64, ptr {}", m, mark_slot);
            let _ = writeln!(self.body, "  call void @zelo_str_release(i64 {})", m);
        }
    }

    fn pop_and_emit_drop_scope(&mut self) {
        if let Some(scope) = self.drop_scopes.pop() {
            if !self.terminated {
                self.emit_scope_cleanup(&scope);
            }
        }
    }

    fn emit_all_active_drops(&mut self) {
        let scopes: Vec<DropScope> = self.drop_scopes.iter().rev().cloned().collect();
        for s in &scopes {
            self.emit_scope_cleanup(s);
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
            self.emit_scope_cleanup(s);
        }
    }

    fn emit_block_raw(&mut self, blk: &HirBlock) -> Option<String> {
        for stmt in &blk.stmts {
            if self.terminated {
                break;
            }
            self.emit_stmt(stmt);
        }
        if !self.terminated {
            if let Some(t) = &blk.tail_expr {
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
            let ok = self.emit_expr(ens);
            let l_ok = self.fresh_lbl("ens_ok");
            let l_fail = self.fresh_lbl("ens_fail");
            let _ = writeln!(self.body, "  br i1 {}, label %{}, label %{}", ok, l_ok, l_fail);
            let _ = writeln!(self.body, "{}:", l_fail);
            let _ = writeln!(self.body, "  call void @zelo_contract_trap(i64 {})", ens.span.line);
            let _ = writeln!(self.body, "  unreachable");
            let _ = writeln!(self.body, "{}:", l_ok);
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
    ) -> String {
        let proved_nz = check_proof && self.is_div0_proved(span);
        if !proved_nz {
            let is_zero = self.fresh_tmp();
            let l_ok = self.fresh_lbl("div_nz");
            let l_trap = self.fresh_lbl("div_zero");
            let _ = writeln!(self.body, "  {} = icmp eq {} {}, 0", is_zero, lty, rv);
            let _ = writeln!(self.body, "  br i1 {}, label %{}, label %{}", is_zero, l_trap, l_ok);
            let _ = writeln!(self.body, "{}:", l_trap);
            let _ = writeln!(self.body, "  call void @zelo_div0_trap(i64 {})", span.line);
            let _ = writeln!(self.body, "  unreachable");
            let _ = writeln!(self.body, "{}:", l_ok);
        }
        let need_ovf = matches!(lty, "i64" | "i32")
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
            let _ = writeln!(self.body, "  br i1 {}, label %{}, label %{}", ovf, l_trap, l_ok);
            let _ = writeln!(self.body, "{}:", l_trap);
            let _ = writeln!(self.body, "  call void @zelo_div0_trap(i64 {})", span.line);
            let _ = writeln!(self.body, "  unreachable");
            let _ = writeln!(self.body, "{}:", l_ok);
        }
        let res = self.fresh_tmp();
        let inst = if is_rem { "srem" } else { "sdiv" };
        let _ = writeln!(self.body, "  {} = {} {} {}, {}", res, inst, lty, lv, rv);
        res
    }

    fn emit_nonneg_alloc_check(&mut self, cap_v: &str, line: u32) {
        let neg = self.fresh_tmp();
        let l_ok = self.fresh_lbl("alloc_ok");
        let l_trap = self.fresh_lbl("alloc_neg");
        let _ = writeln!(self.body, "  {} = icmp slt i64 {}, 0", neg, cap_v);
        let _ = writeln!(self.body, "  br i1 {}, label %{}, label %{}", neg, l_trap, l_ok);
        let _ = writeln!(self.body, "{}:", l_trap);
        let _ = writeln!(self.body, "  call void @zelo_alloc_trap(i64 {})", line);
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

    fn emit_block(&mut self, blk: &HirBlock) -> Option<String> {
        self.push_drop_scope(false, false);
        let tail = self.emit_block_raw(blk);
        self.pop_and_emit_drop_scope();
        tail
    }

    fn emit_loop_body_scoped(&mut self, body: &HirBlock) {
        let can_str_arena = !self.is_in_outlined_kernel()
            && block_allocates_strings(body)
            && !ty_may_contain_str(
                &self.ret_ty,
                &self.mctx.struct_map,
                &self.mctx.enum_map,
                &self.mctx.table_map,
            )
            && !block_may_escape_str(body, &collect_block_local_names(body));
        self.push_drop_scope(true, can_str_arena);
        let _ = self.emit_block_raw(body);
        self.pop_and_emit_drop_scope();
    }

    fn emit_stmt(&mut self, stmt: &HirStmt) {
        match stmt {
            HirStmt::Let { name, ty, value, .. } => {
                let v = self.emit_expr(value);
                if self.terminated {
                    return;
                }
                let slot = self.alloca_entry(name, ty);
                let _ = writeln!(self.body, "  store {} {}, ptr {}", llvm_ty(ty), v, slot);
                self.locals.insert(name.clone(), LocalSlot { ptr: slot.clone(), ty: ty.clone() });
                if !self.is_in_outlined_kernel()
                    && matches!(ty, Ty::Vec(_) | Ty::Table(_) | Ty::Map(_, _))
                    && !self.escaped_vars.contains(name)
                    && is_fresh_owning_expr(value, &self.mctx.fresh_return_fns)
                {
                    if let Some(scope) = self.drop_scopes.last_mut() {
                        scope.owned_drops.push((slot, ty.clone()));
                    }
                }
            }
            HirStmt::Assign { target, op, value, span } => {
                let rhs = self.emit_expr(value);
                if self.terminated {
                    return;
                }
                match target {
                    HirLValue::Var { name, ty, .. } => {
                        let ptr = self.locals[name].ptr.clone();
                        let final_v = if matches!(op, AssignOp::Assign) {
                            rhs
                        } else {
                            let cur = self.fresh_tmp();
                            let _ = writeln!(self.body, "  {} = load {}, ptr {}", cur, llvm_ty(ty), ptr);
                            self.emit_assign_arith(*op, ty, &cur, &rhs, *span)
                        };
                        let _ = writeln!(self.body, "  store {} {}, ptr {}", llvm_ty(ty), final_v, ptr);
                    }
                    HirLValue::Field { base, field, ty, .. } => {
                        if let HirLValue::Var { name, ty: Ty::Struct(sname), .. } = base.as_ref() {
                            let fidx = self.mctx.struct_map[sname]
                                .fields
                                .iter()
                                .position(|(n, _)| n == field)
                                .unwrap_or(0);
                            let base_ptr = self.locals[name].ptr.clone();
                            let fptr = self.fresh_tmp();
                            let _ = writeln!(
                                self.body,
                                "  {} = getelementptr inbounds %struct.{}, ptr {}, i32 0, i32 {}",
                                fptr, sname, base_ptr, fidx
                            );
                            let final_v = if matches!(op, AssignOp::Assign) {
                                rhs
                            } else {
                                let cur = self.fresh_tmp();
                                let _ = writeln!(self.body, "  {} = load {}, ptr {}", cur, llvm_ty(ty), fptr);
                                self.emit_assign_arith(*op, ty, &cur, &rhs, *span)
                            };
                            let _ = writeln!(self.body, "  store {} {}, ptr {}", llvm_ty(ty), final_v, fptr);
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
                            self.emit_table_bounds_check(table_var, table_name, &idx_v);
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
                    HirLValue::VecIndex { base, elem_ty, index, span: lv_span } => {
                        if let HirLValue::Var { name, .. } = base.as_ref() {
                            self.emit_gpu_sync_if_dirty();
                            let idx_v = self.emit_expr(index);
                            let data_ptr = self.load_vec_data_ptr(name);
                            if !self.is_bounds_proved(*lv_span) {
                                self.emit_vec_bounds_check(name, &idx_v);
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
                            let final_v = if matches!(op, AssignOp::Assign) {
                                rhs
                            } else {
                                let cur = self.fresh_tmp();
                                let _ = writeln!(self.body, "  {} = load {}, ptr {}", cur, llvm_ty(elem_ty), elem_ptr);
                                self.emit_assign_arith(*op, elem_ty, &cur, &rhs, *span)
                            };
                            let _ = writeln!(self.body, "  store {} {}, ptr {}", llvm_ty(elem_ty), final_v, elem_ptr);
                        }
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

                let _ = writeln!(self.body, "{}:", l_step);
                let i_cur = self.fresh_tmp();
                let i_next = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = load i64, ptr {}", i_cur, iv_slot);
                let _ = writeln!(self.body, "  {} = add nsw i64 {}, 1", i_next, i_cur);
                let _ = writeln!(self.body, "  store i64 {}, ptr {}", i_next, iv_slot);
                let _ = writeln!(self.body, "  br label %{}", l_cond);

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
                    let rv = self.emit_expr(v);
                    self.emit_ensures_check(&rv);
                    self.emit_all_active_drops();
                    let _ = writeln!(self.body, "  ret {} {}", llvm_ty(&self.ret_ty), rv);
                } else {
                    self.emit_all_active_drops();
                    self.body.push_str("  ret void\n");
                }
                self.terminated = true;
            }
            HirStmt::Become { callee, args, .. } => {
                let target_params: Vec<bool> = self
                    .mctx
                    .fn_map
                    .get(callee)
                    .map(|f| f.params.iter().map(is_by_ref_param).collect())
                    .unwrap_or_default();
                let mut arg_strs = Vec::new();
                let mut uses_local_alloca = false;
                for (idx, (mode, a)) in args.iter().enumerate() {
                    let pass_ref = target_params.get(idx).copied().unwrap_or_else(|| {
                        matches!(mode, ParamMode::Mut | ParamMode::Ref)
                            || matches!(a.ty, Ty::Table(_) | Ty::Vec(_) | Ty::Slice(_))
                    });
                    if pass_ref {
                        if let HirExprKind::Var(n) = &a.kind {
                            let p = self.locals[n].ptr.clone();
                            if !p.starts_with("%arg_") {
                                uses_local_alloca = true;
                            }
                            arg_strs.push(format!("ptr {}", p));
                            continue;
                        }
                        let v = self.emit_expr(a);
                        let ltty = llvm_ty(&a.ty);
                        let tmp_slot = self.alloca_entry("become_ref", &a.ty);
                        let _ = writeln!(self.body, "  store {} {}, ptr {}", ltty, v, tmp_slot);
                        uses_local_alloca = true;
                        arg_strs.push(format!("ptr {}", tmp_slot));
                        continue;
                    }
                    let v = self.emit_expr(a);
                    arg_strs.push(format!("{} {}", llvm_ty(&a.ty), v));
                }
                let llvm_callee = format!("zl_{}", callee);
                let cc = if self.mctx.tail_fns.contains(callee) { "fastcc " } else { "" };
                let must_check_or_drop = !self.current_ensures.is_empty() || self.has_active_cleanups();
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
                    if must_check_or_drop {
                        self.emit_all_active_drops();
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
                    if must_check_or_drop {
                        self.emit_ensures_check(&res);
                        self.emit_all_active_drops();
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
                let _ = writeln!(self.body, "  call void @zelo_assert_fail(i64 {})", span.line);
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
                let _ = self.emit_expr(e);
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
                        let is_slice = matches!(
                            self.locals.get(vec_var).map(|s| &s.ty),
                            Some(Ty::Slice(_))
                        );
                        let len_field = if is_slice { 0 } else { 1 };
                        let cap_p = self.fresh_tmp();
                        let cap_v = self.fresh_tmp();
                        let bytes_v = self.fresh_tmp();
                        let _ = writeln!(
                            self.body,
                            "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 {}",
                            cap_p, slot, len_field
                        );
                        let _ = writeln!(self.body, "  {} = load i64, ptr {}", cap_v, cap_p);
                        let _ = writeln!(
                            self.body,
                            "  {} = mul i64 {}, {}",
                            bytes_v,
                            cap_v,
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
            loop_stack: Vec::new(),
            terminated: false,
            pinned_table_cols: pinned_t,
            pinned_table_lens: pinned_t_lens,
            pinned_vec_ptrs: pinned_v,
            pinned_vec_lens: pinned_v_lens,
            pinned_scalars: pinned_s,
            current_ensures: Vec::new(),
            escaped_vars: HashSet::new(),
            drop_scopes: Vec::new(),
            gpu_dirty: false,
            in_loop_depth: 0,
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
            loop_stack: Vec::new(),
            terminated: false,
            pinned_table_cols: pinned_t,
            pinned_table_lens: pinned_t_lens,
            pinned_vec_ptrs: pinned_v,
            pinned_vec_lens: pinned_v_lens,
            pinned_scalars: pinned_s,
            current_ensures: Vec::new(),
            escaped_vars: HashSet::new(),
            drop_scopes: Vec::new(),
            gpu_dirty: false,
            in_loop_depth: 0,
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
            match op {
                ReduceOp::Add => {
                    let _ = writeln!(inner_fg.body, "  {} = fadd fast double {}, {}", acc_next, acc_cur, item);
                }
                ReduceOp::Mul => {
                    let _ = writeln!(inner_fg.body, "  {} = fmul fast double {}, {}", acc_next, acc_cur, item);
                }
                ReduceOp::Min => {
                    let _ = writeln!(inner_fg.body, "  {} = call fast double @llvm.minnum.f64(double {}, double {})", acc_next, acc_cur, item);
                }
                ReduceOp::Max => {
                    let _ = writeln!(inner_fg.body, "  {} = call fast double @llvm.maxnum.f64(double {}, double {})", acc_next, acc_cur, item);
                }
                ReduceOp::BitXor => {
                    let _ = writeln!(inner_fg.body, "  {} = fadd fast double {}, {}", acc_next, acc_cur, item);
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
            if is_slice {
                kernel_params.push(format!("ptr {}", pname));
            } else if has_slice_capture {
                kernel_params.push(format!("ptr align 64 {}", pname));
            } else {
                kernel_params.push(format!("ptr noalias align 64 {}", pname));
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

    fn emit_table_bounds_check(&mut self, table_var: &str, table_name: &str, idx_v: &str) {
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
        let _ = writeln!(self.body, "  br i1 {}, label %{}, label %{}", ok, l_ok, l_trap);
        let _ = writeln!(self.body, "{}:", l_trap);
        let _ = writeln!(self.body, "  call void @zelo_bounds_trap(i64 {}, i64 {})", idx_v, len_v);
        self.body.push_str("  unreachable\n");
        let _ = writeln!(self.body, "{}:", l_ok);
    }

    fn emit_vec_bounds_check(&mut self, vec_var: &str, idx_v: &str) {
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
        let _ = writeln!(self.body, "  br i1 {}, label %{}, label %{}", ok, l_ok, l_trap);
        let _ = writeln!(self.body, "{}:", l_trap);
        let _ = writeln!(self.body, "  call void @zelo_bounds_trap(i64 {}, i64 {})", idx_v, len_v);
        self.body.push_str("  unreachable\n");
        let _ = writeln!(self.body, "{}:", l_ok);
    }

    fn emit_assign_arith(&mut self, op: AssignOp, ty: &Ty, lhs: &str, rhs: &str, span: Span) -> String {
        let is_fp = ty.is_float();
        let lty = llvm_ty(ty);
        if !is_fp && matches!(op, AssignOp::DivAssign) {
            return self.emit_safe_int_div_rem(false, &lty, lhs, rhs, span, false, None);
        }
        let res = self.fresh_tmp();
        let inst = if is_fp {
            match op {
                AssignOp::AddAssign => "fadd fast",
                AssignOp::SubAssign => "fsub fast",
                AssignOp::MulAssign => "fmul fast",
                AssignOp::DivAssign => "fdiv fast",
                AssignOp::Assign => unreachable!(),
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
                    "sitofp"
                } else if inner.ty.is_float() && to.is_int() {
                    "fptosi"
                } else if inner.ty.is_float() && to.is_float() {
                    if inner.ty.byte_size() < to.byte_size() {
                        "fpext"
                    } else {
                        "fptrunc"
                    }
                } else if inner.ty.byte_size() < to.byte_size() {
                    "sext"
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
                    match op {
                        BinOp::Add => writeln!(self.body, "  {} = fadd fast {} {}, {}", res, lty, lv, rv).unwrap(),
                        BinOp::Sub => writeln!(self.body, "  {} = fsub fast {} {}, {}", res, lty, lv, rv).unwrap(),
                        BinOp::Mul => writeln!(self.body, "  {} = fmul fast {} {}, {}", res, lty, lv, rv).unwrap(),
                        BinOp::Div => writeln!(self.body, "  {} = fdiv fast {} {}, {}", res, lty, lv, rv).unwrap(),
                        BinOp::Eq => writeln!(self.body, "  {} = fcmp oeq {} {}, {}", res, lty, lv, rv).unwrap(),
                        BinOp::Ne => writeln!(self.body, "  {} = fcmp one {} {}, {}", res, lty, lv, rv).unwrap(),
                        BinOp::Lt => writeln!(self.body, "  {} = fcmp olt {} {}, {}", res, lty, lv, rv).unwrap(),
                        BinOp::Le => writeln!(self.body, "  {} = fcmp ole {} {}, {}", res, lty, lv, rv).unwrap(),
                        BinOp::Gt => writeln!(self.body, "  {} = fcmp ogt {} {}, {}", res, lty, lv, rv).unwrap(),
                        BinOp::Ge => writeln!(self.body, "  {} = fcmp oge {} {}, {}", res, lty, lv, rv).unwrap(),
                        _ => {}
                    }
                } else {
                    match op {
                        BinOp::Add => writeln!(self.body, "  {} = add {} {}, {}", res, lty, lv, rv).unwrap(),
                        BinOp::Sub => writeln!(self.body, "  {} = sub {} {}, {}", res, lty, lv, rv).unwrap(),
                        BinOp::Mul => writeln!(self.body, "  {} = mul {} {}, {}", res, lty, lv, rv).unwrap(),
                        BinOp::Div => {
                            let rc = if let HirExprKind::IntLit(v) = rhs.kind { Some(v) } else { None };
                            return self.emit_safe_int_div_rem(false, lty, &lv, &rv, expr.span, true, rc);
                        }
                        BinOp::Rem => {
                            let rc = if let HirExprKind::IntLit(v) = rhs.kind { Some(v) } else { None };
                            return self.emit_safe_int_div_rem(true, lty, &lv, &rv, expr.span, true, rc);
                        }
                        BinOp::BitAnd | BinOp::And => writeln!(self.body, "  {} = and {} {}, {}", res, lty, lv, rv).unwrap(),
                        BinOp::BitOr | BinOp::Or => writeln!(self.body, "  {} = or {} {}, {}", res, lty, lv, rv).unwrap(),
                        BinOp::BitXor => writeln!(self.body, "  {} = xor {} {}, {}", res, lty, lv, rv).unwrap(),
                        BinOp::Shl => writeln!(self.body, "  {} = shl {} {}, {}", res, lty, lv, rv).unwrap(),
                        BinOp::Shr => writeln!(self.body, "  {} = ashr {} {}, {}", res, lty, lv, rv).unwrap(),
                        BinOp::Eq => writeln!(self.body, "  {} = icmp eq {} {}, {}", res, lty, lv, rv).unwrap(),
                        BinOp::Ne => writeln!(self.body, "  {} = icmp ne {} {}, {}", res, lty, lv, rv).unwrap(),
                        BinOp::Lt => writeln!(self.body, "  {} = icmp slt {} {}, {}", res, lty, lv, rv).unwrap(),
                        BinOp::Le => writeln!(self.body, "  {} = icmp sle {} {}, {}", res, lty, lv, rv).unwrap(),
                        BinOp::Gt => writeln!(self.body, "  {} = icmp sgt {} {}, {}", res, lty, lv, rv).unwrap(),
                        BinOp::Ge => writeln!(self.body, "  {} = icmp sge {} {}, {}", res, lty, lv, rv).unwrap(),
                    }
                }
                res
            }
            HirExprKind::Call { callee, args } => self.emit_call(callee, args, &expr.ty),
            HirExprKind::StructLit { name, fields } => {
                let sdecl = self.mctx.struct_map[name];
                let mut cur = "undef".to_string();
                for (idx, (fname, fty)) in sdecl.fields.iter().enumerate() {
                    if let Some((_, fexpr)) = fields.iter().find(|(n, _)| n == fname) {
                        let fv = self.emit_expr(fexpr);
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
            HirExprKind::VecNew { elem_ty, capacity, zeroed } => {
                let cap_v = match capacity {
                    Some(c) => {
                        let cv = self.emit_expr(c);
                        self.emit_nonneg_alloc_check(&cv, expr.span.line);
                        cv
                    }
                    None => "8".to_string(),
                };
                let esize = elem_ty.byte_size().max(1) as i64;
                let bytes = self.fresh_tmp();
                let data = self.fresh_tmp();
                let _ = writeln!(self.body, "  {} = mul i64 {}, {}", bytes, cap_v, esize);
                let alloc_fn = if *zeroed { "@zelo_alloc_zeroed" } else { "@zelo_alloc_aligned" };
                let _ = writeln!(self.body, "  {} = call ptr {}(i64 {})", data, alloc_fn, bytes);
                let init_len = if *zeroed { cap_v.clone() } else { "0".to_string() };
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
                    let v = self.emit_expr(vec);
                    let lv = self.fresh_tmp();
                    let _ = writeln!(self.body, "  {} = extractvalue %ZeloVec {}, 0", lv, v);
                    lv
                }
            }
            HirExprKind::VecPush { vec, value } => {
                let val = self.emit_expr(value);
                if let HirExprKind::Var(n) = &vec.kind {
                    let slot = self.locals[n].ptr.clone();
                    let elem_ty = match &self.locals[n].ty {
                        Ty::Vec(t) => (**t).clone(),
                        _ => Ty::I64,
                    };
                    let esize = elem_ty.byte_size().max(1) as i64;
                    let len_p = self.fresh_tmp();
                    let cap_p = self.fresh_tmp();
                    let data_p = self.fresh_tmp();
                    let len_v = self.fresh_tmp();
                    let cap_v = self.fresh_tmp();
                    let need_grow = self.fresh_tmp();
                    let l_grow = self.fresh_lbl("vgrow");
                    let l_put = self.fresh_lbl("vput");
                    let _ = writeln!(self.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 0", len_p, slot);
                    let _ = writeln!(self.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 1", cap_p, slot);
                    let _ = writeln!(self.body, "  {} = getelementptr inbounds %ZeloVec, ptr {}, i32 0, i32 2", data_p, slot);
                    let _ = writeln!(self.body, "  {} = load i64, ptr {}", len_v, len_p);
                    let _ = writeln!(self.body, "  {} = load i64, ptr {}", cap_v, cap_p);
                    let _ = writeln!(self.body, "  {} = icmp sge i64 {}, {}", need_grow, len_v, cap_v);
                    let _ = writeln!(self.body, "  br i1 {}, label %{}, label %{}", need_grow, l_grow, l_put);

                    let _ = writeln!(self.body, "{}:", l_grow);
                    let cap2 = self.fresh_tmp();
                    let new_cap = self.fresh_tmp();
                    let old_b = self.fresh_tmp();
                    let new_b = self.fresh_tmp();
                    let old_ptr = self.fresh_tmp();
                    let new_ptr = self.fresh_tmp();
                    let _ = writeln!(self.body, "  {} = mul i64 {}, 2", cap2, cap_v);
                    let _ = writeln!(self.body, "  {} = add i64 {}, 8", new_cap, cap2);
                    let _ = writeln!(self.body, "  {} = mul i64 {}, {}", old_b, cap_v, esize);
                    let _ = writeln!(self.body, "  {} = mul i64 {}, {}", new_b, new_cap, esize);
                    let _ = writeln!(self.body, "  {} = load ptr, ptr {}", old_ptr, data_p);
                    let _ = writeln!(self.body, "  {} = call ptr @zelo_realloc_aligned(ptr {}, i64 {}, i64 {})", new_ptr, old_ptr, old_b, new_b);
                    let _ = writeln!(self.body, "  store i64 {}, ptr {}", new_cap, cap_p);
                    let _ = writeln!(self.body, "  store ptr {}, ptr {}", new_ptr, data_p);
                    let _ = writeln!(self.body, "  br label %{}", l_put);

                    let _ = writeln!(self.body, "{}:", l_put);
                    let dp = self.fresh_tmp();
                    let ep = self.fresh_tmp();
                    let len_next = self.fresh_tmp();
                    let _ = writeln!(self.body, "  {} = load ptr, ptr {}", dp, data_p);
                    let _ = writeln!(self.body, "  {} = getelementptr inbounds {}, ptr {}, i64 {}", ep, llvm_ty(&elem_ty), dp, len_v);
                    let _ = writeln!(self.body, "  store {} {}, ptr {}", llvm_ty(&elem_ty), val, ep);
                    let _ = writeln!(self.body, "  {} = add i64 {}, 1", len_next, len_v);
                    let _ = writeln!(self.body, "  store i64 {}, ptr {}", len_next, len_p);
                }
                "0".to_string()
            }
            HirExprKind::VecIndex { vec, index } => {
                self.emit_gpu_sync_if_dirty();
                let idx_v = self.emit_expr(index);
                if let HirExprKind::Var(n) = &vec.kind {
                    let dp = self.load_vec_data_ptr(n);
                    if !self.is_bounds_proved(expr.span) {
                        self.emit_vec_bounds_check(n, &idx_v);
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
                    res
                } else {
                    let vv = self.emit_expr(vec);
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
                        let _ = writeln!(self.body, "  br i1 {}, label %{}, label %{}", oob, l_trap, l_ok);
                        let _ = writeln!(self.body, "{}:", l_trap);
                        let _ = writeln!(self.body, "  call void @zelo_bounds_trap(i64 {}, i64 {})", idx_v, lv);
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
                    res
                }
            }
            HirExprKind::TableNew { table_name, capacity, zeroed } => {
                let cap_v = self.emit_expr(capacity);
                self.emit_nonneg_alloc_check(&cap_v, expr.span.line);
                let cols: Vec<Ty> = self.mctx.table_map[table_name]
                    .columns
                    .iter()
                    .map(|(_, t)| t.clone())
                    .collect();
                let alloc_fn = if *zeroed { "@zelo_alloc_zeroed" } else { "@zelo_alloc_aligned" };
                let init_len = if *zeroed { cap_v.clone() } else { "0".to_string() };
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
                cur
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
                    let _ = writeln!(self.body, "  br i1 {}, label %{}, label %{}", oob, l_trap, l_ok);
                    let _ = writeln!(self.body, "{}:", l_trap);
                    let _ = writeln!(self.body, "  call void @zelo_bounds_trap(i64 {}, i64 {})", len_v, cap_v);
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
                        self.emit_table_bounds_check(n, table_name, &idx_v);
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
            }
            HirExprKind::Match { scrutinee, arms } => {
                let sv = self.emit_expr(scrutinee);
                let is_void = expr.ty == Ty::Void;
                let res_slot = if !is_void {
                    let s = self.alloca_entry("match_res", &expr.ty);
                    let _ = writeln!(
                        self.body,
                        "  store {} {}, ptr {}",
                        llvm_ty(&expr.ty),
                        zero_literal(&expr.ty),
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
                    let mut saved_locals = Vec::new();
                    if let HirPattern::Variant { enum_name, bindings, .. } = &arm.pattern {
                        for (bidx, (bname, bty)) in bindings.iter().enumerate() {
                            if bname == "_" {
                                continue;
                            }
                            let raw = self.fresh_tmp();
                            let _ = writeln!(
                                self.body,
                                "  {} = extractvalue %enum.{} {}, 1, {}",
                                raw, enum_name, sv, bidx
                            );
                            let unpacked = self.unpack_i64_to_ty(&raw, bty);
                            let bslot = self.alloca_entry(bname, bty);
                            let _ = writeln!(self.body, "  store {} {}, ptr {}", llvm_ty(bty), unpacked, bslot);
                            let prev = self.locals.insert(bname.clone(), LocalSlot { ptr: bslot, ty: bty.clone() });
                            saved_locals.push((bname.clone(), prev));
                        }
                    }
                    if let Some(av) = self.emit_block(&arm.body) {
                        if !self.terminated {
                            if let Some(ref rs) = res_slot {
                                let _ = writeln!(self.body, "  store {} {}, ptr {}", llvm_ty(&expr.ty), av, rs);
                            }
                        }
                    }
                    for (bname, prev) in saved_locals {
                        if let Some(p) = prev {
                            self.locals.insert(bname, p);
                        } else {
                            self.locals.remove(&bname);
                        }
                    }
                    if !self.terminated {
                        let _ = writeln!(self.body, "  br label %{}", l_end);
                    }
                }

                let _ = writeln!(self.body, "{}:", l_end);
                self.terminated = false;
                if let Some(rs) = res_slot {
                    let r = self.fresh_tmp();
                    let _ = writeln!(self.body, "  {} = load {}, ptr {}", r, llvm_ty(&expr.ty), rs);
                    r
                } else {
                    "0".to_string()
                }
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
                    let _ = writeln!(self.body, "  br i1 {}, label %{}, label %{}", bad, l_trap, l_ok);
                    let _ = writeln!(self.body, "{}:", l_trap);
                    let _ = writeln!(self.body, "  call void @zelo_bounds_trap(i64 {}, i64 {})", hi, base_len);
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
                let cv = self.emit_expr(cond);
                let is_void = expr.ty == Ty::Void;
                let res_slot = if !is_void {
                    let s = self.alloca_entry("if_res", &expr.ty);
                    let _ = writeln!(
                        self.body,
                        "  store {} {}, ptr {}",
                        llvm_ty(&expr.ty),
                        zero_literal(&expr.ty),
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
                if let Some(tv) = self.emit_block(then_block) {
                    if !self.terminated {
                        if let Some(ref rs) = res_slot {
                            let ctv = self.coerce_val(&tv, &then_block.ty, &expr.ty);
                            let _ = writeln!(self.body, "  store {} {}, ptr {}", llvm_ty(&expr.ty), ctv, rs);
                        }
                    }
                }
                let then_term = self.terminated;
                if !then_term {
                    let _ = writeln!(self.body, "  br label %{}", l_end);
                }

                let _ = writeln!(self.body, "{}:", l_else);
                self.terminated = false;
                if let Some(ev) = self.emit_block(else_block) {
                    if !self.terminated {
                        if let Some(ref rs) = res_slot {
                            let cev = self.coerce_val(&ev, &else_block.ty, &expr.ty);
                            let _ = writeln!(self.body, "  store {} {}, ptr {}", llvm_ty(&expr.ty), cev, rs);
                        }
                    }
                }
                let else_term = self.terminated;
                if !else_term {
                    let _ = writeln!(self.body, "  br label %{}", l_end);
                }

                self.terminated = then_term && else_term;
                if self.terminated {
                    return zero_literal(&expr.ty);
                }
                let _ = writeln!(self.body, "{}:", l_end);
                if let Some(rs) = res_slot {
                    let r = self.fresh_tmp();
                    let _ = writeln!(self.body, "  {} = load {}, ptr {}", r, llvm_ty(&expr.ty), rs);
                    r
                } else {
                    "0".to_string()
                }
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
                let kis = self.emit_expr(&args[3].1);
                let _ = writeln!(
                    self.body,
                    "  call void @zelo_map_insert(ptr {}, i64 {}, i64 {}, i64 {})",
                    m, k_bits, v_bits, kis
                );
                return "0".to_string();
            }
            "__map_get_or" => {
                let m = self.emit_expr(&args[0].1);
                let k = self.emit_expr(&args[1].1);
                let k_bits = self.pack_val_to_i64(&k, &args[1].1.ty);
                let def = self.emit_expr(&args[2].1);
                let def_bits = self.pack_val_to_i64(&def, &args[2].1.ty);
                let kis = self.emit_expr(&args[3].1);
                let raw = self.fresh_tmp();
                let _ = writeln!(
                    self.body,
                    "  {} = call i64 @zelo_map_get_or(ptr {}, i64 {}, i64 {}, i64 {})",
                    raw, m, k_bits, def_bits, kis
                );
                return self.unpack_i64_to_ty(&raw, ret_ty);
            }
            "__map_contains" => {
                let m = self.emit_expr(&args[0].1);
                let k = self.emit_expr(&args[1].1);
                let k_bits = self.pack_val_to_i64(&k, &args[1].1.ty);
                let kis = self.emit_expr(&args[2].1);
                let r8 = self.fresh_tmp();
                let r1 = self.fresh_tmp();
                let _ = writeln!(
                    self.body,
                    "  {} = call i8 @zelo_map_contains(ptr {}, i64 {}, i64 {})",
                    r8, m, k_bits, kis
                );
                let _ = writeln!(self.body, "  {} = icmp ne i8 {}, 0", r1, r8);
                return r1;
            }
            "__map_remove" => {
                let m = self.emit_expr(&args[0].1);
                let k = self.emit_expr(&args[1].1);
                let k_bits = self.pack_val_to_i64(&k, &args[1].1.ty);
                let kis = self.emit_expr(&args[2].1);
                let r8 = self.fresh_tmp();
                let r1 = self.fresh_tmp();
                let _ = writeln!(
                    self.body,
                    "  {} = call i8 @zelo_map_remove(ptr {}, i64 {}, i64 {})",
                    r8, m, k_bits, kis
                );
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
        let target_params: Vec<bool> = self
            .mctx
            .fn_map
            .get(callee)
            .map(|f| f.params.iter().map(is_by_ref_param).collect())
            .unwrap_or_default();

        let mut arg_strs = Vec::new();
        for (idx, (_, a)) in args.iter().enumerate() {
            let pass_ref = target_params.get(idx).copied().unwrap_or(false);
            if pass_ref {
                if let HirExprKind::Var(n) = &a.kind {
                    arg_strs.push(format!("ptr {}", self.locals[n].ptr));
                    continue;
                }
                let v = self.emit_expr(a);
                let ltty = llvm_ty(&a.ty);
                let tmp_slot = self.alloca_entry("arg_ref", &a.ty);
                let _ = writeln!(self.body, "  store {} {}, ptr {}", ltty, v, tmp_slot);
                arg_strs.push(format!("ptr {}", tmp_slot));
                continue;
            }
            let v = self.emit_expr(a);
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

fn is_by_ref_param(p: &HirParam) -> bool {
    matches!(p.mode, ParamMode::Mut | ParamMode::Ref)
        || matches!(p.ty, Ty::Table(_) | Ty::Vec(_) | Ty::Slice(_))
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
// Conservative Escape Analysis & Fresh-Ownership Helpers (Deterministic Drop)
// ---------------------------------------------------------------------------

fn is_fresh_owning_expr(expr: &HirExpr, fresh_return_fns: &HashSet<String>) -> bool {
    match &expr.kind {
        HirExprKind::VecNew { .. } | HirExprKind::TableNew { .. } => true,
        HirExprKind::Call { callee, .. } => {
            matches!(
                callee.as_str(),
                "__map_new"
                    | "fs_read_bytes"
                    | "fs_read_u8_slice"
                    | "fs_read_f16_slice"
                    | "fs_read_f32_slice"
            ) || fresh_return_fns.contains(callee)
        }
        _ => false,
    }
}

/// Positive soundness proof that EVERY return path of `f` produces a freshly allocated,
/// unaliased `Vec`/`table`/`Map` handle (tracking local fresh bindings through statements;
/// `let b = a; b` for borrowed `a` is NEVER classified as fresh -> eliminates Double-Free!).
fn fn_returns_fresh_owned_handle(f: &HirFn, known_fresh_fns: &HashSet<String>) -> bool {
    if !matches!(f.ret_ty, Ty::Vec(_) | Ty::Table(_) | Ty::Map(_, _)) {
        return false;
    }
    let mut fresh_vars: HashSet<String> = HashSet::new();
    let mut non_fresh_vars: HashSet<String> = HashSet::new();
    for p in &f.params {
        non_fresh_vars.insert(p.name.clone());
    }
    block_strictly_returns_fresh(&f.body, true, &mut fresh_vars, &mut non_fresh_vars, known_fresh_fns)
}

fn block_strictly_returns_fresh(
    blk: &HirBlock,
    need_tail: bool,
    fresh_vars: &mut HashSet<String>,
    non_fresh_vars: &mut HashSet<String>,
    known_fresh_fns: &HashSet<String>,
) -> bool {
    for s in &blk.stmts {
        match s {
            HirStmt::Let { name, value, .. } => {
                if !expr_nested_returns_fresh(value, fresh_vars, non_fresh_vars, known_fresh_fns) {
                    return false;
                }
                let is_fresh = expr_strictly_fresh(value, fresh_vars, known_fresh_fns);
                if is_fresh && !non_fresh_vars.contains(name) {
                    fresh_vars.insert(name.clone());
                } else {
                    fresh_vars.remove(name);
                    non_fresh_vars.insert(name.clone());
                }
            }
            HirStmt::Assign { target, value, .. } => {
                if !expr_nested_returns_fresh(value, fresh_vars, non_fresh_vars, known_fresh_fns) {
                    return false;
                }
                if let HirLValue::Var { name, .. } = target {
                    if !expr_strictly_fresh(value, fresh_vars, known_fresh_fns) {
                        fresh_vars.remove(name);
                        non_fresh_vars.insert(name.clone());
                    }
                }
            }
            HirStmt::Return { value: Some(v), .. } => {
                if !expr_nested_returns_fresh(v, fresh_vars, non_fresh_vars, known_fresh_fns) {
                    return false;
                }
                if !expr_strictly_fresh(v, fresh_vars, known_fresh_fns) {
                    return false;
                }
            }
            HirStmt::Return { value: None, .. } => return false,
            HirStmt::Become { callee, args, .. } => {
                for (_, a) in args {
                    if !expr_nested_returns_fresh(a, fresh_vars, non_fresh_vars, known_fresh_fns) {
                        return false;
                    }
                }
                if !known_fresh_fns.contains(callee) {
                    return false;
                }
            }
            HirStmt::If { cond, then_block, else_block, .. } => {
                if !expr_nested_returns_fresh(cond, fresh_vars, non_fresh_vars, known_fresh_fns) {
                    return false;
                }
                let mut tf = fresh_vars.clone();
                let mut tn = non_fresh_vars.clone();
                if !block_strictly_returns_fresh(then_block, false, &mut tf, &mut tn, known_fresh_fns) {
                    return false;
                }
                if let Some(eb) = else_block {
                    let mut ef = fresh_vars.clone();
                    let mut en = non_fresh_vars.clone();
                    if !block_strictly_returns_fresh(eb, false, &mut ef, &mut en, known_fresh_fns) {
                        return false;
                    }
                    fresh_vars.retain(|k| tf.contains(k) && ef.contains(k));
                    non_fresh_vars.extend(tn);
                    non_fresh_vars.extend(en);
                } else {
                    fresh_vars.retain(|k| tf.contains(k));
                    non_fresh_vars.extend(tn);
                }
            }
            HirStmt::While { cond, body, .. } => {
                if !expr_nested_returns_fresh(cond, fresh_vars, non_fresh_vars, known_fresh_fns) {
                    return false;
                }
                let mut bf = fresh_vars.clone();
                let mut bn = non_fresh_vars.clone();
                if !block_strictly_returns_fresh(body, false, &mut bf, &mut bn, known_fresh_fns) {
                    return false;
                }
                fresh_vars.retain(|k| bf.contains(k));
                non_fresh_vars.extend(bn);
            }
            HirStmt::ForRange { start, end, body, .. } => {
                if !expr_nested_returns_fresh(start, fresh_vars, non_fresh_vars, known_fresh_fns)
                    || !expr_nested_returns_fresh(end, fresh_vars, non_fresh_vars, known_fresh_fns)
                {
                    return false;
                }
                let mut bf = fresh_vars.clone();
                let mut bn = non_fresh_vars.clone();
                if !block_strictly_returns_fresh(body, false, &mut bf, &mut bn, known_fresh_fns) {
                    return false;
                }
                fresh_vars.retain(|k| bf.contains(k));
                non_fresh_vars.extend(bn);
            }
            HirStmt::GpuFor2D { r_start, r_end, c_start, c_end, body, .. } => {
                if !expr_nested_returns_fresh(r_start, fresh_vars, non_fresh_vars, known_fresh_fns)
                    || !expr_nested_returns_fresh(r_end, fresh_vars, non_fresh_vars, known_fresh_fns)
                    || !expr_nested_returns_fresh(c_start, fresh_vars, non_fresh_vars, known_fresh_fns)
                    || !expr_nested_returns_fresh(c_end, fresh_vars, non_fresh_vars, known_fresh_fns)
                {
                    return false;
                }
                let mut bf = fresh_vars.clone();
                let mut bn = non_fresh_vars.clone();
                if !block_strictly_returns_fresh(body, false, &mut bf, &mut bn, known_fresh_fns) {
                    return false;
                }
                fresh_vars.retain(|k| bf.contains(k));
                non_fresh_vars.extend(bn);
            }
            HirStmt::Expr(e) | HirStmt::Assert { cond: e, .. } => {
                if !expr_nested_returns_fresh(e, fresh_vars, non_fresh_vars, known_fresh_fns) {
                    return false;
                }
            }
            _ => {}
        }
    }
    if let Some(t) = &blk.tail_expr {
        if !expr_nested_returns_fresh(t, fresh_vars, non_fresh_vars, known_fresh_fns) {
            return false;
        }
        if need_tail {
            return expr_strictly_fresh(t, fresh_vars, known_fresh_fns);
        }
    }
    true
}

fn expr_nested_returns_fresh(
    expr: &HirExpr,
    fresh_vars: &HashSet<String>,
    non_fresh_vars: &HashSet<String>,
    known_fresh_fns: &HashSet<String>,
) -> bool {
    match &expr.kind {
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            if !expr_nested_returns_fresh(cond, fresh_vars, non_fresh_vars, known_fresh_fns) {
                return false;
            }
            let mut tf = fresh_vars.clone();
            let mut tn = non_fresh_vars.clone();
            let mut ef = fresh_vars.clone();
            let mut en = non_fresh_vars.clone();
            block_strictly_returns_fresh(then_block, false, &mut tf, &mut tn, known_fresh_fns)
                && block_strictly_returns_fresh(else_block, false, &mut ef, &mut en, known_fresh_fns)
        }
        HirExprKind::Match { scrutinee, arms } => {
            if !expr_nested_returns_fresh(scrutinee, fresh_vars, non_fresh_vars, known_fresh_fns) {
                return false;
            }
            for arm in arms {
                let mut af = fresh_vars.clone();
                let mut an = non_fresh_vars.clone();
                if !block_strictly_returns_fresh(&arm.body, false, &mut af, &mut an, known_fresh_fns) {
                    return false;
                }
            }
            true
        }
        HirExprKind::Binary { lhs, rhs, .. } => {
            expr_nested_returns_fresh(lhs, fresh_vars, non_fresh_vars, known_fresh_fns)
                && expr_nested_returns_fresh(rhs, fresh_vars, non_fresh_vars, known_fresh_fns)
        }
        HirExprKind::Unary { operand, .. }
        | HirExprKind::Cast { expr: operand, .. }
        | HirExprKind::Field { base: operand, .. }
        | HirExprKind::VecLen { vec: operand }
        | HirExprKind::TableLen { table: operand, .. }
        | HirExprKind::StrLen { str_expr: operand } => {
            expr_nested_returns_fresh(operand, fresh_vars, non_fresh_vars, known_fresh_fns)
        }
        HirExprKind::Call { args, .. } => args
            .iter()
            .all(|(_, a)| expr_nested_returns_fresh(a, fresh_vars, non_fresh_vars, known_fresh_fns)),
        HirExprKind::StructLit { fields, .. } => fields
            .iter()
            .all(|(_, v)| expr_nested_returns_fresh(v, fresh_vars, non_fresh_vars, known_fresh_fns)),
        HirExprKind::EnumLit { payload, .. } => payload
            .iter()
            .all(|v| expr_nested_returns_fresh(v, fresh_vars, non_fresh_vars, known_fresh_fns)),
        HirExprKind::VecPush { vec, value } | HirExprKind::VecIndex { vec, index: value } => {
            expr_nested_returns_fresh(vec, fresh_vars, non_fresh_vars, known_fresh_fns)
                && expr_nested_returns_fresh(value, fresh_vars, non_fresh_vars, known_fresh_fns)
        }
        HirExprKind::TablePush { table, values, .. } => {
            expr_nested_returns_fresh(table, fresh_vars, non_fresh_vars, known_fresh_fns)
                && values
                    .iter()
                    .all(|v| expr_nested_returns_fresh(v, fresh_vars, non_fresh_vars, known_fresh_fns))
        }
        HirExprKind::TableColIndex { table, index, .. } => {
            expr_nested_returns_fresh(table, fresh_vars, non_fresh_vars, known_fresh_fns)
                && expr_nested_returns_fresh(index, fresh_vars, non_fresh_vars, known_fresh_fns)
        }
        HirExprKind::StrSlice { base, start, end }
        | HirExprKind::VecSlice { base, start, end } => {
            expr_nested_returns_fresh(base, fresh_vars, non_fresh_vars, known_fresh_fns)
                && expr_nested_returns_fresh(start, fresh_vars, non_fresh_vars, known_fresh_fns)
                && expr_nested_returns_fresh(end, fresh_vars, non_fresh_vars, known_fresh_fns)
        }
        HirExprKind::StrInterp { parts } => parts.iter().all(|p| match p {
            HirInterpPart::Lit(_) => true,
            HirInterpPart::Expr(e) => expr_nested_returns_fresh(e, fresh_vars, non_fresh_vars, known_fresh_fns),
        }),
        HirExprKind::ParReduce { init, start, end, body, .. } => {
            if !expr_nested_returns_fresh(init, fresh_vars, non_fresh_vars, known_fresh_fns)
                || !expr_nested_returns_fresh(start, fresh_vars, non_fresh_vars, known_fresh_fns)
                || !expr_nested_returns_fresh(end, fresh_vars, non_fresh_vars, known_fresh_fns)
            {
                return false;
            }
            let mut bf = fresh_vars.clone();
            let mut bn = non_fresh_vars.clone();
            block_strictly_returns_fresh(body, false, &mut bf, &mut bn, known_fresh_fns)
        }
        _ => true,
    }
}

fn expr_strictly_fresh(
    expr: &HirExpr,
    fresh_vars: &HashSet<String>,
    known_fresh_fns: &HashSet<String>,
) -> bool {
    match &expr.kind {
        HirExprKind::VecNew { .. } | HirExprKind::TableNew { .. } => true,
        HirExprKind::Call { callee, .. } => {
            matches!(
                callee.as_str(),
                "__map_new"
                    | "fs_read_bytes"
                    | "fs_read_u8_slice"
                    | "fs_read_f16_slice"
                    | "fs_read_f32_slice"
            ) || known_fresh_fns.contains(callee)
        }
        HirExprKind::Var(n) => fresh_vars.contains(n),
        HirExprKind::IfExpr { then_block, else_block, .. } => {
            let mut tf = fresh_vars.clone();
            let mut tn = HashSet::new();
            let mut ef = fresh_vars.clone();
            let mut en = HashSet::new();
            block_strictly_returns_fresh(then_block, true, &mut tf, &mut tn, known_fresh_fns)
                && block_strictly_returns_fresh(else_block, true, &mut ef, &mut en, known_fresh_fns)
        }
        HirExprKind::Match { arms, .. } => arms.iter().all(|a| {
            let mut af = fresh_vars.clone();
            let mut an = HashSet::new();
            block_strictly_returns_fresh(&a.body, true, &mut af, &mut an, known_fresh_fns)
        }),
        _ => false,
    }
}

fn collect_escaped_vars(func: &HirFn) -> HashSet<String> {
    let mut escaped = HashSet::new();
    let mut seen_decls = HashSet::new();
    for p in &func.params {
        escaped.insert(p.name.clone());
        seen_decls.insert(p.name.clone());
    }
    collect_escaped_block(&func.body, true, &mut seen_decls, &mut escaped);
    escaped
}

fn mark_direct_vars_escaped(expr: &HirExpr, escaped: &mut HashSet<String>) {
    match &expr.kind {
        HirExprKind::Var(n) => {
            escaped.insert(n.clone());
        }
        HirExprKind::Field { base, .. } => mark_direct_vars_escaped(base, escaped),
        HirExprKind::StructLit { fields, .. } => {
            for (_, f) in fields {
                mark_direct_vars_escaped(f, escaped);
            }
        }
        HirExprKind::EnumLit { payload, .. } => {
            for p in payload {
                mark_direct_vars_escaped(p, escaped);
            }
        }
        HirExprKind::IfExpr { then_block, else_block, .. } => {
            if let Some(t) = &then_block.tail_expr {
                mark_direct_vars_escaped(t, escaped);
            }
            if let Some(e) = &else_block.tail_expr {
                mark_direct_vars_escaped(e, escaped);
            }
        }
        HirExprKind::Match { arms, .. } => {
            for a in arms {
                if let Some(t) = &a.body.tail_expr {
                    mark_direct_vars_escaped(t, escaped);
                }
            }
        }
        _ => {}
    }
}

fn collect_escaped_block(
    blk: &HirBlock,
    tail_escapes: bool,
    seen_decls: &mut HashSet<String>,
    escaped: &mut HashSet<String>,
) {
    for stmt in &blk.stmts {
        match stmt {
            HirStmt::Let { name, value, .. } => {
                // Shadowing an already-declared variable name disables drop conservatively
                if !seen_decls.insert(name.clone()) {
                    escaped.insert(name.clone());
                }
                // `let b = a` or `let b = if ... { a } else { ... }` aliases `a`
                mark_direct_vars_escaped(value, escaped);
                collect_escaped_expr(value, seen_decls, escaped);
            }
            HirStmt::Assign { target, value, .. } => {
                if let HirLValue::Var { name, .. } = target {
                    // Whole-variable reassignment would overwrite previous handle without dropping it
                    escaped.insert(name.clone());
                }
                mark_direct_vars_escaped(value, escaped);
                collect_escaped_expr(value, seen_decls, escaped);
            }
            HirStmt::If { cond, then_block, else_block, .. } => {
                collect_escaped_expr(cond, seen_decls, escaped);
                collect_escaped_block(then_block, false, seen_decls, escaped);
                if let Some(eb) = else_block {
                    collect_escaped_block(eb, false, seen_decls, escaped);
                }
            }
            HirStmt::While { cond, body, .. } => {
                collect_escaped_expr(cond, seen_decls, escaped);
                collect_escaped_block(body, false, seen_decls, escaped);
            }
            HirStmt::ForRange { start, end, body, .. } => {
                collect_escaped_expr(start, seen_decls, escaped);
                collect_escaped_expr(end, seen_decls, escaped);
                collect_escaped_block(body, false, seen_decls, escaped);
            }
            HirStmt::GpuFor2D { r_start, r_end, c_start, c_end, body, .. } => {
                collect_escaped_expr(r_start, seen_decls, escaped);
                collect_escaped_expr(r_end, seen_decls, escaped);
                collect_escaped_expr(c_start, seen_decls, escaped);
                collect_escaped_expr(c_end, seen_decls, escaped);
                collect_escaped_block(body, false, seen_decls, escaped);
            }
            HirStmt::Return { value: Some(v), .. } => {
                mark_direct_vars_escaped(v, escaped);
                collect_escaped_expr(v, seen_decls, escaped);
            }
            HirStmt::Become { args, .. } => {
                for (_, a) in args {
                    mark_direct_vars_escaped(a, escaped);
                    collect_escaped_expr(a, seen_decls, escaped);
                }
            }
            HirStmt::Assert { cond, .. } | HirStmt::Expr(cond) => {
                collect_escaped_expr(cond, seen_decls, escaped);
            }
            _ => {}
        }
    }
    if let Some(t) = &blk.tail_expr {
        if tail_escapes {
            mark_direct_vars_escaped(t, escaped);
        }
        collect_escaped_expr(t, seen_decls, escaped);
    }
}

fn collect_escaped_expr(
    expr: &HirExpr,
    seen_decls: &mut HashSet<String>,
    escaped: &mut HashSet<String>,
) {
    match &expr.kind {
        HirExprKind::Binary { lhs, rhs, .. } => {
            collect_escaped_expr(lhs, seen_decls, escaped);
            collect_escaped_expr(rhs, seen_decls, escaped);
        }
        HirExprKind::Unary { operand, .. } | HirExprKind::Cast { expr: operand, .. } => {
            collect_escaped_expr(operand, seen_decls, escaped);
        }
        HirExprKind::Call { callee, args } => {
            for (idx, (mode, a)) in args.iter().enumerate() {
                if matches!(mode, ParamMode::Take)
                    || (callee == "__map_insert" && (idx == 1 || idx == 2))
                {
                    mark_direct_vars_escaped(a, escaped);
                }
                collect_escaped_expr(a, seen_decls, escaped);
            }
        }
        HirExprKind::StructLit { fields, .. } => {
            for (_, f) in fields {
                mark_direct_vars_escaped(f, escaped);
                collect_escaped_expr(f, seen_decls, escaped);
            }
        }
        HirExprKind::EnumLit { payload, .. } => {
            for p in payload {
                mark_direct_vars_escaped(p, escaped);
                collect_escaped_expr(p, seen_decls, escaped);
            }
        }
        HirExprKind::VecPush { vec, value } => {
            mark_direct_vars_escaped(value, escaped);
            collect_escaped_expr(vec, seen_decls, escaped);
            collect_escaped_expr(value, seen_decls, escaped);
        }
        HirExprKind::TablePush { table, values, .. } => {
            collect_escaped_expr(table, seen_decls, escaped);
            for v in values {
                mark_direct_vars_escaped(v, escaped);
                collect_escaped_expr(v, seen_decls, escaped);
            }
        }
        HirExprKind::Match { scrutinee, arms } => {
            collect_escaped_expr(scrutinee, seen_decls, escaped);
            for a in arms {
                collect_escaped_block(&a.body, true, seen_decls, escaped);
            }
        }
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            collect_escaped_expr(cond, seen_decls, escaped);
            collect_escaped_block(then_block, true, seen_decls, escaped);
            collect_escaped_block(else_block, true, seen_decls, escaped);
        }
        HirExprKind::ParReduce { init, start, end, body, .. } => {
            collect_escaped_expr(init, seen_decls, escaped);
            collect_escaped_expr(start, seen_decls, escaped);
            collect_escaped_expr(end, seen_decls, escaped);
            collect_escaped_block(body, false, seen_decls, escaped);
        }
        _ => {}
    }
}

fn ty_may_contain_str(
    ty: &Ty,
    structs: &HashMap<String, &HirStruct>,
    enums: &HashMap<String, &HirEnum>,
    tables: &HashMap<String, &HirTable>,
) -> bool {
    match ty {
        Ty::Str => true,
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

/// Only collects local variables initialized with a FRESH owning container (not aliases of outer containers!).
fn collect_block_local_names(blk: &HirBlock) -> HashSet<String> {
    let mut out = HashSet::new();
    for s in &blk.stmts {
        if let HirStmt::Let { name, value, .. } = s {
            let is_alias = matches!(
                value.kind,
                HirExprKind::Var(_) | HirExprKind::Field { .. }
            );
            if !is_alias {
                out.insert(name.clone());
            }
        }
    }
    out
}

/// Returns `true` if any statement inside `blk` might store a heap `str` into a binding
/// or container declared outside `local_names` (so a loop-scoped string arena must not free it).
fn block_may_escape_str(blk: &HirBlock, local_names: &HashSet<String>) -> bool {
    for stmt in &blk.stmts {
        match stmt {
            HirStmt::Assign { target, value, .. } => {
                if value.ty == Ty::Str {
                    let root = lvalue_root_name(target);
                    if root.is_none_or(|r| !local_names.contains(r)) {
                        return true;
                    }
                }
            }
            HirStmt::If { then_block, else_block, .. } => {
                if block_may_escape_str(then_block, local_names)
                    || else_block.as_ref().is_some_and(|e| block_may_escape_str(e, local_names))
                {
                    return true;
                }
            }
            HirStmt::While { body, .. } | HirStmt::ForRange { body, .. } | HirStmt::GpuFor2D { body, .. } => {
                if block_may_escape_str(body, local_names) {
                    return true;
                }
            }
            HirStmt::Let { value, .. } | HirStmt::Expr(value) | HirStmt::Assert { cond: value, .. } => {
                if expr_may_escape_str(value, local_names) {
                    return true;
                }
            }
            HirStmt::Return { value: Some(v), .. } => {
                if expr_may_escape_str(v, local_names) {
                    return true;
                }
            }
            HirStmt::Become { callee, args, .. } => {
                if call_args_may_escape_str(callee, args, local_names) {
                    return true;
                }
            }
            _ => {}
        }
    }
    blk.tail_expr
        .as_ref()
        .is_some_and(|t| expr_may_escape_str(t, local_names))
}

fn call_args_may_escape_str(
    callee: &str,
    args: &[(ParamMode, HirExpr)],
    local_names: &HashSet<String>,
) -> bool {
    if callee == "__map_insert" && args.len() >= 3 {
        if args[1].1.ty == Ty::Str || args[2].1.ty == Ty::Str {
            if let HirExprKind::Var(n) = &args[0].1.kind {
                if !local_names.contains(n) {
                    return true;
                }
            } else {
                return true;
            }
        }
    }
    let has_outer_mut = args.iter().any(|(m, a)| {
        matches!(m, ParamMode::Mut)
            && matches!(&a.kind, HirExprKind::Var(n) if !local_names.contains(n))
    });
    let has_str_arg = args.iter().any(|(_, a)| a.ty == Ty::Str);
    if has_outer_mut && has_str_arg {
        return true;
    }
    args.iter().any(|(_, a)| expr_may_escape_str(a, local_names))
}

fn lvalue_root_name(lv: &HirLValue) -> Option<&str> {
    match lv {
        HirLValue::Var { name, .. } => Some(name.as_str()),
        HirLValue::Field { base, .. } | HirLValue::VecIndex { base, .. } => lvalue_root_name(base),
        HirLValue::TableColIndex { table_var, .. } => Some(table_var.as_str()),
        HirLValue::SharedIndex { .. } => None,
    }
}

fn expr_may_escape_str(expr: &HirExpr, local_names: &HashSet<String>) -> bool {
    match &expr.kind {
        HirExprKind::VecPush { vec, value } => {
            if value.ty == Ty::Str {
                if let HirExprKind::Var(n) = &vec.kind {
                    if !local_names.contains(n) {
                        return true;
                    }
                } else {
                    return true;
                }
            }
            expr_may_escape_str(value, local_names)
        }
        HirExprKind::TablePush { table, values, .. } => {
            let pushes_str = values.iter().any(|v| v.ty == Ty::Str);
            if pushes_str {
                if let HirExprKind::Var(n) = &table.kind {
                    if !local_names.contains(n) {
                        return true;
                    }
                } else {
                    return true;
                }
            }
            values.iter().any(|v| expr_may_escape_str(v, local_names))
        }
        HirExprKind::Call { callee, args } => call_args_may_escape_str(callee, args, local_names),
        HirExprKind::Match { scrutinee, arms } => {
            expr_may_escape_str(scrutinee, local_names)
                || arms.iter().any(|a| block_may_escape_str(&a.body, local_names))
        }
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            expr_may_escape_str(cond, local_names)
                || block_may_escape_str(then_block, local_names)
                || block_may_escape_str(else_block, local_names)
        }
        _ => false,
    }
}

/// Returns `true` if `blk` can allocate strings in the thread-local scoped string arena
/// (via `f"..."`, string slicing/concatenation, or calls that may produce arena strings).
/// Pure scalar/tail-recursive functions return `false`, preserving zero-overhead `musttail` recursion.
fn block_allocates_strings(blk: &HirBlock) -> bool {
    for stmt in &blk.stmts {
        match stmt {
            HirStmt::Let { value, .. }
            | HirStmt::Assign { value, .. }
            | HirStmt::Expr(value)
            | HirStmt::Assert { cond: value, .. } => {
                if expr_allocates_strings(value) {
                    return true;
                }
            }
            HirStmt::Return { value: Some(v), .. } => {
                if expr_allocates_strings(v) {
                    return true;
                }
            }
            HirStmt::Become { args, .. } => {
                if args.iter().any(|(_, a)| expr_allocates_strings(a)) {
                    return true;
                }
            }
            HirStmt::If { cond, then_block, else_block, .. } => {
                if expr_allocates_strings(cond)
                    || block_allocates_strings(then_block)
                    || else_block.as_ref().is_some_and(block_allocates_strings)
                {
                    return true;
                }
            }
            HirStmt::While { cond, body, .. } => {
                if expr_allocates_strings(cond) || block_allocates_strings(body) {
                    return true;
                }
            }
            HirStmt::ForRange { start, end, body, .. } => {
                if expr_allocates_strings(start)
                    || expr_allocates_strings(end)
                    || block_allocates_strings(body)
                {
                    return true;
                }
            }
            HirStmt::GpuFor2D { r_start, r_end, c_start, c_end, body, .. } => {
                if expr_allocates_strings(r_start)
                    || expr_allocates_strings(r_end)
                    || expr_allocates_strings(c_start)
                    || expr_allocates_strings(c_end)
                    || block_allocates_strings(body)
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    blk.tail_expr.as_deref().is_some_and(expr_allocates_strings)
}

fn expr_allocates_strings(expr: &HirExpr) -> bool {
    match &expr.kind {
        HirExprKind::StrInterp { .. } | HirExprKind::StrSlice { .. } => true,
        HirExprKind::Binary { op: BinOp::Add, lhs, rhs } if expr.ty == Ty::Str => {
            let _ = (lhs, rhs);
            true
        }
        HirExprKind::Binary { lhs, rhs, .. } => {
            expr_allocates_strings(lhs) || expr_allocates_strings(rhs)
        }
        HirExprKind::Unary { operand, .. }
        | HirExprKind::Cast { expr: operand, .. }
        | HirExprKind::Field { base: operand, .. }
        | HirExprKind::VecLen { vec: operand }
        | HirExprKind::TableLen { table: operand, .. }
        | HirExprKind::StrLen { str_expr: operand } => expr_allocates_strings(operand),
        HirExprKind::Call { callee, args } => {
            let is_scalar_builtin = matches!(
                callee.as_str(),
                "println_i64"
                    | "print_i64"
                    | "println_f64"
                    | "print_f64"
                    | "println_str"
                    | "print_str"
                    | "arg_count"
                    | "arg_i64"
                    | "arg_str"
                    | "clock_ns"
                    | "sqrt"
                    | "sqrt_f32"
                    | "fma"
                    | "fma_f32"
                    | "exp"
                    | "exp_f32"
                    | "ln_f32"
                    | "sin"
                    | "cos"
                    | "abs_f64"
                    | "min_f64"
                    | "max_f64"
                    | "splitmix64"
                    | "gpu_sync"
                    | "gpu_matmul_f32"
                    | "gpu_matmul_f16"
                    | "gpu_matmul_f16_off"
                    | "gpu_matmul_q8_off"
                    | "gpu_matmul_q4_off"
                    | "__map_new"
                    | "__map_len"
                    | "__map_insert"
                    | "__map_get_or"
                    | "__map_contains"
                    | "__map_remove"
                    | "str_len"
                    | "str_eq"
                    | "str_byte_at"
                    | "str_find"
                    | "str_to_i64"
                    | "str_hash"
            );
            !is_scalar_builtin || args.iter().any(|(_, a)| expr_allocates_strings(a))
        }
        HirExprKind::StructLit { fields, .. } => fields.iter().any(|(_, v)| expr_allocates_strings(v)),
        HirExprKind::EnumLit { payload, .. } => payload.iter().any(expr_allocates_strings),
        HirExprKind::VecNew { capacity, .. } => capacity.as_deref().is_some_and(expr_allocates_strings),
        HirExprKind::TableNew { capacity, .. } => expr_allocates_strings(capacity),
        HirExprKind::VecPush { vec, value } | HirExprKind::VecIndex { vec, index: value } => {
            expr_allocates_strings(vec) || expr_allocates_strings(value)
        }
        HirExprKind::TablePush { table, values, .. } => {
            expr_allocates_strings(table) || values.iter().any(expr_allocates_strings)
        }
        HirExprKind::TableColIndex { table, index, .. } => {
            expr_allocates_strings(table) || expr_allocates_strings(index)
        }
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            expr_allocates_strings(cond)
                || block_allocates_strings(then_block)
                || block_allocates_strings(else_block)
        }
        HirExprKind::Match { scrutinee, arms } => {
            expr_allocates_strings(scrutinee)
                || arms.iter().any(|a| block_allocates_strings(&a.body))
        }
        HirExprKind::ParReduce { init, start, end, body, .. } => {
            expr_allocates_strings(init)
                || expr_allocates_strings(start)
                || expr_allocates_strings(end)
                || block_allocates_strings(body)
        }
        _ => false,
    }
}
