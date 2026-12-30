pub mod drop_gen;
pub mod dwarf_gen;
pub mod ffi_gen;
pub mod ir_gen;
pub mod llvm_api;
pub mod msl_gen;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use zelo_syntax::ast::ExecSpace;
use zelo_syntax::hir::*;
use zelo_verify::ProofReport;

pub use ir_gen::{
    emit_c_header, emit_llvm_ir, emit_llvm_ir_with_codegen_opts,
    emit_llvm_ir_with_metal_source_and_opts, emit_llvm_ir_with_source, exported_library_fns,
    LlvmCodegenOpts,
};

pub fn program_uses_gpu(prog: &HirProgram) -> bool {
    prog.functions.iter().any(|f| block_uses_gpu(&f.body))
}

pub(crate) fn block_uses_gpu(blk: &HirBlock) -> bool {
    for s in &blk.stmts {
        match s {
            HirStmt::ForRange { exec: ExecSpace::Gpu, .. } | HirStmt::GpuFor2D { .. } => return true,
            HirStmt::ForRange { body, .. } | HirStmt::While { body, .. } => {
                if block_uses_gpu(body) {
                    return true;
                }
            }
            HirStmt::If { then_block, else_block, .. } => {
                if block_uses_gpu(then_block) || else_block.as_ref().is_some_and(block_uses_gpu) {
                    return true;
                }
            }
            HirStmt::Let { value, .. } | HirStmt::Assign { value, .. } | HirStmt::Expr(value) => {
                if expr_uses_gpu(value) {
                    return true;
                }
            }
            HirStmt::Return { value: Some(v), .. } => {
                if expr_uses_gpu(v) {
                    return true;
                }
            }
            _ => {}
        }
    }
    blk.tail_expr.as_ref().is_some_and(|e| expr_uses_gpu(e))
}

fn expr_uses_gpu(e: &HirExpr) -> bool {
    match &e.kind {
        HirExprKind::ParReduce { exec: ExecSpace::Gpu, .. } => true,
        HirExprKind::Call { callee, args } => {
            callee == "gpu_matmul_f32"
                || callee == "gpu_matmul_f16"
                || callee == "gpu_matmul_f16_off"
                || callee == "gpu_matmul_q8_off"
                || callee == "gpu_matmul_q4_off"
                || callee == "gpu_matmul_gguf_off"
                || callee == "gpu_matmul_gguf_qkv_off"
                || callee == "gpu_matmul_gguf_gu_off"
                || callee == "gpu_rms_norm_f16"
                || callee == "gpu_residual_rms_norm_f16"
                || callee == "gpu_qkv_rope_cache_f16"
                || callee == "gpu_swiglu_f16"
                || callee == "gpu_embed_one_f16"
                || callee == "gpu_argmax_f32"
                || callee == "gpu_flash_attn_f16kv"
                || callee == "gpu_flash_attn_f32kv"
                || callee == "gpu_sync"
                || args.iter().any(|(_, a)| expr_uses_gpu(a))
        }
        HirExprKind::Binary { lhs, rhs, .. } => expr_uses_gpu(lhs) || expr_uses_gpu(rhs),
        HirExprKind::Unary { operand, .. } | HirExprKind::Cast { expr: operand, .. } => expr_uses_gpu(operand),
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            expr_uses_gpu(cond) || block_uses_gpu(then_block) || block_uses_gpu(else_block)
        }
        _ => false,
    }
}

#[derive(Debug, Clone)]
pub struct LlvmBuildStats {
    pub ir_gen_us: u64,
    pub llvm_opt_emit_us: u64,
    pub link_us: u64,
    pub used_in_process_llvm: bool,
}

/// Compiles a Zelo `HirProgram` through the In-Process LLVM 22 C-API (`libLLVM.dylib`)
/// with `default<O3>` + `-mcpu=native` + `noalias align 64` SoA vectorization + multicore runtime.
pub fn build_release_llvm(
    prog: &HirProgram,
    proofs: &ProofReport,
    out_path: &Path,
    runtime_c_path: &Path,
    cache_dir: &Path,
    opt_level: &str,
) -> Result<LlvmBuildStats, String> {
    build_release_llvm_with_opts(prog, proofs, out_path, runtime_c_path, cache_dir, opt_level, false)
}

pub fn build_release_llvm_with_opts(
    prog: &HirProgram,
    proofs: &ProofReport,
    out_path: &Path,
    runtime_c_path: &Path,
    cache_dir: &Path,
    opt_level: &str,
    no_c_runtime: bool,
) -> Result<LlvmBuildStats, String> {
    build_release_llvm_with_codegen_opts(
        prog,
        proofs,
        out_path,
        runtime_c_path,
        cache_dir,
        opt_level,
        LlvmCodegenOpts {
            no_c_runtime,
            strict_fp: false,
        },
    )
}

pub fn build_release_llvm_with_codegen_opts(
    prog: &HirProgram,
    proofs: &ProofReport,
    out_path: &Path,
    runtime_c_path: &Path,
    cache_dir: &Path,
    opt_level: &str,
    opts: LlvmCodegenOpts,
) -> Result<LlvmBuildStats, String> {
    let no_c_runtime = opts.no_c_runtime;
    let uses_gpu = program_uses_gpu(prog);
    if no_c_runtime && uses_gpu {
        return Err("`--no-c-runtime` cannot be used with GPU/Metal kernels".to_string());
    }
    fs::create_dir_all(cache_dir).map_err(|e| e.to_string())?;
    let src_path = dwarf_gen::infer_source_path(Some(out_path));
    let t0 = std::time::Instant::now();
    let initial = ir_gen::emit_llvm_ir_with_codegen_opts(
        prog,
        proofs,
        None,
        Some(&src_path),
        opts,
    );
    let ir_text = if uses_gpu && !initial.combined_msl.is_empty() {
        if let Ok(metallib_bytes) = compile_aot_metallib(&initial.combined_msl, cache_dir) {
            ir_gen::emit_llvm_ir_with_codegen_opts(
                prog,
                proofs,
                Some(&metallib_bytes),
                Some(&src_path),
                opts,
            )
            .ir
        } else {
            initial.ir
        }
    } else {
        initial.ir
    };
    let ir_gen_us = t0.elapsed().as_micros() as u64;

    let rt_obj = if no_c_runtime {
        None
    } else {
        Some(ensure_runtime_obj(runtime_c_path, cache_dir)?)
    };
    let metal_obj = if uses_gpu && !no_c_runtime {
        let metal_m = runtime_c_path
            .parent()
            .unwrap_or_else(|| Path::new("runtime"))
            .join("zelo_metal.m");
        Some(ensure_metal_obj(&metal_m, cache_dir)?)
    } else {
        None
    };

    let ir_hash = zelo_syntax::cache::fnv1a_64(ir_text.as_bytes());
    let obj_path = cache_dir.join(format!("zelo_mod_{:016x}.o", ir_hash));
    let tmp_obj_path = cache_dir.join(format!("zelo_mod_{:016x}_{}.o", ir_hash, std::process::id()));

    let t1 = std::time::Instant::now();
    let used_in_process = match llvm_api::compile_ir_in_process(&ir_text, &tmp_obj_path, opt_level) {
        Ok(()) => true,
        Err(_e) => {
            // Clean fallback to Homebrew clang if libLLVM.dylib is absent on another host
            let ll_path = cache_dir.join(format!("zelo_mod_{}.ll", std::process::id()));
            fs::write(&ll_path, &ir_text).map_err(|e| e.to_string())?;
            let status = Command::new("clang")
                .args(["-c", "-g", "-O3", "-mcpu=native", "-Wno-override-module"])
                .arg(&ll_path)
                .arg("-o")
                .arg(&tmp_obj_path)
                .status()
                .map_err(|e| format!("failed to invoke clang fallback: {}", e))?;
            let _ = fs::remove_file(&ll_path);
            if !status.success() {
                return Err("clang LLVM IR compilation failed".into());
            }
            false
        }
    };
    let _ = fs::rename(&tmp_obj_path, &obj_path);
    let link_obj = if obj_path.exists() { &obj_path } else { &tmp_obj_path };
    let llvm_opt_emit_us = t1.elapsed().as_micros() as u64;

    let t2 = std::time::Instant::now();
    let (link_libs, link_frameworks) = ffi_gen::collect_extern_link_flags(prog);
    link_native_binary(
        link_obj,
        rt_obj.as_deref(),
        metal_obj.as_deref(),
        &link_libs,
        &link_frameworks,
        out_path,
    )?;
    if link_obj == &tmp_obj_path {
        let _ = fs::remove_file(&tmp_obj_path);
    }
    #[cfg(target_os = "macos")]
    if std::env::var("ZELO_DSYM").ok().as_deref() == Some("1") {
        let _ = Command::new("/usr/bin/dsymutil").arg(out_path).status();
    }
    let link_us = t2.elapsed().as_micros() as u64;

    Ok(LlvmBuildStats {
        ir_gen_us,
        llvm_opt_emit_us,
        link_us,
        used_in_process_llvm: used_in_process,
    })
}

/// Compiles a Zelo `HirProgram` into an embeddable C ABI library (`.dylib` / `.so` or `.a`)
/// plus a matching C99/C++ `.h` header for zero-copy C/Rust host integration.
pub fn build_c_library_llvm(
    prog: &HirProgram,
    proofs: &ProofReport,
    out_path: &Path,
    header_path: &Path,
    runtime_c_path: &Path,
    cache_dir: &Path,
    opt_level: &str,
) -> Result<LlvmBuildStats, String> {
    ir_gen::validate_c_abi_exports(prog)?;
    let uses_gpu = program_uses_gpu(prog);
    fs::create_dir_all(cache_dir).map_err(|e| e.to_string())?;
    let src_path = dwarf_gen::infer_source_path(Some(out_path));
    let t0 = std::time::Instant::now();
    let initial = ir_gen::emit_llvm_ir_for_library_with_source(prog, proofs, None, Some(&src_path));
    let ir_text = if uses_gpu && !initial.combined_msl.is_empty() {
        if let Ok(metallib_bytes) = compile_aot_metallib(&initial.combined_msl, cache_dir) {
            ir_gen::emit_llvm_ir_for_library_with_source(
                prog,
                proofs,
                Some(&metallib_bytes),
                Some(&src_path),
            )
            .ir
        } else {
            initial.ir
        }
    } else {
        initial.ir
    };
    let ir_gen_us = t0.elapsed().as_micros() as u64;

    // Emit matching C99/C11 header
    if let Some(parent) = header_path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    let raw_guard: String = header_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("ZELO_LIB_H")
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_uppercase() } else { '_' })
        .collect();
    let guard = format!("ZELO_HDR_{}", raw_guard);
    let header_src = ir_gen::emit_c_header(prog, &guard, uses_gpu);
    fs::write(header_path, header_src).map_err(|e| format!("failed to write header `{}`: {}", header_path.display(), e))?;

    let rt_obj = ensure_runtime_obj(runtime_c_path, cache_dir)?;
    let metal_obj = if uses_gpu {
        let metal_m = runtime_c_path
            .parent()
            .unwrap_or_else(|| Path::new("runtime"))
            .join("zelo_metal.m");
        Some(ensure_metal_obj(&metal_m, cache_dir)?)
    } else {
        None
    };

    let ir_hash = zelo_syntax::cache::fnv1a_64(ir_text.as_bytes());
    let obj_path = cache_dir.join(format!("zelo_lib_{:016x}.o", ir_hash));
    let tmp_obj_path = cache_dir.join(format!("zelo_lib_{:016x}_{}.o", ir_hash, std::process::id()));
    let t1 = std::time::Instant::now();
    let used_in_process = match llvm_api::compile_ir_in_process(&ir_text, &tmp_obj_path, opt_level) {
        Ok(()) => true,
        Err(_e) => {
            let ll_path = cache_dir.join(format!("zelo_lib_{}.ll", std::process::id()));
            fs::write(&ll_path, &ir_text).map_err(|e| e.to_string())?;
            let status = Command::new("clang")
                .args(["-c", "-g", "-O3", "-fPIC", "-mcpu=native", "-Wno-override-module"])
                .arg(&ll_path)
                .arg("-o")
                .arg(&tmp_obj_path)
                .status()
                .map_err(|e| format!("failed to invoke clang fallback: {}", e))?;
            let _ = fs::remove_file(&ll_path);
            if !status.success() {
                return Err("clang LLVM IR compilation failed".into());
            }
            false
        }
    };
    let _ = fs::rename(&tmp_obj_path, &obj_path);
    let link_obj = if obj_path.exists() { &obj_path } else { &tmp_obj_path };
    let llvm_opt_emit_us = t1.elapsed().as_micros() as u64;

    let t2 = std::time::Instant::now();
    let (link_libs, link_frameworks) = ffi_gen::collect_extern_link_flags(prog);
    let is_static = out_path.extension().and_then(|s| s.to_str()) == Some("a");
    if is_static {
        link_static_archive(link_obj, &rt_obj, metal_obj.as_deref(), out_path)?;
    } else {
        link_shared_library(
            link_obj,
            &rt_obj,
            metal_obj.as_deref(),
            &link_libs,
            &link_frameworks,
            out_path,
        )?;
    }
    if link_obj == &tmp_obj_path {
        let _ = fs::remove_file(&tmp_obj_path);
    }
    #[cfg(target_os = "macos")]
    if !is_static && std::env::var("ZELO_DSYM").ok().as_deref() == Some("1") {
        let _ = Command::new("/usr/bin/dsymutil").arg(out_path).status();
    }
    let link_us = t2.elapsed().as_micros() as u64;

    Ok(LlvmBuildStats {
        ir_gen_us,
        llvm_opt_emit_us,
        link_us,
        used_in_process_llvm: used_in_process,
    })
}

fn link_static_archive(
    obj_path: &Path,
    rt_obj: &Path,
    metal_obj: Option<&Path>,
    out_path: &Path,
) -> Result<(), String> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    let _ = fs::remove_file(out_path);
    let mut cmd = Command::new("ar");
    cmd.arg("rcs").arg(out_path).arg(obj_path).arg(rt_obj);
    if let Some(mobj) = metal_obj {
        cmd.arg(mobj);
    }
    let status = cmd.status().map_err(|e| format!("failed to invoke ar: {}", e))?;
    if !status.success() {
        return Err("ar static archive creation failed".into());
    }
    Ok(())
}

fn link_shared_library(
    obj_path: &Path,
    rt_obj: &Path,
    metal_obj: Option<&Path>,
    link_libs: &[String],
    link_frameworks: &[String],
    out_path: &Path,
) -> Result<(), String> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    #[cfg(target_os = "macos")]
    {
        let sdk = get_macos_sdk_path()?;
        let os_ver = get_macos_major_version();
        let base_name = out_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("libzelo.dylib");
        let install_name = format!("@rpath/{}", base_name);
        let mut cmd = Command::new("/usr/bin/ld");
        cmd.args([
            "-dylib",
            "-arch",
            "arm64",
            "-platform_version",
            "macos",
            &os_ver,
            &os_ver,
            "-install_name",
            &install_name,
        ])
        .arg("-syslibroot")
        .arg(&sdk)
        .arg("-o")
        .arg(out_path)
        .arg(obj_path)
        .arg(rt_obj);
        if let Some(mobj) = metal_obj {
            cmd.arg(mobj)
                .args(["-framework", "Metal", "-framework", "Foundation", "-lobjc"]);
        }
        for fw in link_frameworks {
            cmd.args(["-framework", fw]);
        }
        for lib in link_libs {
            if lib.starts_with('/')
                || lib.starts_with('.')
                || lib.ends_with(".dylib")
                || lib.ends_with(".so")
                || lib.ends_with(".a")
            {
                cmd.arg(lib);
            } else {
                cmd.arg(format!("-l{}", lib));
            }
        }
        let status = cmd
            .args(["-lSystem", "-lm"])
            .status()
            .map_err(|e| format!("failed to invoke /usr/bin/ld -dylib: {}", e))?;
        if !status.success() {
            return Err("/usr/bin/ld -dylib link failed".into());
        }
        Ok(())
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (metal_obj, link_frameworks);
        let mut cmd = Command::new("cc");
        cmd.arg("-shared")
            .arg(obj_path)
            .arg(rt_obj)
            .args(["-O3", "-lpthread", "-lm"]);
        for lib in link_libs {
            if lib.starts_with('/')
                || lib.starts_with('.')
                || lib.ends_with(".dylib")
                || lib.ends_with(".so")
                || lib.ends_with(".a")
            {
                cmd.arg(lib);
            } else {
                cmd.arg(format!("-l{}", lib));
            }
        }
        let status = cmd
            .arg("-o")
            .arg(out_path)
            .status()
            .map_err(|e| e.to_string())?;
        if !status.success() {
            return Err("shared library link failed".into());
        }
        Ok(())
    }
}

fn ensure_runtime_obj(runtime_c_path: &Path, cache_dir: &Path) -> Result<PathBuf, String> {
    let rt_src = fs::read(runtime_c_path)
        .map_err(|e| format!("failed to read runtime `{}`: {}", runtime_c_path.display(), e))?;
    let hash = zelo_syntax::cache::fnv1a_64(&rt_src);
    let obj_path = cache_dir.join(format!("zelo_rt_{:016x}.o", hash));
    if obj_path.exists() {
        return Ok(obj_path);
    }

    let cc = if Path::new("/opt/homebrew/opt/llvm/bin/clang").exists() {
        "/opt/homebrew/opt/llvm/bin/clang"
    } else {
        "clang"
    };
    let mut cmd = Command::new(cc);
    cmd.args(["-c", "-O3", "-fPIC", "-fno-math-errno"]);
    #[cfg(target_arch = "aarch64")]
    {
        cmd.arg("-mcpu=native");
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(sdk) = get_macos_sdk_path() {
            cmd.arg("-isysroot").arg(sdk);
        }
    }
    let status = cmd
        .arg(runtime_c_path)
        .arg("-o")
        .arg(&obj_path)
        .status()
        .map_err(|e| format!("failed to compile runtime `{}`: {}", cc, e))?;
    if !status.success() {
        return Err("failed to compile runtime/zelo_rt.c".into());
    }
    Ok(obj_path)
}

fn compile_aot_metallib(msl_src: &str, cache_dir: &Path) -> Result<Vec<u8>, String> {
    let hash = zelo_syntax::cache::fnv1a_64(msl_src.as_bytes());
    let lib_path = cache_dir.join(format!("zl_shader_{:016x}.metallib", hash));
    if lib_path.exists() {
        return fs::read(&lib_path).map_err(|e| e.to_string());
    }
    let msl_path = cache_dir.join(format!("zl_shader_{:016x}.metal", hash));
    let air_path = cache_dir.join(format!("zl_shader_{:016x}.air", hash));
    fs::write(&msl_path, msl_src).map_err(|e| e.to_string())?;

    let st1 = Command::new("xcrun")
        .args(["-sdk", "macosx", "metal", "-O3", "-ffast-math", "-c"])
        .arg(&msl_path)
        .arg("-o")
        .arg(&air_path)
        .status()
        .map_err(|e| format!("xcrun metal failed: {}", e))?;
    if !st1.success() {
        return Err("xcrun metal AOT compilation failed".into());
    }
    let st2 = Command::new("xcrun")
        .args(["-sdk", "macosx", "metallib"])
        .arg(&air_path)
        .arg("-o")
        .arg(&lib_path)
        .status()
        .map_err(|e| format!("xcrun metallib failed: {}", e))?;
    let _ = fs::remove_file(&msl_path);
    let _ = fs::remove_file(&air_path);
    if !st2.success() {
        return Err("xcrun metallib archive failed".into());
    }
    fs::read(&lib_path).map_err(|e| e.to_string())
}

fn ensure_metal_obj(metal_m_path: &Path, cache_dir: &Path) -> Result<PathBuf, String> {
    let src = fs::read(metal_m_path)
        .map_err(|e| format!("failed to read Metal runtime `{}`: {}", metal_m_path.display(), e))?;
    let hash = zelo_syntax::cache::fnv1a_64(&src);
    let obj_path = cache_dir.join(format!("zelo_metal_{:016x}.o", hash));
    if obj_path.exists() {
        return Ok(obj_path);
    }
    let status = Command::new("/usr/bin/clang")
        .args(["-c", "-O3", "-fobjc-arc", "-arch", "arm64"])
        .arg(metal_m_path)
        .arg("-o")
        .arg(&obj_path)
        .status()
        .map_err(|e| format!("failed to compile runtime/zelo_metal.m: {}", e))?;
    if !status.success() {
        return Err("failed to compile runtime/zelo_metal.m".into());
    }
    Ok(obj_path)
}

fn link_native_binary(
    obj_path: &Path,
    rt_obj: Option<&Path>,
    metal_obj: Option<&Path>,
    link_libs: &[String],
    link_frameworks: &[String],
    out_path: &Path,
) -> Result<(), String> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    #[cfg(target_os = "macos")]
    {
        let sdk = get_macos_sdk_path()?;
        let os_ver = get_macos_major_version();
        let mut cmd = Command::new("/usr/bin/ld");
        cmd.args(["-arch", "arm64", "-platform_version", "macos", &os_ver, &os_ver])
            .arg("-syslibroot")
            .arg(&sdk)
            .arg("-dead_strip")
            .arg("-o")
            .arg(out_path)
            .arg(obj_path);
        if let Some(rt) = rt_obj {
            cmd.arg(rt);
        }
        if let Some(mobj) = metal_obj {
            cmd.arg(mobj)
                .args(["-framework", "Metal", "-framework", "Foundation", "-lobjc"]);
        }
        for fw in link_frameworks {
            cmd.args(["-framework", fw]);
        }
        for lib in link_libs {
            if lib.starts_with('/')
                || lib.starts_with('.')
                || lib.ends_with(".dylib")
                || lib.ends_with(".so")
                || lib.ends_with(".a")
            {
                cmd.arg(lib);
            } else {
                cmd.arg(format!("-l{}", lib));
            }
        }
        let status = cmd
            .args(["-lSystem", "-lm"])
            .status()
            .map_err(|e| format!("failed to invoke /usr/bin/ld: {}", e))?;
        if !status.success() {
            return Err("/usr/bin/ld link failed".into());
        }
        Ok(())
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (metal_obj, link_frameworks);
        let mut cmd = Command::new("cc");
        cmd.arg(obj_path);
        if let Some(rt) = rt_obj {
            cmd.arg(rt);
        }
        cmd.args(["-O3", "-lpthread", "-lm"]);
        for lib in link_libs {
            if lib.starts_with('/')
                || lib.starts_with('.')
                || lib.ends_with(".dylib")
                || lib.ends_with(".so")
                || lib.ends_with(".a")
            {
                cmd.arg(lib);
            } else {
                cmd.arg(format!("-l{}", lib));
            }
        }
        let status = cmd
            .arg("-o")
            .arg(out_path)
            .status()
            .map_err(|e| e.to_string())?;
        if !status.success() {
            return Err("native link failed".into());
        }
        Ok(())
    }
}

#[cfg(target_os = "macos")]
fn get_macos_major_version() -> String {
    if let Ok(out) = Command::new("sw_vers").arg("-productVersion").output() {
        let s = String::from_utf8_lossy(&out.stdout);
        if let Some(major) = s.trim().split('.').next() {
            if major.chars().all(|c| c.is_ascii_digit()) && !major.is_empty() {
                return format!("{}.0.0", major);
            }
        }
    }
    "15.0.0".to_string()
}

#[cfg(target_os = "macos")]
fn get_macos_sdk_path() -> Result<String, String> {
    let default_xcode = "/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk";
    if Path::new(default_xcode).exists() {
        return Ok(default_xcode.to_string());
    }
    let clt = "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk";
    if Path::new(clt).exists() {
        return Ok(clt.to_string());
    }
    let out = Command::new("xcrun")
        .arg("--show-sdk-path")
        .output()
        .map_err(|e| format!("xcrun failed: {}", e))?;
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}
