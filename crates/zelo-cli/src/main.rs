mod lsp;
mod pkg;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{self, Command};
use std::time::Instant;

use zelo_codegen_llvm::{build_release_llvm, emit_llvm_ir};
use zelo_codegen_native::{
    compile_program_arm64, emit_linux_x64_elf_stdout, emit_macos_arm64_macho,
    emit_macos_arm64_supercompiled, emit_wasm32, run_arm64_jit,
};
use zelo_opt::optimize_program;
use zelo_opt::pure_eval::eval_pure_closed;
use zelo_syntax::{lower_and_monomorphize, parse_program, Diagnostic, IncrementalCache};
use zelo_verify::verify_program;

const VERSION: &str = "zelo 0.4.0 (direct-arm64-enum-str-vec-neon, arm64-jit, metal4-fp16-neural-accel-shared-tiles, llvm-22-inproc, octagon-dbm, egraph-pe, lsp, pkg, stdlib)";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BuildMode {
    DevDirect,
    ReleaseLlvm,
    Supercompile,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TargetKind {
    MacosArm64,
    LinuxX64,
    Wasm32,
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        print_usage();
        return;
    }
    if args[0] == "--version" || args[0] == "-V" {
        println!("{}", VERSION);
        return;
    }

    let cmd = args[0].as_str();
    let rest = &args[1..];
    let rc = match cmd {
        "check" => cmd_check(rest),
        "proofs" => cmd_proofs(rest),
        "build" => cmd_build(rest),
        "bench-compile" => cmd_bench_compile(rest),
        "run" => cmd_run(rest),
        "emit-ir" => cmd_emit_ir(rest),
        "lsp" => lsp::run_lsp_stdio(),
        "new" => pkg::cmd_new(rest),
        "pkg" => pkg::cmd_pkg(rest),
        _ => {
            eprintln!("zelo: unknown command `{}` (use --help)", cmd);
            2
        }
    };
    if rc != 0 {
        process::exit(rc);
    }
}

fn print_usage() {
    println!(
        "{}\n\n\
Usage:\n  \
  zelo check <file.zl> [--diag-format json] [--incremental]\n  \
  zelo proofs <file.zl> [--json]\n  \
  zelo build <file.zl> [--dev | --release | --supercompile] [--target macos-arm64|linux-x64|wasm32] [-o <out>]\n  \
  zelo run <file.zl> [--jit | --dev | --release] [-- <args...>]\n  \
  zelo emit-ir <file.zl> [-o <out.ll>]\n  \
  zelo new <project_name>\n  \
  zelo pkg <init|add|lock|list|std> [args...]\n  \
  zelo lsp",
        VERSION
    );
}

fn print_diagnostics(diags: &[Diagnostic], json: bool) {
    if json {
        let arr: Vec<String> = diags.iter().map(|d| d.to_json()).collect();
        eprintln!("[{}]", arr.join(","));
    } else {
        for d in diags {
            eprintln!("{}", d);
        }
    }
}

fn find_runtime_c() -> PathBuf {
    if let Ok(p) = env::var("ZELO_RUNTIME_C") {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return pb;
        }
    }
    if let Ok(exe) = env::current_exe() {
        for anc in exe.ancestors() {
            let cand = anc.join("runtime").join("zelo_rt.c");
            if cand.exists() {
                return cand;
            }
        }
    }
    PathBuf::from("runtime/zelo_rt.c")
}

fn cache_dir_path() -> PathBuf {
    if let Ok(d) = env::var("ZELO_CACHE_DIR") {
        return PathBuf::from(d);
    }
    env::temp_dir().join("zelo-cache")
}

fn cmd_check(args: &[String]) -> i32 {
    let mut file = None;
    let mut json = false;
    let mut incremental = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--diag-format" if i + 1 < args.len() => {
                json = args[i + 1] == "json";
                i += 2;
            }
            "--json" => {
                json = true;
                i += 1;
            }
            "--incremental" => {
                incremental = true;
                i += 1;
            }
            s if !s.starts_with('-') => {
                file = Some(s.to_string());
                i += 1;
            }
            _ => i += 1,
        }
    }
    let Some(path) = file else {
        eprintln!("zelo check: missing input file");
        return 2;
    };
    let t0 = Instant::now();
    let src = match fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("zelo: failed to read `{}`: {}", path, e);
            return 1;
        }
    };
    let ast = match parse_program(&src) {
        Ok(p) => p,
        Err(diags) => {
            print_diagnostics(&diags, json);
            return 1;
        }
    };

    let inc_note = if incremental {
        let cpath = cache_dir_path().join(format!(
            "inc_{:016x}.tsv",
            zelo_syntax::cache::fnv1a_64(path.as_bytes())
        ));
        let mut cache = IncrementalCache::load(&cpath);
        let rep = cache.diff_and_update(&ast, &src);
        cache.save(&cpath);
        format!(
            " | cache: {}/{} unchanged, {} body-only (cutoff saved {} callers)",
            rep.unchanged_functions,
            rep.total_functions,
            rep.body_only_changed,
            rep.early_cutoff_saved_callers
        )
    } else {
        String::new()
    };

    let mut hir = match lower_and_monomorphize(&ast) {
        Ok(h) => h,
        Err(diags) => {
            print_diagnostics(&diags, json);
            return 1;
        }
    };
    let proofs = match verify_program(&hir) {
        Ok(p) => p,
        Err(diags) => {
            print_diagnostics(&diags, json);
            return 1;
        }
    };
    let opt = optimize_program(&mut hir);
    let elapsed_us = t0.elapsed().as_micros();
    if json {
        println!(
            "{{\"status\":\"ok\",\"elapsed_us\":{},\"proved_bounds\":{},\"total_bounds\":{},\"proved_div0\":{},\"egraph_rewrites\":{},\"specialized_fns\":{}}}",
            elapsed_us,
            proofs.proved_bounds_count(),
            proofs.total_bounds_sites,
            proofs.proved_div0_count(),
            opt.egraph_rewrites,
            opt.specialized_functions
        );
    } else {
        println!(
            "ok `{}` in {:.2}ms (Octagon DBM: {}/{} bounds proved, {}/{} div0 proved, {} egraph rewrites, {} @specialize){}",
            path,
            elapsed_us as f64 / 1000.0,
            proofs.proved_bounds_count(),
            proofs.total_bounds_sites,
            proofs.proved_div0_count(),
            proofs.total_div_sites,
            opt.egraph_rewrites,
            opt.specialized_functions,
            inc_note
        );
    }
    0
}

fn cmd_proofs(args: &[String]) -> i32 {
    let mut file = None;
    let mut json = false;
    for a in args {
        if a == "--json" {
            json = true;
        } else if !a.starts_with('-') {
            file = Some(a.clone());
        }
    }
    let Some(path) = file else {
        eprintln!("zelo proofs: missing input file");
        return 2;
    };
    let src = match fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("zelo: {}", e);
            return 1;
        }
    };
    let ast = match parse_program(&src) {
        Ok(p) => p,
        Err(d) => {
            print_diagnostics(&d, json);
            return 1;
        }
    };
    let hir = match lower_and_monomorphize(&ast) {
        Ok(h) => h,
        Err(d) => {
            print_diagnostics(&d, json);
            return 1;
        }
    };
    let proofs = match verify_program(&hir) {
        Ok(p) => p,
        Err(d) => {
            print_diagnostics(&d, json);
            return 1;
        }
    };
    if json {
        println!("{}", proofs.to_json());
    } else {
        println!(
            "Octagon/DBM Proof Report for `{}` ({} us): {}/{} bounds elided, {}/{} div0 elided",
            path,
            proofs.verify_time_us,
            proofs.proved_bounds_count(),
            proofs.total_bounds_sites,
            proofs.proved_div0_count(),
            proofs.total_div_sites
        );
        for c in &proofs.certificates {
            println!(
                "  [{:?}] {}:{} in `{}` ({}) — {}",
                c.kind, c.span.line, c.span.col, c.fn_name, c.target, c.witness
            );
        }
    }
    0
}

fn cmd_emit_ir(args: &[String]) -> i32 {
    let mut file = None;
    let mut out_path = None;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "-o" && i + 1 < args.len() {
            out_path = Some(args[i + 1].clone());
            i += 2;
        } else if !args[i].starts_with('-') {
            file = Some(args[i].clone());
            i += 1;
        } else {
            i += 1;
        }
    }
    let Some(path) = file else {
        eprintln!("zelo emit-ir: missing input file");
        return 2;
    };
    let src = match fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("zelo: {}", e);
            return 1;
        }
    };
    let ast = match parse_program(&src) {
        Ok(p) => p,
        Err(d) => {
            print_diagnostics(&d, false);
            return 1;
        }
    };
    let mut hir = match lower_and_monomorphize(&ast) {
        Ok(h) => h,
        Err(d) => {
            print_diagnostics(&d, false);
            return 1;
        }
    };
    let proofs = match verify_program(&hir) {
        Ok(p) => p,
        Err(d) => {
            print_diagnostics(&d, false);
            return 1;
        }
    };
    let _ = optimize_program(&mut hir);
    let ir = emit_llvm_ir(&hir, &proofs);
    if let Some(op) = out_path {
        if let Err(e) = fs::write(&op, &ir) {
            eprintln!("zelo: {}", e);
            return 1;
        }
    } else {
        print!("{}", ir);
    }
    0
}

fn cmd_bench_compile(args: &[String]) -> i32 {
    // Compiles N distinct files in-process via Direct ARM64 Mach-O to measure true
    // compiler throughput without per-invocation shell/dyld startup overhead.
    if args.is_empty() {
        eprintln!("zelo bench-compile <file1.zl> [file2.zl ...]");
        return 2;
    }
    let out_dir = cache_dir_path().join("batch_out");
    let _ = fs::create_dir_all(&out_dir);
    let t0 = Instant::now();
    let mut total_instrs = 0usize;
    for (idx, path) in args.iter().enumerate() {
        let src = match fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("zelo: {}", e);
                return 1;
            }
        };
        let ast = match parse_program(&src) {
            Ok(p) => p,
            Err(d) => {
                print_diagnostics(&d, false);
                return 1;
            }
        };
        let mut hir = match lower_and_monomorphize(&ast) {
            Ok(h) => h,
            Err(d) => {
                print_diagnostics(&d, false);
                return 1;
            }
        };
        if let Err(d) = verify_program(&hir) {
            print_diagnostics(&d, false);
            return 1;
        }
        let _ = optimize_program(&mut hir);
        let compiled = match compile_program_arm64(&hir) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("zelo: {}", e);
                return 1;
            }
        };
        total_instrs += compiled.instruction_count;
        let out = out_dir.join(format!("batch_{}", idx));
        if let Err(e) = emit_macos_arm64_macho(&compiled, &out) {
            eprintln!("zelo: {}", e);
            return 1;
        }
    }
    let elapsed_ms = t0.elapsed().as_micros() as f64 / 1000.0;
    println!(
        "{{\"files\":{},\"total_ms\":{:.3},\"per_file_ms\":{:.3},\"total_instrs\":{}}}",
        args.len(),
        elapsed_ms,
        elapsed_ms / (args.len() as f64),
        total_instrs
    );
    0
}

fn cmd_build(args: &[String]) -> i32 {
    let mut file = None;
    let mut out_path = None;
    let mut mode = BuildMode::DevDirect;
    let mut target = TargetKind::MacosArm64;
    let mut quiet = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--dev" => {
                mode = BuildMode::DevDirect;
                i += 1;
            }
            "--release" | "-O3" => {
                mode = BuildMode::ReleaseLlvm;
                i += 1;
            }
            "--supercompile" => {
                mode = BuildMode::Supercompile;
                i += 1;
            }
            "--quiet" | "-q" => {
                quiet = true;
                i += 1;
            }
            "--target" if i + 1 < args.len() => {
                target = match args[i + 1].as_str() {
                    "macos-arm64" | "native" => TargetKind::MacosArm64,
                    "linux-x64" | "x86_64-linux" => TargetKind::LinuxX64,
                    "wasm32" | "wasm" => TargetKind::Wasm32,
                    other => {
                        eprintln!("zelo: unsupported target `{}`", other);
                        return 2;
                    }
                };
                i += 2;
            }
            "-o" if i + 1 < args.len() => {
                out_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            s if !s.starts_with('-') => {
                file = Some(s.to_string());
                i += 1;
            }
            _ => i += 1,
        }
    }

    let Some(path) = file else {
        eprintln!("zelo build: missing input file");
        return 2;
    };
    let out = out_path.unwrap_or_else(|| {
        let stem = Path::new(&path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("a.out");
        match target {
            TargetKind::Wasm32 => PathBuf::from(format!("{}.wasm", stem)),
            _ => PathBuf::from(stem),
        }
    });

    let t0 = Instant::now();
    let src = match fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("zelo: {}", e);
            return 1;
        }
    };
    let ast = match parse_program(&src) {
        Ok(p) => p,
        Err(d) => {
            print_diagnostics(&d, false);
            return 1;
        }
    };
    let mut hir = match lower_and_monomorphize(&ast) {
        Ok(h) => h,
        Err(d) => {
            print_diagnostics(&d, false);
            return 1;
        }
    };
    let proofs = match verify_program(&hir) {
        Ok(p) => p,
        Err(d) => {
            print_diagnostics(&d, false);
            return 1;
        }
    };
    let opt = optimize_program(&mut hir);

    if target == TargetKind::Wasm32 {
        match emit_wasm32(&hir, &out) {
            Ok(sz) => {
                if !quiet {
                    println!(
                        "built {} (wasm32 direct, {} B) in {:.2}ms",
                        out.display(),
                        sz,
                        t0.elapsed().as_micros() as f64 / 1000.0
                    );
                }
                return 0;
            }
            Err(e) => {
                eprintln!("zelo wasm32 error: {}", e);
                return 1;
            }
        }
    }

    if mode == BuildMode::Supercompile {
        match eval_pure_closed(&hir, 50_000_000) {
            Ok(sc) => {
                let emit_res = match target {
                    TargetKind::LinuxX64 => emit_linux_x64_elf_stdout(&sc.stdout, sc.exit_code, &out),
                    TargetKind::MacosArm64 => emit_macos_arm64_supercompiled(&sc.stdout, sc.exit_code, &out),
                    TargetKind::Wasm32 => unreachable!(),
                };
                match emit_res {
                    Ok(sz) => {
                        if !quiet {
                            let label = if target == TargetKind::LinuxX64 {
                                "zero-libc x86-64 ELF"
                            } else {
                                "direct signed ARM64 Mach-O"
                            };
                            println!(
                                "supercompiled {} ({} B {}, pure-effect verified) in {:.2}ms",
                                out.display(),
                                sz,
                                label,
                                t0.elapsed().as_micros() as f64 / 1000.0
                            );
                        }
                        return 0;
                    }
                    Err(e) => {
                        eprintln!("zelo supercompile emit error: {}", e);
                        return 1;
                    }
                }
            }
            Err(reason) => {
                if !quiet {
                    eprintln!(
                        "note: --supercompile skipped ({}); falling back to native LLVM -O3",
                        reason
                    );
                }
                mode = BuildMode::ReleaseLlvm;
            }
        }
    }

    if mode == BuildMode::DevDirect && target == TargetKind::MacosArm64 {
        match compile_program_arm64(&hir) {
            Ok(compiled) => {
                match emit_macos_arm64_macho(&compiled, &out) {
                    Ok(sz) => {
                        if !quiet {
                            println!(
                                "built {} (direct ARM64 Mach-O, {} instrs, {} NEON SIMD loops, {} B, zero clang/ld/codesign) in {:.2}ms (elided {} bounds, {} div0)",
                                out.display(),
                                compiled.instruction_count,
                                compiled.neon_loops_emitted,
                                sz,
                                t0.elapsed().as_micros() as f64 / 1000.0,
                                proofs.proved_bounds_count(),
                                proofs.proved_div0_count()
                            );
                        }
                        return 0;
                    }
                    Err(e) => {
                        eprintln!("zelo Mach-O emit error: {}", e);
                        return 1;
                    }
                }
            }
            Err(_defer_reason) => {
                // Programs using `table` / `Vec` / `par for` / C-runtime seamlessly build via In-Process LLVM 22!
                let rt = find_runtime_c();
                match build_release_llvm(&hir, &proofs, &out, &rt, &cache_dir_path(), "default<O1>") {
                    Ok(st) => {
                        if !quiet {
                            println!(
                                "built {} (in-process LLVM 22 -O1, ir {:.2}ms + llvm {:.2}ms + ld {:.2}ms) in {:.2}ms (elided {} bounds, {} div0)",
                                out.display(),
                                st.ir_gen_us as f64 / 1000.0,
                                st.llvm_opt_emit_us as f64 / 1000.0,
                                st.link_us as f64 / 1000.0,
                                t0.elapsed().as_micros() as f64 / 1000.0,
                                proofs.proved_bounds_count(),
                                proofs.proved_div0_count()
                            );
                        }
                        return 0;
                    }
                    Err(e) => {
                        eprintln!("zelo build error: {}", e);
                        return 1;
                    }
                }
            }
        }
    }

    // Release mode: In-Process LLVM 22 `default<O3>` + `-mcpu=native` + multicore SIMD runtime!
    let rt = find_runtime_c();
    match build_release_llvm(&hir, &proofs, &out, &rt, &cache_dir_path(), "default<O3>") {
        Ok(st) => {
            if !quiet {
                println!(
                    "built {} ({} LLVM 22 -O3, ir {:.2}ms + llvm {:.2}ms + ld {:.2}ms) in {:.2}ms (elided {} bounds, {} div0, {} egraph, {} @spec)",
                    out.display(),
                    if st.used_in_process_llvm { "in-process" } else { "clang" },
                    st.ir_gen_us as f64 / 1000.0,
                    st.llvm_opt_emit_us as f64 / 1000.0,
                    st.link_us as f64 / 1000.0,
                    t0.elapsed().as_micros() as f64 / 1000.0,
                    proofs.proved_bounds_count(),
                    proofs.proved_div0_count(),
                    opt.egraph_rewrites,
                    opt.specialized_functions
                );
            }
            0
        }
        Err(e) => {
            eprintln!("zelo release build error: {}", e);
            1
        }
    }
}

fn cmd_run(args: &[String]) -> i32 {
    let mut file = None;
    let mut use_jit = false;
    let mut release = false;
    let mut prog_args: Vec<String> = Vec::new();
    let mut after_sep = false;

    for a in args {
        if after_sep {
            prog_args.push(a.clone());
            continue;
        }
        match a.as_str() {
            "--" => after_sep = true,
            "--jit" => use_jit = true,
            "--release" | "-O3" => release = true,
            "--dev" => use_jit = false,
            s if !s.starts_with('-') && file.is_none() => file = Some(s.to_string()),
            other => prog_args.push(other.to_string()),
        }
    }
    let Some(path) = file else {
        eprintln!("zelo run: missing input file");
        return 2;
    };

    let src = match fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("zelo: {}", e);
            return 1;
        }
    };
    let ast = match parse_program(&src) {
        Ok(p) => p,
        Err(d) => {
            print_diagnostics(&d, false);
            return 1;
        }
    };
    let mut hir = match lower_and_monomorphize(&ast) {
        Ok(h) => h,
        Err(d) => {
            print_diagnostics(&d, false);
            return 1;
        }
    };
    let proofs = match verify_program(&hir) {
        Ok(p) => p,
        Err(d) => {
            print_diagnostics(&d, false);
            return 1;
        }
    };
    let _ = optimize_program(&mut hir);

    // Fast path: in-process Apple Silicon ARM64 `MAP_JIT`!
    if use_jit && !release && prog_args.is_empty() {
        if let Ok(compiled) = compile_program_arm64(&hir) {
            match run_arm64_jit(&compiled) {
                Ok(code) => return (code & 0xff) as i32,
                Err(e) => {
                    eprintln!("zelo jit error: {}", e);
                    return 1;
                }
            }
        }
    }

    // Build temp executable and run
    let tmp_bin = cache_dir_path().join(format!("zelo_run_{}", process::id()));
    let built_ok = if !release {
        if let Ok(compiled) = compile_program_arm64(&hir) {
            emit_macos_arm64_macho(&compiled, &tmp_bin).is_ok()
        } else {
            false
        }
    } else {
        false
    };

    if !built_ok {
        let rt = find_runtime_c();
        let opt = if release { "default<O3>" } else { "default<O1>" };
        if let Err(e) = build_release_llvm(&hir, &proofs, &tmp_bin, &rt, &cache_dir_path(), opt) {
            eprintln!("zelo run build error: {}", e);
            return 1;
        }
    }

    let status = Command::new(&tmp_bin).args(&prog_args).status();
    let _ = fs::remove_file(&tmp_bin);
    match status {
        Ok(st) => st.code().unwrap_or(1),
        Err(e) => {
            eprintln!("zelo exec error: {}", e);
            1
        }
    }
}
