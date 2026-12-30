mod bench_runner;
mod bindings_gen;
mod doc_gen;
mod fmt;
mod lsp;
mod pkg;
mod test_runner;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{self, Command};
use std::time::Instant;

use zelo_codegen_llvm::{
    build_c_library_llvm, build_release_llvm_with_codegen_opts, emit_llvm_ir_with_codegen_opts,
    LlvmCodegenOpts,
};
use zelo_codegen_native::sha256::sha256;
use zelo_codegen_native::{
    compile_program_arm64_with_proofs, emit_linux_arm64_elf_stdout, emit_linux_x64_elf_stdout,
    emit_macos_arm64_macho, emit_macos_arm64_macho_with_rt, emit_macos_arm64_supercompiled,
    emit_wasm32, ensure_runtime_dylib, run_arm64_jit_with_rt, ExternDylib,
};
use zelo_opt::{optimize_program, optimize_program_with_flags};
use zelo_opt::pure_eval::eval_pure_closed;
use zelo_syntax::{
    load_program_from_file, load_program_with_files, lower_and_monomorphize, Diagnostic,
    IncrementalCache,
};
use zelo_verify::verify_program;

const VERSION: &str = "zelo 2.4.0 (stage2-zero-rust-zero-c-bootstrap, stage2-generics-raii, stage2-zero-objc-metal4, simd-json-pmull-lazy, 4ary-heap, wasm32-binary-dom-ui, stage2-octagon-wasm32, metal4-qkv-swiglu-embed, direct-arm64-rt-ffi, static-regex-dfa, zelo-fix-counterexamples, gguf-direct-loader, stream-fusion, simd-regex-json, algebraic-effects, metal4-dequant-gemm, par-sort, direct-arm64-cpu100, f16-kv-quant-lm-head, flash-attn-m4, json-dom, generic-map-iter, vec-fusion-closed-form, arm64-micro-elf, extern-c-ffi, raii-drop-dwarf, llvm-22-inproc, octagon-dbm)";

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
    LinuxArm64,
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
        "fix" => cmd_fix(rest),
        "proofs" => cmd_proofs(rest),
        "build" => cmd_build(rest),
        "bench-compile" => cmd_bench_compile(rest),
        "run" => cmd_run(rest),
        "test" => test_runner::cmd_test(rest, &find_runtime_c(), &cache_dir_path()),
        "bench" => bench_runner::cmd_bench(rest, &find_runtime_c(), &cache_dir_path()),
        "doc" => doc_gen::cmd_doc(rest),
        "fmt" => fmt::cmd_fmt(rest),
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
  zelo fix <file.zl> [--dry-run] [--json]\n  \
  zelo proofs <file.zl> [--json]\n  \
  zelo build <file.zl> [--dev | --release | --supercompile | --lib] [--no-proof-elision] [--no-alg-opt] [--header <out.h>] [--emit-python <out.py>] [--emit-swift <dir|out.swift>] [--no-cache] [--target macos-arm64|linux-x64|wasm32] [-o <out>]\n  \
  zelo run <file.zl> [--jit | --dev | --release] [--no-proof-elision] [--no-alg-opt] [-- <args...>]\n  \
  zelo test [path] [--filter <substr>] [--release] [--json]\n  \
  zelo bench [path...] [--filter <substr>] [--iters N] [--samples S] [--dev] [--json]\n  \
  zelo doc [path...] [-o <dir>] [--std] [--format md|html|both]\n  \
  zelo fmt [path...] [--check]\n  \
  zelo emit-ir <file.zl> [-o <out.ll>]\n  \
  zelo new <project_name>\n  \
  zelo pkg <init|add|lock|verify|list|std> [args...]\n  \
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
            let installed = anc.join("share").join("zelo").join("runtime").join("zelo_rt.c");
            if installed.exists() {
                return installed;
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
    let ast = match load_program_from_file(Path::new(&path)) {
        Ok(p) => p,
        Err(diags) => {
            print_diagnostics(&diags, json);
            return 1;
        }
    };
    let src = fs::read_to_string(&path).unwrap_or_default();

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

fn cmd_fix(args: &[String]) -> i32 {
    let mut file = None;
    let mut dry_run = false;
    let mut json = false;
    for a in args {
        match a.as_str() {
            "--dry-run" => dry_run = true,
            "--json" => json = true,
            s if !s.starts_with('-') => file = Some(s.to_string()),
            _ => {}
        }
    }
    let Some(path) = file else {
        eprintln!("zelo fix: missing input file");
        return 2;
    };
    let orig_path = PathBuf::from(&path);
    let mut content = match fs::read_to_string(&orig_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("zelo fix: failed to read `{}`: {}", path, e);
            return 1;
        }
    };

    let mut total_applied = 0usize;
    let mut passes = 0usize;
    let mut remaining_diags: Vec<Diagnostic> = Vec::new();
    let scratch_path = cache_dir_path().join(format!("zelo_fix_{}.zl", process::id()));

    for pass in 1..=8 {
        passes = pass;
        let check_path = if dry_run {
            let _ = fs::create_dir_all(cache_dir_path());
            if fs::write(&scratch_path, &content).is_err() {
                break;
            }
            scratch_path.as_path()
        } else {
            orig_path.as_path()
        };

        let ast = match load_program_from_file(check_path) {
            Ok(p) => p,
            Err(diags) => {
                remaining_diags = diags;
                break;
            }
        };
        let hir = match lower_and_monomorphize(&ast) {
            Ok(h) => h,
            Err(diags) => {
                remaining_diags = diags;
                break;
            }
        };
        let diags = match verify_program(&hir) {
            Ok(_) => {
                remaining_diags.clear();
                break;
            }
            Err(d) => d,
        };

        // Group same-offset capability insertions so multiple missing effects coalesce cleanly
        // into a single ` with io, fs.Read` or `, io, fs.Read`.
        let mut by_span: std::collections::BTreeMap<(usize, usize), (bool, Vec<String>)> =
            std::collections::BTreeMap::new();
        let mut unfixable: Vec<Diagnostic> = Vec::new();
        for d in diags {
            if let Some(fx) = d.fix.clone() {
                if fx.start == fx.end && fx.start <= content.len() {
                    if let Some(cap) = fx.replacement.strip_prefix(" with ") {
                        let entry = by_span.entry((fx.start, fx.end)).or_insert((false, Vec::new()));
                        if !entry.1.iter().any(|c| c == cap) {
                            entry.1.push(cap.to_string());
                        }
                        continue;
                    }
                    if let Some(cap) = fx.replacement.strip_prefix(", ") {
                        let entry = by_span.entry((fx.start, fx.end)).or_insert((true, Vec::new()));
                        entry.0 = true;
                        if !entry.1.iter().any(|c| c == cap) {
                            entry.1.push(cap.to_string());
                        }
                        continue;
                    }
                    let entry = by_span.entry((fx.start, fx.end)).or_insert((false, Vec::new()));
                    entry.1.push(fx.replacement);
                    continue;
                }
            }
            unfixable.push(d);
        }

        if by_span.is_empty() {
            remaining_diags = unfixable;
            break;
        }

        // Apply edits in reverse byte offset order so earlier positions stay valid
        let mut edits: Vec<((usize, usize), String)> = by_span
            .into_iter()
            .map(|(span, (has_with, caps))| {
                let repl = if caps.iter().all(|c| !c.contains(' ')) {
                    if has_with {
                        format!(", {}", caps.join(", "))
                    } else {
                        format!(" with {}", caps.join(", "))
                    }
                } else {
                    caps.join("")
                };
                (span, repl)
            })
            .collect();
        edits.sort_by(|a, b| b.0 .0.cmp(&a.0 .0));
        let mut last_start = usize::MAX;
        let mut applied_this_pass = 0usize;
        for ((start, end), repl) in edits {
            if end > last_start || start > content.len() || end > content.len() {
                continue;
            }
            content.replace_range(start..end, &repl);
            last_start = start;
            applied_this_pass += 1;
            total_applied += 1;
        }
        if applied_this_pass == 0 {
            remaining_diags = unfixable;
            break;
        }
        if !dry_run {
            if let Err(e) = fs::write(&orig_path, &content) {
                eprintln!("zelo fix: failed to write `{}`: {}", path, e);
                return 1;
            }
        }
        remaining_diags = unfixable;
    }

    if dry_run {
        let _ = fs::remove_file(&scratch_path);
    }

    let ok = remaining_diags.is_empty();
    if json {
        let rem_json: Vec<String> = remaining_diags.iter().map(|d| d.to_json()).collect();
        println!(
            "{{\"status\":\"{}\",\"applied_fixes\":{},\"passes\":{},\"dry_run\":{},\"remaining_errors\":{},\"diagnostics\":[{}]}}",
            if ok { "fixed" } else { "incomplete" },
            total_applied,
            passes,
            dry_run,
            remaining_diags.len(),
            rem_json.join(",")
        );
    } else if ok {
        println!(
            "fixed `{}` ({} edit(s) across {} pass(es){}): 0 errors remaining",
            path,
            total_applied,
            passes,
            if dry_run { ", dry-run" } else { "" }
        );
    } else {
        println!(
            "zelo fix `{}` applied {} edit(s), {} error(s) remaining:",
            path,
            total_applied,
            remaining_diags.len()
        );
        print_diagnostics(&remaining_diags, false);
    }
    if ok { 0 } else { 1 }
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
    let ast = match load_program_from_file(Path::new(&path)) {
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
    let mut no_alg_opt = false;
    let mut no_c_runtime = false;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "-o" && i + 1 < args.len() {
            out_path = Some(args[i + 1].clone());
            i += 2;
        } else if args[i] == "--no-alg-opt" {
            no_alg_opt = true;
            i += 1;
        } else if args[i] == "--no-c-runtime" {
            no_c_runtime = true;
            i += 1;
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
    let ast = match load_program_from_file(Path::new(&path)) {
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
    let _ = optimize_program_with_flags(&mut hir, true, !no_alg_opt);
    let ir = emit_llvm_ir_with_codegen_opts(
        &hir,
        &proofs,
        None,
        None,
        LlvmCodegenOpts {
            no_c_runtime,
            strict_fp: no_alg_opt,
        },
    )
    .ir;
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
        let ast = match load_program_from_file(Path::new(path)) {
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
        let compiled = match compile_program_arm64_with_proofs(
            &hir,
            &proofs.proved_bounds_spans,
            &proofs.proved_div0_spans,
        ) {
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

fn default_host_target() -> TargetKind {
    if cfg!(target_os = "linux") {
        TargetKind::LinuxX64
    } else {
        TargetKind::MacosArm64
    }
}

fn cmd_build(args: &[String]) -> i32 {
    let mut file = None;
    let mut out_path = None;
    let mut header_path: Option<PathBuf> = None;
    let mut emit_python_path: Option<PathBuf> = None;
    let mut emit_swift_path: Option<PathBuf> = None;
    let mut mode = BuildMode::DevDirect;
    let mut target = default_host_target();
    let mut quiet = false;
    let mut no_cache = false;
    let mut no_proof_elision = false;
    let mut no_alg_opt = false;
    let mut no_c_runtime = false;
    let mut elf_compact = false;
    let mut build_lib = false;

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
            "--lib" => {
                build_lib = true;
                mode = BuildMode::ReleaseLlvm;
                i += 1;
            }
            "--header" if i + 1 < args.len() => {
                header_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-python" | "--bindings-py" if i + 1 < args.len() => {
                emit_python_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-swift" | "--bindings-swift" if i + 1 < args.len() => {
                emit_swift_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--no-proof-elision" => {
                no_proof_elision = true;
                i += 1;
            }
            "--no-alg-opt" => {
                no_alg_opt = true;
                i += 1;
            }
            "--no-c-runtime" => {
                no_c_runtime = true;
                i += 1;
            }
            "--supercompile" => {
                mode = BuildMode::Supercompile;
                i += 1;
            }
            "--elf-compact" => {
                elf_compact = true;
                i += 1;
            }
            "--no-cache" => {
                no_cache = true;
                i += 1;
            }
            "--quiet" | "-q" => {
                quiet = true;
                i += 1;
            }
            "--target" if i + 1 < args.len() => {
                target = match args[i + 1].as_str() {
                    "native" => default_host_target(),
                    "macos-arm64" => TargetKind::MacosArm64,
                    "linux-x64" | "x86_64-linux" => TargetKind::LinuxX64,
                    "linux-arm64" | "aarch64-linux" => TargetKind::LinuxArm64,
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
    if !build_lib && (emit_python_path.is_some() || emit_swift_path.is_some()) {
        eprintln!("zelo build error: `--emit-python` and `--emit-swift` require `--lib`");
        return 2;
    }
    let out = out_path.unwrap_or_else(|| {
        let stem = Path::new(&path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("a.out");
        if build_lib {
            if cfg!(target_os = "macos") {
                PathBuf::from(format!("lib{}.dylib", stem))
            } else {
                PathBuf::from(format!("lib{}.so", stem))
            }
        } else {
            match target {
                TargetKind::Wasm32 => PathBuf::from(format!("{}.wasm", stem)),
                _ => PathBuf::from(stem),
            }
        }
    });

    let t0 = Instant::now();
    let (ast, loaded_files) = match load_program_with_files(Path::new(&path)) {
        Ok(p) => p,
        Err(d) => {
            print_diagnostics(&d, false);
            return 1;
        }
    };

    // Persistent content-addressed artifact cache (SHA-256 over transitive sources + mode + target + runtime)
    let rt_path = find_runtime_c();
    let artifact_cache_path = compute_artifact_cache_path(
        &loaded_files,
        mode,
        target,
        &rt_path,
        no_proof_elision,
        no_alg_opt,
        no_c_runtime,
        elf_compact,
    );
    if !build_lib && !no_cache && artifact_cache_path.exists() {
        if let Ok(sz) = restore_cached_artifact(&artifact_cache_path, &out, target != TargetKind::Wasm32) {
            if !quiet {
                println!(
                    "built {} (cached artifact, {} B) in {:.2}ms",
                    out.display(),
                    sz,
                    t0.elapsed().as_micros() as f64 / 1000.0
                );
            }
            return 0;
        }
    }
    let mut hir = match lower_and_monomorphize(&ast) {
        Ok(h) => h,
        Err(d) => {
            print_diagnostics(&d, false);
            return 1;
        }
    };
    let verified_proofs = match verify_program(&hir) {
        Ok(p) => p,
        Err(d) => {
            print_diagnostics(&d, false);
            return 1;
        }
    };
    let proofs = if no_proof_elision {
        zelo_verify::ProofReport::default()
    } else {
        verified_proofs
    };
    let opt = if no_proof_elision {
        zelo_opt::OptStats::default()
    } else {
        zelo_opt::optimize_program_with_flags(&mut hir, mode != BuildMode::DevDirect, !no_alg_opt)
    };

    if build_lib {
        if target != default_host_target() {
            eprintln!("zelo build --lib error: C ABI library output currently supports native host target only");
            return 2;
        }
        let hdr = header_path.unwrap_or_else(|| out.with_extension("h"));
        let rt = find_runtime_c();
        match build_c_library_llvm(&hir, &proofs, &out, &hdr, &rt, &cache_dir_path(), "default<O3>") {
            Ok(st) => {
                if let Some(ref py_out) = emit_python_path {
                    if let Err(e) = bindings_gen::emit_python_bindings(&hir, &out, py_out) {
                        eprintln!("zelo build --lib --emit-python error: {}", e);
                        return 1;
                    }
                }
                if let Some(ref swift_out) = emit_swift_path {
                    if let Err(e) = bindings_gen::emit_swift_bindings(&hir, &out, &hdr, swift_out) {
                        eprintln!("zelo build --lib --emit-swift error: {}", e);
                        return 1;
                    }
                }
                if !quiet {
                    println!(
                        "built C ABI library {} + header {} ({} LLVM 22 -O3, ir {:.2}ms + llvm {:.2}ms + ld {:.2}ms) in {:.2}ms (elided {} bounds, {} div0)",
                        out.display(),
                        hdr.display(),
                        if st.used_in_process_llvm { "in-process" } else { "clang" },
                        st.ir_gen_us as f64 / 1000.0,
                        st.llvm_opt_emit_us as f64 / 1000.0,
                        st.link_us as f64 / 1000.0,
                        t0.elapsed().as_micros() as f64 / 1000.0,
                        proofs.proved_bounds_count(),
                        proofs.proved_div0_count(),
                    );
                }
                return 0;
            }
            Err(e) => {
                eprintln!("zelo build --lib error: {}", e);
                return 1;
            }
        }
    }

    if target == TargetKind::Wasm32 {
        match emit_wasm32(&hir, &out) {
            Ok(sz) => {
                if !no_cache {
                    save_cached_artifact(&out, &artifact_cache_path);
                }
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
                    TargetKind::LinuxArm64 => emit_linux_arm64_elf_stdout(&sc.stdout, sc.exit_code, elf_compact, &out),
                    TargetKind::MacosArm64 => emit_macos_arm64_supercompiled(&sc.stdout, sc.exit_code, &out),
                    TargetKind::Wasm32 => unreachable!(),
                };
                match emit_res {
                    Ok(sz) => {
                        if !no_cache {
                            save_cached_artifact(&out, &artifact_cache_path);
                        }
                        if !quiet {
                            let label = match target {
                                TargetKind::LinuxX64 => "zero-libc x86-64 ELF",
                                TargetKind::LinuxArm64 => {
                                    if elf_compact {
                                        "compact header-folded zero-libc AArch64 ELF"
                                    } else {
                                        "clean gABI zero-libc AArch64 ELF"
                                    }
                                }
                                _ => "direct signed ARM64 Mach-O",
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
        match compile_program_arm64_with_proofs(
            &hir,
            &proofs.proved_bounds_spans,
            &proofs.proved_div0_spans,
        ) {
            Ok(compiled) => {
                if no_c_runtime {
                    if let Some(rt_imp) = compiled
                        .extern_imports
                        .iter()
                        .find(|i| i.dylib == ExternDylib::ZeloRuntime)
                    {
                        eprintln!(
                            "zelo build --no-c-runtime error: program requires C runtime symbol `{}`",
                            rt_imp.c_symbol
                        );
                        return 1;
                    }
                }
                let needs_rt = !no_c_runtime
                    && compiled
                        .extern_imports
                        .iter()
                        .any(|i| i.dylib == ExternDylib::ZeloRuntime);
                let rt_dylib = if needs_rt {
                    ensure_runtime_dylib(&rt_path, &cache_dir_path()).ok()
                } else {
                    None
                };
                match emit_macos_arm64_macho_with_rt(&compiled, &out, rt_dylib.as_deref()) {
                    Ok(sz) => {
                        if !no_cache {
                            save_cached_artifact(&out, &artifact_cache_path);
                        }
                        if !quiet {
                            let imp_note = if compiled.extern_imports.is_empty() {
                                "zero clang/ld/codesign".to_string()
                            } else {
                                format!("{} GOT imports, zero ld/codesign", compiled.extern_imports.len())
                            };
                            println!(
                                "built {} (direct ARM64 Mach-O, {} instrs, {} NEON SIMD loops, {} B, {}) in {:.2}ms (elided {} bounds, {} div0)",
                                out.display(),
                                compiled.instruction_count,
                                compiled.neon_loops_emitted,
                                sz,
                                imp_note,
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
            Err(defer_reason) => {
                if env::var("ZELO_TRACE_ARM64").is_ok() {
                    eprintln!("direct ARM64 deferred: {}", defer_reason);
                }
                // Programs using `table` / `Vec` / `par for` / C-runtime seamlessly build via In-Process LLVM 22!
                let rt = find_runtime_c();
                match build_release_llvm_with_codegen_opts(
                    &hir,
                    &proofs,
                    &out,
                    &rt,
                    &cache_dir_path(),
                    "default<O1>",
                    LlvmCodegenOpts {
                        no_c_runtime,
                        strict_fp: no_alg_opt,
                    },
                ) {
                    Ok(st) => {
                        if !no_cache {
                            save_cached_artifact(&out, &artifact_cache_path);
                        }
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
    match build_release_llvm_with_codegen_opts(
        &hir,
        &proofs,
        &out,
        &rt,
        &cache_dir_path(),
        "default<O3>",
        LlvmCodegenOpts {
            no_c_runtime,
            strict_fp: no_alg_opt,
        },
    ) {
        Ok(st) => {
            if !no_cache {
                save_cached_artifact(&out, &artifact_cache_path);
            }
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
    let mut no_proof_elision = false;
    let mut no_alg_opt = false;
    let mut no_c_runtime = false;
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
            "--no-proof-elision" => no_proof_elision = true,
            "--no-alg-opt" => no_alg_opt = true,
            "--no-c-runtime" => no_c_runtime = true,
            s if !s.starts_with('-') && file.is_none() => file = Some(s.to_string()),
            other => prog_args.push(other.to_string()),
        }
    }
    let Some(path) = file else {
        eprintln!("zelo run: missing input file");
        return 2;
    };

    let ast = match load_program_from_file(Path::new(&path)) {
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
    let verified_proofs = match verify_program(&hir) {
        Ok(p) => p,
        Err(d) => {
            print_diagnostics(&d, false);
            return 1;
        }
    };
    let proofs = if no_proof_elision {
        zelo_verify::ProofReport::default()
    } else {
        verified_proofs
    };
    if !no_proof_elision {
        let _ = zelo_opt::optimize_program_with_flags(&mut hir, release, !no_alg_opt);
    }

    // Fast path: in-process Apple Silicon ARM64 `MAP_JIT`!
    if use_jit && !release && prog_args.is_empty() && cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        if let Ok(compiled) = compile_program_arm64_with_proofs(
            &hir,
            &proofs.proved_bounds_spans,
            &proofs.proved_div0_spans,
        ) {
            let needs_rt = compiled
                .extern_imports
                .iter()
                .any(|i| i.dylib == ExternDylib::ZeloRuntime);
            let rt_dylib = if needs_rt {
                ensure_runtime_dylib(&find_runtime_c(), &cache_dir_path()).ok()
            } else {
                None
            };
            match run_arm64_jit_with_rt(&compiled, rt_dylib.as_deref()) {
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
    let built_ok = if !release && cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        if let Ok(compiled) = compile_program_arm64_with_proofs(
            &hir,
            &proofs.proved_bounds_spans,
            &proofs.proved_div0_spans,
        ) {
            if no_c_runtime {
                if let Some(rt_imp) = compiled
                    .extern_imports
                    .iter()
                    .find(|i| i.dylib == ExternDylib::ZeloRuntime)
                {
                    eprintln!(
                        "zelo run --no-c-runtime error: program requires C runtime symbol `{}`",
                        rt_imp.c_symbol
                    );
                    return 1;
                }
            }
            let needs_rt = !no_c_runtime
                && compiled
                    .extern_imports
                    .iter()
                    .any(|i| i.dylib == ExternDylib::ZeloRuntime);
            let rt_dylib = if needs_rt {
                ensure_runtime_dylib(&find_runtime_c(), &cache_dir_path()).ok()
            } else {
                None
            };
            emit_macos_arm64_macho_with_rt(&compiled, &tmp_bin, rt_dylib.as_deref()).is_ok()
        } else {
            false
        }
    } else {
        false
    };

    if !built_ok {
        let rt = find_runtime_c();
        let opt = if release { "default<O3>" } else { "default<O1>" };
        if let Err(e) = build_release_llvm_with_codegen_opts(
            &hir,
            &proofs,
            &tmp_bin,
            &rt,
            &cache_dir_path(),
            opt,
            LlvmCodegenOpts {
                no_c_runtime,
                strict_fp: no_alg_opt,
            },
        ) {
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

fn compute_artifact_cache_path(
    loaded_files: &[PathBuf],
    mode: BuildMode,
    target: TargetKind,
    rt_path: &Path,
    no_proof_elision: bool,
    no_alg_opt: bool,
    no_c_runtime: bool,
    elf_compact: bool,
) -> PathBuf {
    let mut material = Vec::with_capacity(4096);
    material.extend_from_slice(VERSION.as_bytes());
    if let Ok(exe) = env::current_exe() {
        if let Ok(meta) = fs::metadata(&exe) {
            material.extend_from_slice(&meta.len().to_le_bytes());
            if let Ok(mtime) = meta.modified() {
                if let Ok(dur) = mtime.duration_since(std::time::UNIX_EPOCH) {
                    material.extend_from_slice(&dur.as_nanos().to_le_bytes());
                }
            }
        }
    }
    material.extend_from_slice(
        format!(
            "|{:?}|{:?}|{}|{}|{}|{}|",
            mode, target, no_proof_elision, no_alg_opt, no_c_runtime, elf_compact
        )
        .as_bytes(),
    );
    let mut sorted: Vec<&PathBuf> = loaded_files.iter().collect();
    sorted.sort();
    for f in sorted {
        material.extend_from_slice(f.to_string_lossy().as_bytes());
        material.push(0);
        if let Ok(bytes) = fs::read(f) {
            material.extend_from_slice(&bytes);
        }
        material.push(0xff);
    }
    if let Ok(bytes) = fs::read(rt_path) {
        material.extend_from_slice(&bytes);
    }
    let metal_m = rt_path.with_file_name("zelo_metal.m");
    if let Ok(bytes) = fs::read(&metal_m) {
        material.extend_from_slice(&bytes);
    }
    let digest = sha256(&material);
    let mut hex = String::with_capacity(64);
    for b in &digest {
        use std::fmt::Write as _;
        let _ = write!(hex, "{:02x}", b);
    }
    cache_dir_path().join("artifacts").join(format!("{}.bin", hex))
}

fn restore_cached_artifact(src: &Path, dst: &Path, executable: bool) -> std::io::Result<usize> {
    if let Some(parent) = dst.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    let bytes = fs::read(src)?;
    fs::write(dst, &bytes)?;
    #[cfg(unix)]
    if executable {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(dst, fs::Permissions::from_mode(0o755));
    }
    Ok(bytes.len())
}

fn save_cached_artifact(src: &Path, cache_dst: &Path) {
    if let Some(parent) = cache_dst.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let tmp = cache_dst.with_extension(format!("tmp.{}", process::id()));
    if fs::copy(src, &tmp).is_ok() {
        let _ = fs::rename(&tmp, cache_dst);
    }
}
