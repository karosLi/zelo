use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use zelo_codegen_llvm::build_release_llvm;
use zelo_codegen_native::{compile_program_arm64_with_proofs, emit_macos_arm64_macho};
use zelo_opt::optimize_program;
use zelo_syntax::ast::*;
use zelo_syntax::diag::Span;
use zelo_syntax::{load_program_from_file, lower_and_monomorphize};
use zelo_verify::verify_program;

use crate::fmt::collect_zl_files;

struct TestOutcome {
    file: String,
    name: String,
    passed: bool,
    backend: &'static str,
    elapsed_ms: f64,
    detail: String,
}

/// Native `zelo test [path] [--filter <substr>] [--release] [--json]` test runner.
/// Discovers all `@test fn` functions (or files under `tests/`), synthesizes isolated entry harnesses,
/// and executes them via sub-millisecond Direct ARM64 Mach-O (zero LLVM!) with automatic LLVM 22 fallback
/// for GPU/C-runtime tests.
pub fn cmd_test(args: &[String], runtime_c: &Path, cache_dir: &Path) -> i32 {
    let mut targets: Vec<PathBuf> = Vec::new();
    let mut filter: Option<String> = None;
    let mut force_release = false;
    let mut json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--filter" if i + 1 < args.len() => {
                filter = Some(args[i + 1].clone());
                i += 2;
            }
            "--release" => {
                force_release = true;
                i += 1;
            }
            "--json" => {
                json = true;
                i += 1;
            }
            s if !s.starts_with('-') => {
                targets.push(PathBuf::from(s));
                i += 1;
            }
            _ => i += 1,
        }
    }

    if targets.is_empty() {
        let tests_dir = PathBuf::from("tests");
        let src_dir = PathBuf::from("src");
        if tests_dir.exists() {
            targets.push(tests_dir);
        }
        if src_dir.exists() {
            targets.push(src_dir);
        }
        if targets.is_empty() {
            targets.push(PathBuf::from("."));
        }
    }

    let mut files = Vec::new();
    for t in &targets {
        collect_zl_files(t, &mut files);
    }

    let t_total = Instant::now();
    let mut outcomes: Vec<TestOutcome> = Vec::new();

    for file in &files {
        let prog = match load_program_from_file(file) {
            Ok(p) => p,
            Err(diags) => {
                // Only report parse/load errors if explicitly targeted or under tests/
                let in_tests = file.components().any(|c| c.as_os_str() == "tests");
                if targets.len() == 1 && targets[0].is_file() || in_tests {
                    outcomes.push(TestOutcome {
                        file: file.display().to_string(),
                        name: "<parse>".to_string(),
                        passed: false,
                        backend: "frontend",
                        elapsed_ms: 0.0,
                        detail: diags
                            .into_iter()
                            .map(|d| d.to_string())
                            .collect::<Vec<_>>()
                            .join("; "),
                    });
                }
                continue;
            }
        };

        // Collect all `@test fn` functions in this file (or `main` if file is inside `tests/` with no `@test`)
        let mut test_fns: Vec<String> = prog
            .functions
            .iter()
            .filter(|f| f.is_test)
            .map(|f| f.name.clone())
            .collect();
        if test_fns.is_empty() {
            let in_tests = file.components().any(|c| c.as_os_str() == "tests");
            if in_tests && prog.functions.iter().any(|f| f.name == "main") {
                test_fns.push("main".to_string());
            }
        }

        for tname in test_fns {
            if let Some(ref flt) = filter {
                if !tname.contains(flt) && !file.to_string_lossy().contains(flt) {
                    continue;
                }
            }
            let outcome = run_single_test(file, &prog, &tname, force_release, runtime_c, cache_dir);
            if !json {
                let status = if outcome.passed { "ok" } else { "FAILED" };
                println!(
                    "  test {}::{} [{}] ... {} ({:.2} ms)",
                    outcome.file, outcome.name, outcome.backend, status, outcome.elapsed_ms
                );
                if !outcome.passed && !outcome.detail.is_empty() {
                    for line in outcome.detail.lines() {
                        eprintln!("    | {}", line);
                    }
                }
            }
            outcomes.push(outcome);
        }
    }

    let passed = outcomes.iter().filter(|o| o.passed).count();
    let failed = outcomes.len() - passed;
    let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

    if json {
        let items: Vec<String> = outcomes
            .iter()
            .map(|o| {
                format!(
                    "{{\"file\":\"{}\",\"name\":\"{}\",\"passed\":{},\"backend\":\"{}\",\"elapsed_ms\":{:.2},\"detail\":\"{}\"}}",
                    esc_json(&o.file),
                    esc_json(&o.name),
                    o.passed,
                    o.backend,
                    o.elapsed_ms,
                    esc_json(&o.detail)
                )
            })
            .collect();
        println!(
            "{{\"passed\":{},\"failed\":{},\"total\":{},\"elapsed_ms\":{:.2},\"tests\":[{}]}}",
            passed,
            failed,
            outcomes.len(),
            total_ms,
            items.join(",")
        );
    } else {
        println!(
            "\nzelo test result: {}. {} passed; {} failed; finished in {:.2} ms",
            if failed == 0 { "ok" } else { "FAILED" },
            passed,
            failed,
            total_ms
        );
    }

    if failed == 0 { 0 } else { 1 }
}

fn run_single_test(
    file: &Path,
    base_prog: &Program,
    test_fn: &str,
    force_release: bool,
    runtime_c: &Path,
    cache_dir: &Path,
) -> TestOutcome {
    let t0 = Instant::now();
    let mut prog = base_prog.clone();

    if test_fn != "main" {
        // Replace or synthesize `main() -> i64` calling `test_fn()` and propagating its effects
        let effects = prog
            .functions
            .iter()
            .find(|f| f.name == test_fn)
            .map(|f| f.effects.clone())
            .unwrap_or_default();
        prog.functions.retain(|f| f.name != "main");
        prog.functions.push(FnDecl {
            name: "main".to_string(),
            is_pub: false,
            type_params: Vec::new(),
            type_param_bounds: Vec::new(),
            params: Vec::new(),
            ret_ty: TypeExpr::I64,
            provenance_of: Vec::new(),
            effects,
            requires: Vec::new(),
            ensures: Vec::new(),
            specialize: false,
            is_test: false,
            is_bench: false,
            package_origin: None,
            allowed_caps: None,
            effect_insert_pos: None,
            body: Block {
                stmts: vec![Stmt::Expr(Expr {
                    kind: ExprKind::Call {
                        callee: test_fn.to_string(),
                        type_args: Vec::new(),
                        args: Vec::new(),
                    },
                    span: Span::default(),
                })],
                tail_expr: Some(Box::new(Expr {
                    kind: ExprKind::IntLit(0),
                    span: Span::default(),
                })),
                span: Span::default(),
            },
            span: Span::default(),
        });
    }

    let mut hir = match lower_and_monomorphize(&prog) {
        Ok(h) => h,
        Err(diags) => {
            return TestOutcome {
                file: file.display().to_string(),
                name: test_fn.to_string(),
                passed: false,
                backend: "typecheck",
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                detail: diags.into_iter().map(|d| d.to_string()).collect::<Vec<_>>().join("\n"),
            };
        }
    };
    let proofs = match verify_program(&hir) {
        Ok(p) => p,
        Err(diags) => {
            return TestOutcome {
                file: file.display().to_string(),
                name: test_fn.to_string(),
                passed: false,
                backend: "verify",
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                detail: diags.into_iter().map(|d| d.to_string()).collect::<Vec<_>>().join("\n"),
            };
        }
    };
    let _ = optimize_program(&mut hir);

    let bin_path = std::env::temp_dir().join(format!(
        "zelo_test_{}_{}_{}",
        std::process::id(),
        test_fn.replace(|c: char| !c.is_ascii_alphanumeric(), "_"),
        t0.elapsed().as_nanos()
    ));

    let backend: &'static str;
    if !force_release && cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        if let Ok(compiled) = compile_program_arm64_with_proofs(
            &hir,
            &proofs.proved_bounds_spans,
            &proofs.proved_div0_spans,
        ) {
            if emit_macos_arm64_macho(&compiled, &bin_path).is_ok() {
                backend = "direct-arm64";
            } else {
                match build_release_llvm(&hir, &proofs, &bin_path, runtime_c, cache_dir, "default<O3>") {
                    Ok(_) => backend = "llvm-22",
                    Err(e) => {
                        return TestOutcome {
                            file: file.display().to_string(),
                            name: test_fn.to_string(),
                            passed: false,
                            backend: "llvm-22",
                            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                            detail: e,
                        };
                    }
                }
            }
        } else {
            match build_release_llvm(&hir, &proofs, &bin_path, runtime_c, cache_dir, "default<O3>") {
                Ok(_) => backend = "llvm-22",
                Err(e) => {
                    return TestOutcome {
                        file: file.display().to_string(),
                        name: test_fn.to_string(),
                        passed: false,
                        backend: "llvm-22",
                        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                        detail: e,
                    };
                }
            }
        }
    } else {
        match build_release_llvm(&hir, &proofs, &bin_path, runtime_c, cache_dir, "default<O3>") {
            Ok(_) => backend = "llvm-22",
            Err(e) => {
                return TestOutcome {
                    file: file.display().to_string(),
                    name: test_fn.to_string(),
                    passed: false,
                    backend: "llvm-22",
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    detail: e,
                };
            }
        }
    }

    let run_res = Command::new(&bin_path).output();
    let _ = fs::remove_file(&bin_path);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    match run_res {
        Ok(out) if out.status.success() => TestOutcome {
            file: file.display().to_string(),
            name: test_fn.to_string(),
            passed: true,
            backend,
            elapsed_ms,
            detail: String::new(),
        },
        Ok(out) => {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
            let detail = if !stderr.is_empty() {
                stderr
            } else if !stdout.is_empty() {
                format!("exit {:?}: {}", out.status.code(), stdout)
            } else {
                format!("assertion failed (exit status {:?})", out.status.code())
            };
            TestOutcome {
                file: file.display().to_string(),
                name: test_fn.to_string(),
                passed: false,
                backend,
                elapsed_ms,
                detail,
            }
        }
        Err(e) => TestOutcome {
            file: file.display().to_string(),
            name: test_fn.to_string(),
            passed: false,
            backend,
            elapsed_ms,
            detail: format!("failed to execute test binary: {}", e),
        },
    }
}

fn esc_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}
