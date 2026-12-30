use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use zelo_codegen_llvm::build_release_llvm;
use zelo_opt::optimize_program;
use zelo_syntax::ast::*;
use zelo_syntax::diag::Span;
use zelo_syntax::{load_program_from_file, lower_and_monomorphize};
use zelo_verify::verify_program;

use crate::fmt::collect_zl_files;

struct BenchResult {
    file: String,
    name: String,
    iters: i64,
    samples: usize,
    min_ns: f64,
    median_ns: f64,
    p95_ns: f64,
    mean_ns: f64,
    ops_per_sec: f64,
}

/// Native Zelo microbenchmark runner (`zelo bench [path...] [--filter <substr>] [--iters N] [--samples S] [--dev] [--json]`).
/// Discovers `@bench fn` functions, compiles isolated timing harnesses via in-process LLVM 22 (`-O3` by default),
/// warms up, records per-sample monotonic `clock_ns()` durations, and reports min/median/p95/mean ns/op + ops/s.
pub fn cmd_bench(args: &[String], runtime_c: &Path, cache_dir: &Path) -> i32 {
    let mut targets: Vec<PathBuf> = Vec::new();
    let mut filter: Option<String> = None;
    let mut iters: i64 = 1000;
    let mut samples: usize = 9;
    let mut dev_opt = false;
    let mut json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--filter" if i + 1 < args.len() => {
                filter = Some(args[i + 1].clone());
                i += 2;
            }
            "--iters" if i + 1 < args.len() => {
                if let Ok(v) = args[i + 1].parse::<i64>() {
                    iters = v.max(1);
                }
                i += 2;
            }
            "--samples" if i + 1 < args.len() => {
                if let Ok(v) = args[i + 1].parse::<usize>() {
                    samples = v.clamp(1, 51);
                }
                i += 2;
            }
            "--dev" => {
                dev_opt = true;
                i += 1;
            }
            "--release" => {
                dev_opt = false;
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
        for cand in ["benches", "tests", "src"] {
            let p = PathBuf::from(cand);
            if p.exists() {
                targets.push(p);
            }
        }
        if targets.is_empty() {
            targets.push(PathBuf::from("."));
        }
    }

    let mut files = Vec::new();
    for t in &targets {
        collect_zl_files(t, &mut files);
    }

    let opt_pipeline = if dev_opt { "default<O1>" } else { "default<O3>" };
    let mut results: Vec<BenchResult> = Vec::new();

    for file in &files {
        let Ok(prog) = load_program_from_file(file) else {
            continue;
        };
        let bench_fns: Vec<String> = prog
            .functions
            .iter()
            .filter(|f| f.is_bench)
            .map(|f| f.name.clone())
            .collect();

        for bname in bench_fns {
            if let Some(ref flt) = filter {
                if !bname.contains(flt) && !file.to_string_lossy().contains(flt) {
                    continue;
                }
            }
            match run_single_bench(file, &prog, &bname, iters, samples, opt_pipeline, runtime_c, cache_dir) {
                Ok(res) => {
                    if !json {
                        println!(
                            "  bench {}::{} ({} iters x {} samples): median {:.1} ns/op  min {:.1} ns/op  p95 {:.1} ns/op  ({:.0} ops/s)",
                            res.file,
                            res.name,
                            res.iters,
                            res.samples,
                            res.median_ns,
                            res.min_ns,
                            res.p95_ns,
                            res.ops_per_sec
                        );
                    }
                    results.push(res);
                }
                Err(err) => {
                    eprintln!("zelo bench error in `{}::{}`: {}", file.display(), bname, err);
                    return 1;
                }
            }
        }
    }

    if json {
        let arr: Vec<String> = results
            .iter()
            .map(|r| {
                format!(
                    "{{\"file\":\"{}\",\"name\":\"{}\",\"iters\":{},\"samples\":{},\"min_ns\":{:.3},\"median_ns\":{:.3},\"p95_ns\":{:.3},\"mean_ns\":{:.3},\"ops_per_sec\":{:.1}}}",
                    r.file.replace('\\', "\\\\").replace('"', "\\\""),
                    r.name.replace('\\', "\\\\").replace('"', "\\\""),
                    r.iters,
                    r.samples,
                    r.min_ns,
                    r.median_ns,
                    r.p95_ns,
                    r.mean_ns,
                    r.ops_per_sec
                )
            })
            .collect();
        println!("{{\"count\":{},\"benchmarks\":[{}]}}", results.len(), arr.join(","));
    } else if results.is_empty() {
        println!("zelo bench: no `@bench fn` benchmarks found");
    } else {
        println!("\nzelo bench: {} benchmark(s) completed [{}]", results.len(), opt_pipeline);
    }
    0
}

#[allow(clippy::too_many_arguments)]
fn run_single_bench(
    file: &Path,
    base_prog: &Program,
    bench_fn: &str,
    iters: i64,
    samples: usize,
    opt_pipeline: &str,
    runtime_c: &Path,
    cache_dir: &Path,
) -> Result<BenchResult, String> {
    let mut prog = base_prog.clone();
    let mut effects: Vec<String> = prog
        .functions
        .iter()
        .find(|f| f.name == bench_fn)
        .map(|f| f.effects.clone())
        .unwrap_or_default();
    if !effects.iter().any(|e| e == "clock" || e == "time.Clock") {
        effects.push("clock".to_string());
    }
    if !effects.iter().any(|e| e == "io" || e == "io.Stdout") {
        effects.push("io".to_string());
    }

    let returns_i64 = prog
        .functions
        .iter()
        .find(|f| f.name == bench_fn)
        .map(|f| f.ret_ty == TypeExpr::I64)
        .unwrap_or(false);

    let warmup = (iters / 10).max(1);
    let sp = Span::default();

    let make_call = || Expr {
        kind: ExprKind::Call {
            callee: bench_fn.to_string(),
            type_args: Vec::new(),
            args: Vec::new(),
        },
        span: sp,
    };

    let make_body_stmt = || {
        if returns_i64 {
            Stmt::Assign {
                target: LValue::Var("__sink".into(), sp),
                op: AssignOp::AddAssign,
                value: make_call(),
                span: sp,
            }
        } else {
            Stmt::Expr(make_call())
        }
    };

    // Synthesize `main() -> i64 with clock, io, ...`:
    //   var __sink: i64 = 0
    //   for __w in 0..warmup { __sink += bench_fn() }
    //   for __s in 0..samples {
    //       let __t0 = clock_ns()
    //       for __i in 0..iters { __sink += bench_fn() }
    //       let __dt = clock_ns() - __t0
    //       println_i64(__dt)
    //   }
    //   if __sink == -912837465192837 { println_i64(__sink) }
    //   0
    let main_body = Block {
        stmts: vec![
            Stmt::Let {
                name: "__sink".into(),
                mutable: true,
                ty: Some(TypeExpr::I64),
                value: Expr { kind: ExprKind::IntLit(0), span: sp },
                span: sp,
            },
            Stmt::ForRange {
                var: "__w".into(),
                start: Expr { kind: ExprKind::IntLit(0), span: sp },
                end: Expr { kind: ExprKind::IntLit(warmup), span: sp },
                inclusive: false,
                exec: ExecSpace::Seq,
                body: Block { stmts: vec![make_body_stmt()], tail_expr: None, span: sp },
                span: sp,
            },
            Stmt::ForRange {
                var: "__s".into(),
                start: Expr { kind: ExprKind::IntLit(0), span: sp },
                end: Expr { kind: ExprKind::IntLit(samples as i64), span: sp },
                inclusive: false,
                exec: ExecSpace::Seq,
                body: Block {
                    stmts: vec![
                        Stmt::Let {
                            name: "__t0".into(),
                            mutable: false,
                            ty: Some(TypeExpr::I64),
                            value: Expr {
                                kind: ExprKind::Call {
                                    callee: "clock_ns".into(),
                                    type_args: Vec::new(),
                                    args: Vec::new(),
                                },
                                span: sp,
                            },
                            span: sp,
                        },
                        Stmt::ForRange {
                            var: "__i".into(),
                            start: Expr { kind: ExprKind::IntLit(0), span: sp },
                            end: Expr { kind: ExprKind::IntLit(iters), span: sp },
                            inclusive: false,
                            exec: ExecSpace::Seq,
                            body: Block { stmts: vec![make_body_stmt()], tail_expr: None, span: sp },
                            span: sp,
                        },
                        Stmt::Let {
                            name: "__dt".into(),
                            mutable: false,
                            ty: Some(TypeExpr::I64),
                            value: Expr {
                                kind: ExprKind::Binary {
                                    op: BinOp::Sub,
                                    lhs: Box::new(Expr {
                                        kind: ExprKind::Call {
                                            callee: "clock_ns".into(),
                                            type_args: Vec::new(),
                                            args: Vec::new(),
                                        },
                                        span: sp,
                                    }),
                                    rhs: Box::new(Expr { kind: ExprKind::Var("__t0".into()), span: sp }),
                                },
                                span: sp,
                            },
                            span: sp,
                        },
                        Stmt::Expr(Expr {
                            kind: ExprKind::Call {
                                callee: "println_i64".into(),
                                type_args: Vec::new(),
                                args: vec![CallArg {
                                    mode: ParamMode::Read,
                                    expr: Expr { kind: ExprKind::Var("__dt".into()), span: sp },
                                    span: sp,
                                }],
                            },
                            span: sp,
                        }),
                    ],
                    tail_expr: None,
                    span: sp,
                },
                span: sp,
            },
            Stmt::If {
                cond: Expr {
                    kind: ExprKind::Binary {
                        op: BinOp::Eq,
                        lhs: Box::new(Expr { kind: ExprKind::Var("__sink".into()), span: sp }),
                        rhs: Box::new(Expr { kind: ExprKind::IntLit(-912_837_465_192_837), span: sp }),
                    },
                    span: sp,
                },
                then_block: Block {
                    stmts: vec![Stmt::Expr(Expr {
                        kind: ExprKind::Call {
                            callee: "println_i64".into(),
                            type_args: Vec::new(),
                            args: vec![CallArg {
                                mode: ParamMode::Read,
                                expr: Expr { kind: ExprKind::Var("__sink".into()), span: sp },
                                span: sp,
                            }],
                        },
                        span: sp,
                    })],
                    tail_expr: None,
                    span: sp,
                },
                else_block: None,
                span: sp,
            },
        ],
        tail_expr: Some(Box::new(Expr { kind: ExprKind::IntLit(0), span: sp })),
        span: sp,
    };

    prog.functions.retain(|f| f.name != "main");
    prog.functions.push(FnDecl {
        name: "main".into(),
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
        body: main_body,
        span: sp,
    });

    let mut hir = lower_and_monomorphize(&prog)
        .map_err(|ds| ds.into_iter().map(|d| d.to_string()).collect::<Vec<_>>().join("; "))?;
    let proofs = verify_program(&hir)
        .map_err(|ds| ds.into_iter().map(|d| d.to_string()).collect::<Vec<_>>().join("; "))?;
    let _ = optimize_program(&mut hir);

    let bin = std::env::temp_dir().join(format!(
        "zelo_bench_{}_{}",
        std::process::id(),
        bench_fn.replace(|c: char| !c.is_ascii_alphanumeric(), "_")
    ));
    build_release_llvm(&hir, &proofs, &bin, runtime_c, cache_dir, opt_pipeline)?;
    let out = Command::new(&bin)
        .output()
        .map_err(|e| format!("failed to exec benchmark binary: {}", e))?;
    let _ = fs::remove_file(&bin);
    if !out.status.success() {
        return Err(format!(
            "benchmark exited with {:?}: {}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }

    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut per_op_ns: Vec<f64> = stdout
        .lines()
        .filter_map(|l| l.trim().parse::<i64>().ok())
        .map(|ns| (ns.max(1) as f64) / (iters as f64))
        .collect();
    if per_op_ns.is_empty() {
        return Err("benchmark produced no timing samples".into());
    }
    per_op_ns.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = per_op_ns.len();
    let min_ns = per_op_ns[0];
    let median_ns = per_op_ns[n / 2];
    let p95_idx = ((n as f64 * 0.95).ceil() as usize).saturating_sub(1).min(n - 1);
    let p95_ns = per_op_ns[p95_idx];
    let mean_ns = per_op_ns.iter().sum::<f64>() / (n as f64);
    let ops_per_sec = if median_ns > 0.0 { 1e9 / median_ns } else { 0.0 };

    Ok(BenchResult {
        file: file.display().to_string(),
        name: bench_fn.to_string(),
        iters,
        samples: n,
        min_ns,
        median_ns,
        p95_ns,
        mean_ns,
        ops_per_sec,
    })
}
