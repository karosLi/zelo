use std::fs;
use std::process::Command;

use zelo_codegen_native::{
    compile_program_arm64, emit_linux_x64_elf_stdout, emit_macos_arm64_macho, emit_wasm32,
    run_arm64_jit,
};
use zelo_opt::optimize_program;
use zelo_opt::pure_eval::eval_pure_closed;
use zelo_syntax::{lower_and_monomorphize, parse_program, IncrementalCache};
use zelo_verify::verify_program;

fn check_ok(src: &str) -> zelo_verify::ProofReport {
    let ast = parse_program(src).expect("parse failed");
    let hir = lower_and_monomorphize(&ast).expect("monomorphize failed");
    verify_program(&hir).expect("verify failed")
}

fn check_err_code(src: &str, expected_code: &str) {
    let ast = parse_program(src).expect("parse failed");
    let hir = lower_and_monomorphize(&ast).expect("monomorphize failed");
    let errs = verify_program(&hir).expect_err("expected verification error");
    assert!(
        errs.iter().any(|e| e.code == expected_code),
        "expected error code {}, got {:?}",
        expected_code,
        errs
    );
}

#[test]
fn octagon_proves_binary_search_and_rejects_broken_invariant() {
    let safe_bsearch = r#"
        fn bsearch(arr: Vec<i64>, target: i64) -> i64 {
            var lo: i64 = 0
            var hi: i64 = arr.len()
            while lo < hi {
                let mid = lo + (hi - lo) / 2
                let v = arr[mid]
                if v == target { return mid }
                if v < target { lo = mid + 1 } else { hi = mid }
            }
            -1
        }
    "#;
    let rep = check_ok(safe_bsearch);
    assert_eq!(rep.proved_bounds_count(), 1, "binary search mid must be statically proved");

    // Soundness check: mutating `lo = lo - 1` breaks `lo >= 0`, so Octagon widening MUST drop proof!
    let broken_bsearch = r#"
        fn bsearch_bad(arr: Vec<i64>, target: i64) -> i64 {
            var lo: i64 = 0
            var hi: i64 = arr.len()
            while lo < hi {
                let mid = lo + (hi - lo) / 2
                let v = arr[mid]
                if v == target { return mid }
                lo = lo - 1
            }
            -1
        }
    "#;
    let rep_bad = check_ok(broken_bsearch);
    assert_eq!(
        rep_bad.proved_bounds_count(),
        0,
        "broken invariant lo = lo - 1 MUST NOT be falsely proved safe"
    );
}

#[test]
fn octagon_proves_sliding_window_two_pointer_2d_and_guarded_div() {
    let src = r#"
        fn window4(a: Vec<i64>) -> i64 {
            let n = a.len()
            var s: i64 = 0
            for i in 0..(n - 3) {
                s += a[i] + a[i + 1] + a[i + 2] + a[i + 3]
            }
            s
        }

        fn two_ptr(a: Vec<i64>, i: i64, j: i64) -> i64
            requires i >= 0 && i < j && j < a.len()
        {
            a[i] + a[j]
        }

        fn grid2d(g: Vec<i64>, rows: i64, cols: i64) -> i64
            requires rows > 0 && cols > 0 && g.len() >= rows * cols
        {
            var acc: i64 = 0
            for r in 0..rows {
                for c in 0..cols {
                    acc += g[r * cols + c]
                }
            }
            acc
        }

        fn guarded_div(x: i64, a: i64, d: i64) -> i64 requires a >= 0 {
            let q1 = x / (a + 1)
            if d != 0 {
                return q1 + (x / d)
            }
            q1
        }
    "#;
    let rep = check_ok(src);
    assert_eq!(rep.proved_bounds_count(), 7);
    assert_eq!(rep.proved_div0_count(), 2);
}

#[test]
fn rejects_oob_div0_capabilities_ownership_and_aliasing() {
    // Static negative index
    check_err_code(
        r#"fn f(a: Vec<i64>) -> i64 { a[-1] }"#,
        "E0501",
    );
    // Static off-by-one `a[a.len()]`
    check_err_code(
        r#"fn f(a: Vec<i64>) -> i64 { let n = a.len(); a[n] }"#,
        "E0501",
    );
    // Static division by zero
    check_err_code(
        r#"fn f(x: i64) -> i64 { let d = 0; x / d }"#,
        "E0502",
    );
    // Missing capability (`io`) in pure function
    check_err_code(
        r#"fn pure_fn(x: i64) -> i64 { println_i64(x); x }"#,
        "E0401",
    );
    // Mutating immutable `let`
    check_err_code(
        r#"fn f() -> i64 { let x = 1; x = 2; x }"#,
        "E0302",
    );
    // Use after `take` move
    check_err_code(
        r#"
        fn eat(take x: i64) -> i64 { x }
        fn f() -> i64 { let a = 5; let b = eat(take a); a + b }
        "#,
        "E0301",
    );
    // Conflicting mutable borrow `swap(mut a, mut a)`
    check_err_code(
        r#"
        fn swap(mut x: i64, mut y: i64) { let t = x; x = y; y = t }
        fn f() -> i64 { var a = 1; swap(mut a, mut a); a }
        "#,
        "E0303",
    );
    // Disjoint split borrow `swap(mut p.x, mut p.y)` MUST succeed!
    check_ok(
        r#"
        struct Pt { x: i64, y: i64 }
        fn swap(mut a: i64, mut b: i64) { let t = a; a = b; b = t }
        fn f() -> i64 { var p = Pt { x: 1, y: 2 }; swap(mut p.x, mut p.y); p.x }
        "#,
    );
}

#[test]
fn direct_arm64_jit_macho_elf_wasm_and_mutation_soundness() {
    // 6-point mutation soundness: mutate constant `12345 -> 12347` and verify exact distinct output!
    let mk_src = |inc: i64| {
        format!(
            r#"
            fn lcg(n: i64, s: i64) -> i64 {{
                if n <= 0 {{ return s }}
                let next = (s * 1103515245 + {}) & 2147483647
                become lcg(n - 1, next)
            }}
            fn main() -> i64 with io {{
                let v = lcg(1000, 42)
                println_i64(v)
                0
            }}
            "#,
            inc
        )
    };

    let s1 = mk_src(12345);
    let s2 = mk_src(12347);

    // Pure supercompile both & check distinct exact outputs + tiny ELF size (< 142 B base!)
    let mut hir1 = lower_and_monomorphize(&parse_program(&s1).unwrap()).unwrap();
    let _ = verify_program(&hir1).unwrap();
    let _ = optimize_program(&mut hir1);
    let sc1 = eval_pure_closed(&hir1, 10_000_000).unwrap();

    let mut hir2 = lower_and_monomorphize(&parse_program(&s2).unwrap()).unwrap();
    let _ = verify_program(&hir2).unwrap();
    let _ = optimize_program(&mut hir2);
    let sc2 = eval_pure_closed(&hir2, 10_000_000).unwrap();

    assert_ne!(sc1.stdout, sc2.stdout, "mutation soundness: changed constant must produce exact distinct stdout");

    let elf_path = std::env::temp_dir().join("zelo_test_sc.elf");
    let elf_sz = emit_linux_x64_elf_stdout(&sc1.stdout, sc1.exit_code, &elf_path).unwrap();
    // 139 B header+stub + payload (beats Grace's 142 B+ and Kampfer's 167 B!)
    assert_eq!(elf_sz, 139 + sc1.stdout.len());
    let _ = fs::remove_file(&elf_path);

    // Direct ARM64 Mach-O execution & In-Process MAP_JIT parity on Apple Silicon
    let compiled1 = compile_program_arm64(&hir1).unwrap();
    let jit_rc = run_arm64_jit(&compiled1).unwrap();
    assert_eq!(jit_rc, 0);

    let macho_path = std::env::temp_dir().join("zelo_test_direct_macho");
    emit_macos_arm64_macho(&compiled1, &macho_path).unwrap();
    let out = Command::new(&macho_path).output().unwrap();
    assert!(out.status.success());
    assert_eq!(out.stdout, sc1.stdout, "Direct ARM64 Mach-O stdout must match pure evaluator bit-for-bit");
    let _ = fs::remove_file(&macho_path);

    // Direct Wasm32 1.0 emission
    let wasm_src = r#"
        fn add_mul(a: i64, b: i64) -> i64 {
            var acc: i64 = 0
            for i in 0..10 {
                acc += a * i + b
            }
            acc
        }
    "#;
    let wasm_hir = lower_and_monomorphize(&parse_program(wasm_src).unwrap()).unwrap();
    let wasm_path = std::env::temp_dir().join("zelo_test_mod.wasm");
    let wsz = emit_wasm32(&wasm_hir, &wasm_path).unwrap();
    let wbytes = fs::read(&wasm_path).unwrap();
    assert!(wsz > 20 && &wbytes[0..8] == b"\x00asm\x01\x00\x00\x00");
    let _ = fs::remove_file(&wasm_path);
}

#[test]
fn function_level_incremental_early_cutoff() {
    let v1 = r#"
        fn helper(x: i64) -> i64 { x + 1 }
        fn caller1(a: i64) -> i64 { helper(a) * 2 }
        fn caller2(a: i64) -> i64 { helper(a) + 10 }
    "#;
    let v2 = r#"
        fn helper(x: i64) -> i64 { x + 2 }
        fn caller1(a: i64) -> i64 { helper(a) * 2 }
        fn caller2(a: i64) -> i64 { helper(a) + 10 }
    "#;
    let mut cache = IncrementalCache::default();
    let r1 = cache.diff_and_update(&parse_program(v1).unwrap(), v1);
    assert_eq!(r1.signature_changed, 3);

    // Editing only `helper`'s body keeps its signature identical -> early cutoff saves downstream callers!
    let r2 = cache.diff_and_update(&parse_program(v2).unwrap(), v2);
    assert_eq!(r2.unchanged_functions, 2);
    assert_eq!(r2.body_only_changed, 1);
    assert_eq!(r2.signature_changed, 0);
    assert_eq!(r2.early_cutoff_saved_callers, 2);
}

#[test]
fn direct_arm64_neon_table_f64_and_f32_with_odd_tail() {
    // Odd length `n = 1003` verifies BOTH 128-bit NEON vector loop (V.2D & V.4S) AND exact scalar tail!
    let src = r#"
        table VecF64 { a: f64, b: f64 }
        table VecF32 { a: f32, b: f32 }
        fn main() -> i64 with io {
            let n: i64 = 1003
            var t64 = VecF64::zeroed(n)
            var t32 = VecF32::zeroed(n)
            for i in 0..n {
                t64.a[i] = 1.0
                t64.b[i] = 2.0
                t32.a[i] = 1.0
                t32.b[i] = 3.0
            }
            let s64: f64 = 0.5
            let s32: f32 = 2.0
            for i in 0..n {
                t64.a[i] = t64.a[i] + t64.b[i] * s64
            }
            for i in 0..n {
                t32.a[i] = t32.a[i] + t32.b[i] * s32
            }
            var sum: f64 = 0.0
            for i in 0..n {
                sum += t64.a[i] + (t32.a[i] as f64)
            }
            println_i64(sum as i64)
            0
        }
    "#;
    let ast = parse_program(src).unwrap();
    let mut hir = lower_and_monomorphize(&ast).unwrap();
    let _ = verify_program(&hir).unwrap();
    let _ = optimize_program(&mut hir);
    let compiled = compile_program_arm64(&hir).unwrap();
    assert_eq!(compiled.neon_loops_emitted, 2, "must auto-emit BOTH V.2D and V.4S NEON loops");

    // Expected: each element t64.a = 1 + 2*0.5 = 2.0, t32.a = 1 + 3*2 = 7.0 -> 1003 * 9 = 9027
    let macho_path = std::env::temp_dir().join("zelo_test_neon_table");
    emit_macos_arm64_macho(&compiled, &macho_path).unwrap();
    let out = Command::new(&macho_path).output().unwrap();
    assert!(out.status.success());
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "9027");
    let _ = fs::remove_file(&macho_path);
}

#[test]
fn embedded_stdlib_and_gpu_effect_purity_firewall() {
    let std_src = r#"
        use std.math
        use std.bits
        use std.sort
        fn main() -> i64 {
            assert math.gcd(48, 18) == 6
            assert bits.popcnt(7) == 3
            assert bits.next_pow2(17) == 32
            0
        }
    "#;
    let rep = check_ok(std_src);
    assert!(rep.proved_bounds_count() >= 2); // std.sort binary_search + is_sorted proved!

    // GPU kernel trying to call `println_i64` must be rejected by capability firewall (`E0401`)!
    check_err_code(
        r#"
        fn main() -> i64 with io {
            gpu for i in 0..10 {
                println_i64(i)
            }
            0
        }
        "#,
        "E0401",
    );
}

#[test]
fn lsp_protocol_and_pkg_manager_end_to_end() {
    use std::io::Write;
    use std::process::Stdio;

    let zelo_bin = env!("CARGO_BIN_EXE_zelo");

    // 1. Test `zelo lsp` JSON-RPC 2.0 initialize + didOpen + hover + inlayHint + documentSymbol + shutdown
    let doc_src = "fn bsearch(a: Vec<i64>, t: i64) -> i64 { var lo = 0; var hi = a.len(); while lo < hi { let mid = lo + (hi - lo) / 2; if a[mid] == t { return mid }; lo = mid + 1 }; -1 }";
    let msgs = [
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#.to_string(),
        format!(
            r#"{{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{{"textDocument":{{"uri":"file:///test.zl","languageId":"zelo","version":1,"text":"{}"}}}}}}"#,
            doc_src
        ),
        r#"{"jsonrpc":"2.0","id":2,"method":"textDocument/inlayHint","params":{"textDocument":{"uri":"file:///test.zl"}}}"#.to_string(),
        r#"{"jsonrpc":"2.0","id":3,"method":"textDocument/documentSymbol","params":{"textDocument":{"uri":"file:///test.zl"}}}"#.to_string(),
        r#"{"jsonrpc":"2.0","id":4,"method":"textDocument/completion","params":{"textDocument":{"uri":"file:///test.zl"}}}"#.to_string(),
        r#"{"jsonrpc":"2.0","id":5,"method":"shutdown","params":null}"#.to_string(),
        r#"{"jsonrpc":"2.0","method":"exit","params":null}"#.to_string(),
    ];
    let mut payload = String::new();
    for m in &msgs {
        payload.push_str(&format!("Content-Length: {}\r\n\r\n{}", m.len(), m));
    }

    let mut child = Command::new(zelo_bin)
        .arg("lsp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("failed to spawn zelo lsp");
    child.stdin.take().unwrap().write_all(payload.as_bytes()).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("zelo-lsp"));
    assert!(stdout.contains("publishDiagnostics"));
    assert!(stdout.contains("DBM proved"));
    assert!(stdout.contains("bsearch"));
    assert!(stdout.contains("gpu for"));

    // 2. Test `zelo new` + `zelo pkg lock` + `zelo pkg list`
    let proj_dir = std::env::temp_dir().join(format!("zelo_pkg_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&proj_dir);
    let st_new = Command::new(zelo_bin)
        .args(["new", proj_dir.to_str().unwrap()])
        .status()
        .unwrap();
    assert!(st_new.success());
    assert!(proj_dir.join("zelo.toml").exists());
    assert!(proj_dir.join("zelo.lock").exists());

    let out_list = Command::new(zelo_bin)
        .args(["pkg", "list"])
        .current_dir(&proj_dir)
        .output()
        .unwrap();
    assert!(out_list.status.success());
    assert!(String::from_utf8_lossy(&out_list.stdout).contains("Allowed capabilities: [io]"));
    let _ = fs::remove_dir_all(&proj_dir);
}

#[test]
fn direct_arm64_vec_push_struct_and_vec_neon() {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest_dir.parent().unwrap().parent().unwrap();

    // 1. Direct ARM64 compilation of `examples/direct_vec_struct_neon.zl` (Vec.push + struct + Vec NEON!)
    let vsn_src = fs::read_to_string(root.join("examples/direct_vec_struct_neon.zl")).unwrap();
    let mut vsn_hir = lower_and_monomorphize(&parse_program(&vsn_src).unwrap()).unwrap();
    let _ = verify_program(&vsn_hir).unwrap();
    let _ = optimize_program(&mut vsn_hir);
    let vsn_compiled = compile_program_arm64(&vsn_hir).unwrap();
    assert!(
        vsn_compiled.neon_loops_emitted >= 1,
        "must emit direct ARM64 NEON SIMD loop on Vec<f32>"
    );
    assert_eq!(run_arm64_jit(&vsn_compiled).unwrap(), 0);

    let vsn_bin = std::env::temp_dir().join("zelo_test_direct_vsn");
    emit_macos_arm64_macho(&vsn_compiled, &vsn_bin).unwrap();
    let out = Command::new(&vsn_bin).output().unwrap();
    assert!(out.status.success());
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "9821");
    let _ = fs::remove_file(&vsn_bin);

    // 2. Direct ARM64 compilation of `examples/octagon_generics.zl` (generic struct Pair<A,B> + Vec<i64> + 3 fns)
    let oct_src = fs::read_to_string(root.join("examples/octagon_generics.zl")).unwrap();
    let mut oct_hir = lower_and_monomorphize(&parse_program(&oct_src).unwrap()).unwrap();
    let oct_rep = verify_program(&oct_hir).unwrap();
    assert_eq!(oct_rep.proved_bounds_count(), 7);
    let _ = optimize_program(&mut oct_hir);
    let oct_compiled = compile_program_arm64(&oct_hir).unwrap();
    assert_eq!(run_arm64_jit(&oct_compiled).unwrap(), 0);

    let oct_bin = std::env::temp_dir().join("zelo_test_direct_oct");
    emit_macos_arm64_macho(&oct_compiled, &oct_bin).unwrap();
    let out2 = Command::new(&oct_bin).output().unwrap();
    assert!(out2.status.success());
    assert_eq!(String::from_utf8_lossy(&out2.stdout).trim(), "7838326");
    let _ = fs::remove_file(&oct_bin);
}

#[test]
fn gpu_2d_grid_octagon_proof_and_simdgroup_gemm() {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest_dir.parent().unwrap().parent().unwrap();
    let zelo_bin = env!("CARGO_BIN_EXE_zelo");

    // 1. Static Octagon 2D stride proof inside `gpu for (r, c) in 0..n, 0..n`
    let gemm_path = root.join("examples/gpu_gemm_2d.zl");
    let gemm_src = fs::read_to_string(&gemm_path).unwrap();
    let rep = check_ok(&gemm_src);
    assert_eq!(rep.proved_bounds_count(), 3, "must statically prove both 2D GPU indices + reduce index");
    assert_eq!(rep.proved_div0_count(), 1);

    // 2. GPU purity firewall also applies to 2D `gpu for (r, c)`
    check_err_code(
        r#"
        fn main() -> i64 with io {
            gpu for (r, c) in 0..8, 0..8 {
                println_i64(r + c)
            }
            0
        }
        "#,
        "E0401",
    );

    // 3. Build and execute ALL 4 Metal GEMM/buffer paths (16=staged, 32=gemm32, 40=general, 64=gemm64)
    let bin = std::env::temp_dir().join(format!("zelo_test_gpu_gemm_{}", std::process::id()));
    let cache_dir = std::env::temp_dir().join(format!("zelo_test_metal_cache_{}", std::process::id()));
    let _ = fs::remove_dir_all(&cache_dir);
    let st = Command::new(zelo_bin)
        .args(["build", "--release", gemm_path.to_str().unwrap(), "-o", bin.to_str().unwrap()])
        .current_dir(root)
        .status()
        .unwrap();
    assert!(st.success(), "building examples/gpu_gemm_2d.zl failed");

    for (n, expected) in [("16", "938"), ("32", "7688"), ("40", "14977"), ("64", "61504")] {
        let out = Command::new(&bin)
            .arg(n)
            .env("ZELO_CACHE_DIR", &cache_dir)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "gpu_gemm_2d failed for n={}: {}",
            n,
            String::from_utf8_lossy(&out.stderr)
        );
        let first_line = String::from_utf8_lossy(&out.stdout)
            .lines()
            .next()
            .unwrap_or("")
            .trim()
            .to_string();
        assert_eq!(first_line, expected, "exact GEMM checksum mismatch for n={}", n);
    }

    // 4. Verify persistent `MTLBinaryArchive` `.binarch` files were serialized to cache
    let metal_cache = cache_dir.join("zelo-metal-cache");
    let binarch_count = fs::read_dir(&metal_cache)
        .expect("zelo-metal-cache dir should exist")
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("binarch"))
        .count();
    assert!(
        binarch_count >= 3,
        "expected >= 3 persistent MTLBinaryArchive .binarch files, found {}",
        binarch_count
    );

    let _ = fs::remove_file(&bin);
    let _ = fs::remove_dir_all(&cache_dir);
}

#[test]
fn direct_arm64_and_llvm_enum_match_fstr_slice_parity() {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest_dir.parent().unwrap().parent().unwrap();
    let zelo_bin = env!("CARGO_BIN_EXE_zelo");

    // 1. Exhaustiveness check: missing enum variant MUST fail with E0220!
    let bad_match = r#"
        enum Color { Red, Green, Blue }
        fn f(c: Color) -> i64 {
            match c {
                Color::Red => 1,
                Color::Green => 2,
            }
        }
    "#;
    let ast = parse_program(bad_match).expect("parse failed");
    let errs = lower_and_monomorphize(&ast).expect_err("expected E0220 non-exhaustive match error");
    assert!(
        errs.iter().any(|e| e.code == "E0220"),
        "expected E0220, got {:?}",
        errs
    );

    // 2. Full 4-way parity on `examples/direct_enum_str_match.zl`:
    //    Direct ARM64 MAP_JIT == Direct ARM64 Mach-O == Pure Supercompile == LLVM 22 -O3!
    let expected = "Zelo: v1=40, v2=-1, area10=260, tag=one, ok=true";
    let ex_path = root.join("examples/direct_enum_str_match.zl");
    let src = fs::read_to_string(&ex_path).unwrap();
    let mut hir = lower_and_monomorphize(&parse_program(&src).unwrap()).unwrap();
    let _ = verify_program(&hir).unwrap();
    let _ = optimize_program(&mut hir);

    // Pure supercompile evaluator
    let sc = eval_pure_closed(&hir, 1_000_000).expect("pure supercompile should succeed on enum/match/fstr");
    assert_eq!(String::from_utf8_lossy(&sc.stdout).trim(), expected);

    // Direct ARM64 MAP_JIT + standalone signed Mach-O (ZERO LLVM!)
    let compiled = compile_program_arm64(&hir).expect("direct ARM64 should compile enum/match/str/fstr");
    assert_eq!(run_arm64_jit(&compiled).unwrap(), 0);
    let dev_bin = std::env::temp_dir().join(format!("zelo_test_enum_dev_{}", std::process::id()));
    emit_macos_arm64_macho(&compiled, &dev_bin).unwrap();
    let out_dev = Command::new(&dev_bin).output().unwrap();
    assert!(out_dev.status.success());
    assert_eq!(String::from_utf8_lossy(&out_dev.stdout).trim(), expected);
    let _ = fs::remove_file(&dev_bin);

    // LLVM 22 --release parity
    let rel_bin = std::env::temp_dir().join(format!("zelo_test_enum_rel_{}", std::process::id()));
    let st = Command::new(zelo_bin)
        .args(["build", "--release", ex_path.to_str().unwrap(), "-o", rel_bin.to_str().unwrap()])
        .current_dir(root)
        .status()
        .unwrap();
    assert!(st.success());
    let out_rel = Command::new(&rel_bin).output().unwrap();
    assert!(out_rel.status.success());
    assert_eq!(String::from_utf8_lossy(&out_rel.stdout).trim(), expected);
    let _ = fs::remove_file(&rel_bin);
}

#[test]
fn gpu_fp16_neural_accel_and_shared_tile_stencil() {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest_dir.parent().unwrap().parent().unwrap();
    let zelo_bin = env!("CARGO_BIN_EXE_zelo");

    let ex_path = root.join("examples/gpu_fp16_shared.zl");
    let bin = std::env::temp_dir().join(format!("zelo_test_fp16_shared_{}", std::process::id()));
    let st = Command::new(zelo_bin)
        .args(["build", "--release", ex_path.to_str().unwrap(), "-o", bin.to_str().unwrap()])
        .current_dir(root)
        .status()
        .unwrap();
    assert!(st.success(), "building examples/gpu_fp16_shared.zl failed");

    for (n, expected_sum) in [("64", "3211264"), ("256", "205520896")] {
        let out = Command::new(&bin).arg(n).output().unwrap();
        assert!(out.status.success(), "gpu_fp16_shared failed for n={}", n);
        let line = String::from_utf8_lossy(&out.stdout).trim().to_string();
        assert!(
            line.contains(&format!("sum={}", expected_sum)),
            "expected FP16 GEMM sum={} for n={}, got `{}`",
            expected_sum,
            n,
            line
        );
        assert!(
            line.contains("blur128=332922880"),
            "expected exact shared-tile blur128=332922880, got `{}`",
            line
        );
    }
    let _ = fs::remove_file(&bin);
}

#[test]
fn multi_file_modules_fmt_and_zelo_test_runner() {
    let zelo_bin = env!("CARGO_BIN_EXE_zelo");
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();

    // 1. Repo-level `zelo fmt --check examples tests` & `zelo test`
    let fmt_repo = Command::new(zelo_bin)
        .args(["fmt", "--check", "examples", "tests"])
        .current_dir(&root)
        .output()
        .unwrap();
    assert!(
        fmt_repo.status.success(),
        "repo `zelo fmt --check` failed:\n{}\n{}",
        String::from_utf8_lossy(&fmt_repo.stdout),
        String::from_utf8_lossy(&fmt_repo.stderr)
    );

    let test_repo = Command::new(zelo_bin)
        .args(["test", "--json"])
        .current_dir(&root)
        .output()
        .unwrap();
    assert!(
        test_repo.status.success(),
        "repo `zelo test` failed:\n{}\n{}",
        String::from_utf8_lossy(&test_repo.stdout),
        String::from_utf8_lossy(&test_repo.stderr)
    );
    let repo_json = String::from_utf8_lossy(&test_repo.stdout);
    assert!(
        repo_json.contains("\"passed\":3,\"failed\":0") && repo_json.contains("\"backend\":\"direct-arm64\""),
        "expected 3 direct-arm64 tests passing, got: {}",
        repo_json
    );

    // 2. Temp multi-file project: relative `use ./sub/ops as ops`, messy formatting, passing + failing `@test`
    let tmp = std::env::temp_dir().join(format!("zelo_v05_mod_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(tmp.join("sub")).unwrap();

    fs::write(
        tmp.join("sub/ops.zl"),
        "fn triple(x: i64) -> i64 {\n    x * 3\n}\n\nfn linear(x: i64, b: i64) -> i64 {\n    triple(x) + b\n}\n",
    )
    .unwrap();

    // Deliberately messy indentation to verify `zelo fmt` + idempotency
    let messy_main = r#"use ./sub/ops as ops

fn main() -> i64 with io {
let ans = ops.linear(14, 5)
println_str(f"mod={ans}")
0
}
"#;
    fs::write(tmp.join("main.zl"), messy_main).unwrap();

    // `zelo run --jit` resolves local module and runs in Direct ARM64 MAP_JIT (zero LLVM!)
    let jit_out = Command::new(zelo_bin)
        .args(["run", "--jit", tmp.join("main.zl").to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        jit_out.status.success(),
        "multi-file `zelo run --jit` failed: {}",
        String::from_utf8_lossy(&jit_out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&jit_out.stdout).trim(), "mod=47");

    // `zelo fmt --check` detects unformatted file, `zelo fmt` fixes it, second `--check` passes
    let chk1 = Command::new(zelo_bin)
        .args(["fmt", "--check", tmp.to_str().unwrap()])
        .status()
        .unwrap();
    assert!(!chk1.success(), "expected `zelo fmt --check` to flag messy indentation");

    let do_fmt = Command::new(zelo_bin)
        .args(["fmt", tmp.to_str().unwrap()])
        .status()
        .unwrap();
    assert!(do_fmt.success(), "`zelo fmt` failed");

    let chk2 = Command::new(zelo_bin)
        .args(["fmt", "--check", tmp.to_str().unwrap()])
        .status()
        .unwrap();
    assert!(chk2.success(), "expected `zelo fmt --check` to pass after formatting (idempotency)");

    // Mixed passing & failing `@test` file
    fs::write(
        tmp.join("suite.zl"),
        r#"use ./sub/ops as ops

@test
fn pass_one() {
    assert(ops.triple(7) == 21)
}

@test
fn pass_two() {
    assert(ops.linear(10, 2) == 32)
}

@test
fn fail_intentional() {
    assert(ops.triple(2) == 999)
}
"#,
    )
    .unwrap();

    let runner_out = Command::new(zelo_bin)
        .args(["test", tmp.join("suite.zl").to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(!runner_out.status.success(), "expected non-zero exit when a @test fails");
    let suite_json = String::from_utf8_lossy(&runner_out.stdout);
    assert!(
        suite_json.contains("\"passed\":2,\"failed\":1,\"total\":3"),
        "expected 2 passed, 1 failed in suite JSON, got: {}",
        suite_json
    );

    // Filter to only passing tests -> exit 0
    let filt_out = Command::new(zelo_bin)
        .args(["test", tmp.join("suite.zl").to_str().unwrap(), "--filter", "pass_", "--json"])
        .output()
        .unwrap();
    assert!(filt_out.status.success(), "expected filtered passing tests to succeed");
    assert!(
        String::from_utf8_lossy(&filt_out.stdout).contains("\"passed\":2,\"failed\":0"),
        "expected 2 filtered tests passed"
    );

    // `zelo new` scaffold + `zelo test` works out-of-the-box
    let app_dir = tmp.join("fresh_app");
    let st_new = Command::new(zelo_bin)
        .args(["new", app_dir.to_str().unwrap()])
        .status()
        .unwrap();
    assert!(st_new.success(), "`zelo new` failed");
    let app_test = Command::new(zelo_bin)
        .args(["test", "--json"])
        .current_dir(&app_dir)
        .output()
        .unwrap();
    assert!(
        app_test.status.success(),
        "`zelo test` in scaffolded project failed: {}",
        String::from_utf8_lossy(&app_test.stderr)
    );
    assert!(String::from_utf8_lossy(&app_test.stdout).contains("\"passed\":1,\"failed\":0"));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn metal4_transformer_block_end_to_end() {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest_dir.parent().unwrap().parent().unwrap();
    let zelo_bin = env!("CARGO_BIN_EXE_zelo");

    let ex_path = root.join("examples/transformer_metal4.zl");
    let bin = std::env::temp_dir().join(format!("zelo_test_tf_m4_{}", std::process::id()));
    let st = Command::new(zelo_bin)
        .args(["build", "--release", ex_path.to_str().unwrap(), "-o", bin.to_str().unwrap()])
        .current_dir(root)
        .status()
        .unwrap();
    assert!(st.success(), "building examples/transformer_metal4.zl failed");

    let out1 = Command::new(&bin).arg("64").output().unwrap();
    assert!(out1.status.success(), "transformer_metal4 seq=64 run 1 failed");
    let s1 = String::from_utf8_lossy(&out1.stdout).trim().to_string();

    let out2 = Command::new(&bin).arg("64").output().unwrap();
    assert!(out2.status.success(), "transformer_metal4 seq=64 run 2 failed");
    let s2 = String::from_utf8_lossy(&out2.stdout).trim().to_string();

    assert!(
        s1.contains("transformer_metal4 seq=64 d=512 ff=1536 heads=8:"),
        "unexpected output header: `{}`",
        s1
    );
    assert!(!s1.contains("nan") && !s1.contains("inf"), "non-finite output: `{}`", s1);
    let norm1 = s1.split("l2_norm_sq=").nth(1).unwrap_or("");
    let norm2 = s2.split("l2_norm_sq=").nth(1).unwrap_or("");
    let v1: f64 = norm1.parse().expect("parse l2_norm_sq");
    assert!(v1 > 1000.0 && v1 < 1_000_000.0, "unexpected l2_norm_sq={}", v1);
    assert_eq!(norm1, norm2, "Metal 4 Transformer output must be deterministic across runs");

    let _ = fs::remove_file(&bin);
}
