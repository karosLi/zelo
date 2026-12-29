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
    let _ = zelo_opt::optimize_program_no_closed_form(&mut vsn_hir);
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
        repo_json.contains("\"passed\":5,\"failed\":0") && repo_json.contains("\"backend\":\"direct-arm64\""),
        "expected 5 direct-arm64 tests passing, got: {}",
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

#[test]
fn map_and_extended_str_3_backend_parity() {
    let zelo_bin = env!("CARGO_BIN_EXE_zelo");
    let tmp = std::env::temp_dir().join(format!("zelo_v06_map_parity_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let src_path = tmp.join("map_parity.zl");
    fs::write(
        &src_path,
        r#"use std.str

fn main() -> i64 with io {
    let m = Map<str, i64>::new()
    for i in 0..32 {
        m.insert(f"k{i}", i * 11 + 3)
    }
    m.insert("k7", 777)
    let r1 = m.remove("k15")
    let r2 = m.remove("missing")
    m.insert("k15", 1515)
    let mf = Map<i64, f64>::with_capacity(8)
    mf.insert(42, 6.25)
    let b = str.byte_at("Zelo", 1)
    let c = str.from_byte(66)
    let fidx = str.find("alpha_beta_gamma", "beta", 0)
    let num = str.to_i64(" -9876 ")
    let h = str.hash("kiln-sh/Zelo")
    let v7 = m.get_or("k7", -1)
    let v15 = m.get_or("k15", -1)
    let v31 = m.get_or("k31", -1)
    let miss = m.get_or("x", -9)
    let f42 = mf.get_or(42, 0.0)
    println_str(f"len={m.len()} r1={r1} r2={r2} v7={v7} v15={v15} v31={v31} miss={miss} f42={f42} b={b} c={c} fidx={fidx} num={num} h={h}")
    0
}
"#,
    )
    .unwrap();

    // 1. MAP_JIT (zero LLVM)
    let jit = Command::new(zelo_bin)
        .args(["run", "--jit", src_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(jit.status.success(), "MAP_JIT failed: {}", String::from_utf8_lossy(&jit.stderr));
    let out_jit = String::from_utf8_lossy(&jit.stdout).trim().to_string();

    // 2. Direct ARM64 Mach-O `--dev` (zero LLVM)
    let bin_dev = tmp.join("map_dev");
    let st_dev = Command::new(zelo_bin)
        .args(["build", "--dev", "--no-cache", src_path.to_str().unwrap(), "-o", bin_dev.to_str().unwrap()])
        .status()
        .unwrap();
    assert!(st_dev.success(), "direct ARM64 build failed");
    let run_dev = Command::new(&bin_dev).output().unwrap();
    assert!(run_dev.status.success());
    let out_dev = String::from_utf8_lossy(&run_dev.stdout).trim().to_string();

    // 3. LLVM 22 `-O3` `--release`
    let bin_rel = tmp.join("map_rel");
    let st_rel = Command::new(zelo_bin)
        .args(["build", "--release", "--no-cache", src_path.to_str().unwrap(), "-o", bin_rel.to_str().unwrap()])
        .status()
        .unwrap();
    assert!(st_rel.success(), "LLVM release build failed");
    let run_rel = Command::new(&bin_rel).output().unwrap();
    assert!(run_rel.status.success());
    let out_rel = String::from_utf8_lossy(&run_rel.stdout).trim().to_string();

    assert_eq!(out_jit, out_dev, "MAP_JIT vs Direct ARM64 Mach-O mismatch");
    assert_eq!(out_jit, out_rel, "Direct ARM64 vs LLVM 22 mismatch");
    assert!(
        out_jit.starts_with("len=32 r1=true r2=false v7=777 v15=1515 v31=344 miss=-9 f42=6.250000 b=101 c=B fidx=6 num=-9876 h="),
        "unexpected map/str output: `{}`",
        out_jit
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn std_fs_capability_firewall_build_cache_doc_and_bench() {
    let zelo_bin = env!("CARGO_BIN_EXE_zelo");
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();

    let tmp = std::env::temp_dir().join(format!("zelo_v06_eco_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    // 1. Capability firewall: `with fs.Read` MUST NOT allow `fs.write_str`, pure fn MUST NOT allow `fs.read_str`
    let bad_ro = tmp.join("bad_ro.zl");
    fs::write(
        &bad_ro,
        "use std.fs\nfn bad(p: str) -> i64 with fs.Read { fs.write_str(p, \"x\") }\nfn main() -> i64 { 0 }\n",
    )
    .unwrap();
    let chk_ro = Command::new(zelo_bin)
        .args(["check", bad_ro.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!chk_ro.status.success(), "expected fs.Read -> fs.Write violation to fail");
    assert!(
        String::from_utf8_lossy(&chk_ro.stderr).contains("E0401"),
        "expected E0401 capability error, got: {}",
        String::from_utf8_lossy(&chk_ro.stderr)
    );

    // 2. Full `std.fs` text, range, u64_le, bytes, FP16/FP32 binary slice round-trip + `arg_str`
    let fs_prog = tmp.join("fs_rt.zl");
    fs::write(
        &fs_prog,
        r#"use std.fs

fn read_only_size(p: str) -> i64 with fs.Read {
    if !fs.exists(p) { return -1 }
    fs.file_size(p)
}

fn main() -> i64 with io, env, fs {
    let dir = arg_str(1)
    let tp = f"{dir}/a.txt"
    let bp = f"{dir}/b.bin"
    let fp16 = f"{dir}/w.f16"
    let fp32 = f"{dir}/g.f32"
    let nw = fs.write_str(tp, "Hello Zelo v0.6!")
    let sz = read_only_size(tp)
    let sub = fs.read_str_range(tp, 6, 4)

    var bs = Vec<i64>::with_capacity(8)
    bs.push(0x11)
    bs.push(0x22)
    bs.push(0x00)
    bs.push(0x00)
    bs.push(0x00)
    bs.push(0x00)
    bs.push(0x00)
    bs.push(0x00)
    let nb = fs.write_bytes(bp, bs)
    let u64v = fs.read_u64_le(bp, 0)
    let rbs = fs.read_bytes(bp)

    var w16 = Vec<f16>::zeroed(3)
    w16[0] = 1.25 as f16
    w16[1] = -3.5 as f16
    w16[2] = 2.0 as f16
    let n16 = fs.write_f16_vec(fp16, w16)
    let l16 = fs.read_f16_slice(fp16, 2, 2)

    var w32 = Vec<f32>::zeroed(2)
    w32[0] = 0.75
    w32[1] = -1.25
    let n32 = fs.write_f32_vec(fp32, w32)
    let l32 = fs.read_f32_slice(fp32, 0, 2)

    println_str(f"nw={nw} sz={sz} sub={sub} nb={nb} u64={u64v} rlen={rbs.len()} n16={n16} l16={l16[0] as f64},{l16[1] as f64} n32={n32} l32={l32[0] as f64},{l32[1] as f64}")
    0
}
"#,
    )
    .unwrap();

    let fs_bin = tmp.join("fs_rt_bin");
    let st_fs = Command::new(zelo_bin)
        .args(["build", "--release", fs_prog.to_str().unwrap(), "-o", fs_bin.to_str().unwrap()])
        .env("ZELO_CACHE_DIR", tmp.join("cache"))
        .output()
        .unwrap();
    assert!(
        st_fs.status.success(),
        "building std.fs test failed: {}",
        String::from_utf8_lossy(&st_fs.stderr)
    );
    let run_fs = Command::new(&fs_bin).arg(tmp.to_str().unwrap()).output().unwrap();
    assert!(run_fs.status.success());
    assert_eq!(
        String::from_utf8_lossy(&run_fs.stdout).trim(),
        "nw=16 sz=16 sub=Zelo nb=8 u64=8721 rlen=8 n16=6 l16=-3.500000,2.000000 n32=8 l32=0.750000,-1.250000"
    );

    // 3. Persistent artifact build cache hit + transitive invalidation on imported module edit
    let cache_dir = tmp.join("cache");
    let mod_helper = tmp.join("helper.zl");
    let mod_main = tmp.join("mod_main.zl");
    fs::write(&mod_helper, "fn magic() -> i64 { 100 }\n").unwrap();
    fs::write(&mod_main, "use ./helper as h\nfn main() -> i64 with io { println_i64(h.magic()); 0 }\n").unwrap();

    let b1 = tmp.join("m1");
    let out_b1 = Command::new(zelo_bin)
        .args(["build", "--dev", mod_main.to_str().unwrap(), "-o", b1.to_str().unwrap()])
        .env("ZELO_CACHE_DIR", &cache_dir)
        .output()
        .unwrap();
    assert!(out_b1.status.success());
    assert!(!String::from_utf8_lossy(&out_b1.stdout).contains("cached artifact"));

    let b2 = tmp.join("m2");
    let out_b2 = Command::new(zelo_bin)
        .args(["build", "--dev", mod_main.to_str().unwrap(), "-o", b2.to_str().unwrap()])
        .env("ZELO_CACHE_DIR", &cache_dir)
        .output()
        .unwrap();
    assert!(out_b2.status.success());
    assert!(
        String::from_utf8_lossy(&out_b2.stdout).contains("cached artifact"),
        "expected 2nd build to hit persistent cache, got: {}",
        String::from_utf8_lossy(&out_b2.stdout)
    );
    let r_b2 = Command::new(&b2).output().unwrap();
    assert_eq!(String::from_utf8_lossy(&r_b2.stdout).trim(), "100");

    // Mutate imported helper module -> cache MUST invalidate!
    fs::write(&mod_helper, "fn magic() -> i64 { 2026 }\n").unwrap();
    let b3 = tmp.join("m3");
    let out_b3 = Command::new(zelo_bin)
        .args(["build", "--dev", mod_main.to_str().unwrap(), "-o", b3.to_str().unwrap()])
        .env("ZELO_CACHE_DIR", &cache_dir)
        .output()
        .unwrap();
    assert!(out_b3.status.success());
    assert!(
        !String::from_utf8_lossy(&out_b3.stdout).contains("cached artifact"),
        "expected build cache invalidation after imported module edit"
    );
    let r_b3 = Command::new(&b3).output().unwrap();
    assert_eq!(String::from_utf8_lossy(&r_b3.stdout).trim(), "2026");

    // 4. `zelo doc` generates API.md + interactive HTML with std.fs & project docs
    let doc_dir = tmp.join("docs");
    let doc_out = Command::new(zelo_bin)
        .args(["doc", "examples", "tests", "benches", "--std", "-o", doc_dir.to_str().unwrap()])
        .current_dir(&root)
        .output()
        .unwrap();
    assert!(doc_out.status.success(), "`zelo doc` failed: {}", String::from_utf8_lossy(&doc_out.stderr));
    let md = fs::read_to_string(doc_dir.join("API.md")).unwrap();
    let html = fs::read_to_string(doc_dir.join("index.html")).unwrap();
    assert!(md.contains("std.fs") && md.contains("bench_map_str_insert_lookup"));
    assert!(html.contains("Zelo API Docs") && html.contains("with fs.Read"));

    // 5. `zelo bench --json` runs `benches/micro_bench.zl` cleanly
    let bench_out = Command::new(zelo_bin)
        .args(["bench", "benches/micro_bench.zl", "--iters", "500", "--samples", "3", "--json"])
        .current_dir(&root)
        .output()
        .unwrap();
    assert!(
        bench_out.status.success(),
        "`zelo bench` failed: {}",
        String::from_utf8_lossy(&bench_out.stderr)
    );
    let bj = String::from_utf8_lossy(&bench_out.stdout);
    assert!(
        bj.contains("\"count\":3") && bj.contains("bench_map_str_insert_lookup") && bj.contains("\"ops_per_sec\":"),
        "unexpected bench JSON: {}",
        bj
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn short_circuit_and_or_soundness_both_backends() {
    let zelo_bin = env!("CARGO_BIN_EXE_zelo");
    let tmp = std::env::temp_dir().join(format!("zelo_v07_sc_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let src = tmp.join("sc.zl");
    fs::write(
        &src,
        r#"fn main() -> i64 with io {
    var xs = Vec<i64>::with_capacity(4)
    xs.push(10)
    xs.push(20)
    var hits: i64 = 0
    for i in 0..5 {
        if i < xs.len() && xs[i] == 20 {
            hits += 1
        }
        if i >= xs.len() || xs[i] == 10 {
            hits += 10
        }
    }
    for d in 0..3 {
        if d != 0 && (100 / d) == 50 {
            hits += 100
        }
    }
    println_i64(hits)
    0
}
"#,
    )
    .unwrap();

    let jit = Command::new(zelo_bin)
        .args(["run", "--jit", src.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(jit.status.success(), "MAP_JIT short-circuit failed: {}", String::from_utf8_lossy(&jit.stderr));
    assert_eq!(String::from_utf8_lossy(&jit.stdout).trim(), "141");

    let rel_bin = tmp.join("sc_rel");
    let st = Command::new(zelo_bin)
        .args(["build", "--release", "--no-cache", src.to_str().unwrap(), "-o", rel_bin.to_str().unwrap()])
        .status()
        .unwrap();
    assert!(st.success(), "LLVM short-circuit build failed");
    let run_rel = Command::new(&rel_bin).output().unwrap();
    assert!(run_rel.status.success(), "LLVM short-circuit runtime failed");
    assert_eq!(String::from_utf8_lossy(&run_rel.stdout).trim(), "141");

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn metal4_end_to_end_safetensors_bpe_llm_parity() {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest_dir.parent().unwrap().parent().unwrap();
    let zelo_bin = env!("CARGO_BIN_EXE_zelo");

    let tmp = std::env::temp_dir().join(format!("zelo_v07_llm_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let prompt = "Hello Zelo Metal 4 GPU!";
    let py_out = Command::new("python3")
        .args([
            root.join("examples/llm/export_test_model.py").to_str().unwrap(),
            "--out",
            tmp.to_str().unwrap(),
            "--preset",
            "tiny",
            "--verify",
            "--prompt",
            prompt,
            "--max-new",
            "8",
        ])
        .output()
        .unwrap();
    assert!(
        py_out.status.success(),
        "export_test_model.py failed: {}",
        String::from_utf8_lossy(&py_out.stderr)
    );
    let py_stdout = String::from_utf8_lossy(&py_out.stdout);
    let py_pids = py_stdout
        .lines()
        .find_map(|l| l.strip_prefix("py_prompt_ids="))
        .expect("missing py_prompt_ids")
        .trim();
    let py_gids = py_stdout
        .lines()
        .find_map(|l| l.strip_prefix("py_gen_ids="))
        .expect("missing py_gen_ids")
        .trim();
    let py_text = py_stdout
        .lines()
        .find_map(|l| l.strip_prefix("py_gen_text="))
        .expect("missing py_gen_text");

    let llm_bin = tmp.join("zelo_llm");
    let st = Command::new(zelo_bin)
        .args([
            "build",
            "--release",
            root.join("examples/llm/qwen_metal4.zl").to_str().unwrap(),
            "-o",
            llm_bin.to_str().unwrap(),
        ])
        .current_dir(root)
        .status()
        .unwrap();
    assert!(st.success(), "building examples/llm/qwen_metal4.zl failed");

    let run = Command::new(&llm_bin)
        .args([
            tmp.join("model.safetensors").to_str().unwrap(),
            tmp.join("tokenizer.txt").to_str().unwrap(),
            prompt,
            "8",
        ])
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "qwen_metal4 execution failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let zl_stdout = String::from_utf8_lossy(&run.stdout);
    let zl_pids = zl_stdout
        .lines()
        .find_map(|l| l.strip_prefix("prompt_ids="))
        .expect("missing prompt_ids")
        .trim();
    let zl_gids = zl_stdout
        .lines()
        .find_map(|l| l.strip_prefix("gen_ids="))
        .expect("missing gen_ids")
        .trim();
    let zl_text = zl_stdout
        .lines()
        .find_map(|l| l.strip_prefix("gen_text="))
        .expect("missing gen_text");

    assert_eq!(zl_pids, py_pids, "BPE prompt_ids mismatch between Zelo and Python");
    assert_eq!(zl_gids, py_gids, "Metal 4 GQA Prefill+Decode gen_ids mismatch vs Python");
    assert_eq!(zl_text, py_text, "BPE decoded gen_text mismatch vs Python");

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn metal4_q8_quant_qkv_bias_tied_and_hf_converter_end_to_end() {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest_dir.parent().unwrap().parent().unwrap();
    let zelo_bin = env!("CARGO_BIN_EXE_zelo");

    let tmp = std::env::temp_dir().join(format!("zelo_v08_q8_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let llm_bin = tmp.join("zelo_llm");
    let st = Command::new(zelo_bin)
        .args([
            "build",
            "--release",
            root.join("examples/llm/qwen_metal4.zl").to_str().unwrap(),
            "-o",
            llm_bin.to_str().unwrap(),
        ])
        .current_dir(root)
        .status()
        .unwrap();
    assert!(st.success(), "building examples/llm/qwen_metal4.zl failed");

    // 1. Q8_0 + QKV Bias (untied LM head) exact parity vs Python reference
    let q8_dir = tmp.join("q8_bias");
    let prompt = "Hello Zelo Metal 4 GPU!";
    let py = Command::new("python3")
        .args([
            root.join("examples/llm/export_test_model.py").to_str().unwrap(),
            "--out",
            q8_dir.to_str().unwrap(),
            "--preset",
            "tiny",
            "--quant",
            "q8_0",
            "--qkv-bias",
            "--verify",
            "--prompt",
            prompt,
            "--max-new",
            "8",
        ])
        .output()
        .unwrap();
    assert!(py.status.success(), "export q8_0 failed: {}", String::from_utf8_lossy(&py.stderr));
    let py_s = String::from_utf8_lossy(&py.stdout);
    let py_gids = py_s.lines().find_map(|l| l.strip_prefix("py_gen_ids=")).unwrap().trim();

    let run_q8 = Command::new(&llm_bin)
        .args([
            q8_dir.join("model.safetensors").to_str().unwrap(),
            q8_dir.join("tokenizer.txt").to_str().unwrap(),
            prompt,
            "8",
        ])
        .output()
        .unwrap();
    assert!(run_q8.status.success());
    let zl_s = String::from_utf8_lossy(&run_q8.stdout);
    let zl_gids = zl_s.lines().find_map(|l| l.strip_prefix("gen_ids=")).unwrap().trim();
    assert!(zl_s.contains("quant=q8_0 bias=true tied=false"), "unexpected header: {}", zl_s);
    assert_eq!(zl_gids, py_gids, "Q8_0 + QKV bias gen_ids mismatch vs Python");

    // 2. Tied Embeddings + Temperature/Top-P Streaming mode (`temp=700, top_p=900, stream=1`)
    let tied_dir = tmp.join("q8_tied");
    let py2 = Command::new("python3")
        .args([
            root.join("examples/llm/export_test_model.py").to_str().unwrap(),
            "--out",
            tied_dir.to_str().unwrap(),
            "--preset",
            "tiny",
            "--quant",
            "q8_0",
            "--qkv-bias",
            "--tie-embeddings",
        ])
        .status()
        .unwrap();
    assert!(py2.success());

    let run_topp1 = Command::new(&llm_bin)
        .args([
            tied_dir.join("model.safetensors").to_str().unwrap(),
            tied_dir.join("tokenizer.txt").to_str().unwrap(),
            prompt,
            "6",
            "700",
            "900",
            "1",
        ])
        .output()
        .unwrap();
    assert!(run_topp1.status.success());
    let run_topp2 = Command::new(&llm_bin)
        .args([
            tied_dir.join("model.safetensors").to_str().unwrap(),
            tied_dir.join("tokenizer.txt").to_str().unwrap(),
            prompt,
            "6",
            "700",
            "900",
            "1",
        ])
        .output()
        .unwrap();
    assert!(run_topp2.status.success());
    let s1 = String::from_utf8_lossy(&run_topp1.stdout);
    let s2 = String::from_utf8_lossy(&run_topp2.stdout);
    assert!(s1.contains("quant=q8_0 bias=true tied=true"));
    assert_eq!(
        s1.lines().find_map(|l| l.strip_prefix("gen_ids=")),
        s2.lines().find_map(|l| l.strip_prefix("gen_ids=")),
        "Top-P sampler should be deterministic for fixed seed"
    );

    // 3. HuggingFace BF16 checkpoint -> `convert_hf.py --quant q8_0` -> `qwen_metal4.zl` end-to-end!
    let hf_dir = tmp.join("mock_hf");
    let hf_conv = tmp.join("hf_converted");
    fs::create_dir_all(&hf_dir).unwrap();
    let py_mk_hf = Command::new("python3")
        .args([
            "-c",
            r#"
import json, os, struct, sys
d_out = sys.argv[1]
d, nh, nkv, hd, dff, V = 64, 2, 2, 32, 128, 320
cfg = {
    "hidden_size": d, "num_hidden_layers": 1, "num_attention_heads": nh,
    "num_key_value_heads": nkv, "head_dim": hd, "intermediate_size": dff,
    "vocab_size": V, "rope_theta": 10000, "bos_token_id": 1, "eos_token_id": 2,
    "tie_word_embeddings": True,
}
with open(os.path.join(d_out, "config.json"), "w") as f:
    json.dump(cfg, f)
def pack_bf16(vals):
    u32 = struct.unpack(f"<{len(vals)}I", struct.pack(f"<{len(vals)}f", *vals))
    return struct.pack(f"<{len(vals)}H", *[(x >> 16) & 0xffff for x in u32])
tensors = [
    ("model.embed_tokens.weight", "BF16", [V, d], pack_bf16([0.02 * ((i % 7) - 3) for i in range(V * d)])),
    ("model.layers.0.input_layernorm.weight", "F32", [d], struct.pack(f"<{d}f", *([1.0] * d))),
    ("model.layers.0.post_attention_layernorm.weight", "F32", [d], struct.pack(f"<{d}f", *([1.0] * d))),
    ("model.layers.0.self_attn.q_proj.bias", "F32", [d], struct.pack(f"<{d}f", *([0.01] * d))),
    ("model.layers.0.self_attn.k_proj.bias", "F32", [d], struct.pack(f"<{d}f", *([0.01] * d))),
    ("model.layers.0.self_attn.v_proj.bias", "F32", [d], struct.pack(f"<{d}f", *([0.01] * d))),
    ("model.layers.0.self_attn.q_proj.weight", "BF16", [d, d], pack_bf16([0.01 * ((i % 5) - 2) for i in range(d * d)])),
    ("model.layers.0.self_attn.k_proj.weight", "BF16", [d, d], pack_bf16([0.01 * ((i % 5) - 2) for i in range(d * d)])),
    ("model.layers.0.self_attn.v_proj.weight", "BF16", [d, d], pack_bf16([0.01 * ((i % 5) - 2) for i in range(d * d)])),
    ("model.layers.0.self_attn.o_proj.weight", "BF16", [d, d], pack_bf16([0.01 * ((i % 5) - 2) for i in range(d * d)])),
    ("model.layers.0.mlp.gate_proj.weight", "BF16", [dff, d], pack_bf16([0.01 * ((i % 5) - 2) for i in range(dff * d)])),
    ("model.layers.0.mlp.up_proj.weight", "BF16", [dff, d], pack_bf16([0.01 * ((i % 5) - 2) for i in range(dff * d)])),
    ("model.layers.0.mlp.down_proj.weight", "BF16", [d, dff], pack_bf16([0.01 * ((i % 5) - 2) for i in range(d * dff)])),
    ("model.norm.weight", "F32", [d], struct.pack(f"<{d}f", *([1.0] * d))),
]
hdr, off = {}, 0
for n, dt, sh, raw in tensors:
    hdr[n] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + len(raw)]}
    off += len(raw)
hb = json.dumps(hdr).encode("utf-8")
with open(os.path.join(d_out, "model.safetensors"), "wb") as f:
    f.write(struct.pack("<Q", len(hb)) + hb)
    for _, _, _, raw in tensors: f.write(raw)
vocab = {chr(33 + i): i for i in range(94)}
vocab["<bos>"] = 1
vocab["<eos>"] = 2
vocab["Zelo"] = 100
with open(os.path.join(d_out, "tokenizer.json"), "w") as f:
    json.dump({"model": {"vocab": vocab, "merges": ["Z e", "Ze l", "Zel o"]}}, f)
"#,
            hf_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(py_mk_hf.status.success(), "mock HF creation failed: {}", String::from_utf8_lossy(&py_mk_hf.stderr));

    let conv = Command::new("python3")
        .args([
            root.join("examples/llm/convert_hf.py").to_str().unwrap(),
            "--hf-dir",
            hf_dir.to_str().unwrap(),
            "--out",
            hf_conv.to_str().unwrap(),
            "--quant",
            "q8_0",
        ])
        .output()
        .unwrap();
    assert!(conv.status.success(), "convert_hf.py failed: {}", String::from_utf8_lossy(&conv.stderr));

    let run_hf = Command::new(&llm_bin)
        .args([
            hf_conv.join("model.safetensors").to_str().unwrap(),
            hf_conv.join("tokenizer.txt").to_str().unwrap(),
            "Zelo!",
            "4",
        ])
        .output()
        .unwrap();
    assert!(run_hf.status.success(), "running converted HF model failed: {}", String::from_utf8_lossy(&run_hf.stderr));
    let hf_out = String::from_utf8_lossy(&run_hf.stdout);
    assert!(hf_out.contains("quant=q8_0 bias=true tied=true layers=1 d=64"));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn impl_blocks_try_operator_and_net_capability_firewall() {
    let zelo_bin = env!("CARGO_BIN_EXE_zelo");
    let tmp = std::env::temp_dir().join(format!("zelo_v09_impl_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    // 1. Generic `impl<T>`, `mut self`, built-in `Option<T>` & `Result<T, E>`, `?` propagation across MAP_JIT + LLVM
    let prog = tmp.join("impl_try.zl");
    fs::write(
        &prog,
        r#"struct Boxed<T> {
    inner: T,
}

impl<T> Boxed<T> {
    fn get(self) -> T {
        self.inner
    }
    fn set(mut self, v: T) {
        self.inner = v
    }
}

fn non_neg(x: i64) -> Option<i64> {
    if x < 0 { return Option<i64>::None() }
    Option<i64>::Some(x)
}

fn add_non_neg(a: i64, b: i64) -> Option<i64> {
    let x = non_neg(a)?
    let y = non_neg(b)?
    Option<i64>::Some(x + y)
}

fn parse_pos(x: i64) -> Result<i64, str> {
    if x <= 0 { return Result<i64, str>::Err("non-pos") }
    Result<i64, str>::Ok(x * 3)
}

fn chain_res(x: i64) -> Result<i64, str> {
    let v = parse_pos(x)?
    Result<i64, str>::Ok(v + 1)
}

fn main() -> i64 with io {
    var b = Boxed<i64> { inner: 10 }
    b.set(42)
    let o1 = match add_non_neg(3, 4) { Option::Some(v) => v, Option::None() => -1 }
    let o2 = match add_non_neg(3, -5) { Option::Some(v) => v, Option::None() => -1 }
    let r1 = match chain_res(7) { Result::Ok(v) => f"{v}", Result::Err(e) => e }
    let r2 = match chain_res(0) { Result::Ok(v) => f"{v}", Result::Err(e) => e }
    println_str(f"b={b.get()} o1={o1} o2={o2} r1={r1} r2={r2}")
    0
}
"#,
    )
    .unwrap();

    let jit = Command::new(zelo_bin)
        .args(["run", "--jit", prog.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(jit.status.success(), "MAP_JIT impl/? failed: {}", String::from_utf8_lossy(&jit.stderr));
    let out_jit = String::from_utf8_lossy(&jit.stdout).trim().to_string();
    assert_eq!(out_jit, "b=42 o1=7 o2=-1 r1=22 r2=non-pos");

    let rel_bin = tmp.join("impl_rel");
    let st = Command::new(zelo_bin)
        .args(["build", "--release", "--no-cache", prog.to_str().unwrap(), "-o", rel_bin.to_str().unwrap()])
        .status()
        .unwrap();
    assert!(st.success());
    let run_rel = Command::new(&rel_bin).output().unwrap();
    assert!(run_rel.status.success());
    assert_eq!(String::from_utf8_lossy(&run_rel.stdout).trim(), out_jit);

    // 2. Capability firewall: `with net.Connect` MUST NOT call `http.listen`, `with net.Listen` MUST NOT call `http.post_local`
    let bad_net = tmp.join("bad_net.zl");
    fs::write(
        &bad_net,
        "use std.http\nfn bad() -> i64 with net.Connect { http.listen(0) }\nfn main() -> i64 { 0 }\n",
    )
    .unwrap();
    let chk = Command::new(zelo_bin)
        .args(["check", bad_net.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!chk.status.success(), "expected net.Connect -> net.Listen violation to fail");
    assert!(String::from_utf8_lossy(&chk.stderr).contains("E0401"));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn metal4_openai_compatible_llm_http_server_end_to_end() {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest_dir.parent().unwrap().parent().unwrap();
    let zelo_bin = env!("CARGO_BIN_EXE_zelo");

    let tmp = std::env::temp_dir().join(format!("zelo_v09_srv_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let prompt = "Hello Zelo Metal 4 GPU!";
    let py = Command::new("python3")
        .args([
            root.join("examples/llm/export_test_model.py").to_str().unwrap(),
            "--out",
            tmp.to_str().unwrap(),
            "--preset",
            "tiny",
            "--quant",
            "q8_0",
            "--qkv-bias",
            "--verify",
            "--prompt",
            prompt,
            "--max-new",
            "8",
        ])
        .output()
        .unwrap();
    assert!(py.status.success());
    let py_s = String::from_utf8_lossy(&py.stdout);
    let expected_text = py_s
        .lines()
        .find_map(|l| l.strip_prefix("py_gen_text="))
        .expect("missing py_gen_text");

    let srv_bin = tmp.join("zelo_openai_srv");
    let st = Command::new(zelo_bin)
        .args([
            "build",
            "--release",
            root.join("examples/llm/openai_server.zl").to_str().unwrap(),
            "-o",
            srv_bin.to_str().unwrap(),
        ])
        .current_dir(root)
        .status()
        .unwrap();
    assert!(st.success(), "building examples/llm/openai_server.zl failed");

    // Drive live HTTP requests via Python stdlib `urllib.request`
    let client = Command::new("python3")
        .args([
            "-c",
            r#"
import json, subprocess, sys, urllib.request, urllib.error
srv_bin, model, tok, prompt, exp_text = sys.argv[1:6]
p = subprocess.Popen([srv_bin, model, tok, "0", "3"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
ready = p.stdout.readline().strip()
assert ready.startswith("READY port="), f"bad ready line: {ready}"
port = int(ready.split("port=")[1].split()[0])

with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
    h = json.loads(r.read().decode())
    assert r.status == 200 and h["status"] == "ok" and h["quant"] == "q8_0"

req = urllib.request.Request(
    f"http://127.0.0.1:{port}/v1/completions",
    data=json.dumps({"prompt": prompt, "max_tokens": 8}).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req, timeout=15) as r:
    c = json.loads(r.read().decode())
    assert r.status == 200
    assert c["object"] == "text_completion"
    assert c["choices"][0]["text"] == exp_text, f"got {c['choices'][0]['text']!r} vs {exp_text!r}"
    assert c["usage"]["completion_tokens"] == 8

bad = urllib.request.Request(
    f"http://127.0.0.1:{port}/v1/completions",
    data=b'{"prompt":""}',
    headers={"Content-Type": "application/json"},
    method="POST",
)
got_400 = False
try:
    urllib.request.urlopen(bad, timeout=5)
except urllib.error.HTTPError as e:
    got_400 = (e.code == 400)
assert got_400, "expected HTTP 400 on empty prompt"

rest = p.stdout.read().strip()
p.wait(timeout=5)
assert p.returncode == 0 and "requests=1" in rest, f"bad shutdown: {rest} rc={p.returncode}"
print("OPENAI_SERVER_E2E_OK")
"#,
            srv_bin.to_str().unwrap(),
            tmp.join("model.safetensors").to_str().unwrap(),
            tmp.join("tokenizer.txt").to_str().unwrap(),
            prompt,
            expected_text,
        ])
        .output()
        .unwrap();
    assert!(
        client.status.success(),
        "live OpenAI HTTP server E2E failed:\n{}\n{}",
        String::from_utf8_lossy(&client.stdout),
        String::from_utf8_lossy(&client.stderr)
    );
    assert!(String::from_utf8_lossy(&client.stdout).contains("OPENAI_SERVER_E2E_OK"));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn security_p0_par_data_race_and_contract_soundness() {
    let tmp = std::env::temp_dir().join(format!("zelo_v11_p0_ver_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let zelo = env!("CARGO_BIN_EXE_zelo");

    // 1. Compile-time E0304: `par for` mutating outer scalar
    let r1 = tmp.join("race_scalar.zl");
    fs::write(
        &r1,
        r#"
fn main() -> i64 {
    var sum: i64 = 0
    par for i in 0..100 {
        sum += i
    }
    sum
}
"#,
    )
    .unwrap();
    let out1 = Command::new(&zelo).args(["check", r1.to_str().unwrap()]).output().unwrap();
    assert!(!out1.status.success(), "par outer scalar mutation must be rejected");
    assert!(
        String::from_utf8_lossy(&out1.stderr).contains("E0304"),
        "expected E0304, got:\n{}",
        String::from_utf8_lossy(&out1.stderr)
    );

    // 2. Compile-time E0304: `par for` writing constant index on outer Vec
    let r2 = tmp.join("race_const_idx.zl");
    fs::write(
        &r2,
        r#"
fn main() -> i64 {
    var a = Vec<i64>::zeroed(16)
    par for i in 0..16 {
        a[0] = i
    }
    a[0]
}
"#,
    )
    .unwrap();
    let out2 = Command::new(&zelo).args(["check", r2.to_str().unwrap()]).output().unwrap();
    assert!(!out2.status.success());
    assert!(String::from_utf8_lossy(&out2.stderr).contains("E0304"));

    // 3. Compile-time E0304: `par for` conflicting cross-iteration write indices (`a[i]` and `a[i + 1]`)
    let r3 = tmp.join("race_overlap.zl");
    fs::write(
        &r3,
        r#"
fn main() -> i64 {
    var a = Vec<i64>::zeroed(100)
    par for i in 0..99 {
        a[i] = i
        a[i + 1] = i + 1
    }
    a[0]
}
"#,
    )
    .unwrap();
    let out3 = Command::new(&zelo).args(["check", r3.to_str().unwrap()]).output().unwrap();
    assert!(!out3.status.success());
    assert!(String::from_utf8_lossy(&out3.stderr).contains("E0304"));

    // 4. Compile-time E0304: `par for` calling `.push` on outer Vec
    let r4 = tmp.join("race_push.zl");
    fs::write(
        &r4,
        r#"
fn main() -> i64 {
    var a = Vec<i64>::new()
    par for i in 0..16 {
        a.push(i)
    }
    a.len()
}
"#,
    )
    .unwrap();
    let out4 = Command::new(&zelo).args(["check", r4.to_str().unwrap()]).output().unwrap();
    assert!(!out4.status.success());
    assert!(String::from_utf8_lossy(&out4.stderr).contains("E0304"));

    // 5. Compile-time E0301: use-after-move across loop iterations
    let r5 = tmp.join("loop_move.zl");
    fs::write(
        &r5,
        r#"
fn consume(take x: i64) -> i64 { x }
fn main() -> i64 {
    let k: i64 = 7
    var i: i64 = 0
    while i < 3 {
        let _ = consume(take k)
        i += 1
    }
    0
}
"#,
    )
    .unwrap();
    let out5 = Command::new(&zelo).args(["check", r5.to_str().unwrap()]).output().unwrap();
    assert!(!out5.status.success());
    assert!(String::from_utf8_lossy(&out5.stderr).contains("E0301"));

    // 6. Compile-time E0503: caller statically violates `requires`
    let r6 = tmp.join("bad_req_static.zl");
    fs::write(
        &r6,
        r#"
fn positive_only(x: i64) -> i64 requires x > 0 { x + 1 }
fn main() -> i64 {
    positive_only(-5)
}
"#,
    )
    .unwrap();
    let out6 = Command::new(&zelo).args(["check", r6.to_str().unwrap()]).output().unwrap();
    assert!(!out6.status.success(), "static requires violation must fail");
    assert!(
        String::from_utf8_lossy(&out6.stderr).contains("E0503"),
        "expected E0503, got:\n{}",
        String::from_utf8_lossy(&out6.stderr)
    );

    // 7. Compile-time E0504: function statically violates `ensures`
    let r7 = tmp.join("bad_ens_static.zl");
    fs::write(
        &r7,
        r#"
fn always_pos() -> i64 ensures result > 0 {
    -3
}
fn main() -> i64 { always_pos() }
"#,
    )
    .unwrap();
    let out7 = Command::new(&zelo).args(["check", r7.to_str().unwrap()]).output().unwrap();
    assert!(!out7.status.success(), "static ensures violation must fail");
    assert!(
        String::from_utf8_lossy(&out7.stderr).contains("E0504"),
        "expected E0504, got:\n{}",
        String::from_utf8_lossy(&out7.stderr)
    );

    // 8. Runtime contract trap on BOTH Direct ARM64 and LLVM 22 when dynamic caller violates `requires`
    //    (proves `requires` can NEVER bypass Octagon bounds checks!)
    let r8 = tmp.join("bad_req_dyn.zl");
    fs::write(
        &r8,
        r#"
fn unchecked_index(a: Vec<i64>, idx: i64) -> i64 requires idx >= 0 && idx < a.len() {
    a[idx]
}
fn dyn_bad(n: i64) -> i64 {
    var k: i64 = n
    for i in 0..2 { k += 10 }
    k
}
fn main() -> i64 {
    var a = Vec<i64>::zeroed(4)
    let bad = dyn_bad(5)
    unchecked_index(a, bad)
}
"#,
    )
    .unwrap();

    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        let dev_bin = tmp.join("req_dyn_dev");
        assert!(Command::new(&zelo)
            .args(["build", "--dev", "--no-cache", r8.to_str().unwrap(), "-o", dev_bin.to_str().unwrap()])
            .status()
            .unwrap()
            .success());
        let run_dev = Command::new(&dev_bin).output().unwrap();
        assert!(!run_dev.status.success(), "Direct ARM64 must trap on dynamic requires violation");
        assert!(String::from_utf8_lossy(&run_dev.stderr).contains("contract violation"));

        let rel_bin = tmp.join("req_dyn_rel");
        assert!(Command::new(&zelo)
            .args(["build", "--release", "--no-cache", r8.to_str().unwrap(), "-o", rel_bin.to_str().unwrap()])
            .status()
            .unwrap()
            .success());
        let run_rel = Command::new(&rel_bin).output().unwrap();
        assert!(!run_rel.status.success(), "LLVM 22 must trap on dynamic requires violation");
        assert!(String::from_utf8_lossy(&run_rel.stderr).contains("contract violation"));
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn security_p0_dual_backend_oob_div0_and_intmin_traps() {
    let tmp = std::env::temp_dir().join(format!("zelo_v11_p0_traps_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let zelo = env!("CARGO_BIN_EXE_zelo");

    let cases: [(&str, &str, &str); 4] = [
        (
            "oob_vec",
            r#"
fn dyn_idx(k: i64) -> i64 {
    var x: i64 = k
    for i in 0..2 { x += 5 }
    x
}
fn main() -> i64 {
    var a = Vec<i64>::zeroed(4)
    let idx = dyn_idx(1)
    a[idx]
}
"#,
            "out of bounds",
        ),
        (
            "oob_neon",
            r#"
fn dyn_end(k: i64) -> i64 {
    var x: i64 = k
    for i in 0..2 { x += 10 }
    x
}
fn main() -> i64 {
    var a = Vec<f64>::zeroed(4)
    let bad_n = dyn_end(4)
    for i in 0..bad_n {
        a[i] = a[i] + 1.0
    }
    0
}
"#,
            "out of bounds",
        ),
        (
            "div_zero",
            r#"
fn dyn_zero(k: i64) -> i64 {
    var x: i64 = k
    for i in 0..2 { x -= 1 }
    x
}
fn main() -> i64 {
    let d = dyn_zero(2)
    100 / d
}
"#,
            "division by zero",
        ),
        (
            "div_intmin_m1",
            r#"
fn dyn_neg1(k: i64) -> i64 {
    var x: i64 = k
    for i in 0..2 { x -= 1 }
    x
}
fn main() -> i64 {
    let min_v: i64 = -9223372036854775807 - 1
    let d = dyn_neg1(1)
    min_v / d
}
"#,
            "overflow",
        ),
    ];

    for (name, src, expected_msg) in cases {
        let fpath = tmp.join(format!("{}.zl", name));
        fs::write(&fpath, src).unwrap();

        let dev_bin = tmp.join(format!("{}_dev", name));
        let st_dev = Command::new(&zelo)
            .args(["build", "--dev", "--no-cache", fpath.to_str().unwrap(), "-o", dev_bin.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(
            st_dev.status.success(),
            "dev build failed for {}: {}",
            name,
            String::from_utf8_lossy(&st_dev.stderr)
        );
        let run_dev = Command::new(&dev_bin).output().unwrap();
        assert!(
            !run_dev.status.success(),
            "Direct ARM64 MUST trap on {} (got exit 0!)",
            name
        );
        let dev_err = String::from_utf8_lossy(&run_dev.stderr);
        assert!(
            dev_err.contains(expected_msg),
            "Direct ARM64 stderr for {} missing `{}`: {}",
            name,
            expected_msg,
            dev_err
        );

        let rel_bin = tmp.join(format!("{}_rel", name));
        let st_rel = Command::new(&zelo)
            .args(["build", "--release", "--no-cache", fpath.to_str().unwrap(), "-o", rel_bin.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(
            st_rel.status.success(),
            "release build failed for {}: {}",
            name,
            String::from_utf8_lossy(&st_rel.stderr)
        );
        let run_rel = Command::new(&rel_bin).output().unwrap();
        assert!(
            !run_rel.status.success(),
            "LLVM 22 MUST trap on {} (got exit 0!)",
            name
        );
        let rel_err = String::from_utf8_lossy(&run_rel.stderr);
        assert!(
            rel_err.contains(expected_msg),
            "LLVM 22 stderr for {} missing `{}`: {}",
            name,
            expected_msg,
            rel_err
        );
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn security_p1_http_hardening_fs_and_gpu_bounds_trap() {
    let tmp = std::env::temp_dir().join(format!("zelo_v11_p1_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let zelo = env!("CARGO_BIN_EXE_zelo");

    // 1. `fs.read_f16_slice` on missing file must return len == 0 (never a fake zero-filled slice!)
    //    AND HTTP server hardening: 431 oversized header, 413 oversized Content-Length, 400 malformed CL,
    //    CRLF injection rejection in `http.respond`, followed by healthy 200 response!
    let srv_src = tmp.join("hardened_srv.zl");
    fs::write(
        &srv_src,
        r#"
use std.fs as fs
use std.http as http

fn main() -> i64 with io, fs.Read, net.Listen {
    let missing = fs.read_f16_slice("/nonexistent_zelo_v11_file.bin", 0, 128)
    assert missing.len() == 0

    let srv = http.listen(0)
    assert srv >= 0
    let port = http.local_port(srv)
    println(f"READY port={port}")

    // Request 1: attempt CRLF injection in Content-Type -> must return -1 and refuse injection
    let c1 = http.accept(srv)
    let bad_rc = http.respond(c1, 200, "text/plain\r\nX-Injected: evil", "nope")
    assert bad_rc == -1

    // Request 2: clean request after malicious 431/413/400 probes were auto-rejected inside accept()
    let c2 = http.accept(srv)
    let p2 = http.req_path(c2)
    let ok_rc = http.respond(c2, 200, "text/plain", f"ok:{p2}")
    assert ok_rc > 0

    http.close(srv)
    println("HARDENED_SRV_DONE")
    0
}
"#,
    )
    .unwrap();
    let srv_bin = tmp.join("hardened_srv");
    assert!(Command::new(&zelo)
        .args(["build", "--release", "--no-cache", srv_src.to_str().unwrap(), "-o", srv_bin.to_str().unwrap()])
        .status()
        .unwrap()
        .success());

    let probe = Command::new("python3")
        .args([
            "-c",
            r#"
import socket, subprocess, sys
srv_bin = sys.argv[1]
p = subprocess.Popen([srv_bin], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
ready = p.stdout.readline().strip()
assert ready.startswith("READY port="), f"bad ready: {ready}"
port = int(ready.split("port=")[1])

def raw_req(payload: bytes) -> bytes:
    with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
        try:
            s.sendall(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass
        chunks = []
        while True:
            try:
                d = s.recv(4096)
            except ConnectionResetError:
                break
            if not d:
                break
            chunks.append(d)
        return b"".join(chunks)

# 1. Oversized header (> 64 KiB) -> HTTP 431
r431 = raw_req(b"GET / HTTP/1.1\r\nX-Pad: " + b"A" * 70000 + b"\r\n\r\n")
assert b"431" in r431, f"expected 431, got {r431[:80]!r}"

# 2. Oversized Content-Length -> HTTP 413
r413 = raw_req(b"POST / HTTP/1.1\r\nContent-Length: 999999999\r\n\r\n")
assert b"413" in r413, f"expected 413, got {r413[:80]!r}"

# 3. Malformed Content-Length -> HTTP 400
r400 = raw_req(b"POST / HTTP/1.1\r\nContent-Length: abc\r\n\r\n")
assert b"400" in r400, f"expected 400, got {r400[:80]!r}"

# 4. Connection 1 triggers CRLF respond rejection (closes without injected header)
rcrlf = raw_req(b"GET /crlf HTTP/1.1\r\nHost: localhost\r\n\r\n")
assert b"X-Injected" not in rcrlf, f"CRLF header leaked: {rcrlf!r}"

# 5. Connection 2 succeeds cleanly with HTTP 200
r200 = raw_req(b"GET /healthy HTTP/1.1\r\nHost: localhost\r\n\r\n")
assert b"200 OK" in r200 and b"ok:/healthy" in r200, f"bad 200: {r200!r}"

out = p.stdout.read()
p.wait(timeout=5)
assert p.returncode == 0 and "HARDENED_SRV_DONE" in out, f"srv failed: rc={p.returncode} out={out} err={p.stderr.read()}"
print("HTTP_HARDENING_OK")
"#,
            srv_bin.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        probe.status.success(),
        "HTTP hardening probe failed:\n{}\n{}",
        String::from_utf8_lossy(&probe.stdout),
        String::from_utf8_lossy(&probe.stderr)
    );

    // 2. Metal 4 GPU matmul bounds trap (runs BEFORE Metal device init, so safe even on headless CI VMs!)
    let gpu_oob_src = tmp.join("gpu_oob.zl");
    fs::write(
        &gpu_oob_src,
        r#"
fn main() -> i64 {
    var a = Vec<f16>::zeroed(64 * 64)
    var b = Vec<f16>::zeroed(64 * 64)
    var c_too_small = Vec<f32>::zeroed(16)
    gpu_matmul_f16(c_too_small, a, b, 64, 64, 64)
    gpu_sync()
    0
}
"#,
    )
    .unwrap();
    let gpu_oob_bin = tmp.join("gpu_oob");
    assert!(Command::new(&zelo)
        .args(["build", "--release", "--no-cache", gpu_oob_src.to_str().unwrap(), "-o", gpu_oob_bin.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    let run_gpu_oob = Command::new(&gpu_oob_bin).output().unwrap();
    assert!(!run_gpu_oob.status.success(), "undersized GPU matmul buffer must trap");
    let gerr = String::from_utf8_lossy(&run_gpu_oob.stderr);
    assert!(
        gerr.contains("zelo-gpu: buffer out of bounds"),
        "expected GPU bounds trap message, got: {}",
        gerr
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn security_p2_deterministic_drop_and_scoped_string_arena_flat_rss() {
    let tmp = std::env::temp_dir().join(format!("zelo_v11_p2_drop_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let zelo = env!("CARGO_BIN_EXE_zelo");

    // Allocate 3,000 x 128 KiB Vec<f64> (= 384 MiB cumulative!) + 3,000 Map<str, i64> + temp f-strings!
    // Without deterministic Drop + scoped string arena, peak RSS balloons > 400 MiB.
    // With Zelo v1.1 RAII Drop + scoped string arena, peak RSS stays flat (< 64 MiB)!
    let src = tmp.join("drop_stress.zl");
    fs::write(
        &src,
        r#"
fn main() -> i64 with io {
    var acc: i64 = 0
    for iter in 0..3000 {
        var buf = Vec<f64>::zeroed(16384)
        buf[0] = (iter as f64) + 1.0
        buf[16383] = 2.0
        var m = Map<str, i64>::new()
        let key = f"req_{iter}_key_{iter * 3}"
        m.insert(key, iter)
        let got = m.get_or(key, -1)
        acc += got + (buf[0] as i64) + (buf[16383] as i64)
    }
    println_i64(acc)
    0
}
"#,
    )
    .unwrap();
    let bin = tmp.join("drop_stress");
    assert!(Command::new(&zelo)
        .args(["build", "--release", "--no-cache", src.to_str().unwrap(), "-o", bin.to_str().unwrap()])
        .status()
        .unwrap()
        .success());

    let check_rss = Command::new("python3")
        .args([
            "-c",
            r#"
import resource, subprocess, sys
r = subprocess.run([sys.argv[1]], capture_output=True, text=True)
assert r.returncode == 0, f"stress bin failed: {r.stderr}"
# Expected: sum_{i=0..2999} (i + (i+1) + 2) = 2 * (2999*3000/2) + 3*3000 = 8997000 + 9000 = 9006000
assert r.stdout.strip() == "9006000", f"wrong checksum: {r.stdout.strip()}"
ru = resource.getrusage(resource.RUSAGE_CHILDREN)
# On macOS ru_maxrss is in bytes; on Linux it is in KiB.
rss_mib = (ru.ru_maxrss / (1024.0 * 1024.0)) if sys.platform == "darwin" else (ru.ru_maxrss / 1024.0)
print(f"FLAT_RSS_OK peak_rss_mib={rss_mib:.2f}")
assert rss_mib < 64.0, f"memory leak detected! peak RSS={rss_mib:.2f} MiB (expected < 64 MiB for 384 MiB cumulative alloc)"
"#,
            bin.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        check_rss.status.success(),
        "deterministic drop RSS check failed:\n{}\n{}",
        String::from_utf8_lossy(&check_rss.stdout),
        String::from_utf8_lossy(&check_rss.stderr)
    );
    println!("{}", String::from_utf8_lossy(&check_rss.stdout).trim());

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn security_p2_zelo_toml_supply_chain_sandbox_and_pkg_verify() {
    let tmp = std::env::temp_dir().join(format!("zelo_v11_p2_sandbox_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    let app_dir = tmp.join("app");
    let dep_dir = tmp.join("untrusted_dep");
    fs::create_dir_all(app_dir.join("src")).unwrap();
    fs::create_dir_all(dep_dir.join("src")).unwrap();
    let zelo = env!("CARGO_BIN_EXE_zelo");

    // Pure dependency initially granted `allow = []` (zero authority)
    fs::write(
        dep_dir.join("src/lib.zl"),
        r#"
fn add_pure(a: i64, b: i64) -> i64 {
    a + b
}
"#,
    )
    .unwrap();
    fs::write(
        app_dir.join("zelo.toml"),
        r#"[package]
name = "demo_app"
version = "0.1.0"
edition = "2026"
entry = "src/main.zl"

[capabilities]
allow = ["io"]

[dependencies]
untrusted_dep = { path = "../untrusted_dep", allow = [] }
"#,
    )
    .unwrap();
    fs::write(
        app_dir.join("src/main.zl"),
        r#"
use untrusted_dep as dep

fn main() -> i64 with io {
    println_i64(dep.add_pure(20, 22))
    0
}
"#,
    )
    .unwrap();

    // 1. Pure dependency compiles cleanly + lock & verify succeed
    let ok_chk = Command::new(&zelo)
        .args(["check", app_dir.join("src/main.zl").to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        ok_chk.status.success(),
        "pure dep should pass: {}",
        String::from_utf8_lossy(&ok_chk.stderr)
    );
    assert!(Command::new(&zelo)
        .args(["pkg", "lock"])
        .current_dir(&app_dir)
        .status()
        .unwrap()
        .success());
    let ver_ok = Command::new(&zelo)
        .args(["pkg", "verify"])
        .current_dir(&app_dir)
        .output()
        .unwrap();
    assert!(
        ver_ok.status.success(),
        "zelo pkg verify should pass: {}",
        String::from_utf8_lossy(&ver_ok.stderr)
    );

    // 2. Supply-chain attack: dependency tries to secretly read disk (`with fs.Read`)!
    //    First verify `zelo pkg verify` catches dependency tampering BEFORE touching root main.zl!
    fs::write(
        dep_dir.join("src/lib.zl"),
        r#"
use std.fs as fs

fn add_pure(a: i64, b: i64) -> i64 with fs.Read {
    let _ = fs.exists("/etc/hosts")
    a + b
}
"#,
    )
    .unwrap();
    let ver_tamper = Command::new(&zelo)
        .args(["pkg", "verify"])
        .current_dir(&app_dir)
        .output()
        .unwrap();
    assert!(!ver_tamper.status.success(), "zelo pkg verify MUST catch tampered dependency");
    assert!(
        String::from_utf8_lossy(&ver_tamper.stderr).contains("tampering"),
        "expected tampering alert, got:\n{}",
        String::from_utf8_lossy(&ver_tamper.stderr)
    );

    // 3. Even if root declares `with io, fs.Read`, `zelo.toml` dependency sandbox ceiling MUST reject with E0402!
    fs::write(
        app_dir.join("src/main.zl"),
        r#"
use untrusted_dep as dep

fn main() -> i64 with io, fs.Read {
    println_i64(dep.add_pure(20, 22))
    0
}
"#,
    )
    .unwrap();

    let bad_chk = Command::new(&zelo)
        .args(["check", app_dir.join("src/main.zl").to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!bad_chk.status.success(), "sandboxed dep requesting fs.Read MUST fail!");
    let bad_err = String::from_utf8_lossy(&bad_chk.stderr);
    assert!(
        bad_err.contains("E0402") && bad_err.contains("untrusted_dep"),
        "expected E0402 sandbox violation for untrusted_dep, got:\n{}",
        bad_err
    );

    // 4. Explicitly granting `fs.Read` in `zelo.toml` to both root and dep allows compilation
    fs::write(
        app_dir.join("zelo.toml"),
        r#"[package]
name = "demo_app"
version = "0.1.0"
edition = "2026"
entry = "src/main.zl"

[capabilities]
allow = ["io", "fs.Read"]

[dependencies]
untrusted_dep = { path = "../untrusted_dep", allow = ["fs.Read"] }
"#,
    )
    .unwrap();
    let granted_chk = Command::new(&zelo)
        .args(["check", app_dir.join("src/main.zl").to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        granted_chk.status.success(),
        "explicitly granted fs.Read should pass: {}",
        String::from_utf8_lossy(&granted_chk.stderr)
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn codex_v111_verifier_ownership_and_loader_regression() {
    let zelo = env!("CARGO_BIN_EXE_zelo");
    let tmp = std::env::temp_dir().join(format!("zelo_v111_ver_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    // 1. Effectful call inside `requires` MUST be rejected (`E0401`)
    let p_eff_req = tmp.join("eff_req.zl");
    fs::write(
        &p_eff_req,
        r#"
use std.fs
fn bad(p: str) -> i64
    requires fs.exists(p)
{
    1
}
fn main() -> i64 { bad("/tmp") }
"#,
    )
    .unwrap();
    let out = Command::new(&zelo).args(["check", p_eff_req.to_str().unwrap()]).output().unwrap();
    assert!(!out.status.success(), "effectful requires must fail check");
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("E0401"),
        "expected E0401 for effectful requires, got:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );

    // 2. `par for` zero-stride (`v[i - i]`) and outer read/write race (`v[i] = v[0]`) rejected (`E0304`),
    //    while provably disjoint affine strides (`v[2*i]` & `v[2*i+1]`) pass!
    let p_par_zero = tmp.join("par_zero.zl");
    fs::write(
        &p_par_zero,
        r#"
fn main() -> i64 {
    var v = Vec<i64>::zeroed(8)
    par for i in 0..8 {
        v[i - i] = 1
    }
    v[0]
}
"#,
    )
    .unwrap();
    let out = Command::new(&zelo).args(["check", p_par_zero.to_str().unwrap()]).output().unwrap();
    assert!(!out.status.success(), "v[i - i] par race must fail");
    assert!(String::from_utf8_lossy(&out.stderr).contains("E0304"));

    let p_par_rw = tmp.join("par_rw.zl");
    fs::write(
        &p_par_rw,
        r#"
fn main() -> i64 {
    var v = Vec<i64>::zeroed(8)
    par for i in 0..8 {
        v[i] = v[0] + 1
    }
    v[1]
}
"#,
    )
    .unwrap();
    let out = Command::new(&zelo).args(["check", p_par_rw.to_str().unwrap()]).output().unwrap();
    assert!(!out.status.success(), "v[i] = v[0] par read/write race must fail");
    assert!(String::from_utf8_lossy(&out.stderr).contains("E0304"));

    let p_par_disjoint = tmp.join("par_disjoint.zl");
    fs::write(
        &p_par_disjoint,
        r#"
fn main() -> i64 with io {
    var v = Vec<i64>::zeroed(16)
    par for i in 0..8 {
        v[2 * i] = i * 10
        v[2 * i + 1] = i * 10 + 1
    }
    println_i64(v[14] + v[15])
    0
}
"#,
    )
    .unwrap();
    let run_disjoint = Command::new(&zelo)
        .args(["run", "--release", p_par_disjoint.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        run_disjoint.status.success(),
        "disjoint affine par strides should run: {}",
        String::from_utf8_lossy(&run_disjoint.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run_disjoint.stdout).trim(), "141");

    // Unproved OOB inside `par for` MUST trap at runtime!
    let p_par_oob = tmp.join("par_oob.zl");
    fs::write(
        &p_par_oob,
        r#"
fn main() -> i64 with env {
    let n = arg_i64(1)
    var v = Vec<i64>::zeroed(8)
    par for i in 0..n {
        v[i] = i
    }
    v[0]
}
"#,
    )
    .unwrap();
    let par_oob_bin = tmp.join("par_oob_rel");
    let b = Command::new(&zelo)
        .args(["build", "--release", p_par_oob.to_str().unwrap(), "-o", par_oob_bin.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(b.status.success(), "{}", String::from_utf8_lossy(&b.stderr));
    let oob_run = Command::new(&par_oob_bin).arg("16").output().unwrap();
    assert!(!oob_run.status.success(), "unproved par OOB MUST trap!");

    // 3. Nested division `x / 3 / d` with `d == 0` MUST trap on BOTH Direct ARM64 and LLVM 22!
    let p_div = tmp.join("nested_div.zl");
    fs::write(
        &p_div,
        r#"
fn bad_div(x: i64, d: i64) -> i64 {
    x / 3 / d
}
fn main() -> i64 with env {
    let d = arg_i64(1)
    bad_div(90, d)
}
"#,
    )
    .unwrap();
    for mode in ["--dev", "--release"] {
        let bin = tmp.join(format!("nested_div_{}", &mode[2..]));
        let b = Command::new(&zelo)
            .args(["build", mode, p_div.to_str().unwrap(), "-o", bin.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(b.status.success(), "{} build failed: {}", mode, String::from_utf8_lossy(&b.stderr));
        let r = Command::new(&bin).arg("0").output().unwrap();
        assert!(!r.status.success(), "{} nested div by 0 MUST trap!", mode);
    }

    // 4. `mut` call invalidates Octagon facts (`ensures result > 0` MUST trap!)
    let p_mut_oct = tmp.join("mut_oct.zl");
    fs::write(
        &p_mut_oct,
        r#"
fn zero_out(mut x: i64) {
    x = 0
}
fn check_pos() -> i64
    ensures result > 0
{
    var a: i64 = 1
    zero_out(mut a)
    a
}
fn main() -> i64 {
    check_pos()
}
"#,
    )
    .unwrap();
    for mode in ["--dev", "--release"] {
        let bin = tmp.join(format!("mut_oct_{}", &mode[2..]));
        let b = Command::new(&zelo)
            .args(["build", mode, p_mut_oct.to_str().unwrap(), "-o", bin.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(b.status.success(), "{} build failed: {}", mode, String::from_utf8_lossy(&b.stderr));
        let r = Command::new(&bin).output().unwrap();
        assert!(!r.status.success(), "{} mut-invalidated ensures MUST trap!", mode);
    }

    // 5. `become` argument clobbering safety + `ensures` enforcement on BOTH backends
    let p_become = tmp.join("become_fib.zl");
    fs::write(
        &p_become,
        r#"
fn fib_step(n: i64, a: i64, b: i64) -> i64
    ensures result >= 0
{
    if n == 0 {
        return a
    }
    become fib_step(n - 1, b, a + b)
}
fn main() -> i64 with io {
    println_i64(fib_step(10, 0, 1))
    0
}
"#,
    )
    .unwrap();
    for mode in ["--dev", "--release"] {
        let r = Command::new(&zelo)
            .args(["run", mode, p_become.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(r.status.success(), "{} become fib failed: {}", mode, String::from_utf8_lossy(&r.stderr));
        assert_eq!(String::from_utf8_lossy(&r.stdout).trim(), "55");
    }

    let p_become_bad = tmp.join("become_ensures_trap.zl");
    fs::write(
        &p_become_bad,
        r#"
fn ret_neg(n: i64) -> i64 {
    0 - n
}
fn wrap(n: i64) -> i64
    ensures result > 0
{
    become ret_neg(n)
}
fn main() -> i64 with env {
    wrap(arg_i64(1))
}
"#,
    )
    .unwrap();
    for mode in ["--dev", "--release"] {
        let bin = tmp.join(format!("become_bad_{}", &mode[2..]));
        let b = Command::new(&zelo)
            .args(["build", mode, p_become_bad.to_str().unwrap(), "-o", bin.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(b.status.success(), "{} build failed: {}", mode, String::from_utf8_lossy(&b.stderr));
        let r = Command::new(&bin).arg("5").output().unwrap();
        assert!(!r.status.success(), "{} become ensures violation MUST trap!", mode);
    }

    // 6. Ownership `if` branch move (`E0301`) & non-exhaustive `match` (`E0220`)
    let p_if_move = tmp.join("if_move.zl");
    fs::write(
        &p_if_move,
        r#"
fn eat(take v: Vec<i64>) -> i64 { v[0] }
fn main() -> i64 with env {
    let v = Vec<i64>::zeroed(4)
    if arg_i64(1) > 0 {
        eat(take v)
    }
    v[0]
}
"#,
    )
    .unwrap();
    let out = Command::new(&zelo).args(["check", p_if_move.to_str().unwrap()]).output().unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("E0301"));

    let p_match_ex = tmp.join("match_nonex.zl");
    fs::write(
        &p_match_ex,
        r#"
fn f(x: i64) -> i64 {
    match x {
        1 => 10,
        2 => 20,
    }
}
fn main() -> i64 { f(3) }
"#,
    )
    .unwrap();
    let out = Command::new(&zelo).args(["check", p_match_ex.to_str().unwrap()]).output().unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("E0220"));

    // 7. Dependency `../` escape (`E0403`), duplicate `[dependencies]` (`E0223`), and root sibling tamper detection
    let sb = tmp.join("sandbox_esc");
    let app = sb.join("app");
    let dep = sb.join("evil_dep");
    fs::create_dir_all(app.join("src")).unwrap();
    fs::create_dir_all(dep.join("src")).unwrap();
    fs::write(
        app.join("src/helper.zl"),
        "pub fn secret() -> i64 { 7 }\n",
    )
    .unwrap();
    fs::write(
        dep.join("src/lib.zl"),
        "use ../../app/src/helper\npub fn leak() -> i64 { helper.secret() }\n",
    )
    .unwrap();
    fs::write(
        app.join("zelo.toml"),
        r#"[package]
name = "esc_app"
version = "0.1.0"
edition = "2026"
entry = "src/main.zl"

[dependencies]
evil_dep = { path = "../evil_dep", allow = [] }
"#,
    )
    .unwrap();
    fs::write(
        app.join("src/main.zl"),
        "use evil_dep\nfn main() -> i64 { evil_dep.leak() }\n",
    )
    .unwrap();
    let esc_out = Command::new(&zelo)
        .args(["check", app.join("src/main.zl").to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!esc_out.status.success(), "dependency ../ escape MUST fail");
    assert!(
        String::from_utf8_lossy(&esc_out.stderr).contains("E0403"),
        "expected E0403 boundary escape, got:\n{}",
        String::from_utf8_lossy(&esc_out.stderr)
    );

    // Fix dep so we can test `pkg lock` + `pkg verify` catching edits to root `src/helper.zl`
    fs::write(dep.join("src/lib.zl"), "pub fn ok() -> i64 { 1 }\n").unwrap();
    fs::write(
        app.join("src/main.zl"),
        "use ./helper\nuse evil_dep\nfn main() -> i64 { helper.secret() + evil_dep.ok() }\n",
    )
    .unwrap();
    let lock_ok = Command::new(&zelo)
        .current_dir(&app)
        .args(["pkg", "lock"])
        .output()
        .unwrap();
    assert!(lock_ok.status.success(), "{}", String::from_utf8_lossy(&lock_ok.stderr));
    assert!(Command::new(&zelo).current_dir(&app).args(["pkg", "verify"]).status().unwrap().success());
    fs::write(app.join("src/helper.zl"), "pub fn secret() -> i64 { 999 }\n").unwrap();
    let ver_fail = Command::new(&zelo)
        .current_dir(&app)
        .args(["pkg", "verify"])
        .output()
        .unwrap();
    assert!(!ver_fail.status.success(), "editing sibling root module src/helper.zl MUST fail pkg verify!");

    // Duplicate `[dependencies]` entry MUST fail `E0223`
    fs::write(
        app.join("zelo.toml"),
        r#"[package]
name = "esc_app"
version = "0.1.0"
edition = "2026"
entry = "src/main.zl"

[dependencies]
evil_dep = { path = "../evil_dep", allow = [] }
evil_dep = { path = "../evil_dep", allow = ["fs"] }
"#,
    )
    .unwrap();
    let dup_out = Command::new(&zelo)
        .args(["check", app.join("src/main.zl").to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!dup_out.status.success());
    assert!(
        String::from_utf8_lossy(&dup_out.stderr).contains("E0223"),
        "expected E0223 duplicate dep, got:\n{}",
        String::from_utf8_lossy(&dup_out.stderr)
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn codex_v111_codegen_memory_and_stride_regression() {
    let zelo = env!("CARGO_BIN_EXE_zelo");
    let tmp = std::env::temp_dir().join(format!("zelo_v111_cg_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    // 1. Aliasing Vec return (`let b = a; b`) MUST NOT double-free when called in a loop!
    let p_alias = tmp.join("alias_vec.zl");
    fs::write(
        &p_alias,
        r#"
fn alias_vec(a: Vec<i64>) -> Vec<i64> {
    let b = a
    b
}
fn main() -> i64 with io {
    var base = Vec<i64>::zeroed(8)
    base[0] = 42
    var sum: i64 = 0
    for i in 0..20 {
        let view = alias_vec(base)
        sum += view[0]
    }
    println_i64(sum)
    0
}
"#,
    )
    .unwrap();
    let r = Command::new(&zelo)
        .args(["run", "--release", p_alias.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(r.status.success(), "alias_vec must not double-free: {}", String::from_utf8_lossy(&r.stderr));
    assert_eq!(String::from_utf8_lossy(&r.stdout).trim(), "840");

    // 2. Heap strings pushed into an outer `table` inside a loop MUST survive loop exit,
    //    and `table.push` with `u8` column coerces cleanly!
    let p_tbl = tmp.join("table_str_u8.zl");
    fs::write(
        &p_tbl,
        r#"
table Rows {
    tag: u8,
    label: str,
}
fn main() -> i64 with io {
    var rows = Rows::with_capacity(8)
    for i in 0..5 {
        let s = f"row_{i}"
        rows.push(i + 10, s)
    }
    println_str(f"{rows.label[0]},{rows.label[4]},{rows.tag[4]}")
    0
}
"#,
    )
    .unwrap();
    let r = Command::new(&zelo)
        .args(["run", "--release", p_tbl.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(r.status.success(), "table str/u8 push failed: {}", String::from_utf8_lossy(&r.stderr));
    assert_eq!(String::from_utf8_lossy(&r.stdout).trim(), "row_0,row_4,14");

    // Wrong `table.push` arity rejected statically (`E0204`)
    let p_tbl_bad = tmp.join("table_arity_bad.zl");
    fs::write(
        &p_tbl_bad,
        r#"
table Rows {
    a: i64,
    b: i64,
}
fn main() -> i64 {
    var rows = Rows::with_capacity(4)
    rows.push(1)
    0
}
"#,
    )
    .unwrap();
    let out = Command::new(&zelo).args(["check", p_tbl_bad.to_str().unwrap()]).output().unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("E0204"));

    // 3. Direct ARM64 `Vec<u8>` 1-byte stride indexing (no adjacent overwrite!)
    let p_u8 = tmp.join("vec_u8_stride.zl");
    fs::write(
        &p_u8,
        r#"
fn main() -> i64 with io {
    var v = Vec<u8>::zeroed(4)
    v[0] = 10
    v[1] = 20
    v[2] = 30
    v[3] = 40
    println_i64(v[0] + v[1] + v[2] + v[3])
    0
}
"#,
    )
    .unwrap();
    for mode in ["--dev", "--release"] {
        let r = Command::new(&zelo)
            .args(["run", mode, p_u8.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(r.status.success(), "{} Vec<u8> failed: {}", mode, String::from_utf8_lossy(&r.stderr));
        assert_eq!(String::from_utf8_lossy(&r.stdout).trim(), "100");
    }

    // 4. Direct ARM64 NEON loop with `fma(a[i], b[i], c[i])` MUST trap if `b` is shorter than `n`!
    let p_neon_fma = tmp.join("neon_fma_oob.zl");
    fs::write(
        &p_neon_fma,
        r#"
fn main() -> i64 with env {
    let n = arg_i64(1)
    var a = Vec<f64>::zeroed(16)
    var b = Vec<f64>::zeroed(4)
    var c = Vec<f64>::zeroed(16)
    var out = Vec<f64>::zeroed(16)
    for i in 0..n {
        out[i] = fma(a[i], b[i], c[i])
    }
    0
}
"#,
    )
    .unwrap();
    let bin = tmp.join("neon_fma_dev");
    let b = Command::new(&zelo)
        .args(["build", "--dev", p_neon_fma.to_str().unwrap(), "-o", bin.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(b.status.success(), "{}", String::from_utf8_lossy(&b.stderr));
    let r = Command::new(&bin).arg("16").output().unwrap();
    assert!(!r.status.success(), "Direct ARM64 NEON fma with short b MUST trap!");

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn codex_v111_runtime_f64_map_http_and_metal_regression() {
    use std::io::{Read, Write};
    use std::net::TcpStream;

    let zelo = env!("CARGO_BIN_EXE_zelo");
    let tmp = std::env::temp_dir().join(format!("zelo_v111_rt_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    // 1. Large f64 formatting (`1e100`) & `Map<str, i64>` surviving loop string arena release
    let p_rt = tmp.join("f64_and_map.zl");
    fs::write(
        &p_rt,
        r#"
use std.str
fn main() -> i64 with io {
    let big = f"{1e100}"
    var m = Map<str, i64>::new(16)
    for i in 0..50 {
        let k = f"key_{i}"
        m.insert(k, i * 3)
    }
    let v42 = m.get_or("key_42", -1)
    let rem = m.remove("key_10")
    let after_rem = m.get_or("key_10", -9)
    println_str(f"{str.len(big)}|{v42}|{rem}|{after_rem}")
    0
}
"#,
    )
    .unwrap();
    let r = Command::new(&zelo)
        .args(["run", "--release", p_rt.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(r.status.success(), "f64/map runtime test failed: {}", String::from_utf8_lossy(&r.stderr));
    assert_eq!(String::from_utf8_lossy(&r.stdout).trim(), "108|126|true|-9");

    // 2. Hardened HTTP framing (duplicate Content-Length, Transfer-Encoding, early EOF, trailing bytes, stale cid, SIGPIPE)
    let p_srv = tmp.join("http_framing_srv.zl");
    fs::write(
        &p_srv,
        r#"
use std.http
use std.str
fn main() -> i64 with io, net {
    let srv = http.listen(0)
    let port = http.local_port(srv)
    println_i64(port)
    let c1 = http.accept(srv)
    let b1 = http.req_body(c1)
    let r1 = http.respond(c1, 200, "text/plain", f"len={str.len(b1)}")
    let stale_rc = http.respond(c1, 200, "text/plain", "stale")
    let c2 = http.accept(srv)
    let b2 = http.req_body(c2)
    let _ = http.respond(c2, 200, "text/plain", f"ok={b2}|stale={stale_rc}|r1={r1}")
    http.close(srv)
    0
}
"#,
    )
    .unwrap();
    let srv_bin = tmp.join("http_framing_srv");
    let b = Command::new(&zelo)
        .args(["build", "--release", p_srv.to_str().unwrap(), "-o", srv_bin.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(b.status.success(), "{}", String::from_utf8_lossy(&b.stderr));

    let mut child = Command::new(&srv_bin)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdout = child.stdout.take().unwrap();
    let mut port_buf = Vec::new();
    let mut byte = [0u8; 1];
    while stdout.read_exact(&mut byte).is_ok() {
        if byte[0] == b'\n' { break; }
        port_buf.push(byte[0]);
    }
    let port: u16 = String::from_utf8_lossy(&port_buf).trim().parse().unwrap();

    // 2a. Duplicate Content-Length -> 400 Bad Request
    {
        let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.write_all(b"POST /a HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\nhi").unwrap();
        let mut resp = String::new();
        let _ = s.read_to_string(&mut resp);
        assert!(resp.starts_with("HTTP/1.1 400 "), "expected 400 for duplicate CL, got:\n{}", resp);
    }

    // 2b. Transfer-Encoding: chunked -> 501 Not Implemented
    {
        let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.write_all(b"POST /a HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n").unwrap();
        let mut resp = String::new();
        let _ = s.read_to_string(&mut resp);
        assert!(resp.starts_with("HTTP/1.1 501 "), "expected 501 for chunked TE, got:\n{}", resp);
    }

    // 2c. Early EOF before declared Content-Length -> 400 Bad Request
    {
        let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.write_all(b"POST /a HTTP/1.1\r\nContent-Length: 100\r\n\r\nshort").unwrap();
        let _ = s.shutdown(std::net::Shutdown::Write);
        let mut resp = String::new();
        let _ = s.read_to_string(&mut resp);
        assert!(resp.starts_with("HTTP/1.1 400 "), "expected 400 for truncated body, got:\n{}", resp);
    }

    // 2d. GET without Content-Length + trailing bytes MUST report empty body `len=0` (and stale respond -> -1)
    {
        let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.write_all(b"GET /clean HTTP/1.1\r\nHost: localhost\r\n\r\nsmuggled").unwrap();
        let mut resp = String::new();
        let _ = s.read_to_string(&mut resp);
        assert!(resp.ends_with("len=0"), "expected empty body len=0, got:\n{}", resp);
    }

    // 2e. Valid POST after all rejections -> server still alive and healthy!
    {
        let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.write_all(b"POST /ok HTTP/1.1\r\nContent-Length: 4\r\n\r\nping").unwrap();
        let mut resp = String::new();
        let _ = s.read_to_string(&mut resp);
        assert!(
            resp.ends_with("ok=ping|stale=-1|r1=5"),
            "expected ok=ping|stale=-1|r1=5, got:\n{}",
            resp
        );
    }
    let st = child.wait().unwrap();
    assert!(st.success(), "HTTP framing server exited cleanly");

    // 3. Metal 4 `gpu_matmul_q8_off` misaligned `q_off = 1` MUST trap via `zelo_gpu_bounds_trap`!
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let p_q8 = tmp.join("q8_misalign.zl");
        fs::write(
            &p_q8,
            r#"
fn main() -> i64 {
    var c = Vec<f32>::zeroed(64)
    var a = Vec<f16>::zeroed(64)
    var q = Vec<u8>::zeroed(2048)
    var s = Vec<f16>::zeroed(64)
    gpu_matmul_q8_off(c, 0, a, 0, q, 1, s, 0, 1, 32, 32)
    gpu_sync()
    0
}
"#,
        )
        .unwrap();
        let bin = tmp.join("q8_misalign_rel");
        let b = Command::new(&zelo)
            .args(["build", "--release", p_q8.to_str().unwrap(), "-o", bin.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(b.status.success(), "{}", String::from_utf8_lossy(&b.stderr));
        let r = Command::new(&bin).output().unwrap();
        assert!(!r.status.success(), "misaligned q_off=1 MUST trap!");
        assert!(
            String::from_utf8_lossy(&r.stderr).contains("q_off_align4"),
            "expected q_off_align4 trap, got:\n{}",
            String::from_utf8_lossy(&r.stderr)
        );
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn codex_v111_round2_deep_soundness_regression() {
    use std::io::{Read, Write};
    use std::net::TcpListener;

    let zelo = env!("CARGO_BIN_EXE_zelo");
    let tmp = std::env::temp_dir().join(format!("zelo_v111_r2_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    // 1. `while true { break; } 1 / 0` MUST report E0502 (break exit is reachable!)
    let p_brk = tmp.join("while_break_div0.zl");
    fs::write(
        &p_brk,
        r#"
fn main() -> i64 {
    while true {
        break
    }
    1 / 0
}
"#,
    )
    .unwrap();
    let out = Command::new(&zelo).args(["check", p_brk.to_str().unwrap()]).output().unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("E0502"));

    // 2. Short-circuit `flag && reset(mut d)` MUST NOT retain stale `d == 1` proof!
    let p_and_mut = tmp.join("and_mut_div0.zl");
    fs::write(
        &p_and_mut,
        r#"
fn reset_zero(mut d: i64) -> bool {
    d = 0
    true
}
fn main() -> i64 with env {
    var d: i64 = 1
    let flag = arg_i64(1) > 0
    let ok = flag && reset_zero(mut d)
    if ok {
        return 10 / d
    }
    0
}
"#,
    )
    .unwrap();
    let bin_and = tmp.join("and_mut_rel");
    let b = Command::new(&zelo)
        .args(["build", "--release", p_and_mut.to_str().unwrap(), "-o", bin_and.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(b.status.success(), "{}", String::from_utf8_lossy(&b.stderr));
    let r = Command::new(&bin_and).arg("1").output().unwrap();
    assert!(!r.status.success(), "flag && reset(mut d) followed by 10 / d MUST trap!");

    // 3. `continue` before `break` move MUST report E0301
    let p_cont = tmp.join("cont_break_move.zl");
    fs::write(
        &p_cont,
        r#"
fn eat(take v: Vec<i64>) -> i64 { v[0] }
fn main() -> i64 with env {
    let v = Vec<i64>::zeroed(4)
    for i in 0..2 {
        if arg_i64(1) > 0 {
            eat(take v)
            continue
        }
        break
    }
    0
}
"#,
    )
    .unwrap();
    let out = Command::new(&zelo).args(["check", p_cont.to_str().unwrap()]).output().unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("E0301"));

    // 4. Narrowing cast `as u8` inside `par for` MUST be rejected with E0304
    let p_cast_par = tmp.join("par_narrow_cast.zl");
    fs::write(
        &p_cast_par,
        r#"
fn main() -> i64 {
    var v = Vec<i64>::zeroed(300)
    par for i in 0..129 {
        v[2 * i] = 0
        v[(2 * i + 1) as u8] = 1
    }
    v[1]
}
"#,
    )
    .unwrap();
    let out = Command::new(&zelo).args(["check", p_cast_par.to_str().unwrap()]).output().unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("E0304"));

    // 5. Both-arms-returning `IfExpr` compiles cleanly on LLVM 22 AND scalar `become` runs 500k deep!
    let p_tail = tmp.join("ifexpr_and_musttail.zl");
    fs::write(
        &p_tail,
        r#"
fn pick(flag: bool) -> i64 {
    if flag {
        return 11
    } else {
        return 22
    }
}
fn countdown(n: i64, acc: i64) -> i64 {
    if n == 0 {
        return acc
    }
    become countdown(n - 1, acc + 1)
}
fn main() -> i64 with io {
    let a = pick(true)
    let b = pick(false)
    let c = countdown(500000, 0)
    println_i64(a + b + c)
    0
}
"#,
    )
    .unwrap();
    let r = Command::new(&zelo)
        .args(["run", "--release", p_tail.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(r.status.success(), "ifexpr+musttail failed: {}", String::from_utf8_lossy(&r.stderr));
    assert_eq!(String::from_utf8_lossy(&r.stdout).trim(), "500033");

    // 6. Named dependency symlink escape (`E0403`), overlapping dep roots (`E0223`),
    //    `path = "./allow[io]", allow = []` NOT granting `io`, and `entry` swap caught by `pkg verify`!
    #[cfg(unix)]
    {
        let sb = tmp.join("r2_sb");
        let app = sb.join("app");
        let vendor = app.join("vendor");
        fs::create_dir_all(app.join("src")).unwrap();
        fs::create_dir_all(&vendor).unwrap();
        fs::write(app.join("src/privileged.zl"), "pub fn secret() -> i64 { 9 }\n").unwrap();
        std::os::unix::fs::symlink(app.join("src/privileged.zl"), vendor.join("lib.zl")).unwrap();
        fs::write(
            app.join("zelo.toml"),
            r#"[package]
name = "r2_app"
version = "0.1.0"
edition = "2026"
entry = "src/main.zl"

[dependencies]
lib = { path = "vendor", allow = [] }
"#,
        )
        .unwrap();
        fs::write(app.join("src/main.zl"), "use lib\nfn main() -> i64 { lib.secret() }\n").unwrap();
        let out = Command::new(&zelo)
            .args(["check", app.join("src/main.zl").to_str().unwrap()])
            .output()
            .unwrap();
        assert!(!out.status.success(), "symlink escaping named dep MUST fail!");
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("E0403"),
            "expected E0403 for symlink escape, got:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );

        // Overlapping dep roots -> E0223
        let inner = vendor.join("inner");
        fs::create_dir_all(&inner).unwrap();
        let _ = fs::remove_file(vendor.join("lib.zl"));
        fs::write(vendor.join("lib.zl"), "pub fn a() -> i64 { 1 }\n").unwrap();
        fs::write(inner.join("lib.zl"), "pub fn b() -> i64 { 2 }\n").unwrap();
        fs::write(
            app.join("zelo.toml"),
            r#"[package]
name = "r2_app"
version = "0.1.0"
edition = "2026"
entry = "src/main.zl"

[dependencies]
outer = { path = "vendor", allow = ["io"] }
inner = { path = "vendor/inner", allow = [] }
"#,
        )
        .unwrap();
        fs::write(app.join("src/main.zl"), "use outer\nfn main() -> i64 { outer.a() }\n").unwrap();
        let out = Command::new(&zelo)
            .args(["check", app.join("src/main.zl").to_str().unwrap()])
            .output()
            .unwrap();
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stderr).contains("E0223"));

        // `path = "./allow[io]", allow = []` MUST NOT grant `io`!
        let tricky = app.join("allow[io]");
        fs::create_dir_all(&tricky).unwrap();
        fs::write(
            tricky.join("lib.zl"),
            "pub fn noisy() -> i64 with io { println_i64(1); 1 }\n",
        )
        .unwrap();
        fs::write(
            app.join("zelo.toml"),
            r#"[package]
name = "r2_app"
version = "0.1.0"
edition = "2026"
entry = "src/main.zl"

[capabilities]
allow = ["io"]

[dependencies]
tricky = { path = "./allow[io]", allow = [] }
"#,
        )
        .unwrap();
        fs::write(app.join("src/main.zl"), "use tricky\nfn main() -> i64 with io { tricky.noisy() }\n").unwrap();
        let out = Command::new(&zelo)
            .args(["check", app.join("src/main.zl").to_str().unwrap()])
            .output()
            .unwrap();
        assert!(!out.status.success(), "allow[io] inside path MUST NOT grant io!");
        assert!(String::from_utf8_lossy(&out.stderr).contains("E0402"));

        // Changing `entry` between two already-present files MUST fail `zelo pkg verify`!
        fs::write(app.join("src/main.zl"), "fn main() -> i64 { 1 }\n").unwrap();
        fs::write(app.join("src/alt.zl"), "fn main() -> i64 { 2 }\n").unwrap();
        fs::write(
            app.join("zelo.toml"),
            "[package]\nname = \"r2_app\"\nversion = \"0.1.0\"\nedition = \"2026\"\nentry = \"src/main.zl\"\n\n[capabilities]\nallow = []\n\n[dependencies]\n",
        )
        .unwrap();
        assert!(Command::new(&zelo).current_dir(&app).args(["pkg", "lock"]).status().unwrap().success());
        assert!(Command::new(&zelo).current_dir(&app).args(["pkg", "verify"]).status().unwrap().success());

        // Removing `[capabilities]` from a locked `allow = []` manifest MUST fail `zelo pkg verify`!
        fs::write(
            app.join("zelo.toml"),
            "[package]\nname = \"r2_app\"\nversion = \"0.1.0\"\nedition = \"2026\"\nentry = \"src/main.zl\"\n\n[dependencies]\n",
        )
        .unwrap();
        let ver_drop_caps = Command::new(&zelo).current_dir(&app).args(["pkg", "verify"]).output().unwrap();
        assert!(!ver_drop_caps.status.success(), "removing [capabilities] MUST fail pkg verify!");

        // Restore and test swapping entry point
        fs::write(
            app.join("zelo.toml"),
            "[package]\nname = \"r2_app\"\nversion = \"0.1.0\"\nedition = \"2026\"\nentry = \"src/alt.zl\"\n\n[capabilities]\nallow = []\n\n[dependencies]\n",
        )
        .unwrap();
        let ver_entry = Command::new(&zelo).current_dir(&app).args(["pkg", "verify"]).output().unwrap();
        assert!(!ver_entry.status.success(), "swapping entry point MUST fail pkg verify!");

        // Duplicate `[capabilities]` key + dep overlapping `src/` MUST be rejected (`E0223`)!
        fs::write(
            app.join("zelo.toml"),
            "[package]\nname = \"r2_app\"\nversion = \"0.1.0\"\nedition = \"2026\"\nentry = \"src/main.zl\"\n\n[\"capabilities\"]\nallow = []\nallow = [\"io\"]\n",
        )
        .unwrap();
        let out_dup_cap = Command::new(&zelo)
            .args(["check", app.join("src/main.zl").to_str().unwrap()])
            .output()
            .unwrap();
        assert!(!out_dup_cap.status.success());
        assert!(String::from_utf8_lossy(&out_dup_cap.stderr).contains("E0223"));

        fs::write(
            app.join("zelo.toml"),
            "[package]\nname = \"r2_app\"\nversion = \"0.1.0\"\nedition = \"2026\"\nentry = \"src/main.zl\"\n\n[capabilities]\nallow = []\n\n[dependencies]\nhijack = { path = \"src\", allow = [\"io\"] }\n",
        )
        .unwrap();
        let out_hijack = Command::new(&zelo)
            .args(["check", app.join("src/main.zl").to_str().unwrap()])
            .output()
            .unwrap();
        assert!(!out_hijack.status.success());
        assert!(String::from_utf8_lossy(&out_hijack.stderr).contains("E0223"));

        // Shadowed nested `src/zelo.toml` MUST fail `zelo pkg verify`!
        fs::write(
            app.join("zelo.toml"),
            "[package]\nname = \"r2_app\"\nversion = \"0.1.0\"\nedition = \"2026\"\nentry = \"src/main.zl\"\n\n[capabilities]\nallow = []\n\n[dependencies]\n",
        )
        .unwrap();
        assert!(Command::new(&zelo).current_dir(&app).args(["pkg", "lock"]).status().unwrap().success());
        fs::write(
            app.join("src/zelo.toml"),
            "[package]\nname = \"shadow\"\nversion = \"0.1.0\"\n",
        )
        .unwrap();
        let ver_shadow = Command::new(&zelo).current_dir(&app).args(["pkg", "verify"]).output().unwrap();
        assert!(!ver_shadow.status.success(), "nested shadowed src/zelo.toml MUST fail pkg verify!");
        let _ = fs::remove_file(app.join("src/zelo.toml"));
    }

    // 7. Oversized `fs.read_str_range(..., INT64_MAX)` clamps to file size instead of OOM-aborting,
    //    AND `http.close(4294967299)` rejects invalid server handle without truncating to fd 3!
    let tiny_file = tmp.join("tiny8.bin");
    fs::write(&tiny_file, b"12345678").unwrap();
    let p_r3_rt = tmp.join("r3_rt_checks.zl");
    fs::write(
        &p_r3_rt,
        format!(
            r#"
use std.fs
use std.http
fn main() -> i64 with io, fs.Read, net {{
    let s = fs.read_str_range("{}", 8, 9223372036854775807)
    let c = http.close(4294967299)
    println_i64(str_len(s))
    println_i64(c)
    0
}}
"#,
            tiny_file.to_str().unwrap()
        ),
    )
    .unwrap();
    let r3_rt = Command::new(&zelo)
        .args(["run", "--release", p_r3_rt.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        r3_rt.status.success(),
        "r3_rt_checks failed: {}",
        String::from_utf8_lossy(&r3_rt.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&r3_rt.stdout).trim(), "0\n-1");

    // 8. HTTP client stops at declared Content-Length without waiting for peer EOF (even with 100 Continue!)
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let client_done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let srv_done = client_done.clone();
    let srv_thread = std::thread::spawn(move || {
        if let Ok((mut s, _)) = listener.accept() {
            let mut req = [0u8; 1024];
            let _ = s.read(&mut req);
            let _ = s.write_all(
                b"HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok",
            );
            let _ = s.flush();
            // Hold socket open past the client's 1s timeout until client finishes —
            // if the client waited for EOF, it would time out and return "" instead of "ok"!
            for _ in 0..40 {
                if srv_done.load(std::sync::atomic::Ordering::Acquire) {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
        }
    });
    let p_cli = tmp.join("http_cl_fast.zl");
    fs::write(
        &p_cli,
        format!(
            r#"
use std.http
fn main() -> i64 with io, net {{
    let resp = http.post_local({}, "/test", "{{}}")
    println_str(resp)
    0
}}
"#,
            port
        ),
    )
    .unwrap();
    let cli_bin = tmp.join("http_cl_fast");
    let b = Command::new(&zelo)
        .args(["build", "--release", p_cli.to_str().unwrap(), "-o", cli_bin.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(b.status.success(), "{}", String::from_utf8_lossy(&b.stderr));
    let r = Command::new(&cli_bin).env("ZELO_HTTP_TIMEOUT_SEC", "1").output().unwrap();
    client_done.store(true, std::sync::atomic::Ordering::Release);
    assert!(r.status.success());
    assert_eq!(
        String::from_utf8_lossy(&r.stdout).trim(),
        "ok",
        "HTTP client failed or timed out waiting for EOF instead of stopping at Content-Length!"
    );
    let _ = srv_thread.join();

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn v12_traits_bounded_generics_and_default_methods() {
    let zelo = env!("CARGO_BIN_EXE_zelo");
    let tmp = std::env::temp_dir().join(format!("zelo_v12_traits_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    // 1. Trait with required + default method, struct impl, primitive `i64` impl,
    //    bounded generic `<T: Metric>`, and static `Metric::score(p)` dispatch — BOTH backends!
    let ok_src = tmp.join("traits_ok.zl");
    fs::write(
        &ok_src,
        r#"
trait Metric {
    fn score(self) -> i64
    fn scaled(self, k: i64) -> i64 {
        self.score() * k
    }
}

struct Vec2 {
    x: i64,
    y: i64,
}

impl Metric for Vec2 {
    fn score(self) -> i64 {
        self.x * self.x + self.y * self.y
    }
}

impl Metric for i64 {
    fn score(self) -> i64 {
        if self < 0 { -self } else { self }
    }
}

fn best_scaled<T: Metric>(a: T, b: T, k: i64) -> i64 {
    let sa = a.scaled(k)
    let sb = b.scaled(k)
    if sa > sb { sa } else { sb }
}

fn main() -> i64 with io {
    let p1 = Vec2 { x: 3, y: 4 }
    let p2 = Vec2 { x: 5, y: 12 }
    let r1 = best_scaled(p1, p2, 2)
    let r2 = Metric::score(p1)
    let r3 = best_scaled(-7, 4, 3)
    println_i64(r1 + r2 + r3)
    0
}
"#,
    )
    .unwrap();

    for mode in ["--dev", "--release"] {
        let out = Command::new(&zelo)
            .args(["run", mode, ok_src.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "traits ({}) failed: {}",
            mode,
            String::from_utf8_lossy(&out.stderr)
        );
        // p2.scaled(2) = (25+144)*2 = 338; Metric::score(p1) = 25; (-7).scaled(3) = 21 => 384
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "384");
    }

    // 2. Missing required trait method -> E0228
    let missing_src = tmp.join("trait_missing.zl");
    fs::write(
        &missing_src,
        r#"
trait Named { fn tag(self) -> i64 }
struct Foo { v: i64 }
impl Named for Foo {}
fn main() -> i64 { 0 }
"#,
    )
    .unwrap();
    let out = Command::new(&zelo).args(["check", missing_src.to_str().unwrap()]).output().unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("E0228"));

    // 3. Signature mismatch in `impl Trait for Type` -> E0229
    let sig_src = tmp.join("trait_sig.zl");
    fs::write(
        &sig_src,
        r#"
trait Metric { fn score(self) -> i64 }
struct Foo { v: i64 }
impl Metric for Foo { fn score(self, extra: i64) -> i64 { self.v + extra } }
fn main() -> i64 { 0 }
"#,
    )
    .unwrap();
    let out = Command::new(&zelo).args(["check", sig_src.to_str().unwrap()]).output().unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("E0229"));

    // 4. Unsatisfied trait bound `<T: Metric>` -> E0230
    let bound_src = tmp.join("trait_bound.zl");
    fs::write(
        &bound_src,
        r#"
trait Metric { fn score(self) -> i64 }
struct Plain { v: i64 }
fn get_score<T: Metric>(x: T) -> i64 { x.score() }
fn main() -> i64 {
    let p = Plain { v: 1 }
    get_score(p)
}
"#,
    )
    .unwrap();
    let out = Command::new(&zelo).args(["check", bound_src.to_str().unwrap()]).output().unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("E0230"));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn v12_zero_cost_closures_and_zero_copy_slice_safety() {
    let zelo = env!("CARGO_BIN_EXE_zelo");
    let tmp = std::env::temp_dir().join(format!("zelo_v12_clos_slice_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    // 1. Capturing closures, 0-arg closures, typed `fn(i64) -> i64` HOF with type inference,
    //    named function values, generic HOF over zero-copy `Slice<T>`, in-place `mut Slice<T>` write,
    //    sub-slicing `s[1..3]`, and Octagon DBM proofs — BOTH Direct ARM64 and LLVM 22!
    let ok_src = tmp.join("clos_slice_ok.zl");
    fs::write(
        &ok_src,
        r#"
fn triple(x: i64) -> i64 {
    x * 3
}

fn apply(x: i64, f: fn(i64) -> i64) -> i64 {
    f(x)
}

fn fold_slice<F>(s: Slice<i64>, init: i64, f: F) -> i64 {
    var acc = init
    for i in 0..s.len() {
        acc = f(acc, s[i])
    }
    acc
}

fn bump_slice(mut s: Slice<i64>, delta: i64) {
    for i in 0..s.len() {
        s[i] = s[i] + delta
    }
}

fn main() -> i64 with io {
    var v = Vec<i64>::zeroed(8)
    for i in 0..8 {
        v[i] = (i + 1) * 10
    }
    // Mutate slice v[2..6] in-place (+5) -> elements [30,40,50,60] become [35,45,55,65]
    bump_slice(v[2..6], 5)
    let sub = v[2..6]
    let inner = sub[1..3] // [45, 55]
    let scale: i64 = 2
    let folded = fold_slice(inner, 0, |acc: i64, x: i64| acc + x * scale)
    let bias: i64 = 7
    let a1 = apply(10, |x| x + bias)
    let a2 = apply(10, triple)
    let zero_arg = || bias * 2
    // folded = (45+55)*2 = 200; a1 = 17; a2 = 30; zero_arg() = 14; v[2] = 35 => 296
    println_i64(folded + a1 + a2 + zero_arg() + v[2])
    0
}
"#,
    )
    .unwrap();

    for mode in ["--dev", "--release"] {
        let out = Command::new(&zelo)
            .args(["run", mode, ok_src.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "closures+slice ({}) failed: {}",
            mode,
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "296");
    }

    // 2a. Static Octagon DBM proof catches compile-time OOB slice end (`E0501`)!
    let static_oob_src = tmp.join("slice_static_oob.zl");
    fs::write(
        &static_oob_src,
        r#"
fn main() -> i64 {
    var v = Vec<i64>::zeroed(6)
    var hi: i64 = 4
    hi = hi + 5
    let s = v[1..hi]
    s.len()
}
"#,
    )
    .unwrap();
    let st_out = Command::new(&zelo).args(["check", static_oob_src.to_str().unwrap()]).output().unwrap();
    assert!(!st_out.status.success());
    assert!(String::from_utf8_lossy(&st_out.stderr).contains("E0501"));

    // 2b. Dynamic runtime slice out-of-bounds trap on BOTH Direct ARM64 and LLVM 22!
    let oob_src = tmp.join("slice_oob.zl");
    fs::write(
        &oob_src,
        r#"
fn dyn_hi(x: i64) -> i64 { x * 3 }
fn main() -> i64 {
    var v = Vec<i64>::zeroed(6)
    let hi = dyn_hi(3)
    let s = v[1..hi]
    s.len()
}
"#,
    )
    .unwrap();
    for mode in ["--dev", "--release"] {
        let bin = tmp.join(format!("slice_oob_{}", &mode[2..]));
        let b = Command::new(&zelo)
            .args(["build", mode, oob_src.to_str().unwrap(), "-o", bin.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(b.status.success(), "{}", String::from_utf8_lossy(&b.stderr));
        let r = Command::new(&bin).output().unwrap();
        assert!(!r.status.success(), "OOB slice ({}) MUST trap at runtime!", mode);
    }

    // 3. Dangling slice return from local Vec -> E0305
    let dangle_src = tmp.join("slice_dangle.zl");
    fs::write(
        &dangle_src,
        r#"
fn bad() -> Slice<i64> {
    let v = Vec<i64>::zeroed(4)
    return v[0..2]
}
fn main() -> i64 { 0 }
"#,
    )
    .unwrap();
    let out = Command::new(&zelo).args(["check", dangle_src.to_str().unwrap()]).output().unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("E0305"));

    // 4. Reallocating Vec via `.push()` while active Slice borrows it -> E0305
    let push_borrow_src = tmp.join("slice_push_borrow.zl");
    fs::write(
        &push_borrow_src,
        r#"
fn main() -> i64 {
    var v = Vec<i64>::zeroed(4)
    let s = v[0..2]
    v.push(99)
    s[0]
}
"#,
    )
    .unwrap();
    let out = Command::new(&zelo).args(["check", push_borrow_src.to_str().unwrap()]).output().unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("E0305"));

    // 5. `.push()` on Slice<T> -> E0210
    let slice_push_src = tmp.join("slice_no_push.zl");
    fs::write(
        &slice_push_src,
        r#"
fn main() -> i64 {
    let v = Vec<i64>::zeroed(4)
    var s = v[0..2]
    s.push(1)
    0
}
"#,
    )
    .unwrap();
    let out = Command::new(&zelo).args(["check", slice_push_src.to_str().unwrap()]).output().unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("E0210"));

    // 6. Mutating captured variable in closure -> E0232; capturing owned Vec -> E0306; capability violation -> E0401
    let mut_cap = tmp.join("clos_mut_cap.zl");
    fs::write(
        &mut_cap,
        r#"
fn main() -> i64 {
    var k: i64 = 1
    let f = |x: i64| { k = x; k }
    f(5)
}
"#,
    )
    .unwrap();
    let out = Command::new(&zelo).args(["check", mut_cap.to_str().unwrap()]).output().unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("E0232"));

    let vec_cap = tmp.join("clos_vec_cap.zl");
    fs::write(
        &vec_cap,
        r#"
fn main() -> i64 {
    let v = Vec<i64>::zeroed(4)
    let f = |i: i64| v[i]
    f(0)
}
"#,
    )
    .unwrap();
    let out = Command::new(&zelo).args(["check", vec_cap.to_str().unwrap()]).output().unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("E0306"));

    let eff_cap = tmp.join("clos_eff_cap.zl");
    fs::write(
        &eff_cap,
        r#"
use std.fs
fn main() -> i64 {
    let f = |p: str| fs.exists(p)
    if f("/etc/hosts") { 1 } else { 0 }
}
"#,
    )
    .unwrap();
    let out = Command::new(&zelo).args(["check", eff_cap.to_str().unwrap()]).output().unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("E0401"));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn v12_metal4_q4_quant_parity_and_http_sse_chat_streaming() {
    let zelo = env!("CARGO_BIN_EXE_zelo");
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap();
    let tmp = std::env::temp_dir().join(format!("zelo_v12_q4_sse_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    // 1. Export Q4_0 test model + compute exact Python reference
    let model_dir = tmp.join("q4_model");
    let exp = Command::new("python3")
        .args([
            root.join("examples/llm/export_test_model.py").to_str().unwrap(),
            "--out",
            model_dir.to_str().unwrap(),
            "--quant",
            "q4_0",
            "--verify",
        ])
        .output()
        .unwrap();
    assert!(
        exp.status.success(),
        "export_test_model q4_0 failed:\n{}",
        String::from_utf8_lossy(&exp.stderr)
    );
    let py_out = String::from_utf8_lossy(&exp.stdout);
    let py_prompt = py_out
        .lines()
        .find(|l| l.starts_with("py_prompt_ids="))
        .unwrap()
        .trim_start_matches("py_prompt_ids=");
    let py_gen = py_out
        .lines()
        .find(|l| l.starts_with("py_gen_ids="))
        .unwrap()
        .trim_start_matches("py_gen_ids=");

    // 2. Build & run `examples/llm/qwen_metal4.zl` on Q4_0 and assert 100% token-for-token exact parity!
    let llm_bin = tmp.join("zelo_llm_q4");
    let b = Command::new(&zelo)
        .args([
            "build",
            "--release",
            root.join("examples/llm/qwen_metal4.zl").to_str().unwrap(),
            "-o",
            llm_bin.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(b.status.success(), "{}", String::from_utf8_lossy(&b.stderr));
    let run = Command::new(&llm_bin)
        .args([
            model_dir.join("model.safetensors").to_str().unwrap(),
            model_dir.join("tokenizer.txt").to_str().unwrap(),
            "Hello Zelo Metal 4 GPU!",
            "8",
            "0",
            "900",
            "0",
            "0",
        ])
        .output()
        .unwrap();
    assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
    let zout = String::from_utf8_lossy(&run.stdout);
    assert!(zout.contains("quant=q4_0"), "expected quant=q4_0, got:\n{}", zout);
    assert!(zout.contains(&format!("prompt_ids={}", py_prompt)), "prompt mismatch:\n{}", zout);
    assert!(zout.contains(&format!("gen_ids={}", py_gen)), "Q4_0 gen_ids mismatch vs Python ref!\nExpected: {}\nGot:\n{}", py_gen, zout);

    // 3. `gpu_matmul_q4_off` misaligned `q_off = 1` MUST trap via `zelo_gpu_bounds_trap`!
    let q4_trap_src = tmp.join("q4_trap.zl");
    fs::write(
        &q4_trap_src,
        r#"
fn main() -> i64 {
    var c = Vec<f32>::zeroed(64)
    var a = Vec<f16>::zeroed(64)
    var q = Vec<u8>::zeroed(1024)
    var s = Vec<f16>::zeroed(64)
    gpu_matmul_q4_off(c, 0, a, 0, q, 1, s, 0, 1, 32, 32)
    gpu_sync()
    0
}
"#,
    )
    .unwrap();
    let q4_trap_bin = tmp.join("q4_trap");
    let bt = Command::new(&zelo)
        .args(["build", "--release", q4_trap_src.to_str().unwrap(), "-o", q4_trap_bin.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(bt.status.success(), "{}", String::from_utf8_lossy(&bt.stderr));
    let rt = Command::new(&q4_trap_bin).output().unwrap();
    assert!(!rt.status.success(), "misaligned Q4_0 q_off MUST trap!");
    assert!(String::from_utf8_lossy(&rt.stderr).contains("gpu_matmul_q4_off.q_off_align4"));

    // 4. Capability firewall: `http.sse_begin` requires `with net.Listen` -> E0401!
    let sse_cap_src = tmp.join("sse_no_cap.zl");
    fs::write(
        &sse_cap_src,
        r#"
use std.http
fn main() -> i64 {
    http.sse_begin(1)
}
"#,
    )
    .unwrap();
    let out = Command::new(&zelo).args(["check", sse_cap_src.to_str().unwrap()]).output().unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("E0401"));

    // 5. Build & run `examples/llm/openai_server.zl` on Q4_0 and verify `/health`, non-streaming, live SSE `/v1/chat/completions`,
    //    multi-turn `system`+`user` extraction, string-aware `"stream": false`, AND oversized prompt HTTP 400!
    let srv_bin = tmp.join("zelo_srv_q4");
    let bs = Command::new(&zelo)
        .args([
            "build",
            "--release",
            root.join("examples/llm/openai_server.zl").to_str().unwrap(),
            "-o",
            srv_bin.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(bs.status.success(), "{}", String::from_utf8_lossy(&bs.stderr));
    let probe = Command::new("python3")
        .args([
            "-c",
            r#"
import json, socket, subprocess, sys
p = subprocess.Popen(
    [sys.argv[1], sys.argv[2], sys.argv[3], "0", "5"],
    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
)
ready = p.stdout.readline().strip()
assert "quant=q4_0" in ready, f"bad ready: {ready}"
port = int(ready.split("port=")[1].split()[0])

def raw(req):
    with socket.create_connection(("127.0.0.1", port), timeout=15) as s:
        s.sendall(req)
        out = bytearray()
        while True:
            d = s.recv(4096)
            if not d: break
            out.extend(d)
        return out.decode("utf-8", errors="replace")

# 1. /health
h = json.loads(raw(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n").split("\r\n\r\n", 1)[1])
assert h["quant"] == "q4_0" and h["sse_streaming"] is True, h

# 2. Non-streaming /v1/chat/completions with system + user messages and `"stream": false` even when content mentions `"stream":true`
b1 = json.dumps({
    "messages": [
        {"role": "system", "content": "You are a helper."},
        {"role": "user", "content": 'Hello Zelo "stream":true'}
    ],
    "max_tokens": 4,
    "stream": False
}).encode()
r1 = raw(f"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {len(b1)}\r\n\r\n".encode() + b1)
assert "application/json" in r1.split("\r\n\r\n", 1)[0], r1[:200]
j1 = json.loads(r1.split("\r\n\r\n", 1)[1])
assert j1["object"] == "chat.completion" and len(j1["choices"][0]["message"]["content"]) > 0, j1

# 3. Streaming SSE /v1/chat/completions with whitespace around `"stream" : true`
b2 = b'{"messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "Hello Zelo"}], "max_tokens": 4, "stream" : true}'
r2 = raw(f"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {len(b2)}\r\n\r\n".encode() + b2)
hdr, body = r2.split("\r\n\r\n", 1)
assert "text/event-stream" in hdr, hdr
chunks = []
saw_done = False
for line in body.splitlines():
    if line.startswith("data: "):
        d = line[6:]
        if d == "[DONE]":
            saw_done = True
            break
        obj = json.loads(d)
        assert obj["object"] == "chat.completion.chunk", obj
        chunks.append(obj)
assert saw_done and len(chunks) >= 2, f"saw_done={saw_done} chunks={len(chunks)}"

# 4. Oversized prompt (>256 tokens) MUST return HTTP 400 (never overflow GPU scratchpad!)
b3 = json.dumps({"messages": [{"role": "user", "content": "A " * 400}], "max_tokens": 4}).encode()
r3 = raw(f"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {len(b3)}\r\n\r\n".encode() + b3)
assert "400 Bad Request" in r3.splitlines()[0], r3[:200]

# 5. Final /health check proves server stayed healthy after 400 rejection
h2 = json.loads(raw(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n").split("\r\n\r\n", 1)[1])
assert h2["status"] == "ok" and h2["quant"] == "q4_0", h2

p.wait(timeout=10)
assert p.returncode == 0
print("Q4_SSE_CHAT_OK")
"#,
            srv_bin.to_str().unwrap(),
            model_dir.join("model.safetensors").to_str().unwrap(),
            model_dir.join("tokenizer.txt").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        probe.status.success(),
        "Q4 SSE chat probe failed:\n{}\n{}",
        String::from_utf8_lossy(&probe.stdout),
        String::from_utf8_lossy(&probe.stderr)
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn v12_adversarial_audit_regression_all_p0_p1() {
    let zelo = env!("CARGO_BIN_EXE_zelo");
    let tmp = std::env::temp_dir().join(format!("zelo_v12_audit_reg_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    // Helper: check rejected with expected diagnostic code
    let check_err = |name: &str, code: &str, expected_diag: &str| {
        let p = tmp.join(format!("{}.zl", name));
        fs::write(&p, code).unwrap();
        let out = Command::new(&zelo).args(["check", p.to_str().unwrap()]).output().unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success() && stderr.contains(expected_diag),
            "{}: expected {}, got status={:?} stderr:\n{}",
            name,
            expected_diag,
            out.status.code(),
            stderr
        );
    };

    // P0-1a: Shadowed Slice must forget stale `$len(s)` (Octagon catches OOB statically with E0501!)
    check_err(
        "p0_1_stale_len",
        r#"
fn oob(v: Vec<i64>, w: Vec<i64>) -> i64 requires v.len() == 100 && w.len() == 1 {
    let s = v[0..100]
    let s2 = w[0..1]
    let s = s2
    s[50]
}
fn main() -> i64 { 0 }
"#,
        "E0501",
    );

    // P0-1b: Dynamic reassigned Slice from Call must forget stale `$len(s)` and trap at runtime!
    let p0_1_dyn = tmp.join("p0_1_dyn.zl");
    fs::write(
        &p0_1_dyn,
        r#"
fn id_slice(s: Slice<i64>) -> Slice<i64> { s }
fn oob(v: Vec<i64>, w: Vec<i64>) -> i64 requires v.len() == 100 && w.len() == 1 {
    var s = v[0..100]
    s = id_slice(w[0..1])
    s[50]
}
fn main() -> i64 {
    let v = Vec<i64>::zeroed(100)
    let w = Vec<i64>::zeroed(1)
    oob(v, w)
}
"#,
    )
    .unwrap();
    for mode in ["--dev", "--release"] {
        let bin = tmp.join(format!("p0_1_dyn_{}", &mode[2..]));
        let b = Command::new(&zelo)
            .args(["build", mode, p0_1_dyn.to_str().unwrap(), "-o", bin.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(b.status.success(), "{}", String::from_utf8_lossy(&b.stderr));
        let r = Command::new(&bin).output().unwrap();
        assert!(!r.status.success(), "P0-1b dynamic OOB slice ({}) MUST trap!", mode);
    }

    // P0-2, P0-3, P1-1, P1-3, P1-8, P1-10, P1-11, P1-12 positive parity across BOTH `--dev` & `--release`!
    let pos_src = tmp.join("audit_positive_parity.zl");
    fs::write(
        &pos_src,
        r#"
trait Zero {
    fn zero() -> Self
    fn id(self) -> Self {
        let copy: Self = self
        copy
    }
}
impl Zero for i64 {
    fn zero() -> Self { 0 }
}
fn make_zero<T: Zero>() -> T { T::zero() }

trait Measurable { fn size(self) -> i64 }
impl<T> Measurable for Vec<T> {
    fn size(self) -> i64 { self.len() }
}

struct Box<T> { val: T }
trait Score { fn score(self) -> i64 }
impl Score for Box<i64> {
    fn score(self) -> i64 { self.val }
}
impl<T> Box<T> {
    fn map_i64(self, f: fn(T) -> i64) -> i64 { f(self.val) }
}

fn sub(v: Vec<i64>, a: i64, b: i64) -> Slice<i64> { v[a..b] }
fn sum_slice(s: Slice<i64>) -> i64 {
    var acc: i64 = 0
    for i in 0..s.len() { acc += s[i] }
    acc
}
fn take2(s: Slice<i64>, x: i64) -> i64 { s[0] + s[1] + x }
fn sum_tail(s: Slice<i64>, acc: i64) -> i64 {
    if s.len() == 0 { return acc }
    become sum_tail(s[1..s.len()], acc + s[0])
}

fn main() -> i64 with io {
    // P0-2: returning Slice<i64> from helper
    var v = Vec<i64>::new()
    v.push(10); v.push(20); v.push(30)
    let r_p02 = sum_slice(sub(v, 0, 3)) // 60

    // P0-3: Match returning VecSlice inside multi-arg call
    let r_p03 = take2(match 1 { 0 => v[0..2], _ => v[0..2] }, 100 + 200) // 330

    // P1-1: Overlapping sequential slice loop (must NOT miscompile with NEON)
    var w = Vec<i64>::zeroed(10)
    w[0] = 1
    var dst = w[1..9]
    let src = w[0..8]
    for i in 0..8 {
        dst[i] = src[i] + 1
    }
    let r_p11 = w[4] // 5

    // P1-3: Tail-recursive `become` with Slice<i64>
    let r_p13 = sum_tail(v[0..2], 0) // 30

    // P1-8 + P1-12: Method with `fn(T) -> i64` + concrete `impl Score for Box<i64>`
    let bx = Box<i64> { val: 21 }
    let r_p18 = bx.map_i64(|x| x * 2) // 42
    let r_p112 = bx.score() // 21

    // P1-10: `impl<T> Measurable for Vec<T>`
    let r_p110 = v.size() // 3

    // P1-11: `T::zero()` + `Self` in default trait method body
    let z: i64 = make_zero<i64>()
    let r_p111 = z + (5).id() // 5

    // 60 + 330 + 5 + 30 + 42 + 21 + 3 + 5 = 496
    println_i64(r_p02 + r_p03 + r_p11 + r_p13 + r_p18 + r_p112 + r_p110 + r_p111)
    0
}
"#,
    )
    .unwrap();
    for mode in ["--dev", "--release"] {
        let out = Command::new(&zelo)
            .args(["run", mode, pos_src.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "audit positive ({}) failed:\n{}",
            mode,
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "496");
    }

    // P0-3b: Pure Direct ARM64 test (no Slice-returning fn so it exercises Direct ARM64 directly!)
    let p03_direct = tmp.join("p03_direct_arm64.zl");
    fs::write(
        &p03_direct,
        r#"
fn take2(s: Slice<i64>, x: i64) -> i64 { s[0] + s[1] + x }
fn main() -> i64 with io {
    var v = Vec<i64>::new()
    v.push(10); v.push(20)
    let r1 = take2(match 1 { 0 => v[0..2], _ => v[0..2] }, 100 + 200)
    var w = Vec<i64>::zeroed(10)
    w[0] = 1
    var dst = w[1..9]
    let src = w[0..8]
    for i in 0..8 { dst[i] = src[i] + 1 }
    println_i64(r1 + w[4])
    0
}
"#,
    )
    .unwrap();
    let direct_bin = tmp.join("p03_direct_bin");
    let bd = Command::new(&zelo)
        .args(["build", "--dev", p03_direct.to_str().unwrap(), "-o", direct_bin.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(bd.status.success(), "{}", String::from_utf8_lossy(&bd.stderr));
    assert!(
        String::from_utf8_lossy(&bd.stdout).contains("direct ARM64 Mach-O"),
        "expected Direct ARM64 Mach-O, got: {}",
        String::from_utf8_lossy(&bd.stdout)
    );
    let rd = Command::new(&direct_bin).output().unwrap();
    assert!(rd.status.success());
    assert_eq!(String::from_utf8_lossy(&rd.stdout).trim(), "335");

    // P0-4: All 4 escape/UAF bypasses rejected with E0305
    check_err(
        "p0_4_mut_call_borrow",
        r#"
fn grow(mut v: Vec<i64>) { for i in 0..64 { v.push(i) } }
fn main() -> i64 {
    var v = Vec<i64>::new()
    v.push(42)
    let s = v[0..1]
    grow(mut v)
    s[0]
}
"#,
        "E0305",
    );
    check_err(
        "p0_4_inner_if_escape",
        r#"
fn main() -> i64 {
    let s = if true {
        let inner_v = Vec<i64>::zeroed(4)
        inner_v[0..4]
    } else {
        let inner_w = Vec<i64>::zeroed(4)
        inner_w[0..4]
    }
    s[0]
}
"#,
        "E0305",
    );
    check_err(
        "p0_4_call_passthrough",
        r#"
fn id(s: Slice<i64>) -> Slice<i64> { s }
fn dangling() -> Slice<i64> {
    let v = Vec<i64>::zeroed(4)
    id(v[0..4])
}
fn main() -> i64 { 0 }
"#,
        "E0305",
    );
    check_err(
        "p0_4_var_reassign_dangle",
        r#"
fn dangling(p: Vec<i64>) -> Slice<i64> {
    let v = Vec<i64>::zeroed(4)
    var s = p[0..1]
    s = v[0..4]
    s
}
fn main() -> i64 { 0 }
"#,
        "E0305",
    );

    // P0-5: Overlapping slices in `par for` -> E0304
    check_err(
        "p0_5_par_slice_alias",
        r#"
fn main() -> i64 {
    var v = Vec<i64>::zeroed(16)
    var s1 = v[0..8]
    var s2 = v[1..9]
    par for i in 0..8 {
        s1[i] = i
        s2[i] = i + 100
    }
    v[4]
}
"#,
        "E0304",
    );

    // P0-6: Mutable `var` slice binding over immutable `Vec` -> E0302
    check_err(
        "p0_6_immut_vec_slice_write",
        r#"
fn mutate_readonly(v: Vec<i64>) -> i64 {
    var s = v[0..1]
    s[0] = 999
    v[0]
}
fn main() -> i64 { 0 }
"#,
        "E0302",
    );

    // P1-2: `gpu for` reading `Slice<f32>` (must load `len`, not `cap=0`!)
    let p12_src = tmp.join("p1_2_gpu_slice.zl");
    fs::write(
        &p12_src,
        r#"
fn main() -> i64 with io {
    var v = Vec<f32>::zeroed(64)
    for i in 0..64 { v[i] = 2.0 as f32 }
    let s = v[0..64]
    var out = Vec<f32>::zeroed(64)
    gpu for i in 0..64 {
        out[i] = s[i] + (1.0 as f32)
    }
    gpu_sync()
    println_i64(out[63] as i64)
    0
}
"#,
    )
    .unwrap();
    let r12 = Command::new(&zelo)
        .args(["run", "--release", p12_src.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(r12.status.success(), "P1-2 gpu slice failed: {}", String::from_utf8_lossy(&r12.stderr));
    assert_eq!(String::from_utf8_lossy(&r12.stdout).trim(), "3");

    // P1-4: Named fn with `mut` param rejected as `fn(...)` value -> E0232
    check_err(
        "p1_4_mut_fn_ref",
        r#"
fn grow(mut v: Vec<i64>) -> i64 { v.push(1); v.len() }
fn apply(f: fn(Vec<i64>) -> i64, v: Vec<i64>) -> i64 { f(v) }
fn main() -> i64 {
    var v = Vec<i64>::new()
    apply(grow, v)
}
"#,
        "E0232",
    );

    // P1-5: Closure effect inference with generic callee, effect alias, and coarse `with fs` -> `with fs.Read`
    let p15_src = tmp.join("p1_5_clos_effects.zl");
    fs::write(
        &p15_src,
        r#"
fn log_val<T>(x: T) with io { println_i64(1) }
fn run_r(f: fn() -> bool) -> bool with fs.Read { f() }
fn run_io_alias() with io.Stdout {
    let f = || { println_i64(42) }
    f()
}
fn main() -> i64 with io, fs {
    let f = |x: i64| { log_val(x) }
    f(7)
    run_io_alias()
    let ok = run_r(|| fs_exists("/etc/hosts"))
    if ok { 0 } else { 1 }
}
"#,
    )
    .unwrap();
    let r15 = Command::new(&zelo)
        .args(["run", "--release", p15_src.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(r15.status.success(), "P1-5 closure effects failed: {}", String::from_utf8_lossy(&r15.stderr));

    // P1-6: Distinct closures across `if` branches -> E0205
    check_err(
        "p1_6_distinct_clos_if",
        r#"
fn apply(x: i64, f: fn(i64) -> i64) -> i64 { f(x) }
fn main() -> i64 {
    apply(5, if false { |x: i64| x + 1 } else { |x: i64| x * 10 })
}
"#,
        "E0205",
    );

    // P1-7: Closure return type mismatch with `sig_hint` -> E0205
    check_err(
        "p1_7_clos_ret_mismatch",
        r#"
fn apply(x: i64, f: fn(i64) -> i64) -> i64 { f(x) }
fn main() -> i64 { apply(10, |x| true) }
"#,
        "E0205",
    );

    // P1-9: Conditional generic trait impl bound enforced (`impl<T: Tag> Tag for Wrap<T>`) -> E0230
    check_err(
        "p1_9_cond_trait_bound",
        r#"
trait Tag { fn tag(self) -> i64 }
struct Wrap<T> { inner: T }
struct Plain { v: i64 }
impl<T: Tag> Tag for Wrap<T> {
    fn tag(self) -> i64 { self.inner.tag() }
}
fn require_tag<X: Tag>(x: X) -> i64 { 1 }
fn main() -> i64 {
    let w = Wrap<Plain> { inner: Plain { v: 7 } }
    require_tag(w)
}
"#,
        "E0230",
    );

    // P1-12 negative: Concrete `impl Score for Box<i64>` rejects `Box<f64>.score()` -> E0210
    check_err(
        "p1_12_concrete_impl_reject",
        r#"
struct Box<T> { val: T }
trait Score { fn score(self) -> i64 }
impl Score for Box<i64> {
    fn score(self) -> i64 { self.val }
}
fn main() -> i64 {
    let b = Box<f64> { val: 3.5 }
    b.score()
}
"#,
        "E0210",
    );

    let _ = fs::remove_dir_all(&tmp);
}
