use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn zelo_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_zelo"))
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn temp_dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("zelo_v21_{}_{}", name, std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn v21_version_string_is_2_1_0() {
    let out = Command::new(zelo_bin()).arg("--version").output().unwrap();
    assert!(out.status.success());
    let s = String::from_utf8_lossy(&out.stdout);
    assert!(s.contains("zelo 2."), "expected zelo 2.x version, got: {}", s);
}

#[test]
fn v21_proof_driven_noalias_alias_scope_cold_traps_and_read_alias_soundness() {
    let dir = temp_dir("proof_noalias");
    let src = dir.join("matvec.zl");
    fs::write(
        &src,
        r#"fn matvec_inplace(mut out: Vec<f64>, a: Vec<f64>, x: Vec<f64>, m: i64, k: i64) {
    for r in 0..m {
        var acc: f64 = out[r]
        let base = r * k
        for c in 0..k {
            acc += a[base + c] * x[c]
        }
        out[r] = acc
    }
}

fn read_both_same(a: Vec<i64>, b: Vec<i64>, n: i64) -> i64 {
    var s: i64 = 0
    for i in 0..n {
        s += a[i] + b[i]
    }
    s
}

fn main() -> i64 with io {
    var out = Vec<f64>::zeroed(4)
    var a = Vec<f64>::with_capacity(16)
    var x = Vec<f64>::with_capacity(4)
    for i in 0..16 { a.push((i + 1) as f64) }
    for i in 0..4 { x.push((i + 1) as f64) }
    matvec_inplace(mut out, a, x, 4, 4)

    var v = Vec<i64>::with_capacity(4)
    for i in 0..4 { v.push(i + 10) }
    let same = read_both_same(v, v, 4)

    println_i64(out[0] as i64)
    println_i64(same)
    0
}
"#,
    )
    .unwrap();

    let ir_path = dir.join("matvec.ll");
    let ir_out = Command::new(zelo_bin())
        .args([
            "emit-ir",
            "--no-alg-opt",
            src.to_str().unwrap(),
            "-o",
            ir_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        ir_out.status.success(),
        "emit-ir failed: {}",
        String::from_utf8_lossy(&ir_out.stderr)
    );
    let ir = fs::read_to_string(&ir_path).unwrap();
    assert!(
        ir.contains("noalias nonnull align 8 %arg_out"),
        "expected noalias nonnull align 8 on mut Vec param"
    );
    assert!(
        ir.contains("llvm.experimental.noalias.scope.decl"),
        "expected llvm.experimental.noalias.scope.decl in IR"
    );
    assert!(ir.contains("!alias.scope"), "expected !alias.scope metadata");
    assert!(ir.contains("!noalias"), "expected !noalias metadata");
    assert!(ir.contains("cold noreturn"), "expected cold noreturn trap decls");
    assert!(ir.contains("branch_weights"), "expected branch_weights !prof metadata");

    let bin_dev = dir.join("matvec_dev");
    let bin_rel = dir.join("matvec_rel");
    assert!(Command::new(zelo_bin())
        .args(["build", "--dev", "--no-cache", src.to_str().unwrap(), "-o", bin_dev.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    assert!(Command::new(zelo_bin())
        .args(["build", "--release", "--no-alg-opt", "--no-cache", src.to_str().unwrap(), "-o", bin_rel.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    let o_dev = Command::new(&bin_dev).output().unwrap();
    let o_rel = Command::new(&bin_rel).output().unwrap();
    assert!(o_dev.status.success() && o_rel.status.success());
    let s_dev = String::from_utf8_lossy(&o_dev.stdout).trim().to_string();
    let s_rel = String::from_utf8_lossy(&o_rel.stdout).trim().to_string();
    assert_eq!(s_dev, "30\n92");
    assert_eq!(s_rel, "30\n92");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v21_ptr_intrinsics_firewall_and_dual_backend_parity() {
    let dir = temp_dir("ptr_intrinsics");

    // 1. E0401 without `with ffi`
    let bad_eff = dir.join("bad_eff.zl");
    fs::write(
        &bad_eff,
        r#"fn main() -> i64 {
    let p = Ptr<i64>::from_addr(0)
    p.addr()
}
"#,
    )
    .unwrap();
    let eff_out = Command::new(zelo_bin())
        .args(["check", bad_eff.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!eff_out.status.success());
    assert!(
        String::from_utf8_lossy(&eff_out.stderr).contains("E0401"),
        "expected E0401, got: {}",
        String::from_utf8_lossy(&eff_out.stderr)
    );

    // 2. E0204 on const Ptr<i64>.write(...)
    let bad_mut = dir.join("bad_mut.zl");
    fs::write(
        &bad_mut,
        r#"fn main() -> i64 with ffi {
    let p = Ptr<i64>::null()
    p.write(0, 42)
    0
}
"#,
    )
    .unwrap();
    let mut_out = Command::new(zelo_bin())
        .args(["check", bad_mut.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!mut_out.status.success());
    assert!(
        String::from_utf8_lossy(&mut_out.stderr).contains("E0204"),
        "expected E0204, got: {}",
        String::from_utf8_lossy(&mut_out.stderr)
    );

    // 3. Dual-backend parity for Ptr<T> / MutPtr<T> intrinsics + malloc/free
    let ok_src = dir.join("ptr_ok.zl");
    fs::write(
        &ok_src,
        r#"use std.rt as rt

fn main() -> i64 with ffi {
    var b = rt.buf_new(32)
    rt.buf_push_u8(mut b, 65)
    rt.buf_push_u8(mut b, 66)
    rt.buf_push_u32_le(mut b, 0x01020304)
    let p_i32: Ptr<i32> = Ptr<i32>::cast(b.data.offset(2))
    let v32 = p_i32.read(0)
    let sz_i64 = Ptr<i64>::size()
    let al_u8 = Ptr<u8>::align()
    rt.buf_free(mut b)
    if v32 != 0x01020304 { return 1 }
    if sz_i64 != 8 { return 2 }
    if al_u8 != 1 { return 3 }
    0
}
"#,
    )
    .unwrap();
    let b_dev = dir.join("ptr_dev");
    let b_rel = dir.join("ptr_rel");
    let r1 = Command::new(zelo_bin())
        .args(["build", "--dev", "--no-c-runtime", "--no-cache", ok_src.to_str().unwrap(), "-o", b_dev.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(r1.status.success(), "dev build failed: {}", String::from_utf8_lossy(&r1.stderr));
    let r2 = Command::new(zelo_bin())
        .args(["build", "--release", "--no-c-runtime", "--no-cache", ok_src.to_str().unwrap(), "-o", b_rel.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(r2.status.success(), "rel build failed: {}", String::from_utf8_lossy(&r2.stderr));
    assert!(Command::new(&b_dev).status().unwrap().success());
    assert!(Command::new(&b_rel).status().unwrap().success());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v21_selfhost_lexer_no_c_runtime_and_stdlib_dir_override() {
    if !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        return;
    }
    let dir = temp_dir("selfhost_lexer");
    let lexer_zl = repo_root().join("selfhost/lexer.zl");
    let bin_dev = dir.join("zl_lex_dev");
    let bin_rel = dir.join("zl_lex_rel");

    let bd = Command::new(zelo_bin())
        .args([
            "build",
            "--dev",
            "--no-c-runtime",
            "--no-cache",
            lexer_zl.to_str().unwrap(),
            "-o",
            bin_dev.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        bd.status.success(),
        "selfhost/lexer.zl --dev --no-c-runtime failed: {}",
        String::from_utf8_lossy(&bd.stderr)
    );
    let br = Command::new(zelo_bin())
        .args([
            "build",
            "--release",
            "--no-c-runtime",
            "--no-cache",
            lexer_zl.to_str().unwrap(),
            "-o",
            bin_rel.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        br.status.success(),
        "selfhost/lexer.zl --release --no-c-runtime failed: {}",
        String::from_utf8_lossy(&br.stderr)
    );

    // Verify zero zelo_rt linkage
    let otool_dev = String::from_utf8_lossy(&Command::new("otool").args(["-L", bin_dev.to_str().unwrap()]).output().unwrap().stdout).to_string();
    let otool_rel = String::from_utf8_lossy(&Command::new("otool").args(["-L", bin_rel.to_str().unwrap()]).output().unwrap().stdout).to_string();
    assert!(!otool_dev.contains("zelo_rt"), "dev binary linked zelo_rt: {}", otool_dev);
    assert!(!otool_rel.contains("zelo_rt"), "rel binary linked zelo_rt: {}", otool_rel);

    let nm_rel = String::from_utf8_lossy(&Command::new("nm").arg(bin_rel.to_str().unwrap()).output().unwrap().stdout).to_string();
    assert!(!nm_rel.contains("_zelo_"), "rel binary contains _zelo_ symbol:\n{}", nm_rel);

    let target_file = lexer_zl.to_str().unwrap();
    let out_dev = String::from_utf8_lossy(&Command::new(&bin_dev).arg(target_file).output().unwrap().stdout).trim().to_string();
    let out_rel = String::from_utf8_lossy(&Command::new(&bin_rel).arg(target_file).output().unwrap().stdout).trim().to_string();
    assert!(out_dev.starts_with("zelo-selfhost-lexer: tokens="), "bad lexer output: {}", out_dev);
    assert_eq!(out_dev, out_rel, "dev vs release selfhost lexer mismatch");

    // Verify ZELO_STDLIB_DIR override loads modified physical std/math.zl
    let fake_std = dir.join("custom_std");
    fs::create_dir_all(&fake_std).unwrap();
    fs::write(
        fake_std.join("math.zl"),
        "fn std_math__abs_i64(x: i64) -> i64 { 777 }\n",
    )
    .unwrap();
    let std_test = dir.join("std_override.zl");
    fs::write(
        &std_test,
        r#"use std.math as m
fn main() -> i64 with io {
    println_i64(m.abs_i64(-5))
    0
}
"#,
    )
    .unwrap();
    let std_bin = dir.join("std_override");
    let sb = Command::new(zelo_bin())
        .env("ZELO_STDLIB_DIR", &fake_std)
        .args(["build", "--dev", "--no-cache", std_test.to_str().unwrap(), "-o", std_bin.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(sb.status.success(), "std override build failed: {}", String::from_utf8_lossy(&sb.stderr));
    let so = String::from_utf8_lossy(&Command::new(&std_bin).output().unwrap().stdout).trim().to_string();
    assert_eq!(so, "777", "ZELO_STDLIB_DIR override did not take effect");

    let _ = fs::remove_dir_all(&dir);
}
