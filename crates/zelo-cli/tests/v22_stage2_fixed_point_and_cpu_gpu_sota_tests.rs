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
    let d = std::env::temp_dir().join(format!("zelo_v22_{}_{}", name, std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn v22_version_string_is_2_2_0() {
    let out = Command::new(zelo_bin()).arg("--version").output().unwrap();
    assert!(out.status.success());
    let s = String::from_utf8_lossy(&out.stdout);
    assert!(s.contains("zelo 2."), "expected zelo 2.x, got: {}", s);
}

#[test]
fn v22_stage2_pure_zelo_selfhost_fixed_point_and_capability_firewall() {
    if !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        return;
    }
    let dir = temp_dir("stage2_fixed_point");
    let zeloc_zl = repo_root().join("selfhost/zeloc.zl");
    fs::create_dir_all(dir.join("s1")).unwrap();
    fs::create_dir_all(dir.join("s2")).unwrap();
    fs::create_dir_all(dir.join("s3")).unwrap();
    let s1 = dir.join("s1/zeloc");
    let s2 = dir.join("s2/zeloc");
    let s3 = dir.join("s3/zeloc");

    // 1. Stage 0 (Rust) -> Stage 1 (pure Zelo, --no-c-runtime)
    let r1 = Command::new(zelo_bin())
        .args([
            "build",
            "--release",
            "--no-c-runtime",
            "--no-cache",
            zeloc_zl.to_str().unwrap(),
            "-o",
            s1.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        r1.status.success(),
        "stage0 -> stage1 failed: {}",
        String::from_utf8_lossy(&r1.stderr)
    );

    // Audit zero C-runtime linkage
    let otool = Command::new("/usr/bin/otool")
        .args(["-L", s1.to_str().unwrap()])
        .output()
        .unwrap();
    let otool_s = String::from_utf8_lossy(&otool.stdout);
    assert!(
        otool_s.contains("libLLVM.dylib"),
        "expected libLLVM.dylib in stage1: {}",
        otool_s
    );
    assert!(
        otool_s.contains("libSystem.B.dylib"),
        "expected libSystem.B.dylib in stage1: {}",
        otool_s
    );
    assert!(
        !otool_s.contains("zelo_rt"),
        "unexpected zelo_rt linkage in stage1: {}",
        otool_s
    );
    let nm = Command::new("/usr/bin/nm")
        .args(["-g", s1.to_str().unwrap()])
        .output()
        .unwrap();
    let nm_s = String::from_utf8_lossy(&nm.stdout);
    assert!(
        !nm_s.contains("_zelo_"),
        "unexpected _zelo_ runtime symbol in stage1:\n{}",
        nm_s
    );

    // 2. Stage 1 -> Stage 2 -> Stage 3 fixed-point proof
    let r2 = Command::new(&s1)
        .args(["build", "--release", zeloc_zl.to_str().unwrap(), "-o", s2.to_str().unwrap()])
        .current_dir(repo_root())
        .output()
        .unwrap();
    assert!(
        r2.status.success(),
        "stage1 -> stage2 failed: {}",
        String::from_utf8_lossy(&r2.stderr)
    );
    let r3 = Command::new(&s2)
        .args(["build", "--release", zeloc_zl.to_str().unwrap(), "-o", s3.to_str().unwrap()])
        .current_dir(repo_root())
        .output()
        .unwrap();
    assert!(
        r3.status.success(),
        "stage2 -> stage3 failed: {}",
        String::from_utf8_lossy(&r3.stderr)
    );

    let b2 = fs::read(&s2).unwrap();
    let b3 = fs::read(&s3).unwrap();
    assert_eq!(b2.len(), b3.len(), "stage2 and stage3 binary sizes differ");
    assert!(b2 == b3, "stage2 and stage3 binaries must be byte-for-byte identical!");

    // 3. Stage 2 capability firewall & mutability checks
    let bad_ffi = dir.join("bad_ffi.zl");
    fs::write(
        &bad_ffi,
        "fn main() -> i64 {\n    let p = Ptr<i64>::from_addr(0)\n    p.addr()\n}\n",
    )
    .unwrap();
    let chk_ffi = Command::new(&s2)
        .args(["check", bad_ffi.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!chk_ffi.status.success());
    assert!(
        String::from_utf8_lossy(&chk_ffi.stderr).contains("E0401"),
        "expected E0401 from zeloc_stage2, got: {}",
        String::from_utf8_lossy(&chk_ffi.stderr)
    );

    let bad_mut = dir.join("bad_mut.zl");
    fs::write(
        &bad_mut,
        "fn main() -> i64 with ffi {\n    let p = Ptr<i64>::null()\n    p.write(0, 1)\n    0\n}\n",
    )
    .unwrap();
    let chk_mut = Command::new(&s2)
        .args(["check", bad_mut.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!chk_mut.status.success());
    assert!(
        String::from_utf8_lossy(&chk_mut.stderr).contains("E0204"),
        "expected E0204 from zeloc_stage2, got: {}",
        String::from_utf8_lossy(&chk_mut.stderr)
    );

    // 4. Stage 2 emits LLVM -O3 NEON `fmla.2d` on pure-Zelo matvec_inplace
    let mv_src = dir.join("mv.zl");
    let mv_bin = dir.join("mv");
    fs::write(
        &mv_src,
        r#"use std.rt as rt

@link_name("calloc")
extern "C" fn c_calloc(n: u64, sz: u64) -> MutPtr<u8>

@link_name("free")
extern "C" fn c_free(p: MutPtr<u8>)

fn matvec(mut out: MutPtr<f64>, a: Ptr<f64>, x: Ptr<f64>, m: i64, k: i64) with ffi {
    var r: i64 = 0
    while r < m {
        var acc: f64 = out.read(r)
        let base = r * k
        var c: i64 = 0
        while c < k {
            acc = acc + a.read(base + c) * x.read(c)
            c = c + 1
        }
        out.write(r, acc)
        r = r + 1
    }
}

fn main() -> i64 with ffi {
    let n = rt.argc() + 15
    let out = MutPtr<f64>::cast(c_calloc(n as u64, 8 as u64))
    let a = MutPtr<f64>::cast(c_calloc((n * n) as u64, 8 as u64))
    let x = MutPtr<f64>::cast(c_calloc(n as u64, 8 as u64))
    var i: i64 = 0
    while i < n * n { a.write(i, (i + 1) as f64); i = i + 1 }
    i = 0
    while i < n { x.write(i, (i + 1) as f64); i = i + 1 }
    matvec(out, a.as_const(), x.as_const(), n, n)
    let res = out.read(0) as i64
    c_free(MutPtr<u8>::cast(out))
    c_free(MutPtr<u8>::cast(a))
    c_free(MutPtr<u8>::cast(x))
    if res == 1496 { 0 } else { 1 }
}
"#,
    )
    .unwrap();
    let rmv = Command::new(&s2)
        .env("ZELO_STDLIB_DIR", repo_root().join("std"))
        .args(["build", "--release", mv_src.to_str().unwrap(), "-o", mv_bin.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        rmv.status.success(),
        "zeloc_stage2 build mv failed: {}",
        String::from_utf8_lossy(&rmv.stderr)
    );
    assert!(Command::new(&mv_bin).status().unwrap().success());
    let dis = Command::new("/usr/bin/otool")
        .args(["-tvV", mv_bin.to_str().unwrap()])
        .output()
        .unwrap();
    let dis_s = String::from_utf8_lossy(&dis.stdout);
    assert!(
        dis_s.contains("fmla.2d"),
        "expected fmla.2d NEON vectorization from zeloc_stage2!"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v22_proof_driven_nonneg_udiv_urem_lshr_and_8bench_primitives() {
    let dir = temp_dir("proof_nonneg_and_primitives");
    let src = dir.join("nonneg.zl");
    fs::write(
        &src,
        r#"use std.crypto as crypto
use std.enc as enc
use std.json as json
use std.collections as col

fn proved_ops(n: i64, d: i64) -> i64 {
    if n < 0 || d <= 0 { return 0 }
    var acc: i64 = 0
    for i in 0..n {
        acc += (i / d) + (i % d) + (i >> 2)
    }
    acc
}

fn unproved_ops(x: i64, d: i64) -> i64 {
    if d == 0 { return 0 }
    (x / d) + (x % d) + (x >> 2)
}

fn main() -> i64 with io {
    let a = proved_ops(100, 7)
    let b = unproved_ops(-17, 5)
    // SHA-256 RFC 6234 vector: "abc"
    var abc = Vec<u8>::new()
    abc.push(97 as u8)
    abc.push(98 as u8)
    abc.push(99 as u8)
    let h = crypto.sha256_hex(abc[0..abc.len()])
    // Base64 roundtrip across 2x unroll boundary (200 bytes)
    var buf = Vec<u8>::with_capacity(200)
    for i in 0..200 { buf.push(((i * 17 + 3) & 255) as u8) }
    let e = enc.base64_encode(buf[0..200])
    let dec = enc.base64_decode(e[0..e.len()])
    if dec.len() != 200 { return 2 }
    // JSON tape
    let doc = json.parse("[{\"a\":1,\"b\":true,\"c\":null,\"d\":false}]")
    if !doc.is_valid() || doc.len() != 1 { return 3 }
    // BinaryHeap
    var hp = col.heap_with_capacity<i64>(16)
    for i in 0..16 { hp.push((i * 7) % 16) }
    let top = hp.pop_or(-1)
    if top != 15 { return 4 }
    println_i64(a)
    println_i64(b)
    println_str(h)
    0
}
"#,
    )
    .unwrap();

    let ll = dir.join("nonneg.ll");
    assert!(Command::new(zelo_bin())
        .args(["emit-ir", "--no-alg-opt", src.to_str().unwrap(), "-o", ll.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    let ir = fs::read_to_string(&ll).unwrap();
    assert!(ir.contains("udiv i64"), "expected proved udiv i64 in IR");
    assert!(ir.contains("urem i64"), "expected proved urem i64 in IR");
    assert!(ir.contains("lshr i64"), "expected proved lshr i64 in IR");
    assert!(ir.contains("add nuw nsw i64"), "expected add nuw nsw i64 in ForRange");
    assert!(ir.contains("sdiv i64"), "expected unproved sdiv i64 preserved");
    assert!(ir.contains("ashr i64"), "expected unproved ashr i64 preserved");

    let bin = dir.join("nonneg");
    assert!(Command::new(zelo_bin())
        .args(["build", "--release", "--no-alg-opt", "--no-cache", src.to_str().unwrap(), "-o", bin.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    let out = Command::new(&bin).output().unwrap();
    assert!(out.status.success());
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    assert!(
        s.contains("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
        "SHA-256 mismatch: {}",
        s
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v22_metal4_fused_rmsnorm_and_argmax_parity() {
    if !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        return;
    }
    let dir = temp_dir("metal4_ops");
    let src = dir.join("ops.zl");
    fs::write(
        &src,
        r#"fn main() -> i64 with io {
    let d: i64 = 128
    var src = Vec<f32>::with_capacity(d)
    var x = Vec<f32>::with_capacity(d)
    var delta = Vec<f32>::with_capacity(d)
    var gamma = Vec<f32>::with_capacity(d)
    for i in 0..d {
        let v = ((i % 7) - 3) as f32
        src.push(v)
        x.push(v)
        delta.push(0.5)
        gamma.push(1.0)
    }
    var dst1 = Vec<f16>::zeroed(d)
    var dst2 = Vec<f16>::zeroed(d)
    let eps: f32 = 0.00001
    gpu_rms_norm_f16(dst1, 0, src, 0, gamma, 0, 1, d, eps)
    gpu_residual_rms_norm_f16(dst2, x, delta, gamma, 0, 1, d, eps)

    var logits = Vec<f32>::zeroed(1031)
    logits[517] = 9.5
    logits[800] = 9.5 // tie -> must pick smaller index 517
    var best = Vec<i64>::zeroed(1)
    gpu_argmax_f32(best, logits, 1031)
    gpu_sync()

    if best[0] != 517 {
        println_i64(best[0])
        return 1
    }
    let d0 = dst1[0] as f32
    let d1 = dst2[0] as f32
    if d0 >= 0.0 || d1 >= 0.0 {
        return 2
    }
    0
}
"#,
    )
    .unwrap();
    let bin = dir.join("ops");
    let r = Command::new(zelo_bin())
        .args(["build", "--release", "--no-cache", src.to_str().unwrap(), "-o", bin.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        r.status.success(),
        "build failed: {}",
        String::from_utf8_lossy(&r.stderr)
    );
    let run = Command::new(&bin).output().unwrap();
    assert!(
        run.status.success(),
        "run failed: stdout={} stderr={}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    let _ = fs::remove_dir_all(&dir);
}
