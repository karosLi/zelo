use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn copy_dir_recursive(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).unwrap();
    for entry in fs::read_dir(src).unwrap() {
        let entry = entry.unwrap();
        let ty = entry.file_type().unwrap();
        let dst_path = dst.join(entry.file_name());
        if ty.is_dir() {
            copy_dir_recursive(&entry.path(), &dst_path);
        } else {
            fs::copy(entry.path(), dst_path).unwrap();
        }
    }
}

fn assert_no_foreign_sources(dir: &Path) {
    for entry in fs::read_dir(dir).unwrap() {
        let entry = entry.unwrap();
        let path = entry.path();
        if path.is_dir() {
            assert_no_foreign_sources(&path);
        } else if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            assert!(
                ext != "rs" && ext != "c" && ext != "m",
                "unexpected non-Zelo source file in cleanroom: {}",
                path.display()
            );
        }
    }
}

#[test]
fn v24_cleanroom_zero_rust_zero_c_bootstrap_and_full_matrix() {
    if !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        return;
    }
    let root = repo_root();
    let dir = std::env::temp_dir().join(format!("zelo_v24_cleanroom_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    // 1. Copy ONLY pure-Zelo dirs + portable LLVM IR seed (0 .rs / 0 .c / 0 .m)
    copy_dir_recursive(&root.join("bootstrap"), &dir.join("bootstrap"));
    copy_dir_recursive(&root.join("selfhost"), &dir.join("selfhost"));
    copy_dir_recursive(&root.join("std"), &dir.join("std"));
    assert_no_foreign_sources(&dir);

    let boot = Command::new("/bin/sh")
        .args(["bootstrap/bootstrap.sh", "--verify"])
        .current_dir(&dir)
        .output()
        .unwrap();
    assert!(
        boot.status.success(),
        "cleanroom bootstrap failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&boot.stdout),
        String::from_utf8_lossy(&boot.stderr)
    );
    let boot_out = String::from_utf8_lossy(&boot.stdout);
    assert!(
        boot_out.contains("FIXED POINT VERIFIED"),
        "expected fixed point verification message, got:\n{}",
        boot_out
    );

    let zeloc = dir.join("build/zeloc");
    let zeloc_s3 = dir.join("build/s3/zeloc");
    assert_eq!(
        fs::read(&zeloc).unwrap(),
        fs::read(&zeloc_s3).unwrap(),
        "cleanroom stage2 != stage3 binary!"
    );
    let nm = Command::new("/usr/bin/nm")
        .args(["-u", zeloc.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        !String::from_utf8_lossy(&nm.stdout).contains("zelo_"),
        "unexpected zelo_ C runtime symbol in cleanroom zeloc"
    );

    // 2. Zero-C Hardware-Accelerated Stdlib + Generics + RAII + Strict RFC 8259 JSON
    let std_src = dir.join("std_matrix.zl");
    let std_bin = dir.join("std_matrix");
    fs::write(
        &std_src,
        r#"use std.hash
use std.crypto
use std.enc
use std.sort
use std.json
use std.collections
use std.time

fn check_bad(s: str) -> bool {
    let d = json.parse(s)
    !d.is_valid()
}

fn main() -> i64 with io {
    let t0 = time.now_ns()

    // Generic 4-ary BinaryHeap<i64>
    var h = collections.heap_with_capacity<i64>(16)
    h.push(10)
    h.push(42)
    h.push(7)
    if h.pop_or(0) != 42 { return 1 }

    // 16B NEON SwissTable Map<i64, i64>
    var m = Map<i64, i64>::new()
    for i in 0..1000 { m.insert(i, i * 13 + 7) }
    if m.len() != 1000 || m.get_or(42, -1) != 553 { return 2 }

    // Hardware ARMv8 CRC-32C
    var msg = Vec<u8>::with_capacity(9)
    let lit = "123456789"
    for i in 0..9 { msg.push(str_byte_at(lit, i) as u8) }
    if (hash.crc32c_bytes(msg.as_slice()) as i64) != 3808858755 { return 3 }

    // Hardware ARMv8 Crypto SHA-256 (short + multi-block)
    if crypto.sha256_hex(msg.as_slice()) != "15e2b0d3c33891ebb0f1ef609ec419420c20e320ce94c65fbc8c3312448eb225" {
        return 4
    }
    var big = Vec<u8>::zeroed(200)
    for i in 0..200 { big[i] = ((i * 7 + 3) & 127) as u8 }
    if crypto.sha256_hex(big.as_slice()) != "07c3968ae6fd4625ac3c0df8aa0ae76e5963180570379d6d3551e3c29d384b46" {
        return 5
    }

    // Strict RFC 4648 Base64 roundtrip
    let b64 = enc.base64_encode(big.as_slice())
    let dec = enc.base64_decode(b64.as_slice())
    if dec.len() != 200 { return 6 }
    for i in 0..200 {
        if dec[i] != big[i] { return 7 }
    }

    // Radix sort with trivial-pass skip
    var arr = Vec<i64>::with_capacity(500)
    var st: i64 = 42
    for i in 0..500 {
        st = (st * 1103515245 + 12345) & 0x7fffffff
        arr.push(st)
    }
    sort.sort_i64(arr.as_slice())
    for i in 0..499 {
        if arr[i] > arr[i + 1] { return 8 }
    }

    // 10/10 RFC 8259 invalid JSON rejections + valid object query
    if !check_bad("01") { return 10 }
    if !check_bad("-01") { return 11 }
    if !check_bad("1.") { return 12 }
    if !check_bad("1e+") { return 13 }
    if !check_bad("\"\\q\"") { return 14 }
    if !check_bad("\"\\u123\"") { return 15 }
    if !check_bad("") { return 16 }
    if !check_bad("1 2") { return 17 }
    if !check_bad("[1,]") { return 18 }
    if !check_bad("[\"a\nb\"]") { return 19 }
    let good = json.parse("[{\"id\":42,\"name\":\"zelo\"}]")
    if !good.is_valid() || good.at(0).get_i64("id", -1) != 42 || good.at(0).get_str("name", "") != "zelo" {
        return 20
    }

    // Scoped RAII Vec churn (4-slot scratch cache)
    var csum: i64 = 0
    for i in 0..50000 {
        var tmp = Vec<i64>::with_capacity(16)
        tmp.push(i)
        csum += tmp[0]
    }
    if csum != 1249975000 { return 21 }

    let t1 = time.now_ns()
    if t1 < t0 { return 22 }
    println_str("V24_STD_MATRIX_OK")
    0
}
"#,
    )
    .unwrap();
    let b_std = Command::new(&zeloc)
        .args(["build", "--release", std_src.to_str().unwrap(), "-o", std_bin.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        b_std.status.success(),
        "cleanroom std_matrix build failed: {}",
        String::from_utf8_lossy(&b_std.stderr)
    );
    let r_std = Command::new(&std_bin).output().unwrap();
    assert!(
        r_std.status.success(),
        "std_matrix run failed ({}): stdout={} stderr={}",
        r_std.status,
        String::from_utf8_lossy(&r_std.stdout),
        String::from_utf8_lossy(&r_std.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&r_std.stdout).trim(), "V24_STD_MATRIX_OK");

    let ot_std = Command::new("/usr/bin/otool")
        .args(["-L", std_bin.to_str().unwrap()])
        .output()
        .unwrap();
    let ot_std_s = String::from_utf8_lossy(&ot_std.stdout);
    assert!(ot_std_s.contains("libSystem.B.dylib"));
    assert!(
        !ot_std_s.contains("zelo_rt"),
        "unexpected zelo_rt linkage in zero-C binary: {}",
        ot_std_s
    );

    // 3. Zero-ObjC-file Pure-Zelo Metal 4 GPU Compute (16 KiB zero-copy)
    let mtl_src = dir.join("mtl_zc.zl");
    let mtl_bin = dir.join("mtl_zc");
    fs::write(
        &mtl_src,
        r##"use std.metal

fn main() -> i64 with io {
    let st = metal.create_state()
    if st.is_null() { return 1 }
    let msl = "#include <metal_stdlib>\nusing namespace metal;\nkernel void zl_add1(device float* a [[buffer(0)]], uint gid [[thread_position_in_grid]]) { a[gid] = a[gid] * 2.0f + 1.0f; }\n"
    let pso = metal.compile_msl_pso(st.as_const(), msl.as_ptr(), "zl_add1".as_ptr())
    if pso.is_null() { return 2 }
    var v = Vec<f32>::zeroed(4096)
    v[3] = 20.5 as f32
    let mb = metal.wrap_buffer(st.as_const(), MutPtr<u8>::cast(v.as_mut_ptr()).as_const(), 4096 * 4)
    if mb.is_null() { return 3 }
    var bufs = Vec<Ptr<u8>>::with_capacity(1)
    bufs.push(mb.as_const())
    let rc = metal.dispatch_1d(st.as_const(), pso.as_const(), bufs.as_ptr(), 1, 64)
    metal.sync(st.as_const())
    let out = v[3] as f64
    println_str(f"metal_rc={rc} v3={out}")
    if rc != 0 || ((out - 42.0) > 0.01) || ((out - 42.0) < -0.01) { return 4 }
    0
}
"##,
    )
    .unwrap();
    let b_mtl = Command::new(&zeloc)
        .args(["build", "--release", mtl_src.to_str().unwrap(), "-o", mtl_bin.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        b_mtl.status.success(),
        "cleanroom metal build failed: {}",
        String::from_utf8_lossy(&b_mtl.stderr)
    );
    let r_mtl = Command::new(&mtl_bin).output().unwrap();
    assert!(
        r_mtl.status.success(),
        "cleanroom metal run failed ({}): stdout={} stderr={}",
        r_mtl.status,
        String::from_utf8_lossy(&r_mtl.stdout),
        String::from_utf8_lossy(&r_mtl.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&r_mtl.stdout).trim(), "metal_rc=0 v3=42");
    let ot_mtl = Command::new("/usr/bin/otool")
        .args(["-L", mtl_bin.to_str().unwrap()])
        .output()
        .unwrap();
    let ot_mtl_s = String::from_utf8_lossy(&ot_mtl.stdout);
    assert!(ot_mtl_s.contains("Metal.framework"));
    assert!(!ot_mtl_s.contains("zelo_metal"));

    // 4. Cleanroom `zeloc fmt` and `zeloc test` + `--target wasm32`
    let tool_src = dir.join("sample_test.zl");
    fs::write(&tool_src, "fn test_basic() {\nlet x = 1 + 1\n}\n").unwrap();
    let fmt_rc = Command::new(&zeloc)
        .args(["fmt", tool_src.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(fmt_rc.status.success());
    let fmt_chk = Command::new(&zeloc)
        .args(["fmt", "--check", tool_src.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(fmt_chk.status.success());
    let tst_out = Command::new(&zeloc)
        .args(["test", tool_src.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(tst_out.status.success());
    assert!(String::from_utf8_lossy(&tst_out.stdout).contains("test_basic"));

    let wasm_src = dir.join("w.zl");
    let wasm_out = dir.join("w.wasm");
    fs::write(&wasm_src, "fn add(a: i64, b: i64) -> i64 { a + b }\nfn main() -> i64 { add(19, 23) }\n").unwrap();
    let bw = Command::new(&zeloc)
        .args(["build", "--target", "wasm32", wasm_src.to_str().unwrap(), "-o", wasm_out.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(bw.status.success());
    let wbytes = fs::read(&wasm_out).unwrap();
    assert!(wbytes.starts_with(b"\x00asm\x01\x00\x00\x00"));

    let _ = fs::remove_dir_all(&dir);
}
