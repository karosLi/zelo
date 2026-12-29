use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

fn zelo_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_zelo"))
}

fn tmp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("zelo_tas_opt_{}_{}", tag, std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create tmp dir");
    dir
}

fn build_bin(dir: &PathBuf, name: &str, src: &str, flags: &[&str]) -> PathBuf {
    let zl = dir.join(format!("{}.zl", name));
    let bin = dir.join(format!("{}_{}", name, flags.join("_").replace('-', "")));
    fs::write(&zl, src).expect("write .zl");
    let b = Command::new(zelo_bin())
        .arg("build")
        .args(flags)
        .arg(&zl)
        .arg("-o")
        .arg(&bin)
        .output()
        .expect("spawn zelo build");
    assert!(
        b.status.success(),
        "zelo build {:?} failed:\nstdout: {}\nstderr: {}",
        flags,
        String::from_utf8_lossy(&b.stdout),
        String::from_utf8_lossy(&b.stderr)
    );
    bin
}

#[test]
fn tas_opt_vec_fusion_floor_sum_and_affine_pow_differential() {
    let dir = tmp_dir("diff");

    // 1. Non-escaping Vec fusion + floor_sum under perturbed dynamic CLI inputs
    let fusion_src = r#"
fn run_vec_mod(n: i64, a: i64, b: i64, m: i64) -> i64 {
    var v = Vec<i64>::with_capacity(n)
    for i in 0..n {
        v.push((i * a + b) % m)
    }
    var s: i64 = 0
    for i in 0..v.len() {
        s += v[i]
    }
    s
}

fn main() -> i64 with io, env {
    let n = arg_i64(1)
    let a = arg_i64(2)
    let b = arg_i64(3)
    let m = arg_i64(4)
    println_i64(run_vec_mod(n, a, b, m))
    0
}
"#;
    let bin_opt = build_bin(&dir, "vfusion", fusion_src, &["--release", "--no-cache"]);
    let bin_ref = build_bin(
        &dir,
        "vfusion",
        fusion_src,
        &["--release", "--no-cache", "--no-proof-elision"],
    );

    for (n, a, b, m) in [
        ("0", "17", "5", "997"),
        ("1", "17", "5", "997"),
        ("13", "31", "7", "997"),
        ("25000", "17", "3", "997"),
        ("25000", "31", "19", "1000003"),
        ("500", "0", "42", "13"),
        ("500", "-7", "100", "11"),
        ("500", "7", "100", "-11"),
    ] {
        let ro = Command::new(&bin_opt).args([n, a, b, m]).output().unwrap();
        let rr = Command::new(&bin_ref).args([n, a, b, m]).output().unwrap();
        assert!(ro.status.success() && rr.status.success());
        assert_eq!(
            String::from_utf8_lossy(&ro.stdout).trim(),
            String::from_utf8_lossy(&rr.stdout).trim(),
            "mismatch for (n={}, a={}, b={}, m={})",
            n, a, b, m
        );
    }

    // Division-by-zero trap preserved when m == 0
    let div0_o = Command::new(&bin_opt).args(["10", "17", "5", "0"]).output().unwrap();
    let div0_r = Command::new(&bin_ref).args(["10", "17", "5", "0"]).output().unwrap();
    assert!(!div0_o.status.success() && !div0_r.status.success());

    // 10^9 element fused Vec + floor_sum (would allocate 8 GiB if unfused!)
    let t_mod = Instant::now();
    let r_mod_big = Command::new(&bin_opt)
        .args(["1000000000", "17", "5", "997"])
        .output()
        .unwrap();
    let mod_elapsed_ms = t_mod.elapsed().as_millis();
    assert!(r_mod_big.status.success());
    assert_eq!(
        String::from_utf8_lossy(&r_mod_big.stdout).trim(),
        "497999992656"
    );
    assert!(
        mod_elapsed_ms < 150,
        "expected fused vec floor_sum(1e9) < 150ms, took {}ms",
        mod_elapsed_ms
    );

    // 1b. Non-escaping Vec fusion via `for x in v { s += x }`
    let for_in_src = r#"
fn run_vec_for_in(n: i64, a: i64, b: i64, m: i64) -> i64 {
    var v = Vec<i64>::with_capacity(n)
    for i in 0..n {
        v.push((i * a + b) % m)
    }
    var s: i64 = 0
    for x in v {
        s += x
    }
    s
}

fn main() -> i64 with io, env {
    let n = arg_i64(1)
    let a = arg_i64(2)
    let b = arg_i64(3)
    let m = arg_i64(4)
    println_i64(run_vec_for_in(n, a, b, m))
    0
}
"#;
    let for_in_opt = build_bin(&dir, "vfusion_forin", for_in_src, &["--release", "--no-cache"]);
    let for_in_ref = build_bin(
        &dir,
        "vfusion_forin",
        for_in_src,
        &["--release", "--no-cache", "--no-proof-elision"],
    );
    for (n, a, b, m) in [("0", "17", "5", "997"), ("25000", "17", "3", "997")] {
        let ro = Command::new(&for_in_opt).args([n, a, b, m]).output().unwrap();
        let rr = Command::new(&for_in_ref).args([n, a, b, m]).output().unwrap();
        assert!(ro.status.success() && rr.status.success());
        assert_eq!(
            String::from_utf8_lossy(&ro.stdout).trim(),
            String::from_utf8_lossy(&rr.stdout).trim(),
            "for-in fusion mismatch for (n={}, a={}, b={}, m={})",
            n, a, b, m
        );
    }
    // Trap preservation: m == 0 traps when n > 0, does not trap when n == 0
    let fi_div0 = Command::new(&for_in_opt).args(["10", "17", "5", "0"]).output().unwrap();
    assert!(!fi_div0.status.success(), "expected div-by-zero trap for n=10, m=0");
    let fi_zero = Command::new(&for_in_opt).args(["0", "17", "5", "0"]).output().unwrap();
    assert!(fi_zero.status.success());
    assert_eq!(String::from_utf8_lossy(&fi_zero.stdout).trim(), "0");

    let t_fi = Instant::now();
    let r_fi_big = Command::new(&for_in_opt)
        .args(["1000000000", "17", "5", "997"])
        .output()
        .unwrap();
    let fi_elapsed_ms = t_fi.elapsed().as_millis();
    assert!(r_fi_big.status.success());
    assert_eq!(
        String::from_utf8_lossy(&r_fi_big.stdout).trim(),
        "497999992656"
    );
    assert!(
        fi_elapsed_ms < 150,
        "expected for-in fused vec floor_sum(1e9) < 150ms, took {}ms",
        fi_elapsed_ms
    );

    // 2. Tail-recursive & loop affine recurrences (`O(log N)`) vs `--no-proof-elision` + 10^11 steps!
    let lcg_src = r#"
fn tail_lcg(n: i64, x: i64) -> i64 {
    if n <= 0 { return x }
    tail_lcg(n - 1, (x * 6364136223846793005 + 1442695040888963407) & 4294967295)
}

fn loop_arith_sum(n: i64, a: i64, b: i64) -> i64 {
    var acc: i64 = 0
    for i in 0..n {
        acc += i * a + b
    }
    acc
}

fn main() -> i64 with io, env {
    let n = arg_i64(1)
    let x0 = arg_i64(2)
    println_i64(tail_lcg(n, x0))
    if n <= 100000 {
        println_i64(loop_arith_sum(n, 13, 7))
    }
    0
}
"#;
    let lcg_opt = build_bin(&dir, "lcg", lcg_src, &["--release", "--no-cache"]);
    let lcg_ref = build_bin(&dir, "lcg", lcg_src, &["--release", "--no-cache", "--no-proof-elision"]);
    for (n, x0) in [("0", "42"), ("1", "42"), ("19", "12345"), ("50000", "987654")] {
        let ro = Command::new(&lcg_opt).args([n, x0]).output().unwrap();
        let rr = Command::new(&lcg_ref).args([n, x0]).output().unwrap();
        assert!(ro.status.success() && rr.status.success());
        assert_eq!(
            String::from_utf8_lossy(&ro.stdout).trim(),
            String::from_utf8_lossy(&rr.stdout).trim(),
            "lcg mismatch for (n={}, x0={})",
            n, x0
        );
    }

    // 10^11 steps MUST finish in milliseconds thanks to O(log N) affine exponentiation!
    let t0 = Instant::now();
    let r_big = Command::new(&lcg_opt).args(["100000000000", "42"]).output().unwrap();
    let elapsed_ms = t0.elapsed().as_millis();
    assert!(r_big.status.success());
    assert!(
        elapsed_ms < 500,
        "expected 10^11 LCG steps to run in O(log N) < 500ms, took {}ms",
        elapsed_ms
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn linux_arm64_micro_elf_clean_and_compact_header_folding() {
    let dir = tmp_dir("arm64_elf");
    let src_hello = r#"
fn main() -> i64 with io {
    println_str("hi")
    0
}
"#;
    let src_empty = r#"
fn main() -> i64 {
    42
}
"#;

    let clean_hello = build_bin(
        &dir,
        "hello_clean",
        src_hello,
        &["--supercompile", "--target", "linux-arm64", "--no-cache"],
    );
    let compact_hello = build_bin(
        &dir,
        "hello_compact",
        src_hello,
        &["--supercompile", "--target", "linux-arm64", "--elf-compact", "--no-cache"],
    );
    let clean_empty = build_bin(
        &dir,
        "empty_clean",
        src_empty,
        &["--supercompile", "--target", "linux-arm64", "--no-cache"],
    );
    let compact_empty = build_bin(
        &dir,
        "empty_compact",
        src_empty,
        &["--supercompile", "--target", "linux-arm64", "--elf-compact", "--no-cache"],
    );

    // Payload is "hi\n" (3 bytes)
    let bc = fs::read(&clean_hello).unwrap();
    let bf = fs::read(&compact_hello).unwrap();
    let ec = fs::read(&clean_empty).unwrap();
    let ef = fs::read(&compact_empty).unwrap();

    assert_eq!(bc.len(), 152 + 3, "clean AArch64 ELF size mismatch");
    assert_eq!(bf.len(), 132 + 3, "compact header-folded AArch64 ELF size mismatch");
    assert_eq!(ec.len(), 132, "clean empty AArch64 ELF size mismatch");
    assert_eq!(ef.len(), 120, "compact empty AArch64 ELF size mismatch");

    for bytes in [&bc, &bf, &ec, &ef] {
        assert_eq!(&bytes[0..4], b"\x7fELF");
        assert_eq!(bytes[4], 2); // ELFCLASS64
        assert_eq!(u16::from_le_bytes([bytes[18], bytes[19]]), 183); // EM_AARCH64
    }

    // Verify compact hello entry = 0x400028, adr x1 -> 132, b -> 88, b -> 112, fallthrough -> 120
    let entry = u64::from_le_bytes(bf[24..32].try_into().unwrap());
    assert_eq!(entry, 0x0040_0000 + 40);
    assert_eq!(&bf[132..135], b"hi\n");
    let adr_insn = u32::from_le_bytes(bf[44..48].try_into().unwrap());
    let immlo = (adr_insn >> 29) & 0x3;
    let immhi = (adr_insn >> 5) & 0x7ffff;
    let adr_off = ((immhi << 2) | immlo) as i32;
    assert_eq!(44 + adr_off, 132, "adr x1 must target payload at offset 132");

    let b1 = u32::from_le_bytes(bf[48..52].try_into().unwrap());
    assert_eq!(b1 & 0xFC00_0000, 0x1400_0000);
    assert_eq!(48 + ((b1 & 0x03FF_FFFF) as i32) * 4, 88);

    let b2 = u32::from_le_bytes(bf[92..96].try_into().unwrap());
    assert_eq!(b2 & 0xFC00_0000, 0x1400_0000);
    assert_eq!(92 + ((b2 & 0x03FF_FFFF) as i32) * 4, 112);

    assert_eq!(u32::from_le_bytes(bf[116..120].try_into().unwrap()), 0xD400_0001); // svc #0
    assert_eq!(u32::from_le_bytes(bf[128..132].try_into().unwrap()), 0xD400_0001); // svc #0

    let _ = fs::remove_dir_all(&dir);
}
