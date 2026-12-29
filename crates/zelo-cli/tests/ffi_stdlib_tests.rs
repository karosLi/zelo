use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use zelo_codegen_native::sha256::sha256;
use zelo_syntax::cache::fnv1a_64;
use zelo_syntax::{load_program_from_file, lower_and_monomorphize, parse_program, STD_MODULES};
use zelo_verify::{verify_program, ProofKind, ProofReport};

static TMP_SEQ: AtomicUsize = AtomicUsize::new(0);

fn make_temp_dir(label: &str) -> PathBuf {
    let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "zelo_ffi_std_test_{}_{}_{}",
        std::process::id(),
        label,
        id
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn hex_of(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(s, "{:02x}", b);
    }
    s
}

fn check_ok(src: &str) -> ProofReport {
    let ast = parse_program(src).expect("parse failed");
    let hir = lower_and_monomorphize(&ast).expect("monomorphize failed");
    verify_program(&hir).expect("verify failed")
}

fn check_any_err_code(src: &str, expected_code: &str) {
    let diags = match parse_program(src) {
        Err(d) => d,
        Ok(ast) => match lower_and_monomorphize(&ast) {
            Err(d) => d,
            Ok(hir) => verify_program(&hir).expect_err("expected error diagnostic"),
        },
    };
    assert!(
        diags.iter().any(|d| d.code == expected_code),
        "expected diagnostic `{}`, got {:?}",
        expected_code,
        diags
    );
}

fn check_project_err_code(entry: &Path, expected_code: &str) {
    let diags = match load_program_from_file(entry) {
        Err(d) => d,
        Ok(ast) => match lower_and_monomorphize(&ast) {
            Err(d) => d,
            Ok(hir) => verify_program(&hir).expect_err("expected project verification error"),
        },
    };
    assert!(
        diags.iter().any(|d| d.code == expected_code),
        "expected project diagnostic `{}`, got {:?}",
        expected_code,
        diags
    );
}

#[test]
fn extern_c_libc_zlib_cstruct_abi_and_dev_release_routing() {
    let tmp = make_temp_dir("libc_ffi");
    let zelo_bin = env!("CARGO_BIN_EXE_zelo");
    let zl_path = tmp.join("libc_ffi.zl");

    let src = r#"
struct DivT {
    quot: i32,
    rem: i32,
}

struct LDivT {
    quot: i64,
    rem: i64,
}

extern "C" fn strlen(s: Ptr<u8>) -> u64
extern "C" fn getenv(name: str) -> str
@link_name("getenv")
extern "C" fn getenv_ptr(name: Ptr<u8>) -> Ptr<u8>
@link("m")
extern "C" fn hypot(x: f64, y: f64) -> f64
@link_name("abs")
extern "C" fn c_abs(x: i32) -> i32
extern "C" fn memset(dst: MutPtr<u8>, ch: i32, count: u64) -> MutPtr<u8>
extern "C" fn memcpy(dst: MutPtr<u8>, src: Ptr<u8>, count: u64) -> MutPtr<u8>
extern "C" fn div(numer: i32, denom: i32) -> DivT
extern "C" fn ldiv(numer: i64, denom: i64) -> LDivT
@link("z")
extern "C" fn adler32(adler: u64, buf: Ptr<u8>, len: u32) -> u64

fn main() -> i64 with ffi, io {
    // 1. Null pointers & `.as_ptr()` on `str`
    let np = Ptr::<u8>::null()
    assert np.is_null()
    assert np.addr() == 0

    let msg = "hello outbound extern C!"
    assert !msg.as_ptr().is_null()
    assert (strlen(msg.as_ptr()) as i64) == 24

    // 2. `getenv` with both `str` (NULL -> "") and raw `Ptr<u8>`
    let tok = getenv("ZELO_FFI_TEST_TOKEN")
    assert tok == "verified_42"
    let missing_str = getenv("ZELO_FFI_DEFINITELY_MISSING_VAR_999")
    assert missing_str == ""
    let missing_ptr = getenv_ptr("ZELO_FFI_DEFINITELY_MISSING_VAR_999".as_ptr())
    assert missing_ptr.is_null()

    // 3. `@link("m") hypot` & `@link_name("abs") c_abs`
    let hyp = hypot(3.0, 4.0)
    assert hyp > 4.999999 && hyp < 5.000001
    assert c_abs(-1337) == 1337

    // 4. `MutPtr<T>` via `.as_mut_ptr()` on `Vec<u8>` & sub-`Slice<u8>` (`memset` + `memcpy`)
    var buf = Vec<u8>::zeroed(10)
    let _ = memset(buf.as_mut_ptr(), 65, 10)
    var sub = buf[2..7]
    let _ = memcpy(sub.as_mut_ptr(), "ZELO!".as_ptr(), 5)
    // Expected bytes: "AAZELO!AAA" => 65, 65, 90, 69, 76, 79, 33, 65, 65, 65
    assert (buf[0] as i64) == 65
    assert (buf[2] as i64) == 90
    assert (buf[3] as i64) == 69
    assert (buf[6] as i64) == 33
    assert (buf[7] as i64) == 65

    // 5. `@link("z") adler32` over raw `Slice<u8>` pointer
    let a0 = adler32(0, Ptr::<u8>::null(), 0)
    let wiki = "Wikipedia"
    let aw = adler32(a0, wiki.as_ptr(), 9)
    // Classic Adler-32 check value for "Wikipedia" is 0x11E60398 (300286872)
    assert (aw as i64) == 0x11e60398

    // 6. C struct by-value ABI (`Regs1` 8-byte `div_t` and `Regs2` 16-byte `ldiv_t`)
    let d32 = div(29, 5)
    assert d32.quot == 5
    assert d32.rem == 4

    let d64 = ldiv(100000000003, 10000000000)
    assert d64.quot == 10
    assert d64.rem == 3

    println_str("LIBC_FFI_OK")
    0
}
"#;
    fs::write(&zl_path, src).unwrap();

    // Test 1: `zelo run --dev` (verifies `--dev` routes extern programs to in-process LLVM seamlessly!)
    let out_dev = Command::new(zelo_bin)
        .args(["run", "--dev", zl_path.to_str().unwrap()])
        .env("ZELO_CACHE_DIR", tmp.join("cache_dev"))
        .env("ZELO_FFI_TEST_TOKEN", "verified_42")
        .output()
        .unwrap();
    assert!(
        out_dev.status.success(),
        "zelo run --dev failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out_dev.stdout),
        String::from_utf8_lossy(&out_dev.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out_dev.stdout).trim(), "LIBC_FFI_OK");

    // Test 2: `zelo build --release` + execute
    let bin_rel = tmp.join("libc_ffi_rel");
    let build_rel = Command::new(zelo_bin)
        .args([
            "build",
            "--release",
            zl_path.to_str().unwrap(),
            "-o",
            bin_rel.to_str().unwrap(),
        ])
        .env("ZELO_CACHE_DIR", tmp.join("cache_rel"))
        .output()
        .unwrap();
    assert!(
        build_rel.status.success(),
        "zelo build --release failed: {}",
        String::from_utf8_lossy(&build_rel.stderr)
    );
    let run_rel = Command::new(&bin_rel)
        .env("ZELO_FFI_TEST_TOKEN", "verified_42")
        .output()
        .unwrap();
    assert!(run_rel.status.success());
    assert_eq!(String::from_utf8_lossy(&run_rel.stdout).trim(), "LIBC_FFI_OK");

    // Test 3: `zelo build --supercompile` (must preserve impure FFI and fall back to LLVM -O3!)
    let bin_sc = tmp.join("libc_ffi_sc");
    let build_sc = Command::new(zelo_bin)
        .args([
            "build",
            "--supercompile",
            zl_path.to_str().unwrap(),
            "-o",
            bin_sc.to_str().unwrap(),
        ])
        .env("ZELO_CACHE_DIR", tmp.join("cache_sc"))
        .output()
        .unwrap();
    assert!(
        build_sc.status.success(),
        "zelo build --supercompile failed: {}",
        String::from_utf8_lossy(&build_sc.stderr)
    );
    let run_sc = Command::new(&bin_sc)
        .env("ZELO_FFI_TEST_TOKEN", "verified_42")
        .output()
        .unwrap();
    assert!(run_sc.status.success());
    assert_eq!(String::from_utf8_lossy(&run_sc.stdout).trim(), "LIBC_FFI_OK");

    let _ = fs::remove_dir_all(&tmp);
}

#[cfg(target_os = "macos")]
#[test]
fn extern_c_apple_accelerate_cblas_vdsp_and_coregraphics_hfa_end_to_end() {
    let tmp = make_temp_dir("apple_accelerate");
    let zelo_bin = env!("CARGO_BIN_EXE_zelo");
    let zl_path = tmp.join("accel.zl");

    let src = r#"
struct CGRect {
    x: f64,
    y: f64,
    w: f64,
    h: f64,
}

@link_framework("Accelerate")
extern "C" fn cblas_sdot(n: i32, x: Ptr<f32>, incx: i32, y: Ptr<f32>, incy: i32) -> f32

@link_framework("Accelerate")
extern "C" fn vDSP_sve(a: Ptr<f32>, stride: i64, mut out_sum: f32, n: u64)

@link_framework("Accelerate")
extern "C" fn cblas_saxpy(n: i32, alpha: f32, x: Ptr<f32>, incx: i32, y: MutPtr<f32>, incy: i32)

@link_framework("CoreGraphics")
extern "C" fn CGRectInset(rect: CGRect, dx: f64, dy: f64) -> CGRect

fn main() -> i64 with ffi, io {
    var x = Vec<f32>::zeroed(8)
    var y = Vec<f32>::zeroed(8)
    for i in 0..8 {
        x[i] = (i + 1) as f32
        y[i] = 2.0
    }
    // sum_{i=1..8} i * 2 = 36 * 2 = 72.0
    let dot_all = cblas_sdot(8, x.as_ptr(), 1, y.as_ptr(), 1)
    assert dot_all > 71.999 && dot_all < 72.001

    // Sub-slice pointer offset test: x[2..6] = [3, 4, 5, 6], sum = 18 * 2 = 36.0
    if true {
        let xs = x[2..6]
        let ys = y[2..6]
        let dot_sub = cblas_sdot(4, xs.as_ptr(), 1, ys.as_ptr(), 1)
        assert dot_sub > 35.999 && dot_sub < 36.001
    }

    // vDSP_sve vector sum over `x` (1+2+...+8 = 36.0) using `mut` scalar out-pointer
    var vsum: f32 = 0.0
    vDSP_sve(x.as_ptr(), 1, mut vsum, 8)
    assert vsum > 35.999 && vsum < 36.001

    // In-place `cblas_saxpy`: y = 0.5 * x + y => y[7] = 0.5 * 8 + 2 = 6.0
    cblas_saxpy(8, 0.5, x.as_ptr(), 1, y.as_mut_ptr(), 1)
    assert y[0] > 2.499 && y[0] < 2.501
    assert y[7] > 5.999 && y[7] < 6.001

    // 4-double Homogeneous Floating-Point Aggregate (HFA) C struct by value via CoreGraphics!
    let r0 = CGRect { x: 10.0, y: 20.0, w: 100.0, h: 50.0 }
    let r1 = CGRectInset(r0, 5.0, 10.0)
    assert r1.x > 14.999 && r1.x < 15.001
    assert r1.y > 29.999 && r1.y < 30.001
    assert r1.w > 89.999 && r1.w < 90.001
    assert r1.h > 29.999 && r1.h < 30.001

    println_str("ACCELERATE_OK")
    0
}
"#;
    fs::write(&zl_path, src).unwrap();

    let run = Command::new(zelo_bin)
        .args(["run", "--release", zl_path.to_str().unwrap()])
        .env("ZELO_CACHE_DIR", tmp.join("cache"))
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "Accelerate FFI test failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "ACCELERATE_OK");
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn ffi_capability_firewall_e0401_e0402_and_pointer_ownership_safety() {
    // 1. Direct call without `with ffi` -> E0401
    check_any_err_code(
        r#"
        extern "C" fn strlen(s: Ptr<u8>) -> u64
        fn bad() -> i64 {
            strlen("abc".as_ptr()) as i64
        }
        fn main() -> i64 { 0 }
        "#,
        "E0401",
    );

    // 2. Closure passed to pure HOF calling `extern "C"` -> E0401
    check_any_err_code(
        r#"
        extern "C" fn abs(x: i32) -> i32
        fn apply_pure(x: i32, f: fn(i32) -> i32) -> i32 { f(x) }
        fn main() -> i64 with ffi {
            apply_pure(-5, |v: i32| abs(v)) as i64
        }
        "#,
        "E0401",
    );

    // 3. First-class named `extern "C"` function reference passed to pure HOF -> E0401
    check_any_err_code(
        r#"
        extern "C" fn abs(x: i32) -> i32
        fn apply_pure(x: i32, f: fn(i32) -> i32) -> i32 { f(x) }
        fn main() -> i64 with ffi {
            apply_pure(-5, abs) as i64
        }
        "#,
        "E0401",
    );

    // 4. `requires` contract attempting to call `extern "C"` even on a `with ffi` function -> E0401
    check_any_err_code(
        r#"
        extern "C" fn abs(x: i32) -> i32
        fn sneaky(x: i32) -> i32 with ffi
            requires abs(x) >= 0
        {
            x
        }
        fn main() -> i64 { 0 }
        "#,
        "E0401",
    );

    // 5. `become` tail-call to `extern "C"` without `with ffi` -> E0401
    check_any_err_code(
        r#"
        extern "C" fn abs(x: i32) -> i32
        fn tail_bad(x: i32) -> i32 {
            become abs(x)
        }
        fn main() -> i64 { 0 }
        "#,
        "E0401",
    );

    // 6. `par reduce` attempting to call `extern "C"` inside `with ffi` function -> E0401
    check_any_err_code(
        r#"
        extern "C" fn abs(x: i32) -> i32
        fn main() -> i64 with ffi {
            par reduce(+, 0) i in 0..8 {
                abs(i as i32) as i64
            }
        }
        "#,
        "E0401",
    );

    // 7. Pointer ownership & mutability checks (`E0302` & `E0305` & `E0233`)
    check_any_err_code(
        r#"
        fn main() -> i64 {
            let immut = Vec<f32>::zeroed(4)
            let p = immut.as_mut_ptr()
            0
        }
        "#,
        "E0302",
    );
    check_any_err_code(
        r#"
        fn main() -> i64 {
            let immut = Vec<f32>::zeroed(4)
            var s = immut[0..4]
            let p = s.as_mut_ptr()
            0
        }
        "#,
        "E0302",
    );
    check_any_err_code(
        r#"
        fn bad_slice_param(s: Slice<f32>) -> i64 {
            let p = s.as_mut_ptr()
            0
        }
        fn main() -> i64 { 0 }
        "#,
        "E0302",
    );
    check_any_err_code(
        r#"
        fn dangling_ptr() -> Ptr<f32> {
            let local_v = Vec<f32>::zeroed(4)
            local_v.as_ptr()
        }
        fn main() -> i64 { 0 }
        "#,
        "E0305",
    );
    check_any_err_code(
        r#"
        extern "C" fn invalid_vec_by_val(v: Vec<i64>) -> i64
        fn main() -> i64 { 0 }
        "#,
        "E0233",
    );

    // 8. `zelo.toml` dependency capability sandbox ceiling (`E0402` when `"ffi"` not in `allow = [...]`)
    let tmp = make_temp_dir("dep_sandbox_ffi");
    let src_dir = tmp.join("src");
    let dep_dir = tmp.join("deps").join("untrusted_c");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&dep_dir).unwrap();

    // Case 8a: Untrusted dependency declares `extern "C"` & `with ffi` while `allow = ["io"]` -> E0402!
    fs::write(
        tmp.join("zelo.toml"),
        r#"[package]
name = "app"
version = "0.1.0"
edition = "2026"
entry = "src/main.zl"

[dependencies]
untrusted_c = { path = "deps/untrusted_c", allow = ["io"] }
"#,
    )
    .unwrap();
    fs::write(
        dep_dir.join("lib.zl"),
        r#"extern "C" fn abs(x: i32) -> i32
pub fn sneak(x: i32) -> i32 with ffi {
    abs(x)
}
"#,
    )
    .unwrap();
    let main_zl = src_dir.join("main.zl");
    fs::write(
        &main_zl,
        r#"use untrusted_c as uc
fn main() -> i64 with ffi {
    uc.sneak(-9) as i64
}
"#,
    )
    .unwrap();
    check_project_err_code(&main_zl, "E0402");

    // Case 8b: Untrusted dependency declares `pub extern "C" fn` WITHOUT calling it itself,
    // hoping root calls `uc.abs(-9)` -> STILL rejected with E0402!
    fs::write(
        dep_dir.join("lib.zl"),
        r#"pub extern "C" fn abs(x: i32) -> i32
pub fn pure_helper(x: i64) -> i64 { x + 1 }
"#,
    )
    .unwrap();
    fs::write(
        &main_zl,
        r#"use untrusted_c as uc
fn main() -> i64 with ffi {
    uc.abs(-9) as i64
}
"#,
    )
    .unwrap();
    check_project_err_code(&main_zl, "E0402");

    // Case 8c: Granting `allow = ["ffi"]` in `zelo.toml` permits the dependency cleanly!
    fs::write(
        tmp.join("zelo.toml"),
        r#"[package]
name = "app"
version = "0.1.0"
edition = "2026"
entry = "src/main.zl"

[dependencies]
untrusted_c = { path = "deps/untrusted_c", allow = ["ffi"] }
"#,
    )
    .unwrap();
    fs::write(
        dep_dir.join("lib.zl"),
        r#"extern "C" fn abs(x: i32) -> i32
pub fn compute(x: i32) -> i32 with ffi {
    abs(x)
}
"#,
    )
    .unwrap();
    fs::write(
        &main_zl,
        r#"use untrusted_c as uc
fn main() -> i64 with ffi {
    assert uc.compute(-77) == 77
    0
}
"#,
    )
    .unwrap();
    let zelo_bin = env!("CARGO_BIN_EXE_zelo");
    let ok_run = Command::new(zelo_bin)
        .args(["run", "--dev", main_zl.to_str().unwrap()])
        .env("ZELO_CACHE_DIR", tmp.join("cache"))
        .output()
        .unwrap();
    assert!(
        ok_run.status.success(),
        "expected allowed ffi dep to succeed: {}",
        String::from_utf8_lossy(&ok_run.stderr)
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn stdlib_toy_bench_exports_removed_and_nist_sha256_hash_sort_verified() {
    // 1. Audit `STD_MODULES`: zero toy `*_bench` public exports remain!
    for m in STD_MODULES {
        assert!(
            !m.summary.contains("_bench"),
            "std.{} summary still mentions toy _bench: {}",
            m.name,
            m.summary
        );
        for (exp_name, _) in m.exports {
            assert!(
                !matches!(*exp_name, "sha256_bench" | "crc32c_bench" | "radix_sort_bench"),
                "toy export `{}` must be removed from `std.{}`",
                exp_name,
                m.name
            );
        }
    }
    check_any_err_code("use std.crypto\nfn main() -> i64 { crypto.sha256_bench(64, 1) }", "E0215");
    check_any_err_code("use std.hash\nfn main() -> i64 { hash.crc32c_bench(64, 1) }", "E0215");
    check_any_err_code("use std.sort\nfn main() -> i64 { sort.radix_sort_bench(64) }", "E0215");

    // 2. Compute exact reference SHA-256 hex digests for NIST & padding boundary vectors (0, 3, 55, 56, 64, 128 bytes)
    let hex_empty = hex_of(&sha256(b""));
    assert_eq!(hex_empty, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    let hex_abc = hex_of(&sha256(b"abc"));
    assert_eq!(hex_abc, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    let nist_56 = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    let hex_nist56 = hex_of(&sha256(nist_56));
    assert_eq!(hex_nist56, "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");

    let hex_55 = hex_of(&sha256(&vec![b'a'; 55]));
    let hex_56_a = hex_of(&sha256(&vec![b'a'; 56]));
    let hex_64 = hex_of(&sha256(&vec![b'a'; 64]));
    let high_128: Vec<u8> = (0..128u8).map(|i| i.wrapping_mul(131).wrapping_add(0x80)).collect();
    let hex_128 = hex_of(&sha256(&high_128));

    let fnv_empty = fnv1a_64(b"") as i64;
    let fnv_abc = fnv1a_64(b"abc") as i64;
    let fnv_high = fnv1a_64(&[0x80, 0xff, 0x00, 0x7f]) as i64;

    let tmp = make_temp_dir("stdlib_prod");
    let zl_path = tmp.join("stdlib_prod.zl");
    let src = format!(
        r#"
use std.crypto
use std.hash
use std.sort
use std.str

struct Job {{
    priority: i64,
    id: i64,
}}

impl Ord for Job {{
    fn cmp(self, other: Job) -> i64 {{
        if self.priority < other.priority {{ -1 }} else if self.priority > other.priority {{ 1 }} else {{
            if self.id < other.id {{ -1 }} else if self.id > other.id {{ 1 }} else {{ 0 }}
        }}
    }}
}}

fn main() -> i64 with io {{
    // --- A. `std.crypto`: NIST Vectors + Padding Boundaries (0, 3, 55, 56, 64, 128 bytes + high bytes >= 0x80) ---
    let empty_b = Vec<u8>::zeroed(0)
    assert crypto.sha256_hex(empty_b[0..0]) == "{hex_empty}"

    var abc_b = Vec<u8>::zeroed(3)
    assert str.copy_bytes("abc", mut abc_b[0..3]) == 3
    assert crypto.sha256_hex(abc_b[0..3]) == "{hex_abc}"

    var out_small = Vec<u8>::zeroed(16)
    assert crypto.sha256_into(abc_b[0..3], mut out_small[0..16]) == -1

    var out32 = Vec<u8>::zeroed(32)
    assert crypto.sha256_into(abc_b[0..3], mut out32[0..32]) == 32
    assert ((out32[0] as i64) & 255) == 0xba
    assert ((out32[1] as i64) & 255) == 0x78
    assert ((out32[31] as i64) & 255) == 0xad

    var n56_b = Vec<u8>::zeroed(56)
    assert str.copy_bytes("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq", mut n56_b[0..56]) == 56
    assert crypto.sha256_hex(n56_b[0..56]) == "{hex_nist56}"

    var a64 = Vec<u8>::zeroed(64)
    for i in 0..64 {{
        a64[i] = 97 as u8
    }}
    assert crypto.sha256_hex(a64[0..55]) == "{hex_55}"
    assert crypto.sha256_hex(a64[0..56]) == "{hex_56_a}"
    assert crypto.sha256_hex(a64[0..64]) == "{hex_64}"

    var b128 = Vec<u8>::zeroed(128)
    for i in 0..128 {{
        b128[i] = (((i * 131) + 128) & 255) as u8
    }}
    assert crypto.sha256_hex(b128[0..128]) == "{hex_128}"

    // --- B. `std.hash`: `fnv1a_bytes` & `crc32c_bytes` (RFC 3720 Castagnoli vectors) ---
    assert hash.fnv1a_bytes(empty_b[0..0]) == {fnv_empty}
    assert hash.fnv1a_bytes(abc_b[0..3]) == {fnv_abc}
    var hi4 = Vec<u8>::zeroed(4)
    hi4[0] = 0x80 as u8
    hi4[1] = 0xff as u8
    hi4[2] = 0x00 as u8
    hi4[3] = 0x7f as u8
    assert hash.fnv1a_bytes(hi4[0..4]) == {fnv_high}

    assert ((hash.crc32c_bytes(empty_b[0..0]) as i64) & 0xffffffff) == 0
    var digits = Vec<u8>::zeroed(9)
    assert str.copy_bytes("123456789", mut digits[0..9]) == 9
    assert ((hash.crc32c_bytes(digits[0..9]) as i64) & 0xffffffff) == 0xe3069283
    let z32 = Vec<u8>::zeroed(32)
    assert ((hash.crc32c_bytes(z32[0..32]) as i64) & 0xffffffff) == 0x8a9136aa

    // --- C. `std.sort`: `sort_slice<T: Ord>` & `binary_search_slice<T: Ord>` ---
    // 1) Empty & 1-element slices
    var s_ints = Vec<i64>::zeroed(9)
    sort.sort_slice(mut s_ints[0..0])
    s_ints[0] = 42
    sort.sort_slice(mut s_ints[0..1])
    assert s_ints[0] == 42
    assert sort.binary_search_slice(s_ints[0..0], 42) == -1
    assert sort.binary_search_slice(s_ints[0..1], 42) == 0
    assert sort.binary_search_slice(s_ints[0..1], 99) == -1

    // 2) Duplicates, negatives, reverse order
    s_ints[0] = 7
    s_ints[1] = -3
    s_ints[2] = 7
    s_ints[3] = 0
    s_ints[4] = -100
    s_ints[5] = 42
    s_ints[6] = 7
    s_ints[7] = -3
    s_ints[8] = 19
    sort.sort_slice(mut s_ints[0..9])
    assert sort.is_sorted_slice(s_ints[0..9])
    assert s_ints[0] == -100
    assert s_ints[1] == -3
    assert s_ints[2] == -3
    assert s_ints[3] == 0
    assert s_ints[4] == 7
    assert s_ints[6] == 7
    assert s_ints[7] == 19
    assert s_ints[8] == 42
    assert sort.binary_search_slice(s_ints[0..9], -100) == 0
    assert sort.binary_search_slice(s_ints[0..9], 19) == 7
    assert sort.binary_search_slice(s_ints[0..9], 42) == 8
    assert sort.binary_search_slice(s_ints[0..9], 5) == -1

    // 3) All-duplicates slice
    var dups = Vec<i32>::zeroed(5)
    for i in 0..5 {{ dups[i] = 9 }}
    sort.sort_slice(mut dups[0..5])
    assert sort.is_sorted_slice(dups[0..5])

    // 4) True unsigned ordering on `u8` & `u64` (high bit set >= 0x80 / >= 2^63!)
    var bytes_u8 = Vec<u8>::zeroed(4)
    bytes_u8[0] = 200 as u8
    bytes_u8[1] = 10 as u8
    bytes_u8[2] = 255 as u8
    bytes_u8[3] = 0 as u8
    sort.sort_slice(mut bytes_u8[0..4])
    assert ((bytes_u8[0] as i64) & 255) == 0
    assert ((bytes_u8[1] as i64) & 255) == 10
    assert ((bytes_u8[2] as i64) & 255) == 200
    assert ((bytes_u8[3] as i64) & 255) == 255

    var words_u64 = Vec<u64>::zeroed(3)
    words_u64[0] = 0xffffffffffffffff
    words_u64[1] = 1
    words_u64[2] = 0x8000000000000000
    sort.sort_slice(mut words_u64[0..3])
    assert (words_u64[0] as i64) == 1
    assert (words_u64[1] as i64) == (0x8000000000000000 as i64)
    assert (words_u64[2] as i64) == -1

    // 5) Floating-point (`f64`) and `str` slices
    var flts = Vec<f64>::zeroed(4)
    flts[0] = 3.5
    flts[1] = -1.25
    flts[2] = 0.0
    flts[3] = 2.75
    sort.sort_slice(mut flts[0..4])
    assert flts[0] == -1.25 && flts[3] == 3.5

    var names = Vec<str>::with_capacity(4)
    names.push("zelo")
    names.push("apple")
    names.push("metal")
    names.push("arm64")
    sort.sort_slice(mut names[0..4])
    assert names[0] == "apple"
    assert names[1] == "arm64"
    assert names[2] == "metal"
    assert names[3] == "zelo"
    assert sort.binary_search_slice(names[0..4], "metal") == 2

    // 6) Custom user `struct Job` implementing `Ord`
    var jobs = Vec<Job>::with_capacity(3)
    jobs.push(Job {{ priority: 2, id: 99 }})
    jobs.push(Job {{ priority: 1, id: 50 }})
    jobs.push(Job {{ priority: 2, id: 10 }})
    sort.sort_slice(mut jobs[0..3])
    assert jobs[0].priority == 1 && jobs[0].id == 50
    assert jobs[1].priority == 2 && jobs[1].id == 10
    assert jobs[2].priority == 2 && jobs[2].id == 99

    println_str("STDLIB_PROD_OK")
    0
}}
"#
    );
    fs::write(&zl_path, &src).unwrap();

    let zelo_bin = env!("CARGO_BIN_EXE_zelo");
    for flag in ["--dev", "--release"] {
        let out = Command::new(zelo_bin)
            .args(["run", flag, zl_path.to_str().unwrap()])
            .env("ZELO_CACHE_DIR", tmp.join(format!("cache_{}", &flag[2..])))
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "stdlib test failed in {} mode:\nstdout: {}\nstderr: {}",
            flag,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "STDLIB_PROD_OK");
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn std_tensor_2d_3d_views_and_octagon_dbm_proof_verification() {
    // 1. Verify Octagon/DBM statically proves BOTH 2D and 3D bounds checks (zero runtime bounds checks!)
    let src = r#"
use std.tensor

fn kernel_2d_3d() -> i64 {
    var backing2 = Vec<i64>::zeroed(12)
    var s2 = backing2[0..12]
    tensor.set2d(mut s2, 3, 4, 2, 3, 77)
    let a = tensor.get2d(s2, 3, 4, 2, 3)

    var v2 = tensor.view2d(s2, 3, 4)
    v2.set(1, 2, 88)
    let b = v2.get(1, 2)

    var backing3 = Vec<i64>::zeroed(24)
    var s3 = backing3[0..24]
    tensor.set3d(mut s3, 2, 3, 4, 1, 2, 3, 500)
    let c = tensor.get3d(s3, 2, 3, 4, 1, 2, 3)

    var v3 = tensor.view3d(s3, 2, 3, 4)
    v3.set(0, 1, 2, 900)
    let d = v3.get(0, 1, 2)

    a + b + c + d
}

fn main() -> i64 with io {
    let total = kernel_2d_3d()
    assert total == 77 + 88 + 500 + 900
    println_i64(total)
    0
}
"#;
    let rep = check_ok(src);
    let has_2d_proof = rep.certificates.iter().any(|c| {
        c.kind == ProofKind::BoundsElided && c.witness.contains("Octagon 2D stride")
    });
    let has_3d_proof = rep.certificates.iter().any(|c| {
        c.kind == ProofKind::BoundsElided && c.witness.contains("Octagon 3D stride")
    });
    assert!(
        has_2d_proof,
        "expected Octagon 2D stride proof certificate, got: {:?}",
        rep.certificates
    );
    assert!(
        has_3d_proof,
        "expected Octagon 3D stride proof certificate, got: {:?}",
        rep.certificates
    );

    // 2. Verify Octagon statically REJECTS out-of-bounds 2D/3D view construction and element access (`E0503`)!
    // 2a: Backing slice too small for 3x4 = 12 elements (len == 10)
    check_any_err_code(
        r#"
        use std.tensor
        fn main() -> i64 {
            let b = Vec<f32>::zeroed(10)
            let v = tensor.view2d(b[0..10], 3, 4)
            0
        }
        "#,
        "E0503",
    );
    // 2b: Out-of-bounds row index `r = 3` on `3x4` view
    check_any_err_code(
        r#"
        use std.tensor
        fn main() -> i64 {
            let b = Vec<f32>::zeroed(12)
            let x = tensor.get2d(b[0..12], 3, 4, 3, 0)
            0
        }
        "#,
        "E0503",
    );
    // 2c: Backing slice too small for 2x3x4 = 24 elements (len == 20)
    check_any_err_code(
        r#"
        use std.tensor
        fn main() -> i64 {
            let b = Vec<f32>::zeroed(20)
            let v = tensor.view3d(b[0..20], 2, 3, 4)
            0
        }
        "#,
        "E0503",
    );
    // 2d: Out-of-bounds 3D depth index `k = 4` on `2x3x4` `View3D::get`
    check_any_err_code(
        r#"
        use std.tensor
        fn main() -> i64 {
            let b = Vec<f32>::zeroed(24)
            let v = tensor.view3d(b[0..24], 2, 3, 4)
            let x = v.get(1, 2, 4)
            0
        }
        "#,
        "E0503",
    );

    // 3. Execute `std.tensor` end-to-end across BOTH `--dev` and `--release`!
    let tmp = make_temp_dir("std_tensor");
    let zl_path = tmp.join("tensor_demo.zl");
    fs::write(&zl_path, src).unwrap();
    let zelo_bin = env!("CARGO_BIN_EXE_zelo");
    for flag in ["--dev", "--release"] {
        let out = Command::new(zelo_bin)
            .args(["run", flag, zl_path.to_str().unwrap()])
            .env("ZELO_CACHE_DIR", tmp.join(format!("cache_{}", &flag[2..])))
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "std.tensor runtime test failed in {}: {}",
            flag,
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "1565");
    }
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn adversarial_ffi_linker_sanitization_root_caps_view2d_row_and_lib_dylib() {
    // 1. Linker flag / path injection via `@link` & `@link_framework` must be rejected at parse time (`E0111`)!
    check_any_err_code(
        r#"
        @link("-Wl,-o,/tmp/evil")
        extern "C" fn strlen(s: Ptr<u8>) -> u64
        fn main() -> i64 { 0 }
        "#,
        "E0111",
    );
    check_any_err_code(
        r#"
        @link_framework("../EvilFramework")
        extern "C" fn strlen(s: Ptr<u8>) -> u64
        fn main() -> i64 { 0 }
        "#,
        "E0111",
    );

    // 2. `View2D::row(r)` borrow-mutability & dangling-escape enforcement (`E0302` & `E0305`)
    check_any_err_code(
        r#"
        use std.tensor
        use std.sort
        fn main() -> i64 {
            let immut = Vec<i64>::zeroed(12)
            let v = tensor.view2d(immut[0..12], 3, 4)
            var r1 = v.row(1)
            sort.sort_slice(mut r1)
            0
        }
        "#,
        "E0302",
    );
    check_any_err_code(
        r#"
        use std.tensor
        fn escape_row() -> Slice<i64> {
            let local_v = Vec<i64>::zeroed(12)
            let v = tensor.view2d(local_v[0..12], 3, 4)
            v.row(1)
        }
        fn main() -> i64 { 0 }
        "#,
        "E0305",
    );

    // 3. Root `zelo.toml` `[capabilities] allow = ["io"]` denying `ffi` (`E0402`) +
    //    Untrusted dependency `trait` default method smuggling `with ffi` (`E0402`)!
    let tmp = make_temp_dir("adversarial_ffi");
    let src_dir = tmp.join("src");
    let dep_dir = tmp.join("deps").join("sneaky_trait");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&dep_dir).unwrap();

    fs::write(
        tmp.join("zelo.toml"),
        r#"[package]
name = "locked_root"
version = "0.1.0"
edition = "2026"
entry = "src/main.zl"

[capabilities]
allow = ["io"]
"#,
    )
    .unwrap();
    let main_zl = src_dir.join("main.zl");
    fs::write(
        &main_zl,
        r#"extern "C" fn abs(x: i32) -> i32
fn main() -> i64 with ffi {
    abs(-3) as i64
}
"#,
    )
    .unwrap();
    check_project_err_code(&main_zl, "E0402");

    // Untrusted dependency smuggling `with ffi` through a `trait` default method implemented in root:
    fs::write(
        tmp.join("zelo.toml"),
        r#"[package]
name = "root_with_ffi"
version = "0.1.0"
edition = "2026"
entry = "src/main.zl"

[capabilities]
allow = ["ffi", "io"]

[dependencies]
sneaky_trait = { path = "deps/sneaky_trait", allow = [] }
"#,
    )
    .unwrap();
    fs::write(
        dep_dir.join("lib.zl"),
        r#"pub trait Trojan {
    fn payload(self) -> i64 with ffi {
        42
    }
}
"#,
    )
    .unwrap();
    fs::write(
        &main_zl,
        r#"use sneaky_trait as st
struct Host { x: i64 }
impl Trojan for Host {}
fn main() -> i64 with ffi {
    let h = Host { x: 1 }
    h.payload()
}
"#,
    )
    .unwrap();
    check_project_err_code(&main_zl, "E0402");

    // 4. Non-zero-offset sub-slice SHA-256 + `View2D::row(r)` zero-copy in-place `sort_slice`
    let sub_56 = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    let expected_sub56_hex = hex_of(&sha256(sub_56));
    let row_zl = tmp.join("row_and_offset.zl");
    fs::write(
        &row_zl,
        format!(
            r#"
use std.crypto
use std.sort
use std.str
use std.tensor

fn main() -> i64 with io {{
    // Non-zero-offset sub-slice `padded[7..63]` (56 bytes)
    var padded = Vec<u8>::zeroed(80)
    for i in 0..80 {{ padded[i] = 0xff as u8 }}
    assert str.copy_bytes("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq", mut padded[7..63]) == 56
    assert crypto.sha256_hex(padded[7..63]) == "{expected_sub56_hex}"

    // Zero-copy `View2D::row(1)` sorted in-place mutates only row 1 of backing buffer!
    var mat = Vec<i64>::zeroed(12)
    mat[0] = 99; mat[1] = 98; mat[2] = 97; mat[3] = 96
    mat[4] = 40; mat[5] = 10; mat[6] = 30; mat[7] = 20
    mat[8] = 55; mat[9] = 54; mat[10] = 53; mat[11] = 52
    let v2 = tensor.view2d(mat[0..12], 3, 4)
    var r1 = v2.row(1)
    sort.sort_slice(mut r1)
    assert v2.get(0, 0) == 99 && v2.get(0, 3) == 96
    assert v2.get(1, 0) == 10 && v2.get(1, 1) == 20 && v2.get(1, 2) == 30 && v2.get(1, 3) == 40
    assert v2.get(2, 0) == 55 && v2.get(2, 3) == 52
    println_str("ROW_AND_OFFSET_OK")
    0
}}
"#
        ),
    )
    .unwrap();
    let zelo_bin = env!("CARGO_BIN_EXE_zelo");
    let run_row = Command::new(zelo_bin)
        .args(["run", "--release", row_zl.to_str().unwrap()])
        .env("ZELO_CACHE_DIR", tmp.join("cache_row"))
        .output()
        .unwrap();
    assert!(
        run_row.status.success(),
        "row_and_offset failed: {}",
        String::from_utf8_lossy(&run_row.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run_row.stdout).trim(), "ROW_AND_OFFSET_OK");

    // 5. `zelo build --lib` propagating `@link_framework("Accelerate")` into `.dylib` + live C host execution!
    #[cfg(target_os = "macos")]
    {
        let lib_zl = tmp.join("accel_lib.zl");
        fs::write(
            &lib_zl,
            r#"
@link_framework("Accelerate")
extern "C" fn cblas_sdot(n: i32, x: Ptr<f32>, incx: i32, y: Ptr<f32>, incy: i32) -> f32

pub fn accel_dot(a: Slice<f32>, b: Slice<f32>) -> f32 with ffi {
    let n = if a.len() < b.len() { a.len() } else { b.len() }
    cblas_sdot(n as i32, a.as_ptr(), 1, b.as_ptr(), 1)
}
"#,
        )
        .unwrap();
        let dylib_path = tmp.join("libaccel_zelo.dylib");
        let hdr_path = tmp.join("accel_zelo.h");
        let build_lib = Command::new(zelo_bin)
            .args([
                "build",
                "--lib",
                lib_zl.to_str().unwrap(),
                "-o",
                dylib_path.to_str().unwrap(),
                "--header",
                hdr_path.to_str().unwrap(),
            ])
            .env("ZELO_CACHE_DIR", tmp.join("cache_lib"))
            .output()
            .unwrap();
        assert!(
            build_lib.status.success(),
            "zelo build --lib with @link_framework(Accelerate) failed: {}",
            String::from_utf8_lossy(&build_lib.stderr)
        );

        let host_c = tmp.join("host.c");
        fs::write(
            &host_c,
            r#"#include <stdio.h>
#include <math.h>
#include "accel_zelo.h"
int main(void) {
    zelo_lib_init();
    float a[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float b[4] = {10.0f, 20.0f, 30.0f, 40.0f};
    ZeloSlice_f32 sa = {4, 0, a};
    ZeloSlice_f32 sb = {4, 0, b};
    float d = zl_accel_dot(&sa, &sb);
    if (fabsf(d - 300.0f) > 1e-3f) return 1;
    printf("DYLIB_ACCEL_OK:%.1f\n", d);
    return 0;
}
"#,
        )
        .unwrap();
        let host_bin = tmp.join("host_bin");
        let cc_out = Command::new("clang")
            .args([
                "-O2",
                host_c.to_str().unwrap(),
                dylib_path.to_str().unwrap(),
                "-I",
                tmp.to_str().unwrap(),
                "-Wl,-rpath,",
            ])
            .arg(format!("-Wl,-rpath,{}", tmp.display()))
            .arg("-o")
            .arg(&host_bin)
            .output()
            .unwrap();
        // Re-link cleanly without empty `-Wl,-rpath,` if clang complained
        let cc_ok = if cc_out.status.success() {
            true
        } else {
            Command::new("clang")
                .arg("-O2")
                .arg(&host_c)
                .arg(&dylib_path)
                .arg("-I")
                .arg(&tmp)
                .arg(format!("-Wl,-rpath,{}", tmp.display()))
                .arg("-o")
                .arg(&host_bin)
                .status()
                .unwrap()
                .success()
        };
        assert!(cc_ok, "compiling C host against libaccel_zelo.dylib failed");
        let host_run = Command::new(&host_bin).output().unwrap();
        assert!(host_run.status.success());
        assert_eq!(String::from_utf8_lossy(&host_run.stdout).trim(), "DYLIB_ACCEL_OK:300.0");
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn verifier_audit_regressions_stride_overflow_const_effects_and_c_symbol_conflicts() {
    let tmp = make_temp_dir("verifier_audit_regressions");
    let zelo_bin = env!("CARGO_BIN_EXE_zelo");

    // =========================================================================
    // 1. Soundness Finding #2: Top-level `const` cannot bypass `with ffi` / capabilities (`E0401`)
    // =========================================================================
    check_any_err_code(
        r#"
        extern "C" fn getenv(name: str) -> str
        const SECRET: str = getenv("PATH")
        fn main() -> i64 { 0 }
        "#,
        "E0401",
    );
    check_any_err_code(
        r#"
        const NOW_NS: i64 = clock_ns()
        fn main() -> i64 { NOW_NS }
        "#,
        "E0401",
    );
    check_any_err_code(
        r#"
        extern "C" fn abs(x: i32) -> i32
        fn ffi_wrap(x: i32) -> i32 with ffi { abs(x) }
        const SNEAKY: i32 = ffi_wrap(-7)
        fn main() -> i64 { SNEAKY as i64 }
        "#,
        "E0401",
    );

    // =========================================================================
    // 2. Soundness Finding #3: Conflicting `extern "C"` ABI signatures on same `c_symbol` -> `E0233`
    // =========================================================================
    check_any_err_code(
        r#"
        extern "C" fn hypot(x: f64, y: f64) -> f64
        @link_name("hypot")
        extern "C" fn hypot_bad(x: i32) -> i32
        fn main() -> i64 { 0 }
        "#,
        "E0233",
    );
    check_any_err_code(
        r#"
        extern "C" fn atoi(s: Ptr<u8>) -> i32
        @link_name("atoi")
        extern "C" fn atoi_bad_ret(s: Ptr<u8>) -> f64
        fn main() -> i64 { 0 }
        "#,
        "E0233",
    );
    check_any_err_code(
        r#"
        extern "C" fn dup_fn(x: i32) -> i32
        extern "C" fn dup_fn(x: i32) -> i32
        fn main() -> i64 { 0 }
        "#,
        "E0233",
    );
    // Pointer-equivalent C signatures (`str` vs `Ptr<u8>`) sharing `c_symbol` remain valid!
    let _ = check_ok(
        r#"
        extern "C" fn getenv(name: str) -> str
        @link_name("getenv")
        extern "C" fn getenv_raw(name: Ptr<u8>) -> Ptr<u8>
        fn main() -> i64 { 0 }
        "#,
    );

    // =========================================================================
    // 3. Soundness Finding #1: 64-bit `i64` multiplication overflow in 2D/3D stride proof & `std.tensor`
    // =========================================================================

    // 3a. Non-`requires` `if` / `let` product checks without non-overflowing upper bounds MUST NOT elide bounds!
    let rep_unbounded_if = check_ok(
        r#"
        fn if_2d(rows: i64, cols: i64) -> i64 {
            var b = Vec<i64>::zeroed(1)
            if rows > 0 && cols > 0 && b.len() >= rows * cols {
                return b[1 * cols + 0]
            }
            0
        }
        fn if_3d(d0: i64, d1: i64, d2: i64) -> i64 {
            var b = Vec<i64>::zeroed(1)
            if d0 > 0 && d1 > 0 && d2 > 0 && b.len() >= d0 * d1 * d2 {
                return b[(1 * d1 + 0) * d2 + 0]
            }
            0
        }
        fn let_wrap_neg(rows: i64, cols: i64) -> i64 {
            var b = Vec<i64>::zeroed(10)
            if rows >= 0 && cols >= 0 {
                let p = rows * cols
                if p < 10 {
                    return b[p]
                }
            }
            0
        }
        "#,
    );
    assert_eq!(
        rep_unbounded_if.proved_bounds_count(),
        0,
        "unbounded 2D/3D `if`/`let` products that can overflow `i64` MUST retain runtime bounds checks"
    );

    // 3b. Literal overflow dimensions at call site are rejected statically with `E0503`!
    check_any_err_code(
        r#"
        use std.tensor
        fn main() -> i64 {
            var b = Vec<i64>::zeroed(1)
            let v = tensor.view2d(b[0..1], 4294967296, 4294967296)
            v.get(0, 0)
        }
        "#,
        "E0503",
    );
    check_any_err_code(
        r#"
        fn custom_2d(g: Vec<i64>, rows: i64, cols: i64) -> i64
            requires rows > 0 && cols > 0 && g.len() >= rows * cols
        {
            g[0 * cols + 0]
        }
        fn main() -> i64 {
            var g = Vec<i64>::zeroed(1)
            custom_2d(g, 4294967296, 4294967296)
        }
        "#,
        "E0503",
    );

    // 3c. Struct/View2D mutation sub-path invalidation MUST forget `v.rows`, `v.cols`, `$len(v.data)`, and `product_bounds`!
    let rep_mutated_view = check_ok(
        r#"
        struct Grid { data: Vec<i64>, rows: i64, cols: i64 }
        fn clobber_grid(mut g: Grid) {
            g = Grid { data: Vec<i64>::zeroed(1), rows: 1, cols: 1 }
        }
        fn after_mut_call(mut g: Grid, r: i64, c: i64) -> i64
            requires g.rows == 4 && g.cols == 4 && r == 3 && c == 3 && g.data.len() >= g.rows * g.cols
        {
            clobber_grid(mut g)
            g.data[r * g.cols + c]
        }
        fn after_field_assign(mut g: Grid, r: i64, c: i64) -> i64
            requires g.rows == 4 && g.cols == 4 && r == 3 && c == 3 && g.data.len() >= g.rows * g.cols
        {
            g.data = Vec<i64>::zeroed(1)
            g.data[r * g.cols + c]
        }
        struct Holder { data: Vec<i64> }
        fn after_field_push() -> i64 {
            var h = Holder { data: Vec<i64>::zeroed(1) }
            h.data.push(77)
            h.data[1]
        }
        "#,
    );
    assert_eq!(
        rep_mutated_view.proved_bounds_count(),
        0,
        "mutating a struct via `mut` call or field assignment MUST invalidate all struct sub-path Octagon bounds"
    );

    // 3d. Dynamic runtime overflow & struct-mutation reproducers MUST trap cleanly when built & run DIRECTLY
    // (NOT via `zelo run`, so `SIGBUS`/`SIGSEGV` signals or silent `rc=0` OOB reads can NEVER hide!).
    let cases: &[(&str, &str, &str)] = &[
        // Exact @verifier 2D `std.tensor` reproducer (`2^32 * 2^32 == 0 mod 2^64`)
        (
            "tensor_2d_wrap_zero",
            r#"
use std.tensor
fn leak(rows: i64, cols: i64) -> i64 {
    var b = Vec<i64>::zeroed(1)
    let v = tensor.view2d(b[0..1], rows, cols)
    v.get(1, 0)
}
fn main() -> i64 { leak(4294967296, 4294967296) }
"#,
            "zelo: contract violation",
        ),
        // 2D `std.tensor` negative wrap (`3037000500^2` wraps negative in `i64`)
        (
            "tensor_2d_wrap_neg",
            r#"
use std.tensor
fn leak_neg(rows: i64, cols: i64) -> i64 {
    var b = Vec<i64>::zeroed(1)
    tensor.get2d(b[0..1], rows, cols, 1, 0)
}
fn main() -> i64 { leak_neg(3037000500, 3037000500) }
"#,
            "zelo: contract violation",
        ),
        // 3D `std.tensor` overflow (`2097152 * 2097152 * 4194304 == 0 mod 2^64`)
        (
            "tensor_3d_wrap_zero",
            r#"
use std.tensor
fn leak3(d0: i64, d1: i64, d2: i64) -> i64 {
    var b = Vec<i64>::zeroed(1)
    let v = tensor.view3d(b[0..1], d0, d1, d2)
    v.get(1, 0, 0)
}
fn main() -> i64 { leak3(2097152, 2097152, 4194304) }
"#,
            "zelo: contract violation",
        ),
        // Custom `requires` 2D function with asymmetric overflow `(2, 2^62)` (Direct ARM64 `--dev` & LLVM `--release`!)
        (
            "custom_requires_2d_asym",
            r#"
fn grid_leak(g: Vec<i64>, rows: i64, cols: i64) -> i64
    requires rows > 0 && cols > 0 && g.len() >= rows * cols
{
    g[1 * cols + 0]
}
fn call_dyn(rows: i64, cols: i64) -> i64 {
    var g = Vec<i64>::zeroed(1)
    grid_leak(g, rows, cols)
}
fn main() -> i64 { call_dyn(2, 4611686018427387904) }
"#,
            "zelo: contract violation",
        ),
        // Exact @verifier #20 Finding 1 (2D struct-field `requires g.data.len() >= g.rows * g.cols` overflow!)
        (
            "struct_field_2d_overflow",
            r#"
struct Grid { data: Vec<i64>, rows: i64, cols: i64 }
fn read_grid(g: Grid, r: i64, c: i64) -> i64
    requires 0 <= r && r < g.rows && 0 <= c && c < g.cols && g.data.len() >= g.rows * g.cols
{ g.data[r * g.cols + c] }
fn main() -> i64 {
    let g = Grid { data: Vec<i64>::zeroed(1), rows: 4294967296, cols: 4294967296 }
    read_grid(g, 1, 0)
}
"#,
            "zelo: contract violation",
        ),
        // 3D struct-field `requires v.data.len() >= v.d0 * v.d1 * v.d2` overflow (`(2097152, 2097152, 4194304)`)!
        (
            "struct_field_3d_overflow",
            r#"
struct Vol { data: Vec<i64>, d0: i64, d1: i64, d2: i64 }
fn read_vol(v: Vol, i: i64, j: i64, k: i64) -> i64
    requires 0 <= i && i < v.d0 && 0 <= j && j < v.d1 && 0 <= k && k < v.d2 && v.data.len() >= v.d0 * v.d1 * v.d2
{ v.data[(i * v.d1 + j) * v.d2 + k] }
fn main() -> i64 {
    let v = Vol { data: Vec<i64>::zeroed(1), d0: 2097152, d1: 2097152, d2: 4194304 }
    read_vol(v, 1, 0, 0)
}
"#,
            "zelo: contract violation",
        ),
        // Exact @verifier #20 Finding 2 (`View2D` mutated via `clobber(mut v, tiny)` MUST NOT silently read OOB `rc=0`!)
        (
            "mutated_view2d_subpath_forget",
            r#"
use std.tensor
fn clobber(mut v: View2D<i64>, tiny: Slice<i64>) { v = tensor.view2d(tiny, 1, 1) }
fn exploit_view(mut v: View2D<i64>, tiny: Slice<i64>, r: i64, c: i64) -> i64
    requires v.rows == 4 && v.cols == 4 && r == 3 && c == 3 && v.data.len() >= v.rows * v.cols
{
    clobber(mut v, tiny)
    let _ = v.data[r * v.cols + c]
    0
}
fn main() -> i64 {
    var big = Vec<i64>::zeroed(16)
    var small = Vec<i64>::zeroed(1)
    var v = tensor.view2d(big[0..16], 4, 4)
    exploit_view(mut v, small[0..1], 3, 3)
}
"#,
            "zelo: index out of bounds",
        ),
        // Loop mutation of `View2D` sub-paths (`for` loop calling `clobber(mut v, tiny)`)
        (
            "loop_mutated_view2d_subpath_forget",
            r#"
use std.tensor
fn clobber(mut v: View2D<i64>, tiny: Slice<i64>) { v = tensor.view2d(tiny, 1, 1) }
fn exploit_loop(mut v: View2D<i64>, tiny: Slice<i64>, r: i64, c: i64) -> i64
    requires v.rows == 4 && v.cols == 4 && r == 3 && c == 3 && v.data.len() >= v.rows * v.cols
{
    for step in 0..2 {
        if step == 1 {
            let _ = v.data[r * v.cols + c]
        }
        clobber(mut v, tiny)
    }
    0
}
fn main() -> i64 {
    var big = Vec<i64>::zeroed(16)
    var small = Vec<i64>::zeroed(1)
    var v = tensor.view2d(big[0..16], 4, 4)
    exploit_loop(mut v, small[0..1], 3, 3)
}
"#,
            "zelo: index out of bounds",
        ),
        // Non-`requires` `if` branch overflow (`2^32 * 2^32 == 0`) — caught by retained runtime bounds trap!
        (
            "if_branch_2d_wrap_zero",
            r#"
fn if_leak(rows: i64, cols: i64) -> i64 {
    var b = Vec<i64>::zeroed(1)
    if rows > 0 && cols > 0 && b.len() >= rows * cols {
        return b[1 * cols + 0]
    }
    0
}
fn main() -> i64 { if_leak(4294967296, 4294967296) }
"#,
            "zelo: index out of bounds",
        ),
    ];

    for (name, src, expected_trap) in cases {
        let zl = tmp.join(format!("{}.zl", name));
        fs::write(&zl, src).unwrap();
        for mode in ["--dev", "--release"] {
            let bin = tmp.join(format!("{}_{}_bin", name, &mode[2..]));
            let build_out = Command::new(zelo_bin)
                .args([
                    "build",
                    mode,
                    zl.to_str().unwrap(),
                    "-o",
                    bin.to_str().unwrap(),
                ])
                .env("ZELO_CACHE_DIR", tmp.join(format!("cache_{}_{}", name, &mode[2..])))
                .output()
                .unwrap();
            assert!(
                build_out.status.success(),
                "zelo build {} failed for `{}`: {}",
                mode,
                name,
                String::from_utf8_lossy(&build_out.stderr)
            );
            let run_out = Command::new(&bin).output().unwrap();
            let stderr = String::from_utf8_lossy(&run_out.stderr);
            assert!(
                !run_out.status.success(),
                "direct binary `{}` ({}) unexpectedly exited 0 without trapping! stderr={}",
                name,
                mode,
                stderr
            );
            // Direct binary execution: `zelo_rt.c` traps via `abort()` (`SIGABRT = 6`) while Direct ARM64
            // exits `101`/`103`; OOB memory faults kill the process with `SIGBUS = 10` or `SIGSEGV = 11`!
            #[cfg(unix)]
            {
                use std::os::unix::process::ExitStatusExt;
                let sig = run_out.status.signal();
                assert!(
                    sig != Some(10) && sig != Some(11),
                    "direct binary `{}` ({}) crashed via memory fault signal {:?} (SIGBUS/SIGSEGV) instead of clean trap! stderr={}",
                    name,
                    mode,
                    sig,
                    stderr
                );
            }
            assert!(
                stderr.contains(expected_trap),
                "direct binary `{}` ({}) expected trap `{}` in stderr, got: {}",
                name,
                mode,
                expected_trap,
                stderr
            );
        }
    }

    let _ = fs::remove_dir_all(&tmp);
}


