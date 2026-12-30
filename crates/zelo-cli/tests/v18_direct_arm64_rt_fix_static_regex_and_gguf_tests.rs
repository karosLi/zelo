use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn zelo_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_zelo"))
}

fn temp_dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("zelo_v18_{}_{}", name, std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn v18_pillar1_direct_arm64_sret_and_dynamic_rt_and_extern_c() {
    if !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        return;
    }
    let dir = temp_dir("p1_arm64_rt");
    let src_path = dir.join("p1.zl");
    let data_path = dir.join("sample.txt");
    let bin_path = dir.join("p1_bin");
    fs::write(&data_path, "hello world from direct arm64\n").unwrap();

    let src = format!(
        r#"use std.fs
use std.hash
use std.json
use std.regex
use std.sort

@link("c")
@link_name("strlen")
extern "C" fn c_strlen(s: str) -> i64

struct Pair {{
    a: i64,
    b: i64,
}}

fn make_pair(x: i64, y: i64) -> Pair {{
    Pair {{ a: x, b: y }}
}}

fn make_vec(n: i64) -> Vec<i64> {{
    (0..n).map(|i| i * 2).filter(|v| v % 4 == 0).collect()
}}

fn main() -> i64 with io, fs.Read, ffi {{
    // 1. Internal sret (x8) Struct & Vec returns (including fused .collect())
    let p = make_pair(20, 22)
    let v = make_vec(10)
    var sum_v: i64 = 0
    for i in 0..v.len() {{
        sum_v += v[i]
    }}

    // 2. libzelo_rt.dylib direct dynamic calls (std.fs, std.hash, std.sort, std.json)
    let txt = fs.read_str("{}")
    let bytes = fs.read_bytes("{}")
    let crc = hash.crc32c_bytes(bytes[0..bytes.len()])
    var arr = Vec<i64>::with_capacity(4)
    arr.push(9)
    arr.push(1)
    arr.push(5)
    arr.push(3)
    sort.sort_i64(arr[0..arr.len()])
    let ok_json = json.validate("{{\"k\":123}}")

    // 3. libSystem math + scalar/pointer extern "C" fn
    let m = (sin(0.0) + cos(0.0)) as i64
    let sl = c_strlen("abcdef")

    // 4. Static regex DFA compiled pure (zero runtime regex compile!)
    let rx_ok = regex.is_match("WARN|ERROR", "2026 ERROR boom")
    let rx_pos = regex.find("[0-9]+", "abc123def")

    println_str(f"pair={{p.a + p.b}} sum_v={{sum_v}} txt_len={{txt.len()}} sorted0={{arr[0]}} json={{ok_json}} math={{m}} strlen={{sl}} rx={{rx_ok}}@{{rx_pos}} crc_nz={{crc > 0}}")
    0
}}
"#,
        data_path.display(),
        data_path.display()
    );
    fs::write(&src_path, src).unwrap();

    let build_out = Command::new(zelo_bin())
        .args([
            "build",
            "--dev",
            "--no-cache",
            src_path.to_str().unwrap(),
            "-o",
            bin_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    let build_stdout = String::from_utf8_lossy(&build_out.stdout);
    let build_stderr = String::from_utf8_lossy(&build_out.stderr);
    assert!(
        build_out.status.success(),
        "build failed:\nstdout: {}\nstderr: {}",
        build_stdout,
        build_stderr
    );
    assert!(
        build_stdout.contains("direct ARM64 Mach-O"),
        "expected Direct ARM64 Mach-O (not LLVM fallback), got:\n{}",
        build_stdout
    );

    let run_out = Command::new(&bin_path).output().unwrap();
    let run_stdout = String::from_utf8_lossy(&run_out.stdout);
    let run_stderr = String::from_utf8_lossy(&run_out.stderr);
    assert!(
        run_out.status.success(),
        "binary failed:\nstdout: {}\nstderr: {}",
        run_stdout,
        run_stderr
    );
    assert_eq!(
        run_stdout.trim(),
        "pair=42 sum_v=40 txt_len=30 sorted0=1 json=true math=1 strlen=6 rx=true@3 crc_nz=true"
    );

    // Also verify in-process MAP_JIT execution of the exact same program!
    let jit_out = Command::new(zelo_bin())
        .args(["run", "--jit", src_path.to_str().unwrap()])
        .output()
        .unwrap();
    let jit_stdout = String::from_utf8_lossy(&jit_out.stdout);
    let jit_stderr = String::from_utf8_lossy(&jit_out.stderr);
    assert!(
        jit_out.status.success(),
        "jit failed:\nstdout: {}\nstderr: {}",
        jit_stdout,
        jit_stderr
    );
    assert_eq!(
        jit_stdout.trim(),
        "pair=42 sum_v=40 txt_len=30 sorted0=1 json=true math=1 strlen=6 rx=true@3 crc_nz=true"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v18_pillar4_compile_time_static_regex_dfa_pure_arm64() {
    let dir = temp_dir("p4_static_rx");
    let src_path = dir.join("rx.zl");
    let bin_path = dir.join("rx_bin");
    let src = r#"use std.regex

fn main() -> i64 with io {
    let a = regex.is_match("^WARN|ERROR$", "ERROR")
    let b = regex.is_match("^WARN|ERROR$", "INFO")
    let c = regex.find("[0-9]+", "id=4209 ok")
    let d = regex.count_matches("[a-z]+", "foo 123 bar 45 baz")
    println_str(f"a={a} b={b} c={c} d={d}")
    0
}
"#;
    fs::write(&src_path, src).unwrap();

    // Verify optimizer actually rewrites static regexes into pure HIR DFAs
    let ast = zelo_syntax::load_program_from_file(&src_path).unwrap();
    let mut hir = zelo_syntax::lower_and_monomorphize(&ast).unwrap();
    let stats = zelo_opt::optimize_program_no_closed_form(&mut hir);
    assert!(
        stats.static_regex_dfas >= 3,
        "expected >= 3 static regex DFAs, got {}",
        stats.static_regex_dfas
    );

    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        let build_out = Command::new(zelo_bin())
            .args([
                "build",
                "--dev",
                "--no-cache",
                src_path.to_str().unwrap(),
                "-o",
                bin_path.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        let build_stdout = String::from_utf8_lossy(&build_out.stdout);
        assert!(build_out.status.success(), "{}", build_stdout);
        assert!(
            build_stdout.contains("zero clang/ld/codesign"),
            "pure static regex should have ZERO GOT imports (no libzelo_rt.dylib needed!):\n{}",
            build_stdout
        );
        let run_out = Command::new(&bin_path).output().unwrap();
        assert!(run_out.status.success());
        assert_eq!(
            String::from_utf8_lossy(&run_out.stdout).trim(),
            "a=true b=false c=3 d=3"
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v18_pillar2_octagon_counterexamples_and_zelo_fix_loop() {
    let dir = temp_dir("p2_fix_cex");

    // 1. Octagon DBM counterexample JSON on E0502 (div0)
    let div_path = dir.join("div0.zl");
    fs::write(
        &div_path,
        r#"fn bad_div(x: i64, d: i64) -> i64 requires d == 0 {
    x / d
}
fn main() -> i64 { bad_div(10, 0) }
"#,
    )
    .unwrap();
    let chk = Command::new(zelo_bin())
        .args(["check", "--json", div_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!chk.status.success());
    let chk_err = String::from_utf8_lossy(&chk.stderr);
    assert!(chk_err.contains("\"code\":\"E0502\""), "{}", chk_err);
    assert!(
        chk_err.contains("\"counterexample\":\"d = 0\""),
        "expected concrete DBM counterexample in JSON:\n{}",
        chk_err
    );

    // 2. Transitive multi-hop capability healing with `zelo fix`
    let fix_path = dir.join("unfixed.zl");
    fs::write(
        &fix_path,
        r#"use std.fs

fn leaf(p: str) -> i64 {
    let sz = fs.file_size(p)
    println_i64(sz)
    sz
}

fn mid(p: str) -> i64 {
    leaf(p)
}

fn main() -> i64 {
    let _n = mid("/etc/hosts")
    0
}
"#,
    )
    .unwrap();

    // First check emits E0401 with structured `fix` patch
    let before = Command::new(zelo_bin())
        .args(["check", "--json", fix_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!before.status.success());
    let before_err = String::from_utf8_lossy(&before.stderr);
    assert!(before_err.contains("\"code\":\"E0401\""), "{}", before_err);
    assert!(before_err.contains("\"fix\":{"), "{}", before_err);

    // Dry-run reports fixed without modifying the file
    let dry = Command::new(zelo_bin())
        .args(["fix", "--dry-run", "--json", fix_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(dry.status.success(), "{}", String::from_utf8_lossy(&dry.stdout));
    let dry_out = String::from_utf8_lossy(&dry.stdout);
    assert!(dry_out.contains("\"status\":\"fixed\""), "{}", dry_out);
    assert!(!fs::read_to_string(&fix_path).unwrap().contains("with "));

    // Apply `zelo fix` -> heals leaf, mid, and main across multiple passes!
    let fix = Command::new(zelo_bin())
        .args(["fix", fix_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(fix.status.success(), "{}", String::from_utf8_lossy(&fix.stdout));

    let after = Command::new(zelo_bin())
        .args(["check", fix_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        after.status.success(),
        "expected 0 errors after zelo fix:\n{}",
        String::from_utf8_lossy(&after.stderr)
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v18_pillar3_synthetic_gguf_v3_loader_and_transpose() {
    let dir = temp_dir("p3_gguf");
    let gguf_path = dir.join("tiny.gguf");

    // Build a minimal valid GGUF v3 file with:
    // - KV: general.architecture = "llama", llama.embedding_length = 32
    // - Tensor 0: "norm.weight" [32] F32 (all 1.5)
    // - Tensor 1: "blk.0.attn_q.weight" [32, 32] Q8_0
    // - Tokenizer KV: 2 tokens + 1 merge
    let mut buf: Vec<u8> = Vec::new();
    let push_str = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes()); // v3
    buf.extend_from_slice(&2u64.to_le_bytes()); // n_tensors
    buf.extend_from_slice(&3u64.to_le_bytes()); // n_kv

    // KV 0: general.architecture = "llama"
    push_str(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut buf, "llama");

    // KV 1: llama.embedding_length = 32 (u32)
    push_str(&mut buf, "llama.embedding_length");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&32u32.to_le_bytes());

    // KV 2: tokenizer.ggml.tokens = ["a", "b"]
    push_str(&mut buf, "tokenizer.ggml.tokens");
    buf.extend_from_slice(&9u32.to_le_bytes()); // array
    buf.extend_from_slice(&8u32.to_le_bytes()); // string
    buf.extend_from_slice(&2u64.to_le_bytes()); // count
    push_str(&mut buf, "a");
    push_str(&mut buf, "b");

    // Tensor 0: norm.weight [32] F32 at offset 0
    push_str(&mut buf, "norm.weight");
    buf.extend_from_slice(&1u32.to_le_bytes());
    buf.extend_from_slice(&32u64.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes()); // F32
    buf.extend_from_slice(&0u64.to_le_bytes());

    // Tensor 1: blk.0.attn_q.weight [32, 32] Q8_0 at offset 128
    push_str(&mut buf, "blk.0.attn_q.weight");
    buf.extend_from_slice(&2u32.to_le_bytes());
    buf.extend_from_slice(&32u64.to_le_bytes());
    buf.extend_from_slice(&32u64.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes()); // Q8_0
    buf.extend_from_slice(&128u64.to_le_bytes());

    // Align to 32 bytes
    while buf.len() % 32 != 0 {
        buf.push(0);
    }
    // Data for norm.weight (32 * f32 = 128 B)
    for _ in 0..32 {
        buf.extend_from_slice(&1.5f32.to_le_bytes());
    }
    // Data for blk.0.attn_q.weight (32 rows of 1 Q8_0 block = 32 * 34 = 1088 B)
    // Scale = 1.0 in f16 (0x3c00), qs[k] = row % 64 (so element (out=row, in=k) == row)
    for row in 0..32u8 {
        buf.extend_from_slice(&0x3c00u16.to_le_bytes());
        for _k in 0..32u8 {
            buf.push(row);
        }
    }
    fs::write(&gguf_path, &buf).unwrap();

    let src_path = dir.join("check_gguf.zl");
    let src = format!(
        r#"fn main() -> i64 with io, fs.Read {{
    let g = gguf_open("{}")
    let arch = gguf_meta_str(g, "general.architecture")
    let d = gguf_meta_i64(g, "llama.embedding_length", 0)
    let qm = gguf_quant_mode(g)
    let has_q = gguf_has_tensor(g, "blk.0.attn_q.weight")
    let dim0 = gguf_tensor_dim(g, "blk.0.attn_q.weight", 0)
    var norm = Vec<f32>::zeroed(32)
    let _ln = gguf_load_1d_f32_into(norm, 0, g, "norm.weight")
    var w_f16 = Vec<f16>::zeroed(32 * 32)
    let _lm = gguf_load_mat_f16_into(w_f16, 0, g, "blk.0.attn_q.weight")
    let bpe = gguf_export_bpe_text(g)
    gguf_close(g)
    // After transpose [out, in] -> [in, out]: w_f16[in=0, out=7] must equal 7.0!
    let tval = (w_f16[7] as f32) as i64
    let nval = (norm[0] * 10.0) as i64
    println_str(f"arch={{arch}} d={{d}} qm={{qm}} has={{has_q}} dim0={{dim0}} n10={{nval}} t7={{tval}} bpe_ok={{bpe.len() > 0}}")
    0
}}
"#,
        gguf_path.display()
    );
    fs::write(&src_path, src).unwrap();

    let run = Command::new(zelo_bin())
        .args(["run", "--release", src_path.to_str().unwrap()])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        run.status.success(),
        "gguf test failed:\nstdout: {}\nstderr: {}",
        stdout,
        stderr
    );
    assert_eq!(
        stdout.trim(),
        "arch=llama d=32 qm=8 has=true dim0=32 n10=15 t7=7 bpe_ok=true"
    );
    let _ = fs::remove_dir_all(&dir);
}
