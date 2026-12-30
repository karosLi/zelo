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
    let d = std::env::temp_dir().join(format!("zelo_v20_{}_{}", name, std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn push_gguf_str(b: &mut Vec<u8>, s: &str) {
    b.extend_from_slice(&(s.len() as u64).to_le_bytes());
    b.extend_from_slice(s.as_bytes());
}

fn push_gguf_kv_str_array(b: &mut Vec<u8>, k: &str, vals: &[&str]) {
    push_gguf_str(b, k);
    b.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
    b.extend_from_slice(&8u32.to_le_bytes()); // STRING
    b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for v in vals {
        push_gguf_str(b, v);
    }
}

fn align32(b: &mut Vec<u8>) {
    while b.len() % 32 != 0 {
        b.push(0);
    }
}

#[test]
fn v20_emit_ir_no_alg_opt_selective_loop_vectorize_and_apple_m4() {
    let dir = temp_dir("ir_loop_vec");

    let rem_src = dir.join("push_rem.zl");
    fs::write(
        &rem_src,
        r#"fn main() -> i64 with io {
    let n: i64 = 1000
    var v = Vec<i64>::with_capacity(n)
    for i in 0..n {
        v.push((i * 17 + 3) % 997)
    }
    println_i64(v[0] + v[n - 1])
    0
}
"#,
    )
    .unwrap();

    let rem_ir_path = dir.join("push_rem.ll");
    let rem_out = Command::new(zelo_bin())
        .args([
            "emit-ir",
            "--no-alg-opt",
            rem_src.to_str().unwrap(),
            "-o",
            rem_ir_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        rem_out.status.success(),
        "emit-ir --no-alg-opt failed: {}",
        String::from_utf8_lossy(&rem_out.stderr)
    );
    let rem_ir = fs::read_to_string(&rem_ir_path).unwrap();
    assert!(
        !rem_ir.contains("call ptr @zelo_vec_realloc_cpu"),
        "proved_push_spans should elide @zelo_vec_realloc_cpu under --no-alg-opt"
    );
    assert!(
        !rem_ir.contains("vpush_grow"),
        "proved_push_spans should elide vpush_grow branch under --no-alg-opt"
    );
    assert!(
        rem_ir.contains("llvm.loop.vectorize.enable") && rem_ir.contains("i1 false"),
        "ForRange with proved VecPush containing Rem should disable loop vectorization"
    );
    assert!(
        rem_ir.contains("llvm.loop.unroll.count") && rem_ir.contains("i32 4"),
        "ForRange with proved VecPush containing Rem should set llvm.loop.unroll.count = 4"
    );
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        assert!(
            rem_ir.contains("\"target-cpu\"=\"apple-m4\""),
            "expected apple-m4 target-cpu attribute on macOS arm64"
        );
    }

    // A simple push without Div/Rem must NOT receive llvm.loop.vectorize.enable = false
    let simple_src = dir.join("push_simple.zl");
    fs::write(
        &simple_src,
        r#"fn main() -> i64 with io {
    let n: i64 = 1000
    var v = Vec<i64>::with_capacity(n)
    for i in 0..n {
        v.push(i * 17 + 3)
    }
    println_i64(v[0] + v[n - 1])
    0
}
"#,
    )
    .unwrap();
    let simple_ir_path = dir.join("push_simple.ll");
    let simple_out = Command::new(zelo_bin())
        .args([
            "emit-ir",
            "--no-alg-opt",
            simple_src.to_str().unwrap(),
            "-o",
            simple_ir_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(simple_out.status.success());
    let simple_ir = fs::read_to_string(&simple_ir_path).unwrap();
    assert!(
        !simple_ir.contains("llvm.loop.unroll.count"),
        "ForRange without Div/Rem must NOT set scalar unroll loop metadata"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v20_gguf_load_bpe_into_parity_and_unzeroed_arena() {
    let dir = temp_dir("bpe_parity");
    let gguf_path = dir.join("tiny_bpe.gguf");

    let tokens = [
        "<unk>", "<s>", "</s>", "h", "e", "l", "o", "he", "ll", "hello", " ", "world",
    ];
    let merges = ["h e", "l l", "he ll", "hello  "];

    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes()); // n_tensors
    b.extend_from_slice(&2u64.to_le_bytes()); // n_kv
    push_gguf_kv_str_array(&mut b, "tokenizer.ggml.tokens", &tokens);
    push_gguf_kv_str_array(&mut b, "tokenizer.ggml.merges", &merges);
    align32(&mut b);
    fs::write(&gguf_path, &b).unwrap();

    let src = dir.join("check_bpe.zl");
    let tok_mod = repo_root().join("examples/llm/tokenizer.zl");
    fs::copy(&tok_mod, dir.join("tokenizer.zl")).unwrap();
    fs::write(
        &src,
        format!(
            r#"use ./tokenizer as tok

fn main() -> i64 with io, fs.Read {{
    let h = gguf_open("{gguf}")
    if h < 0 {{ return 1 }}

    var id_a = Vec<str>::with_capacity(1)
    var t2i_a = Map<str, i64>::new()
    var mr_a = Map<i64, i64>::new()
    var mt_a = Map<i64, i64>::new()
    let loaded_a = gguf_load_bpe_into(h, id_a, t2i_a, mr_a, mt_a)

    let bpe_txt = gguf_export_bpe_text(h)
    var id_b = Vec<str>::with_capacity(1)
    var t2i_b = Map<str, i64>::new()
    var mr_b = Map<i64, i64>::new()
    var mt_b = Map<i64, i64>::new()
    tok.tok_load_str(bpe_txt, id_b, t2i_b, mr_b, mt_b)

    if loaded_a != id_b.len() {{
        println_i64(loaded_a)
        println_i64(id_b.len())
        return 2
    }}
    if id_a.len() != id_b.len() {{ return 3 }}
    for i in 0..id_a.len() {{
        if id_a[i] != id_b[i] {{ return 4 }}
        if t2i_a.get_or(id_a[i], -1) != t2i_b.get_or(id_b[i], -1) {{ return 5 }}
    }}
    let k0 = 3 * 1000000 + 4
    let k1 = 5 * 1000000 + 5
    if mr_a.get_or(k0, -1) != mr_b.get_or(k0, -1) {{ return 6 }}
    if mt_a.get_or(k0, -1) != mt_b.get_or(k0, -1) {{ return 7 }}
    if mr_a.get_or(k1, -1) != mr_b.get_or(k1, -1) {{ return 8 }}
    if mt_a.get_or(k1, -1) != mt_b.get_or(k1, -1) {{ return 9 }}

    var arena = Vec<u8>::with_capacity(1)
    let arena_ok = gguf_init_raw_arena_u8(arena, 65536)
    if arena_ok < 0 {{ return 10 }}
    if arena.len() != 65536 {{ return 11 }}

    gguf_close(h)
    println("BPE_PARITY_OK")
    0
}}
"#,
            gguf = gguf_path.to_str().unwrap()
        ),
    )
    .unwrap();

    let bin = dir.join("check_bpe");
    let build = Command::new(zelo_bin())
        .args(["build", "--release", src.to_str().unwrap(), "-o", bin.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "build failed: {}",
        String::from_utf8_lossy(&build.stderr)
    );
    let run = Command::new(&bin).output().unwrap();
    assert!(
        run.status.success(),
        "run exited {:?}: stdout={} stderr={}",
        run.status.code(),
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(String::from_utf8_lossy(&run.stdout).contains("BPE_PARITY_OK"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v20_version_string_is_2_0_0() {
    let out = Command::new(zelo_bin()).arg("--version").output().unwrap();
    assert!(out.status.success());
    let s = String::from_utf8_lossy(&out.stdout);
    assert!(
        s.contains("zelo 2."),
        "expected zelo --version to report zelo 2.x, got: {}",
        s
    );
}
