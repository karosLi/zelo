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
    let d = std::env::temp_dir().join(format!("zelo_v19_{}_{}", name, std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = bits & 0x007F_FFFF;
    if exp <= 0 {
        return sign;
    }
    if exp >= 31 {
        return sign | 0x7C00;
    }
    sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
}

fn push_gguf_str(b: &mut Vec<u8>, s: &str) {
    b.extend_from_slice(&(s.len() as u64).to_le_bytes());
    b.extend_from_slice(s.as_bytes());
}

fn push_gguf_kv_str(b: &mut Vec<u8>, k: &str, v: &str) {
    push_gguf_str(b, k);
    b.extend_from_slice(&8u32.to_le_bytes());
    push_gguf_str(b, v);
}

fn push_gguf_kv_u32(b: &mut Vec<u8>, k: &str, v: u32) {
    push_gguf_str(b, k);
    b.extend_from_slice(&4u32.to_le_bytes());
    b.extend_from_slice(&v.to_le_bytes());
}

fn push_gguf_kv_f32(b: &mut Vec<u8>, k: &str, v: f32) {
    push_gguf_str(b, k);
    b.extend_from_slice(&6u32.to_le_bytes());
    b.extend_from_slice(&v.to_le_bytes());
}

fn align32(b: &mut Vec<u8>) {
    while b.len() % 32 != 0 {
        b.push(0);
    }
}

fn make_q4_0_matrix(rows: usize, cols: usize, qval: u8, scale_f32: f32) -> Vec<u8> {
    assert_eq!(cols % 32, 0);
    let d = f32_to_f16_bits(scale_f32).to_le_bytes();
    let byte = (qval & 0x0F) | ((qval & 0x0F) << 4);
    let mut out = Vec::with_capacity(rows * (cols / 32) * 18);
    for _ in 0..(rows * (cols / 32)) {
        out.extend_from_slice(&d);
        out.extend(std::iter::repeat(byte).take(16));
    }
    out
}

fn make_q4_k_matrix(rows: usize, cols: usize, scale_f32: f32) -> Vec<u8> {
    assert_eq!(cols % 256, 0);
    let d = f32_to_f16_bits(scale_f32).to_le_bytes();
    let dmin = f32_to_f16_bits(0.0).to_le_bytes();
    let mut blk = [0u8; 144];
    blk[0..2].copy_from_slice(&d);
    blk[2..4].copy_from_slice(&dmin);
    // scales[0..12]: 6-bit scale=1 for all 8 sub-blocks, min=0
    for j in 0..4 {
        blk[4 + j] = 1;
        blk[4 + 4 + j] = 0;
        blk[4 + 8 + j] = 0x01;
    }
    // qs: small alternating nibbles so outputs remain finite and non-trivial
    for i in 0..128 {
        blk[16 + i] = if i % 2 == 0 { 0x97 } else { 0x79 };
    }
    let mut out = Vec::with_capacity(rows * (cols / 256) * 144);
    for _ in 0..(rows * (cols / 256)) {
        out.extend_from_slice(&blk);
    }
    out
}

fn make_q5_k_matrix(rows: usize, cols: usize, scale_f32: f32) -> Vec<u8> {
    assert_eq!(cols % 256, 0);
    let d = f32_to_f16_bits(scale_f32).to_le_bytes();
    let dmin = f32_to_f16_bits(0.0).to_le_bytes();
    let mut blk = [0u8; 176];
    blk[0..2].copy_from_slice(&d);
    blk[2..4].copy_from_slice(&dmin);
    for j in 0..4 {
        blk[4 + j] = 1;
        blk[4 + 4 + j] = 0;
        blk[4 + 8 + j] = 0x01;
    }
    // qh (16..48) = 0, qs (48..176) = alternating nibbles
    for i in 0..128 {
        blk[48 + i] = if i % 3 == 0 { 0x86 } else { 0x68 };
    }
    let mut out = Vec::with_capacity(rows * (cols / 256) * 176);
    for _ in 0..(rows * (cols / 256)) {
        out.extend_from_slice(&blk);
    }
    out
}

fn make_q6_k_matrix(rows: usize, cols: usize, scale_f32: f32) -> Vec<u8> {
    assert_eq!(cols % 256, 0);
    let d = f32_to_f16_bits(scale_f32).to_le_bytes();
    let mut blk = [0u8; 210];
    // ql: 0..128 (0x21 -> lo=1, hi=2), qh: 128..192 (0x55), scales: 192..208 (1), d: 208..210
    for i in 0..128 {
        blk[i] = 0x21;
    }
    for i in 0..64 {
        blk[128 + i] = 0x00;
    }
    for i in 0..16 {
        blk[192 + i] = 1;
    }
    blk[208..210].copy_from_slice(&d);
    let mut out = Vec::with_capacity(rows * (cols / 256) * 210);
    for _ in 0..(rows * (cols / 256)) {
        out.extend_from_slice(&blk);
    }
    out
}

fn make_f16_matrix(rows: usize, cols: usize, val: f32) -> Vec<u8> {
    let bits = f32_to_f16_bits(val).to_le_bytes();
    let mut out = Vec::with_capacity(rows * cols * 2);
    for _ in 0..(rows * cols) {
        out.extend_from_slice(&bits);
    }
    out
}

#[test]
fn v19_no_alg_opt_parity_cache_isolation_and_push_elision() {
    let dir = temp_dir("alg_opt_and_push");

    // 1. Parity + artifact cache isolation (WITHOUT --no-cache!) across:
    //    --release, --release --no-alg-opt, --release --no-proof-elision
    let churn_src = dir.join("churn.zl");
    fs::write(
        &churn_src,
        r#"fn main() -> i64 with io {
    let n: i64 = 10000
    var total: i64 = 0
    for r in 0..50 {
        var v = Vec<i64>::with_capacity(n)
        for i in 0..n {
            v.push((i * 17 + r) % 997)
        }
        var s: i64 = 0
        for i in 0..v.len() {
            s += v[i]
        }
        total += s
    }
    println_i64(total)
    0
}
"#,
    )
    .unwrap();

    let bin_rel = dir.join("churn_rel");
    let bin_noalg = dir.join("churn_noalg");
    let bin_noelide = dir.join("churn_noelide");

    // Intentionally omit --no-cache to prove cache key isolates --no-alg-opt & --no-proof-elision
    let b1 = Command::new(zelo_bin())
        .args(["build", "--release", churn_src.to_str().unwrap(), "-o", bin_rel.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(b1.status.success(), "{}", String::from_utf8_lossy(&b1.stderr));

    let b2 = Command::new(zelo_bin())
        .args([
            "build",
            "--release",
            "--no-alg-opt",
            churn_src.to_str().unwrap(),
            "-o",
            bin_noalg.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(b2.status.success(), "{}", String::from_utf8_lossy(&b2.stderr));

    let b3 = Command::new(zelo_bin())
        .args([
            "build",
            "--release",
            "--no-proof-elision",
            churn_src.to_str().unwrap(),
            "-o",
            bin_noelide.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(b3.status.success(), "{}", String::from_utf8_lossy(&b3.stderr));

    // Confirm binaries were built distinctly (cache did NOT collapse --release and --no-alg-opt)
    let bytes_rel = fs::read(&bin_rel).unwrap();
    let bytes_noalg = fs::read(&bin_noalg).unwrap();
    let bytes_noelide = fs::read(&bin_noelide).unwrap();
    assert_ne!(
        bytes_rel, bytes_noalg,
        "artifact cache must distinguish --release from --release --no-alg-opt"
    );
    assert_ne!(
        bytes_noalg, bytes_noelide,
        "artifact cache must distinguish --release --no-alg-opt from --release --no-proof-elision"
    );

    let o1 = Command::new(&bin_rel).output().unwrap();
    let o2 = Command::new(&bin_noalg).output().unwrap();
    let o3 = Command::new(&bin_noelide).output().unwrap();
    assert!(o1.status.success() && o2.status.success() && o3.status.success());
    let s1 = String::from_utf8_lossy(&o1.stdout).trim().to_string();
    let s2 = String::from_utf8_lossy(&o2.stdout).trim().to_string();
    let s3 = String::from_utf8_lossy(&o3.stdout).trim().to_string();
    assert_eq!(s1, s2, "checksum mismatch: --release vs --no-alg-opt");
    assert_eq!(s1, s3, "checksum mismatch: --release vs --no-proof-elision");

    // 2. Non-fusable Vec::with_capacity(n) + for i in 0..n { v.push(...) } must elide
    //    both @zelo_vec_realloc_cpu AND post-loop bounds checks via Octagon proved_push_spans.
    let push_src = dir.join("push_elide.zl");
    fs::write(
        &push_src,
        r#"fn main() -> i64 with io {
    let n: i64 = 100
    var v = Vec<i64>::with_capacity(n)
    for i in 0..n {
        v.push((i * 17 + 3) % 997)
    }
    println_i64(v[0] + v[99])
    0
}
"#,
    )
    .unwrap();

    let proofs_out = Command::new(zelo_bin())
        .args(["proofs", "--json", push_src.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(proofs_out.status.success(), "{}", String::from_utf8_lossy(&proofs_out.stderr));
    let proofs_json = String::from_utf8_lossy(&proofs_out.stdout);
    assert!(
        proofs_json.contains("\"proved_bounds\":2,\"total_bounds\":2"),
        "expected proved_bounds 2/2, got: {}",
        proofs_json
    );

    let ir_path = dir.join("push_elide.ll");
    let ir_out = Command::new(zelo_bin())
        .args(["emit-ir", push_src.to_str().unwrap(), "-o", ir_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(ir_out.status.success(), "{}", String::from_utf8_lossy(&ir_out.stderr));
    let ir_text = fs::read_to_string(&ir_path).unwrap();
    assert!(
        !ir_text.contains("call ptr @zelo_vec_realloc_cpu"),
        "Octagon proved_push_spans must elide @zelo_vec_realloc_cpu call in IR"
    );
    assert!(
        !ir_text.contains("vpush_grow"),
        "Octagon proved_push_spans must emit branchless push without vpush_grow block"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v19_synthetic_multi_quant_gguf_v3_end_to_end_qwen_metal4() {
    if !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        return;
    }
    let dir = temp_dir("multi_quant_gguf");
    let gguf_path = dir.join("mixed_kquant.gguf");
    let llm_bin = dir.join("zelo_llm_v19_test");

    // Minimal valid Llama-architecture GGUF v3 model with mixed Q4_K (12), Q5_K (13), Q6_K (14), Q4_0 (2):
    // - d_model = 256 (multiple of 256 for K-quants & 32 for Q4_0)
    // - n_layers = 1, n_heads = 4, n_kv_heads = 2 (head_dim = 64 for FlashAttention fast path)
    // - d_ff = 256, vocab = 8
    // - attn_q: Q4_K (12), attn_k: Q5_K (13), attn_v: Q6_K (14), attn_output: Q4_0 (2)
    // - ffn_gate: Q4_K (12), ffn_up: Q6_K (14), ffn_down: Q5_K (13), output: Q6_K (14)
    let d_model: usize = 256;
    let kv_dim: usize = 128;
    let d_ff: usize = 256;
    let vocab: usize = 8;

    let norm_f32: Vec<u8> = std::iter::repeat(1.0f32.to_le_bytes())
        .take(d_model)
        .flatten()
        .collect();
    let tok_embd = make_f16_matrix(vocab, d_model, 0.05);
    let wq = make_q4_k_matrix(d_model, d_model, 0.02);
    let wk = make_q5_k_matrix(kv_dim, d_model, 0.02);
    let wv = make_q6_k_matrix(kv_dim, d_model, 0.02);
    let wo = make_q4_0_matrix(d_model, d_model, 9, 0.02);
    let wg = make_q4_k_matrix(d_ff, d_model, 0.02);
    let wu = make_q6_k_matrix(d_ff, d_model, 0.02);
    let wd = make_q5_k_matrix(d_model, d_ff, 0.02);
    let wout = make_q6_k_matrix(vocab, d_model, 0.02);

    struct TSpec<'a> {
        name: &'a str,
        dims: Vec<u64>,
        ttype: u32,
        data: &'a [u8],
    }
    let specs = vec![
        TSpec { name: "token_embd.weight", dims: vec![d_model as u64, vocab as u64], ttype: 1, data: &tok_embd },
        TSpec { name: "output_norm.weight", dims: vec![d_model as u64], ttype: 0, data: &norm_f32 },
        TSpec { name: "output.weight", dims: vec![d_model as u64, vocab as u64], ttype: 14, data: &wout },
        TSpec { name: "blk.0.attn_norm.weight", dims: vec![d_model as u64], ttype: 0, data: &norm_f32 },
        TSpec { name: "blk.0.ffn_norm.weight", dims: vec![d_model as u64], ttype: 0, data: &norm_f32 },
        TSpec { name: "blk.0.attn_q.weight", dims: vec![d_model as u64, d_model as u64], ttype: 12, data: &wq },
        TSpec { name: "blk.0.attn_k.weight", dims: vec![d_model as u64, kv_dim as u64], ttype: 13, data: &wk },
        TSpec { name: "blk.0.attn_v.weight", dims: vec![d_model as u64, kv_dim as u64], ttype: 14, data: &wv },
        TSpec { name: "blk.0.attn_output.weight", dims: vec![d_model as u64, d_model as u64], ttype: 2, data: &wo },
        TSpec { name: "blk.0.ffn_gate.weight", dims: vec![d_model as u64, d_ff as u64], ttype: 12, data: &wg },
        TSpec { name: "blk.0.ffn_up.weight", dims: vec![d_model as u64, d_ff as u64], ttype: 14, data: &wu },
        TSpec { name: "blk.0.ffn_down.weight", dims: vec![d_ff as u64, d_model as u64], ttype: 13, data: &wd },
    ];

    let mut offsets = Vec::with_capacity(specs.len());
    let mut cur_off: usize = 0;
    for s in &specs {
        if cur_off % 32 != 0 {
            cur_off += 32 - (cur_off % 32);
        }
        offsets.push(cur_off as u64);
        cur_off += s.data.len();
    }

    let mut buf = Vec::with_capacity(cur_off + 4096);
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
    buf.extend_from_slice(&(specs.len() as u64).to_le_bytes()); // n_tensors
    buf.extend_from_slice(&10u64.to_le_bytes()); // n_kv

    push_gguf_kv_str(&mut buf, "general.architecture", "llama");
    push_gguf_kv_u32(&mut buf, "llama.embedding_length", d_model as u32);
    push_gguf_kv_u32(&mut buf, "llama.block_count", 1);
    push_gguf_kv_u32(&mut buf, "llama.attention.head_count", 4);
    push_gguf_kv_u32(&mut buf, "llama.attention.head_count_kv", 2);
    push_gguf_kv_u32(&mut buf, "llama.feed_forward_length", d_ff as u32);
    push_gguf_kv_f32(&mut buf, "llama.rope.freq_base", 10000.0);
    push_gguf_kv_f32(&mut buf, "llama.attention.layer_norm_rms_epsilon", 1e-5);
    push_gguf_kv_u32(&mut buf, "tokenizer.ggml.bos_token_id", 1);
    // tokenizer.ggml.tokens array of 8 strings
    push_gguf_str(&mut buf, "tokenizer.ggml.tokens");
    buf.extend_from_slice(&9u32.to_le_bytes()); // array
    buf.extend_from_slice(&8u32.to_le_bytes()); // string
    buf.extend_from_slice(&(vocab as u64).to_le_bytes());
    for t in ["<unk>", "<s>", "</s>", "a", "b", "c", "d", "e"] {
        push_gguf_str(&mut buf, t);
    }

    for (s, off) in specs.iter().zip(offsets.iter()) {
        push_gguf_str(&mut buf, s.name);
        buf.extend_from_slice(&(s.dims.len() as u32).to_le_bytes());
        for dim in &s.dims {
            buf.extend_from_slice(&dim.to_le_bytes());
        }
        buf.extend_from_slice(&s.ttype.to_le_bytes());
        buf.extend_from_slice(&off.to_le_bytes());
    }

    align32(&mut buf);
    let data_base = buf.len();
    for (s, off) in specs.iter().zip(offsets.iter()) {
        let target = data_base + (*off as usize);
        while buf.len() < target {
            buf.push(0);
        }
        buf.extend_from_slice(s.data);
    }
    fs::write(&gguf_path, &buf).unwrap();

    let qwen_zl = repo_root().join("examples/llm/qwen_metal4.zl");
    let build = Command::new(zelo_bin())
        .args(["build", "--release", qwen_zl.to_str().unwrap(), "-o", llm_bin.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "qwen_metal4 build failed:\n{}",
        String::from_utf8_lossy(&build.stderr)
    );

    let run = Command::new(&llm_bin)
        .args([gguf_path.to_str().unwrap(), "abcd", "4", "0", "1000", "0"])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        run.status.success(),
        "qwen_metal4 multi-quant GGUF run failed:\nstdout: {}\nstderr: {}",
        stdout,
        stderr
    );
    assert!(stdout.contains("model:"), "missing model summary:\n{}", stdout);
    assert!(stdout.contains("gen_ids=["), "missing gen_ids:\n{}", stdout);
    assert!(stdout.contains("perf: prefill="), "missing perf line:\n{}", stdout);

    let _ = fs::remove_dir_all(&dir);
}
