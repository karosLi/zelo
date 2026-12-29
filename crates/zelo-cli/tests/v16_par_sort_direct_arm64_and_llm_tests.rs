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

fn tmp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("zelo_v16_{}_{}", tag, std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create tmp dir");
    dir
}

#[test]
fn v16_multicore_par_sort_u32_and_i64_edge_cases_and_500k_parity() {
    let dir = tmp_dir("par_sort");
    let src_path = dir.join("par_sort_test.zl");
    let bin_path = dir.join("par_sort_test");
    fs::write(
        &src_path,
        r#"
use std.sort

fn main() -> i64 with io {
    // 1. Edge cases for u32 (empty, singleton, sorted, reverse, duplicates)
    var e32 = Vec<u32>::new()
    sort.sort_u32(mut e32[0..e32.len()])
    sort.par_sort_u32(mut e32[0..e32.len()])

    var s1 = Vec<u32>::new()
    s1.push(42 as u32)
    sort.sort_u32(mut s1[0..s1.len()])
    sort.par_sort_u32(mut s1[0..s1.len()])
    assert s1[0] == (42 as u32)

    // 2. Extremes for i64 (MIN, -1, 0, MAX, duplicates)
    var ext = Vec<i64>::new()
    ext.push(9223372036854775807)
    ext.push(-1)
    ext.push(0)
    ext.push(-9223372036854775807 - 1)
    ext.push(0)
    ext.push(-1)
    ext.push(9223372036854775807)
    sort.par_sort_i64(mut ext[0..ext.len()])
    assert ext[0] == (-9223372036854775807 - 1)
    assert ext[1] == -1
    assert ext[2] == -1
    assert ext[3] == 0
    assert ext[4] == 0
    assert ext[5] == 9223372036854775807
    assert ext[6] == 9223372036854775807

    // 3. Large 500k LCG parity: sort_u32 vs par_sort_u32, sort_i64 vs par_sort_i64
    let n: i64 = 500000
    var a32 = Vec<u32>::zeroed(n)
    var b32 = Vec<u32>::zeroed(n)
    var a64 = Vec<i64>::zeroed(n)
    var b64 = Vec<i64>::zeroed(n)
    var st: i64 = 123456789
    for i in 0..n {
        st = (st * 6364136223846793005 + 1442695040888963407) & 4294967295
        let uv = st as u32
        a32[i] = uv
        b32[i] = uv
        let sv = if (i & 1) == 0 { st } else { -st }
        a64[i] = sv
        b64[i] = sv
    }
    sort.sort_u32(mut a32[0..n])
    sort.par_sort_u32(mut b32[0..n])
    sort.sort_i64(mut a64[0..n])
    sort.par_sort_i64(mut b64[0..n])

    var ck32: u64 = 0
    var ck64: i64 = 0
    for i in 0..n {
        assert a32[i] == b32[i]
        assert a64[i] == b64[i]
        if i > 0 {
            assert a32[i - 1] <= a32[i]
            assert a64[i - 1] <= a64[i]
        }
        ck32 = (ck32 * 31 + (a32[i] as u64)) & 2147483647
        ck64 = (ck64 * 31 + a64[i]) & 2147483647
    }

    // 4. Reverse + skewed duplicates (100k)
    let m: i64 = 100000
    var rev64 = Vec<i64>::zeroed(m)
    var dup32 = Vec<u32>::zeroed(m)
    for i in 0..m {
        rev64[i] = (m - i) * 3 - 50000
        dup32[i] = ((i * 17) & 7) as u32
    }
    sort.par_sort_i64(mut rev64[0..m])
    sort.par_sort_u32(mut dup32[0..m])
    for i in 1..m {
        assert rev64[i - 1] <= rev64[i]
        assert dup32[i - 1] <= dup32[i]
    }
    println_i64((ck32 as i64) ^ ck64)
    0
}
"#,
    )
    .unwrap();

    let b = Command::new(zelo_bin())
        .args([
            "build",
            "--release",
            "--no-cache",
            src_path.to_str().unwrap(),
            "-o",
            bin_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        b.status.success(),
        "build failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&b.stdout),
        String::from_utf8_lossy(&b.stderr)
    );
    let r = Command::new(&bin_path).output().unwrap();
    assert!(
        r.status.success(),
        "run failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&r.stdout),
        String::from_utf8_lossy(&r.stderr)
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v16_direct_arm64_100pct_cpu_examples_and_cli_par_reduce_parity() {
    let root = repo_root();
    let dir = tmp_dir("direct_arm64");

    for rel in [
        "examples/particles_soa.zl",
        "examples/specialize_open.zl",
        "examples/stdlib_showcase.zl",
    ] {
        let ex_path = root.join(rel);
        let out_dev = dir.join(format!("{}_dev", ex_path.file_stem().unwrap().to_str().unwrap()));
        let bd = Command::new(zelo_bin())
            .args([
                "build",
                "--dev",
                "--no-cache",
                ex_path.to_str().unwrap(),
                "-o",
                out_dev.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        let bd_out = String::from_utf8_lossy(&bd.stdout);
        assert!(
            bd.status.success() && bd_out.contains("direct ARM64 Mach-O"),
            "expected direct ARM64 Mach-O for `{}`:\nstdout: {}\nstderr: {}",
            rel,
            bd_out,
            String::from_utf8_lossy(&bd.stderr)
        );
    }

    // CLI args + clock_ns + println_f64 + par for + par reduce parity
    let cli_zl = dir.join("cli_par_arm64.zl");
    let cli_dev = dir.join("cli_par_dev");
    let cli_rel = dir.join("cli_par_rel");
    fs::write(
        &cli_zl,
        r#"
fn main() -> i64 with io, env, clock {
    let ac = arg_count()
    let n = arg_i64(1)
    let tag = arg_str(2)
    let t0 = clock_ns()
    var v = Vec<i64>::zeroed(n)
    par for i in 0..n {
        v[i] = i * 3 + 1
    }
    let s = par reduce(+, 0) i in 0..n {
        v[i]
    }
    let mx = par reduce(max, -1) i in 0..n {
        v[i]
    }
    let t1 = clock_ns()
    assert t1 >= t0
    println_i64(ac)
    println_str(tag)
    println_i64(s)
    println_i64(mx)
    println_f64(1.25)
    0
}
"#,
    )
    .unwrap();

    let bd = Command::new(zelo_bin())
        .args([
            "build",
            "--dev",
            "--no-cache",
            cli_zl.to_str().unwrap(),
            "-o",
            cli_dev.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    let bd_out = String::from_utf8_lossy(&bd.stdout);
    assert!(
        bd.status.success() && bd_out.contains("direct ARM64 Mach-O"),
        "expected direct ARM64 Mach-O for cli_par_arm64.zl:\nstdout: {}\nstderr: {}",
        bd_out,
        String::from_utf8_lossy(&bd.stderr)
    );

    let br = Command::new(zelo_bin())
        .args([
            "build",
            "--release",
            "--no-cache",
            cli_zl.to_str().unwrap(),
            "-o",
            cli_rel.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(br.status.success());

    let rd = Command::new(&cli_dev).args(["200", "hello"]).output().unwrap();
    let rr = Command::new(&cli_rel).args(["200", "hello"]).output().unwrap();
    assert!(rd.status.success() && rr.status.success());
    assert_eq!(
        String::from_utf8_lossy(&rd.stdout),
        String::from_utf8_lossy(&rr.stdout),
        "direct ARM64 vs LLVM release mismatch on CLI + par reduce"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v16_hf_converter_f16_kv_and_gpu_quantized_tied_lm_head_q8_q4() {
    let root = repo_root();
    let dir = tmp_dir("hf_tied_kv16");
    let hf_dir = dir.join("mock_hf");
    fs::create_dir_all(&hf_dir).unwrap();

    let mk = Command::new("python3")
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
    assert!(mk.status.success(), "{}", String::from_utf8_lossy(&mk.stderr));

    let llm_bin = dir.join("zelo_llm");
    let bl = Command::new(zelo_bin())
        .args([
            "build",
            "--release",
            root.join("examples/llm/qwen_metal4.zl").to_str().unwrap(),
            "-o",
            llm_bin.to_str().unwrap(),
        ])
        .current_dir(&root)
        .output()
        .unwrap();
    assert!(bl.status.success(), "{}", String::from_utf8_lossy(&bl.stderr));

    for quant in ["q8_0", "q4_0"] {
        let out_dir = dir.join(format!("conv_{}", quant));
        let cv = Command::new("python3")
            .args([
                root.join("examples/llm/convert_hf.py").to_str().unwrap(),
                "--hf-dir",
                hf_dir.to_str().unwrap(),
                "--out",
                out_dir.to_str().unwrap(),
                "--quant",
                quant,
            ])
            .output()
            .unwrap();
        assert!(cv.status.success(), "{}", String::from_utf8_lossy(&cv.stderr));

        let st_bytes = fs::read(out_dir.join("model.safetensors")).unwrap();
        let hlen = u64::from_le_bytes(st_bytes[0..8].try_into().unwrap()) as usize;
        let hdr_str = std::str::from_utf8(&st_bytes[8..8 + hlen]).unwrap();
        assert!(hdr_str.contains("\"kv_f16\":\"1\""));
        assert!(hdr_str.contains("\"quant_tied_lm_head\":\"1\""));

        let r1 = Command::new(&llm_bin)
            .args([
                out_dir.join("model.safetensors").to_str().unwrap(),
                out_dir.join("tokenizer.txt").to_str().unwrap(),
                "Zelo",
                "6",
            ])
            .output()
            .unwrap();
        let r2 = Command::new(&llm_bin)
            .args([
                out_dir.join("model.safetensors").to_str().unwrap(),
                out_dir.join("tokenizer.txt").to_str().unwrap(),
                "Zelo",
                "6",
            ])
            .output()
            .unwrap();
        assert!(r1.status.success() && r2.status.success());
        let s1 = String::from_utf8_lossy(&r1.stdout);
        let s2 = String::from_utf8_lossy(&r2.stdout);
        let g1 = s1.lines().find_map(|l| l.strip_prefix("gen_ids=")).unwrap();
        let g2 = s2.lines().find_map(|l| l.strip_prefix("gen_ids=")).unwrap();
        assert!(!g1.trim().is_empty() && g1 != "[]");
        assert_eq!(g1, g2, "non-deterministic output on quant={}", quant);
    }

    let _ = fs::remove_dir_all(&dir);
}
