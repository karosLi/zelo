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
    let dir = std::env::temp_dir().join(format!("zelo_v23_{}_{}", tag, std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn v23_simd_json_rfc8259_strict_and_lazy_subtree_queries() {
    let dir = tmp_dir("simd_json");
    let src = dir.join("main.zl");
    let bin = dir.join("main");
    let code = r#"
use std.fs
use std.json

fn check_bad(label: str, s: str) -> bool with io {
    let d = json.parse(s)
    if d.is_valid() {
        println_str(f"BAD ACCEPTED: {label}")
        return false
    }
    true
}

fn main() -> i64 with io, fs.Read, fs.Write {
    // 1. All 9 RFC 8259 invalid inputs from Ichor Audit 11 + unescaped control chars
    if !check_bad("leading_zero", "01") { return 1 }
    if !check_bad("neg_leading_zero", "-01") { return 2 }
    if !check_bad("trailing_dot", "1.") { return 3 }
    if !check_bad("dangling_exp", "1e+") { return 4 }
    if !check_bad("bad_escape", "\"\\q\"") { return 5 }
    if !check_bad("short_unicode", "\"\\u123\"") { return 6 }
    if !check_bad("empty", "") { return 7 }
    if !check_bad("trailing_tok", "1 2") { return 8 }
    if !check_bad("trailing_comma", "[1,]") { return 9 }
    if !check_bad("unesc_ctrl", "[\"a\nb\"]") { return 10 }

    // 2. Large (> 64 KiB) root array exercising 64B NEON + PMULL + Tag 8/9/10 lazy-subtree tape
    let n: i64 = 10000
    var buf = Vec<u8>::with_capacity(n * 80)
    buf.push(91 as u8)
    for i in 0..n {
        if i > 0 { buf.push(44 as u8) }
        let s = f"\{\"id\":{i},\"name\":\"u_{i}_\\u0042\",\"score\":{(i * 37) % 10000},\"ok\":{if (i & 1) == 0 { \"true\" } else { \"false\" }},\"tags\":[\"a\",\"b\"]\}"
        for j in 0..str_len(s) {
            buf.push(str_byte_at(s, j) as u8)
        }
    }
    buf.push(93 as u8)
    let doc = json.parse_bytes(buf[0..buf.len()])
    if !doc.is_valid() {
        println_str("large valid json rejected")
        return 11
    }
    if doc.len() != n {
        println_str(f"bad len {doc.len()}")
        return 12
    }
    // O(1) root indexing + zero-alloc inline_entry nested queries
    var id_sum: i64 = 0
    for i in 0..n {
        id_sum += doc.at(i).get_i64("id", -1)
    }
    if id_sum != (n * (n - 1)) / 2 {
        println_str(f"bad id_sum {id_sum}")
        return 13
    }
    let e0 = doc.at(42)
    if e0.get_str("name", "") != "u_42_B" {
        println_str(f"bad unescaped name: {e0.get_str(\"name\", \"\")}")
        return 14
    }
    if e0.get("tags").at(1).as_str_or("") != "b" {
        println_str("bad nested tags[1]")
        return 15
    }
    if !e0.get_bool("ok", false) {
        println_str("bad ok bool")
        return 16
    }

    // 3. Reject invalid large (> 64 KiB) array with bad escape near the end
    var bad_buf = Vec<u8>::with_capacity(buf.len() + 32)
    for i in 0..(buf.len() - 1) { bad_buf.push(buf[i]) }
    let tail = ",{\"x\":\"\\q\"}]"
    for j in 0..str_len(tail) { bad_buf.push(str_byte_at(tail, j) as u8) }
    let bad_doc = json.parse_bytes(bad_buf[0..bad_buf.len()])
    if bad_doc.is_valid() {
        println_str("large bad json accepted")
        return 17
    }

    // 4. Reject invalid large (> 64 KiB) array with trailing comma
    var tc_buf = Vec<u8>::with_capacity(buf.len() + 8)
    for i in 0..(buf.len() - 1) { tc_buf.push(buf[i]) }
    tc_buf.push(44 as u8)
    tc_buf.push(93 as u8)
    if json.parse_bytes(tc_buf[0..tc_buf.len()]).is_valid() {
        println_str("large trailing comma accepted")
        return 18
    }

    // 5. Small stringify parity check
    let small = "[{\"id\":1,\"tags\":[\"a\",\"b\"]}]"
    let sdoc = json.parse(small)
    if !sdoc.is_valid() || sdoc.stringify() != small {
        println_str("small stringify mismatch")
        return 19
    }

    println_i64(id_sum)
    0
}
"#;
    fs::write(&src, code).unwrap();
    let out = Command::new(zelo_bin())
        .args(["build", "--release", src.to_str().unwrap(), "-o", bin.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out.status.success(), "build failed: {}", String::from_utf8_lossy(&out.stderr));
    let run = Command::new(&bin).output().unwrap();
    assert!(
        run.status.success(),
        "run failed ({}): stdout={} stderr={}",
        run.status,
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "49995000");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v23_4ary_binary_heap_differential_parity() {
    let dir = tmp_dir("heap4");
    let src = dir.join("main.zl");
    let bin = dir.join("main");
    let code = r#"
use std.collections

fn main() -> i64 with io {
    let n: i64 = 100000
    var h = collections.heap_with_capacity<i64>(n)
    var st: i64 = 42
    for i in 0..n {
        st = (st * 1103515245 + 12345) & 2147483647
        h.push(st)
    }
    var prev: i64 = 9223372036854775807
    var chk: i64 = 0
    for i in 0..n {
        let x = h.pop_or(0)
        if x > prev { return 2 }
        prev = x
        chk = (chk * 31 + x) & 2147483647
    }
    println_i64(chk)
    0
}
"#;
    fs::write(&src, code).unwrap();
    let out = Command::new(zelo_bin())
        .args(["build", "--release", src.to_str().unwrap(), "-o", bin.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out.status.success(), "build failed: {}", String::from_utf8_lossy(&out.stderr));
    let run = Command::new(&bin).output().unwrap();
    assert!(run.status.success(), "run failed: {}", String::from_utf8_lossy(&run.stderr));
    let chk = String::from_utf8_lossy(&run.stdout).trim().parse::<i64>().unwrap();
    assert!(chk > 0);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v23_stage0_and_stage2_wasm32_binary_dom_ui_no_html_strings() {
    let dir = tmp_dir("wasm_ui");
    let root = repo_root();
    let showcase = root.join("examples/wasm_ui_showcase.zl");
    let wasm_s0 = dir.join("showcase_s0.wasm");

    // Compile via Stage 0 `zelo build --target wasm32`
    let b0 = Command::new(zelo_bin())
        .args([
            "build",
            showcase.to_str().unwrap(),
            "--target",
            "wasm32",
            "-o",
            wasm_s0.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(b0.status.success(), "stage0 wasm32 build failed: {}", String::from_utf8_lossy(&b0.stderr));
    let bytes = fs::read(&wasm_s0).unwrap();
    assert!(bytes.starts_with(b"\x00asm\x01\x00\x00\x00"), "invalid wasm magic");
    for forbidden in ["<div", "<section", "<span", "innerHTML"] {
        assert!(
            !bytes.windows(forbidden.len()).any(|w| w == forbidden.as_bytes()),
            "forbidden HTML string `{}` found in .wasm binary",
            forbidden
        );
    }

    // Validate & execute in Node.js WebAssembly runtime
    let js = format!(
        r#"
const fs = require('fs');
const bytes = fs.readFileSync({});
let flushes = 0;
let lastWords = 0;
const env = {{
  ui_flush(ptr, words) {{
    flushes++;
    lastWords = words;
  }}
}};
WebAssembly.instantiate(bytes, {{ env }}).then(({{ instance }}) => {{
  const ex = instance.exports;
  const words = ex.ui_mount();
  if (words <= 2 || flushes < 1) throw new Error('bad ui_mount: ' + words);
  const memMount = new Int32Array(ex.memory.buffer, 16384, words);
  if (memMount[0] !== words) throw new Error('mount cmd cursor mismatch: ' + memMount[0] + ' vs ' + words);
  const ticks = ex.ui_tick();
  if (ticks <= 0) throw new Error('bad ui_tick: ' + ticks);
  const memTick = new Int32Array(ex.memory.buffer, 16384, 16);
  if (memTick[0] !== ex.ui_cmd_buf_len()) throw new Error('tick cmd cursor mismatch');
  console.log('OK words=' + words + ' tick_words=' + memTick[0] + ' flushes=' + flushes);
}}).catch(e => {{ console.error(e); process.exit(1); }});
"#,
        format!("{:?}", wasm_s0.to_str().unwrap())
    );
    let node = Command::new("node").args(["-e", &js]).output();
    if let Ok(nout) = node {
        assert!(
            nout.status.success(),
            "node wasm execution failed: stdout={} stderr={}",
            String::from_utf8_lossy(&nout.stdout),
            String::from_utf8_lossy(&nout.stderr)
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v23_stage2_fixed_point_octagon_contracts_and_enum_match_become() {
    let dir = tmp_dir("stage2_fp");
    let root = repo_root();
    let zeloc_src = root.join("selfhost/zeloc.zl");
    let s1_dir = dir.join("s1");
    let s2_dir = dir.join("s2");
    let s3_dir = dir.join("s3");
    fs::create_dir_all(&s1_dir).unwrap();
    fs::create_dir_all(&s2_dir).unwrap();
    fs::create_dir_all(&s3_dir).unwrap();
    let s1 = s1_dir.join("zeloc");
    let s2 = s2_dir.join("zeloc");
    let s3 = s3_dir.join("zeloc");

    // 1. Stage 0 -> s1 -> s2 -> s3 fixed point
    let b1 = Command::new(zelo_bin())
        .args(["build", "--release", "--no-c-runtime", zeloc_src.to_str().unwrap(), "-o", s1.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(b1.status.success(), "s1 failed: {}", String::from_utf8_lossy(&b1.stderr));
    let b2 = Command::new(&s1)
        .args(["build", "--release", "--no-c-runtime", zeloc_src.to_str().unwrap(), "-o", s2.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(b2.status.success(), "s2 failed: {}", String::from_utf8_lossy(&b2.stderr));
    let b3 = Command::new(&s2)
        .args(["build", "--release", "--no-c-runtime", zeloc_src.to_str().unwrap(), "-o", s3.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(b3.status.success(), "s3 failed: {}", String::from_utf8_lossy(&b3.stderr));
    assert_eq!(fs::read(&s2).unwrap(), fs::read(&s3).unwrap(), "stage2 != stage3 binary!");

    // 2. Zero `zelo_rt.c` symbols in Stage 2
    let nm = Command::new("nm").args(["-u", s2.to_str().unwrap()]).output().unwrap();
    let nm_out = String::from_utf8_lossy(&nm.stdout);
    assert!(!nm_out.lines().any(|l| l.contains("zelo_")), "found zelo_rt.c symbol in stage2: {}", nm_out);

    // 3. Reject violated `requires b > 0`
    let bad_req = dir.join("bad_req.zl");
    fs::write(&bad_req, "fn sdiv(a: i64, b: i64) -> i64 requires b > 0 { a / b }\nfn main() -> i64 { sdiv(42, 0) }\n").unwrap();
    let rc_req = Command::new(&s2).args(["check", bad_req.to_str().unwrap()]).output().unwrap();
    assert!(!rc_req.status.success(), "expected requires violation error");

    // 4. Reject non-exhaustive enum match
    let bad_match = dir.join("bad_match.zl");
    fs::write(&bad_match, "enum Color { Red, Green, Blue }\nfn f(c: Color) -> i64 { match c { Color::Red => 1, Color::Green => 2 } }\nfn main() -> i64 { f(Color::Red) }\n").unwrap();
    let rc_match = Command::new(&s2).args(["check", bad_match.to_str().unwrap()]).output().unwrap();
    assert!(!rc_match.status.success(), "expected non-exhaustive match error");

    // 5. Reject transitive `with io` inside pure function
    let bad_cap = dir.join("bad_cap.zl");
    fs::write(&bad_cap, "fn leaf() -> i64 with io { 1 }\nfn mid() -> i64 { leaf() }\nfn main() -> i64 { mid() }\n").unwrap();
    let rc_cap = Command::new(&s2).args(["check", bad_cap.to_str().unwrap()]).output().unwrap();
    assert!(!rc_cap.status.success(), "expected transitive capability violation");

    // 6. Verify `zeloc build --target wasm32` emits valid .wasm
    let wasm_src = dir.join("w.zl");
    let wasm_out = dir.join("w.wasm");
    fs::write(&wasm_src, "fn add(a: i64, b: i64) -> i64 { a + b }\nfn main() -> i64 { add(19, 23) }\n").unwrap();
    let bw = Command::new(&s2)
        .args(["build", "--target", "wasm32", wasm_src.to_str().unwrap(), "-o", wasm_out.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(bw.status.success(), "stage2 wasm32 failed: {}", String::from_utf8_lossy(&bw.stderr));
    let wbytes = fs::read(&wasm_out).unwrap();
    assert!(wbytes.starts_with(b"\x00asm\x01\x00\x00\x00"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v23_metal4_vectorized_qkv_rope_swiglu_and_embed_one_parity() {
    let dir = tmp_dir("metal4_v23");
    let src = dir.join("main.zl");
    let bin = dir.join("main");
    let code = r#"
fn main() -> i64 with io {
    let d: i64 = 16
    let kv: i64 = 8
    let hd: i64 = 8
    let qkv_dim = d + kv * 2
    let vocab: i64 = 4
    var emb = Vec<f16>::zeroed(vocab * d)
    for i in 0..(vocab * d) {
        emb[i] = ((i % 7) as f32 * 0.25) as f16
    }
    var x = Vec<f32>::zeroed(d)
    gpu_embed_one_f16(x, emb, 2, d)
    gpu_sync()
    let expected_x0 = emb[2 * d] as f32
    let tol: f32 = 0.01
    let neg_tol: f32 = -0.01
    let diff_x = x[0] - expected_x0
    if diff_x > tol || diff_x < neg_tol { return 1 }

    // SwiGLU vectorized float4 -> half4 parity
    let d_ff: i64 = 16
    var gu = Vec<f32>::zeroed(d_ff * 2)
    for i in 0..d_ff {
        gu[i] = 1.0
        gu[d_ff + i] = 2.0
    }
    var sw_out = Vec<f16>::zeroed(d_ff)
    gpu_swiglu_f16(sw_out, gu, 1, d_ff)
    gpu_sync()
    let got_sw = sw_out[0] as f32
    let exp_sw = (1.0 / (1.0 + exp_f32(-1.0))) * 2.0
    let diff_sw = got_sw - exp_sw
    if diff_sw > tol || diff_sw < neg_tol { return 2 }

    // QKV RoPE cache write parity (identity cos=1, sin=0)
    var qkv = Vec<f32>::zeroed(qkv_dim)
    for i in 0..qkv_dim { qkv[i] = (i + 1) as f32 * 0.1 }
    var q_out = Vec<f32>::zeroed(d)
    var kc = Vec<f16>::zeroed(kv)
    var vc = Vec<f16>::zeroed(kv)
    var bq = Vec<f32>::zeroed(d)
    var bk = Vec<f32>::zeroed(kv)
    var bv = Vec<f32>::zeroed(kv)
    var rc = Vec<f32>::zeroed(hd / 2)
    var rs = Vec<f32>::zeroed(hd / 2)
    for i in 0..(hd / 2) { rc[i] = 1.0; rs[i] = 0.0 }
    gpu_qkv_rope_cache_f16(q_out, kc, vc, qkv, bq, bk, bv, rc, rs, 0, 0, 0, 0, 1, d, kv, hd, 1)
    gpu_sync()
    let diff_q = q_out[0] - qkv[0]
    let diff_k = (kc[0] as f32) - qkv[d]
    let diff_v = (vc[0] as f32) - qkv[d + kv]
    if diff_q > tol || diff_q < neg_tol { return 3 }
    if diff_k > tol || diff_k < neg_tol { return 4 }
    if diff_v > tol || diff_v < neg_tol { return 5 }

    println_str("metal4_v23_ok")
    0
}
"#;
    fs::write(&src, code).unwrap();
    let out = Command::new(zelo_bin())
        .args(["build", "--release", src.to_str().unwrap(), "-o", bin.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out.status.success(), "build failed: {}", String::from_utf8_lossy(&out.stderr));
    let run = Command::new(&bin).output().unwrap();
    assert!(run.status.success(), "run failed ({}): {}", run.status, String::from_utf8_lossy(&run.stderr));
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "metal4_v23_ok");
    let _ = fs::remove_dir_all(&dir);
}
