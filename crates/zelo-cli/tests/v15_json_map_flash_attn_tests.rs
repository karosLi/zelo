use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn zelo_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_zelo"))
}

fn tmp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("zelo_v15_{}_{}", tag, std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create tmp dir");
    dir
}

fn run_zelo_build_exec(dir: &PathBuf, name: &str, src: &str, flags: &[&str]) -> String {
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
    let r = Command::new(&bin).output().expect("run compiled binary");
    assert!(
        r.status.success(),
        "binary {:?} exited {:?}:\nstdout: {}\nstderr: {}",
        bin,
        r.status,
        String::from_utf8_lossy(&r.stdout),
        String::from_utf8_lossy(&r.stderr)
    );
    String::from_utf8_lossy(&r.stdout).trim().to_string()
}

fn run_zelo_build_expect_err(dir: &PathBuf, name: &str, src: &str, expected_code: &str) {
    let zl = dir.join(format!("{}.zl", name));
    let bin = dir.join(name);
    fs::write(&zl, src).expect("write .zl");
    let b = Command::new(zelo_bin())
        .arg("build")
        .arg("--release")
        .arg("--no-cache")
        .arg(&zl)
        .arg("-o")
        .arg(&bin)
        .output()
        .expect("spawn zelo build");
    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&b.stdout),
        String::from_utf8_lossy(&b.stderr)
    );
    assert!(
        !b.status.success() && combined.contains(expected_code),
        "expected build failure containing `{}`:\n{}",
        expected_code,
        combined
    );
}

#[test]
fn v15_json_dom_navigation_unescape_stringify_and_dangling_guard() {
    let dir = tmp_dir("json_dom");

    let src = r#"
use std.json

@link_name("zelo_live_alloc_count")
extern "C" fn live_allocs() -> i64 with ffi

fn build_doc() -> JsonDoc {
    json.parse("{\"user\":{\"name\":\"Ada\\nLovelace\",\"rocket\":\"\\uD83D\\uDE80\",\"id\":42,\"score\":98.5,\"active\":true,\"none\":null},\"items\":[10,{\"k\":\"v\",\"nested\":[true,false]},\"hi\\u0041\"],\"empty_obj\":{},\"empty_arr\":[]}")
}

fn run_checks() {
    let doc = build_doc()
    assert doc.is_valid()
    assert doc.kind() == 2
    assert doc.len() == 4

    let user = doc.get("user")
    assert user.is_obj()
    assert user.get_str("name", "") == "Ada\nLovelace"
    assert user.get_str("rocket", "") == "🚀"
    assert user.get_i64("id", -1) == 42
    assert user.get_f64("score", 0.0) == 98.5
    assert user.get_bool("active", false) == true
    assert user.get("none").is_null()
    assert user.get("missing").get("deep").as_i64_or(777) == 777
    assert user.get("missing").as_str_or("fallback") == "fallback"

    let items = doc.get("items")
    assert items.is_arr() && items.len() == 3
    assert items.at(0).as_i64_or(0) == 10
    assert items.at(1).get_str("k", "") == "v"
    assert items.at(1).get("nested").at(1).as_bool_or(true) == false
    assert items.at(2).as_str_or("") == "hiA"
    assert !items.at(99).is_valid()

    assert doc.get("empty_obj").is_obj() && doc.get("empty_obj").len() == 0
    assert doc.get("empty_arr").is_arr() && doc.get("empty_arr").len() == 0

    // Object key_at / val_at iteration
    assert user.key_at(0) == "name"
    assert user.val_at(2).as_i64_or(0) == 42

    // Stringify round-trip
    let s = doc.get("items").stringify()
    let doc2 = json.parse(s)
    assert doc2.is_valid() && doc2.len() == 3
    assert doc2.at(1).get_str("k", "") == "v"
}

fn main() -> i64 with io, ffi {
    run_checks()
    assert live_allocs() == 0
    println_str("V15_JSON_DOM_OK")
    0
}
"#;
    assert_eq!(
        run_zelo_build_exec(&dir, "json_dom", src, &["--release", "--no-cache"]),
        "V15_JSON_DOM_OK"
    );

    // Dangling borrow rejection (`E0305`): cannot return `json.parse_bytes(local_vec[0..n])`
    let bad_src = r#"
use std.json

fn make_dangling() -> JsonDoc {
    var buf = Vec<u8>::zeroed(2)
    buf[0] = 123 as u8
    buf[1] = 125 as u8
    json.parse_bytes(buf[0..2])
}

fn main() -> i64 {
    let d = make_dangling()
    if d.is_valid() { 0 } else { 1 }
}
"#;
    run_zelo_build_expect_err(&dir, "json_dangling", bad_src, "E0305");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v15_generic_map_hash_eq_raii_and_foreach_iteration() {
    let dir = tmp_dir("generic_map");

    let src = r#"
@link_name("zelo_live_alloc_count")
extern "C" fn live_allocs() -> i64 with ffi

struct Key {
    tag: str,
    id: i64,
}
impl Hash for Key {
    fn hash(self) -> i64 {
        str_hash(self.tag) ^ splitmix64(self.id)
    }
}
impl Eq for Key {
    fn eq(self, other: Key) -> bool {
        self.id == other.id && str_eq(self.tag, other.tag)
    }
}

struct Bag {
    items: Vec<i64>,
}

fn make_vec(a: i64, b: i64) -> Vec<i64> {
    var v = Vec<i64>::with_capacity(4)
    v.push(a)
    v.push(b)
    v
}

fn test_generic_map_and_loops() {
    let m = Map<Key, Vec<i64> >::with_capacity(8)
    assert m.is_empty()

    for i in 0..40 {
        let k = Key { tag: "k", id: i }
        m.insert(k, make_vec(i, i * 10))
    }
    assert m.len() == 40
    assert !m.is_empty()

    // Overwrite existing key (must drop old Vec value cleanly)
    let k5 = Key { tag: "k", id: 5 }
    m.insert(k5, make_vec(555, 666))
    let got5 = m.get_or(k5, make_vec(-1, -1)) // hit: rvalue default must NOT leak
    assert got5.len() == 2 && got5[0] == 555 && got5[1] == 666

    // Miss with lvalue default (must clone so caller variable isn't double-freed!)
    let fallback = make_vec(9, 8)
    let miss = m.get_or(Key { tag: "nope", id: 999 }, fallback)
    assert miss.len() == 2 && miss[0] == 9 && miss[1] == 8
    assert fallback.len() == 2 && fallback[0] == 9

    // get() -> Option<Vec<i64>>
    let opt = m.get(Key { tag: "k", id: 7 })
    match opt {
        Option::Some(v) => { assert v[0] == 7 && v[1] == 70 }
        Option::None => { assert false }
    }

    // for (k, v) in map + continue + break
    var seen_sum: i64 = 0
    var seen_cnt: i64 = 0
    for (k, v) in m {
        if k.id == 0 { continue }
        seen_sum += v[0]
        seen_cnt += 1
        if seen_cnt == 100 { break }
    }
    assert seen_cnt == 39

    // keys() / values()
    let ks = m.keys()
    let vs = m.values()
    assert ks.len() == 40 && vs.len() == 40

    // Remove half and clear
    for i in 0..20 {
        assert m.remove(Key { tag: "k", id: i })
    }
    assert m.len() == 20
    m.clear()
    assert m.is_empty() && m.len() == 0

    // Struct-valued generic map
    let bm = Map<i64, Bag>::new()
    bm.insert(1, Bag { items: make_vec(11, 22) })
    bm.insert(2, Bag { items: make_vec(33, 44) })
    var bag_total: i64 = 0
    for (k, b) in bm {
        bag_total += k
        for x in b.items {
            bag_total += x
        }
    }
    assert bag_total == 113

    // Primitive Map<str, i64> iteration + removal during loop
    let sm = Map<str, i64>::new()
    sm.insert("a", 1)
    sm.insert("b", 2)
    sm.insert("c", 3)
    var ssum: i64 = 0
    for (k, v) in sm {
        ssum += v
        if str_eq(k, "b") {
            assert sm.remove(k)
        }
    }
    assert ssum == 6 && sm.len() == 2 && !sm.contains("b")

    // for x in vec does NOT move vec!
    var nums = make_vec(4, 6)
    nums.push(10)
    var nsum: i64 = 0
    for x in nums {
        if x == 6 { continue }
        nsum += x
    }
    assert nsum == 14
    nums.push(20)
    assert nums.len() == 4
}

fn main() -> i64 with io, ffi {
    test_generic_map_and_loops()
    assert live_allocs() == 0
    println_str("V15_MAP_FOREACH_OK")
    0
}
"#;
    assert_eq!(
        run_zelo_build_exec(&dir, "generic_map", src, &["--release", "--no-cache"]),
        "V15_MAP_FOREACH_OK"
    );

    // Key missing Hash & Eq -> E0230
    let no_trait_src = r#"
struct Unhashable { x: i64 }
fn main() -> i64 {
    let m = Map<Unhashable, i64>::new()
    m.len()
}
"#;
    run_zelo_build_expect_err(&dir, "map_no_trait", no_trait_src, "E0230");

    // Mutating Vec inside `for x in vec` -> E0305
    let mut_in_loop_src = r#"
fn main() -> i64 {
    var v = Vec<i64>::new()
    v.push(1)
    var s: i64 = 0
    for x in v {
        v.push(x)
        s += x
    }
    s
}
"#;
    run_zelo_build_expect_err(&dir, "vec_mut_foreach", mut_in_loop_src, "E0305");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v15_metal4_flash_attention_f32kv_and_f16kv_accuracy_and_bounds_trap() {
    let dir = tmp_dir("flash_attn");

    let src = r#"
fn abs_f32(x: f32) -> f32 {
    if x < 0.0 { -x } else { x }
}

fn check_case(seq_len: i64, kv_len: i64, pos_off: i64, n_heads: i64, n_kv_heads: i64, head_dim: i64, use_f16kv: bool) {
    let d_model = n_heads * head_dim
    let kv_dim = n_kv_heads * head_dim
    let kv_group = n_heads / n_kv_heads
    let scale = 1.0 / sqrt_f32(head_dim as f32)

    var q = Vec<f32>::zeroed(seq_len * d_model)
    var k32 = Vec<f32>::zeroed(kv_len * kv_dim)
    var v32 = Vec<f32>::zeroed(kv_len * kv_dim)
    var k16 = Vec<f16>::zeroed(kv_len * kv_dim)
    var v16 = Vec<f16>::zeroed(kv_len * kv_dim)
    var out = Vec<f16>::zeroed(seq_len * d_model)

    for i in 0..(seq_len * d_model) {
        q[i] = ((((i * 19 + 7) & 63) - 32) as f32) * 0.03125
    }
    for i in 0..(kv_len * kv_dim) {
        let kv = ((((i * 23 + 11) & 63) - 32) as f32) * 0.03125
        let vv = ((((i * 29 + 5) & 63) - 32) as f32) * 0.03125
        k32[i] = kv
        v32[i] = vv
        k16[i] = kv as f16
        v16[i] = vv as f16
    }

    if use_f16kv {
        gpu_flash_attn_f16kv(out, 0, q, 0, k16, v16, 0, seq_len, kv_len, pos_off, n_heads, n_kv_heads, head_dim)
    } else {
        gpu_flash_attn_f32kv(out, 0, q, 0, k32, v32, 0, seq_len, kv_len, pos_off, n_heads, n_kv_heads, head_dim)
    }
    gpu_sync()

    // Verify exact CPU FP32 causal GQA reference on first, mid, and last query positions
    var q_checks = Vec<i64>::new()
    q_checks.push(0)
    if seq_len > 2 { q_checks.push(seq_len / 2) }
    if seq_len > 1 { q_checks.push(seq_len - 1) }

    for qi in 0..q_checks.len() {
        let qp = q_checks[qi]
        let max_k = if pos_off + qp < kv_len - 1 { pos_off + qp } else { kv_len - 1 }
        for h in 0..n_heads {
            let kvh = h / kv_group
            var scores = Vec<f32>::zeroed(max_k + 1)
            var mx: f32 = -1000000.0
            for kp in 0..=max_k {
                var dot: f32 = 0.0
                for d in 0..head_dim {
                    let kv = if use_f16kv { k16[kp * kv_dim + kvh * head_dim + d] as f32 } else { k32[kp * kv_dim + kvh * head_dim + d] }
                    dot += q[qp * d_model + h * head_dim + d] * kv
                }
                let s = dot * scale
                scores[kp] = s
                if s > mx { mx = s }
            }
            var den: f32 = 0.0
            for kp in 0..=max_k {
                let e = exp_f32(scores[kp] - mx)
                scores[kp] = e
                den += e
            }
            for d in 0..head_dim {
                var acc: f32 = 0.0
                for kp in 0..=max_k {
                    let vv = if use_f16kv { v16[kp * kv_dim + kvh * head_dim + d] as f32 } else { v32[kp * kv_dim + kvh * head_dim + d] }
                    acc += (scores[kp] / den) * vv
                }
                let got = out[qp * d_model + h * head_dim + d] as f32
                let tol: f32 = if use_f16kv { 0.005 as f32 } else { 0.002 as f32 }
                assert abs_f32(got - acc) < tol
            }
        }
    }
}

fn main() -> i64 with io {
    // seq_len = 5 exercises max_k < sg_id (idle simdgroups 1..7 on early tokens!)
    check_case(1, 1, 0, 8, 2, 64, false)
    check_case(5, 5, 0, 8, 2, 64, false)
    check_case(19, 19, 0, 8, 2, 64, true)
    check_case(1, 37, 36, 4, 2, 128, false)
    check_case(1, 37, 36, 4, 2, 128, true)
    println_str("V15_FLASH_ATTN_OK")
    0
}
"#;
    assert_eq!(
        run_zelo_build_exec(&dir, "flash_attn", src, &["--release", "--no-cache"]),
        "V15_FLASH_ATTN_OK"
    );

    // Out-of-bounds KV cache trap check
    let trap_src = r#"
fn main() -> i64 {
    var out = Vec<f16>::zeroed(64)
    var q = Vec<f32>::zeroed(64)
    var k = Vec<f32>::zeroed(16)
    var v = Vec<f32>::zeroed(16)
    gpu_flash_attn_f32kv(out, 0, q, 0, k, v, 0, 1, 1, 0, 1, 1, 64)
    gpu_sync()
    0
}
"#;
    let zl = dir.join("flash_trap.zl");
    let bin = dir.join("flash_trap");
    fs::write(&zl, trap_src).unwrap();
    let b = Command::new(zelo_bin())
        .args(["build", "--release", "--no-cache", zl.to_str().unwrap(), "-o", bin.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(b.status.success(), "{}", String::from_utf8_lossy(&b.stderr));
    let r = Command::new(&bin).output().unwrap();
    assert!(!r.status.success(), "expected bounds trap on undersized KV buffer");
    assert!(String::from_utf8_lossy(&r.stderr).contains("gpu_flash_attn_f32kv"));

    let _ = fs::remove_dir_all(&dir);
}
