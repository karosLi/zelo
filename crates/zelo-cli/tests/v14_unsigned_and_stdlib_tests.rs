use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn zelo_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_zelo"))
}

fn tmp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("zelo_v14_{}_{}", tag, std::process::id()));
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

#[test]
fn unsigned_semantics_parity_across_all_backends() {
    let dir = tmp_dir("unsigned");

    // 1. Pure u8 + u64 (covered natively by Direct ARM64 --dev, LLVM --release, --no-proof-elision, and --supercompile!)
    let u8_u64_src = r#"
fn main() -> i64 with io {
    let b_hi: u8 = 255 as u8
    let b_mid: u8 = 128 as u8
    let w_hi = b_hi as i64
    let w_mid = b_mid as i64
    let sh_u8 = (b_hi >> (1 as u8)) as i64
    let d_u8 = (b_hi / (2 as u8)) as i64
    let m_u8 = (b_hi % (100 as u8)) as i64
    let cmp_u8 = if b_hi > (127 as u8) && (0 as u8) < b_mid { 1 } else { 0 }

    let big: u64 = 0x8000000000000000 as u64
    let big_shr = (big >> (1 as u64)) as i64
    let big_div = (big / (2 as u64)) as i64
    let big_rem = (big % (10 as u64)) as i64
    let big_cmp = if big > (1 as u64) && (1 as u64) < big { 1 } else { 0 }
    let f_u8 = (b_hi as f64) as i64

    println_i64(w_hi)
    println_i64(w_mid)
    println_i64(sh_u8)
    println_i64(d_u8)
    println_i64(m_u8)
    println_i64(cmp_u8)
    println_i64(big_shr)
    println_i64(big_div)
    println_i64(big_rem)
    println_i64(big_cmp)
    println_i64(f_u8)
    0
}
"#;
    let exp_u8_u64 = "255\n128\n127\n127\n55\n1\n4611686018427387904\n4611686018427387904\n8\n1\n255";
    assert_eq!(run_zelo_build_exec(&dir, "u8u64", u8_u64_src, &["--dev"]), exp_u8_u64);
    assert_eq!(run_zelo_build_exec(&dir, "u8u64", u8_u64_src, &["--release"]), exp_u8_u64);
    assert_eq!(
        run_zelo_build_exec(&dir, "u8u64", u8_u64_src, &["--release", "--no-proof-elision"]),
        exp_u8_u64
    );
    assert_eq!(
        run_zelo_build_exec(&dir, "u8u64", u8_u64_src, &["--supercompile"]),
        exp_u8_u64
    );

    // 2. u32 widening, lshr, udiv, urem, ult/ugt, uitofp (without ANY `& 0xffffffff` workaround!)
    let u32_src = r#"
fn main() -> i64 with io {
    let x: u32 = 2380675165 as u32
    let x_i64 = x as i64
    let all_ones: u32 = 0xffffffff as u32
    let shr = (all_ones >> (8 as u32)) as i64
    let q = (all_ones / (2 as u32)) as i64
    let r = (all_ones % (1000 as u32)) as i64
    let cmp = if x > (1 as u32) && (1 as u32) < all_ones { 1 } else { 0 }
    let as_f = (x as f64) as i64
    println_i64(x_i64)
    println_i64(shr)
    println_i64(q)
    println_i64(r)
    println_i64(cmp)
    println_i64(as_f)
    0
}
"#;
    let exp_u32 = "2380675165\n16777215\n2147483647\n295\n1\n2380675165";
    assert_eq!(run_zelo_build_exec(&dir, "u32", u32_src, &["--dev"]), exp_u32);
    assert_eq!(run_zelo_build_exec(&dir, "u32", u32_src, &["--release"]), exp_u32);
    assert_eq!(
        run_zelo_build_exec(&dir, "u32", u32_src, &["--supercompile"]),
        exp_u32
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v14_stdlib_accelerators_and_swisstable_edge_cases() {
    let dir = tmp_dir("stdlib");
    let src = r#"
use std.hash
use std.crypto
use std.enc
use std.sort
use std.collections
use std.json
use std.str

fn bytes_from_str(s: str) -> Vec<u8> {
    let n = str.len(s)
    var b = Vec<u8>::zeroed(n)
    for i in 0..n {
        b[i] = str.byte_at(s, i) as u8
    }
    b
}

fn str_from_bytes(b: Slice<u8>) -> str {
    var s = ""
    for i in 0..b.len() {
        s = s + str.from_byte(b[i] as i64)
    }
    s
}

fn main() -> i64 with io {
    // 1. Hardware CRC-32C Castagnoli check value ("123456789" -> 0xe3069283 = 3808858755)
    //    No `& 4294967295` mask needed thanks to zext fix!
    let digits = bytes_from_str("123456789")
    let crc = hash.crc32c_bytes(digits[0..digits.len()]) as i64
    assert crc == 3808858755

    let empty = Vec<u8>::new()
    assert (hash.crc32c_bytes(empty[0..0]) as i64) == 0

    // 2. Hardware SHA-256 NIST vectors (empty, "abc")
    assert crypto.sha256_hex(empty[0..0]) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    let abc = bytes_from_str("abc")
    assert crypto.sha256_hex(abc[0..3]) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"

    // 3. NEON Base64 RFC 4648 + odd lengths + strict canonical pad rejection ("AB==")
    for len in 0..131 {
        var raw = Vec<u8>::zeroed(len)
        for i in 0..len {
            raw[i] = ((i * 73 + 19) & 255) as u8
        }
        let encoded = enc.base64_encode(raw[0..len])
        let decoded = enc.base64_decode(encoded[0..encoded.len()])
        assert decoded.len() == len
        for i in 0..len {
            assert (decoded[i] as i64) == (raw[i] as i64)
        }
    }
    let bad_pad = bytes_from_str("AB==")
    assert enc.base64_decode(bad_pad[0..4]).len() == 0
    let bad_len = bytes_from_str("ABC")
    assert enc.base64_decode(bad_len[0..3]).len() == 0
    let bad_chr = bytes_from_str("AB*D")
    assert enc.base64_decode(bad_chr[0..4]).len() == 0
    let hex_s = enc.hex_encode(abc[0..3])
    assert hex_s == "616263"
    let hex_b = enc.hex_decode(hex_s)
    assert hex_b.len() == 3 && (hex_b[0] as i64) == 97 && (hex_b[2] as i64) == 99

    // 4. In-place O(1)-extra-mem American Flag sort_i64 + generic Introsort
    var nums = Vec<i64>::new()
    nums.push(9223372036854775807)
    nums.push(-9223372036854775808)
    nums.push(0)
    nums.push(-1)
    nums.push(1)
    nums.push(-42)
    nums.push(42)
    nums.push(-42)
    for k in 0..200 {
        nums.push(((k * 1103515245 + 12345) & 2147483647) - 1073741824)
    }
    sort.sort_i64(mut nums[0..nums.len()])
    assert nums[0] == -9223372036854775808
    assert nums[nums.len() - 1] == 9223372036854775807
    for i in 1..nums.len() {
        assert nums[i - 1] <= nums[i]
    }
    var organ = Vec<i64>::new()
    for i in 0..100 { organ.push(i) }
    for i in 0..100 { organ.push(99 - i) }
    sort.sort_slice(mut organ[0..organ.len()])
    for i in 1..organ.len() {
        assert organ[i - 1] <= organ[i]
    }

    // 5. Generic 4-ary BinaryHeap<i64> & BinaryHeap<str>
    var h = collections.heap_with_capacity<i64>(16)
    assert h.is_empty()
    assert h.pop_or(-1) == -1
    h.push(5)
    h.push(100)
    h.push(17)
    h.push(100)
    h.push(-3)
    assert h.len() == 5
    assert h.pop_or(-1) == 100
    assert h.pop_or(-1) == 100
    assert h.pop_or(-1) == 17
    assert h.pop_or(-1) == 5
    assert h.pop_or(-1) == -3
    assert h.is_empty()

    var sh = collections.heap_new<str>()
    sh.push("alpha")
    sh.push("zeta")
    sh.push("mid")
    assert sh.pop_or("") == "zeta"
    assert sh.pop_or("") == "mid"
    assert sh.pop_or("") == "alpha"

    // Exhaustive BinaryHeap<i64> boundary test for sizes 1..36 (covers every new_len % 4)
    for sz in 1..36 {
        var bh = collections.heap_with_capacity<i64>(sz)
        var s: i64 = sz * 1337 + 17
        for i in 0..sz {
            s = (s * 1103515245 + 12345) & 2147483647
            bh.push(s % 97)
        }
        var prev: i64 = 9223372036854775807
        for i in 0..sz {
            let v = bh.pop_or(-999)
            assert v <= prev
            prev = v
        }
        assert bh.is_empty()
    }

    // 6. NEON strict RFC 8259 JsonDoc
    let ok_doc = json.parse("[{\"a\":1,\"b\":[true,false,null,\"hi\\u0041\"]},{\"x\":-3.5e+2}]")
    assert ok_doc.is_valid()
    assert ok_doc.len() == 2
    assert !json.parse("01").is_valid()
    assert !json.parse("[1,]").is_valid()
    assert !json.parse("{\"a\":1,}").is_valid()
    assert !json.parse("\"bad\\u123g\"").is_valid()
    assert !json.parse("{\"a\":1} trailing").is_valid()
    assert !json.parse("").is_valid()

    // 7. SwissTable Map<i64, i64> & Map<str, i64> tombstone churn
    let m = Map<i64, i64>::with_capacity(64)
    for round in 0..20 {
        for i in 0..500 {
            let k = round * 1000 + i
            m.insert(k, k * 2 + 1)
        }
        for i in 0..500 {
            let k = round * 1000 + i
            assert m.get_or(k, -1) == k * 2 + 1
            assert m.remove(k)
            assert !m.contains(k)
        }
    }
    assert m.len() == 0

    let sm = Map<str, i64>::new()
    sm.insert("hello", 42)
    sm.insert("world", 99)
    assert sm.get_or("hello", 0) == 42
    assert sm.remove("hello")
    assert !sm.contains("hello")
    assert sm.len() == 1

    println_str("V14_ALL_OK")
    0
}
"#;
    assert_eq!(run_zelo_build_exec(&dir, "stdlib_v14", src, &["--release"]), "V14_ALL_OK");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_v14_large_ips4o_sort_and_swisstable_distribution() {
    let dir = tmp_dir("large_ips4o_map");
    let src = r#"
use std.sort

fn main() -> i64 with io {
    // 1. 100,000 mixed negative & positive 64-bit ints (n > 65536 IPS4o + rem_bits = 64)
    let n: i64 = 100000
    var a = Vec<i64>::with_capacity(n)
    a.push(9223372036854775807)
    a.push(-9223372036854775808)
    var st: i64 = 0x123456789abcdef
    for i in 2..n {
        st = st * 6364136223846793005 + 1442695040888963407
        a.push(st)
    }
    sort.sort_i64(mut a[0..n])
    assert a[0] == -9223372036854775808
    assert a[n - 1] == 9223372036854775807
    for i in 1..n {
        assert a[i - 1] <= a[i]
    }
    // Already-sorted early exit
    sort.sort_i64(mut a[0..n])
    assert a[0] == -9223372036854775808
    assert a[n - 1] == 9223372036854775807

    // 2. 100,000 narrow-range ints (0..3, hits rem_bits <= 8 with n > 65536)
    var narrow = Vec<i64>::with_capacity(n)
    for i in 0..n {
        narrow.push((i * 7 + 3) & 3)
    }
    sort.sort_i64(mut narrow[0..n])
    assert narrow[0] == 0
    assert narrow[n - 1] == 3
    for i in 1..n {
        assert narrow[i - 1] <= narrow[i]
    }

    // 3. SwissTable Map<i64, i64> with 50,000 insert + lookup + delete
    let m_n: i64 = 50000
    let m = Map<i64, i64>::with_capacity(m_n)
    for i in 0..m_n {
        let k = (i * 2654435761) & 2147483647
        m.insert(k, i * 5 + 11)
    }
    assert m.len() == m_n
    for i in 0..m_n {
        let k = (i * 2654435761) & 2147483647
        assert m.get_or(k, -1) == i * 5 + 11
    }
    for i in 0..25000 {
        let k = (i * 2654435761) & 2147483647
        assert m.remove(k)
        assert !m.contains(k)
    }
    assert m.len() == 25000
    for i in 25000..m_n {
        let k = (i * 2654435761) & 2147483647
        assert m.get_or(k, -1) == i * 5 + 11
    }

    println_str("LARGE_IPS4O_MAP_OK")
    0
}
"#;
    assert_eq!(run_zelo_build_exec(&dir, "large_ips4o_map", src, &["--release"]), "LARGE_IPS4O_MAP_OK");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_v14_octagon_shift_map_inline_and_crc32c_tails() {
    let dir = tmp_dir("opt4_verify");

    // 1. Verify BinaryHeap<i64> gets Octagon shift bounds-check elision on --release
    let heap_src = r#"
use std.collections

fn main() -> i64 with io {
    var h = collections.heap_with_capacity<i64>(128)
    var st: i64 = 42
    for i in 0..128 {
        st = (st * 1103515245 + 12345) & 2147483647
        h.push(st)
    }
    var prev: i64 = 9223372036854775807
    for i in 0..128 {
        let v = h.pop_or(-1)
        assert v <= prev
        prev = v
    }
    println_str("HEAP_OK")
    0
}
"#;
    let heap_zl = dir.join("heap_elide.zl");
    let heap_bin = dir.join("heap_elide_bin");
    fs::write(&heap_zl, heap_src).expect("write heap zl");
    let hb = Command::new(zelo_bin())
        .args(["build", "--release"])
        .arg(&heap_zl)
        .arg("-o")
        .arg(&heap_bin)
        .output()
        .expect("build heap");
    let hb_out = format!(
        "{}\n{}",
        String::from_utf8_lossy(&hb.stdout),
        String::from_utf8_lossy(&hb.stderr)
    );
    assert!(hb.status.success(), "heap build failed:\n{}", hb_out);
    assert!(
        hb_out.contains("elided ") && !hb_out.contains("elided 0 bounds"),
        "expected Octagon shift bounds elision on BinaryHeap, got:\n{}",
        hb_out
    );
    let hr = Command::new(&heap_bin).output().expect("run heap bin");
    assert_eq!(String::from_utf8_lossy(&hr.stdout).trim(), "HEAP_OK");

    // 2. Verify emit-ir contains cross-language `available_externally @zelo_map_get_or_i64`
    let map_src = r#"
fn main() -> i64 with io {
    let m = Map<i64, i64>::with_capacity(16)
    m.insert(7, 42)
    println_i64(m.get_or(7, 0))
    0
}
"#;
    let map_zl = dir.join("map_inline.zl");
    fs::write(&map_zl, map_src).expect("write map zl");
    let mi = Command::new(zelo_bin())
        .args(["emit-ir"])
        .arg(&map_zl)
        .output()
        .expect("emit-ir map");
    assert!(mi.status.success(), "emit-ir failed: {}", String::from_utf8_lossy(&mi.stderr));
    let ir = String::from_utf8_lossy(&mi.stdout);
    assert!(
        ir.contains("define available_externally i64 @zelo_map_get_or_i64"),
        "expected available_externally ZeloMap IR in emit-ir output"
    );

    // 3. Verify hybrid NEON PMULL + CRC32CX across exact & odd block boundaries (4095, 4096, 4097, 8193)
    let crc_src = r#"
use std.hash

fn check_len(n: i64) -> i64 {
    var b = Vec<u8>::zeroed(n)
    for i in 0..n {
        b[i] = ((i * 37 + 11) & 255) as u8
    }
    hash.crc32c_bytes(b[0..n]) as i64
}

fn main() -> i64 with io {
    let c0 = check_len(4095)
    let c1 = check_len(4096)
    let c2 = check_len(4097)
    let c3 = check_len(8193)
    println_i64(c0)
    println_i64(c1)
    println_i64(c2)
    println_i64(c3)
    0
}
"#;
    let out = run_zelo_build_exec(&dir, "crc_tails", crc_src, &["--release"]);
    let got: Vec<u32> = out.lines().map(|l| l.trim().parse().expect("u32")).collect();
    assert_eq!(got.len(), 4);
    for (idx, &n) in [4095usize, 4096, 4097, 8193].iter().enumerate() {
        let mut crc: u32 = 0xffff_ffff;
        for i in 0..n {
            crc ^= ((i * 37 + 11) & 255) as u32;
            for _ in 0..8 {
                crc = if (crc & 1) != 0 {
                    (crc >> 1) ^ 0x82f6_3b78
                } else {
                    crc >> 1
                };
            }
        }
        let expected = crc ^ 0xffff_ffff;
        assert_eq!(got[idx], expected, "CRC32C mismatch for len={}", n);
    }

    let _ = fs::remove_dir_all(&dir);
}
