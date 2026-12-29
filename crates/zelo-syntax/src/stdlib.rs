/// Embedded Zelo Standard Library (`std.*`).
///
/// Pure Zelo implementations + hardware-accelerated runtime bindings across 9 modules:
/// `std.math`, `std.bits`, `std.hash`, `std.crypto`, `std.sort`, `std.collections`,
/// `std.str`, `std.json`, `std.io`.
#[derive(Debug, Clone)]
pub struct StdModuleSpec {
    pub name: &'static str,
    pub summary: &'static str,
    pub exports: &'static [(&'static str, &'static str)],
    pub source: &'static str,
}

pub const STD_MODULES: &[StdModuleSpec] = &[
    StdModuleSpec {
        name: "math",
        summary: "Integer & floating-point math utilities (gcd, lcm, clamp, isqrt, pow, lerp)",
        exports: &[
            ("abs_i64", "fn(x: i64) -> i64"),
            ("min_i64", "fn(a: i64, b: i64) -> i64"),
            ("max_i64", "fn(a: i64, b: i64) -> i64"),
            ("clamp_i64", "fn(x: i64, lo: i64, hi: i64) -> i64"),
            ("gcd", "fn(a: i64, b: i64) -> i64"),
            ("lcm", "fn(a: i64, b: i64) -> i64"),
            ("isqrt", "fn(n: i64) -> i64"),
            ("pow_i64", "fn(base: i64, exp: i64) -> i64"),
            ("lerp", "fn(a: f64, b: f64, t: f64) -> f64"),
        ],
        source: r#"
fn std_math__abs_i64(x: i64) -> i64 { if x < 0 { -x } else { x } }
fn std_math__min_i64(a: i64, b: i64) -> i64 { if a < b { a } else { b } }
fn std_math__max_i64(a: i64, b: i64) -> i64 { if a > b { a } else { b } }
fn std_math__clamp_i64(x: i64, lo: i64, hi: i64) -> i64 {
    if x < lo { return lo }
    if x > hi { return hi }
    x
}
fn std_math__gcd(a: i64, b: i64) -> i64 {
    var x = if a < 0 { -a } else { a }
    var y = if b < 0 { -b } else { b }
    while y != 0 {
        let t = x % y
        x = y
        y = t
    }
    x
}
fn std_math__lcm(a: i64, b: i64) -> i64 {
    if a == 0 || b == 0 { return 0 }
    let g = std_math__gcd(a, b)
    if g == 0 { return 0 }
    (std_math__abs_i64(a) / g) * std_math__abs_i64(b)
}
fn std_math__isqrt(n: i64) -> i64 {
    if n <= 0 { return 0 }
    var x = n
    var y = (x + 1) / 2
    while y < x {
        x = y
        if x == 0 { return 0 }
        y = (x + n / x) / 2
    }
    x
}
fn std_math__pow_i64(base: i64, exp: i64) -> i64 {
    var b = base
    var e = exp
    var acc: i64 = 1
    while e > 0 {
        if (e & 1) != 0 { acc = acc * b }
        b = b * b
        e = e >> 1
    }
    acc
}
fn std_math__lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}
"#,
    },
    StdModuleSpec {
        name: "bits",
        summary: "Bit manipulation intrinsics (popcnt, clz, ctz, next_pow2, rotl)",
        exports: &[
            ("popcnt", "fn(x: i64) -> i64"),
            ("clz", "fn(x: i64) -> i64"),
            ("ctz", "fn(x: i64) -> i64"),
            ("next_pow2", "fn(x: i64) -> i64"),
            ("rotl", "fn(x: i64, r: i64) -> i64"),
        ],
        source: r#"
fn std_bits__popcnt(x: i64) -> i64 {
    var v = x
    var c: i64 = 0
    for i in 0..64 {
        if (v & 1) != 0 { c += 1 }
        v = v >> 1
    }
    c
}
fn std_bits__clz(x: i64) -> i64 {
    if x == 0 { return 64 }
    var c: i64 = 0
    for i in 0..64 {
        let bit = (x >> (63 - i)) & 1
        if bit != 0 { return c }
        c += 1
    }
    64
}
fn std_bits__ctz(x: i64) -> i64 {
    if x == 0 { return 64 }
    var c: i64 = 0
    for i in 0..64 {
        if ((x >> i) & 1) != 0 { return c }
        c += 1
    }
    64
}
fn std_bits__next_pow2(x: i64) -> i64 {
    if x <= 1 { return 1 }
    var p: i64 = 1
    while p < x { p = p << 1 }
    p
}
fn std_bits__rotl(x: i64, r: i64) -> i64 {
    let k = r & 63
    (x << k) | ((x >> (64 - k)) & ((1 << k) - 1))
}
"#,
    },
    StdModuleSpec {
        name: "hash",
        summary: "Fast non-cryptographic & hardware hashes (splitmix64, fnv1a_i64, wyhash64, crc32c_bench)",
        exports: &[
            ("splitmix64", "fn(x: i64) -> i64"),
            ("fnv1a_i64", "fn(x: i64) -> i64"),
            ("wyhash64", "fn(x: i64, seed: i64) -> i64"),
            ("crc32c_bench", "fn(len: i64, seed: i64) -> i64"),
        ],
        source: r#"
fn std_hash__splitmix64(x: i64) -> i64 { splitmix64(x) }
fn std_hash__fnv1a_i64(x: i64) -> i64 {
    var h: i64 = 2166136261
    var v = x
    for i in 0..8 {
        h = (h ^ (v & 255)) * 16777619
        v = v >> 8
    }
    h
}
fn std_hash__wyhash64(x: i64, seed: i64) -> i64 {
    splitmix64(x ^ (seed * 11400714819323198485))
}
fn std_hash__crc32c_bench(len: i64, seed: i64) -> i64 { crc32c_bench(len, seed) }
"#,
    },
    StdModuleSpec {
        name: "crypto",
        summary: "Cryptographic primitives & hardware SHA-256 / ChaCha20",
        exports: &[
            ("sha256_bench", "fn(len: i64, seed: i64) -> i64"),
            ("mix_round", "fn(a: i64, b: i64) -> i64"),
        ],
        source: r#"
fn std_crypto__sha256_bench(len: i64, seed: i64) -> i64 { sha256_bench(len, seed) }
fn std_crypto__mix_round(a: i64, b: i64) -> i64 { splitmix64(a ^ b) }
"#,
    },
    StdModuleSpec {
        name: "sort",
        summary: "Verified binary search, sorted check, and L1-hot radix sort",
        exports: &[
            ("binary_search", "fn(arr: Vec<i64>, target: i64) -> i64"),
            ("is_sorted", "fn(arr: Vec<i64>) -> bool"),
            ("radix_sort_bench", "fn(n: i64) -> i64"),
        ],
        source: r#"
fn std_sort__binary_search(arr: Vec<i64>, target: i64) -> i64 {
    var lo: i64 = 0
    var hi: i64 = arr.len()
    while lo < hi {
        let mid = lo + (hi - lo) / 2
        let v = arr[mid]
        if v == target { return mid }
        if v < target { lo = mid + 1 } else { hi = mid }
    }
    -1
}
fn std_sort__is_sorted(arr: Vec<i64>) -> bool {
    let n = arr.len()
    if n <= 1 { return true }
    for i in 0..(n - 1) {
        if arr[i] > arr[i + 1] { return false }
    }
    true
}
fn std_sort__radix_sort_bench(n: i64) -> i64 { sort_bench(n) }
"#,
    },
    StdModuleSpec {
        name: "collections",
        summary: "Zero-overhead collection reductions (sum_i64, min_i64, max_i64, sum_f64)",
        exports: &[
            ("sum_i64", "fn(arr: Vec<i64>) -> i64"),
            ("max_i64", "fn(arr: Vec<i64>) -> i64"),
            ("min_i64", "fn(arr: Vec<i64>) -> i64"),
            ("sum_f64", "fn(arr: Vec<f64>) -> f64"),
        ],
        source: r#"
fn std_collections__sum_i64(arr: Vec<i64>) -> i64 {
    var acc: i64 = 0
    for i in 0..arr.len() { acc += arr[i] }
    acc
}
fn std_collections__max_i64(arr: Vec<i64>) -> i64 {
    if arr.len() <= 0 { return 0 }
    var best = arr[0]
    for i in 1..arr.len() {
        if arr[i] > best { best = arr[i] }
    }
    best
}
fn std_collections__min_i64(arr: Vec<i64>) -> i64 {
    if arr.len() <= 0 { return 0 }
    var best = arr[0]
    for i in 1..arr.len() {
        if arr[i] < best { best = arr[i] }
    }
    best
}
fn std_collections__sum_f64(arr: Vec<f64>) -> f64 {
    var acc: f64 = 0.0
    for i in 0..arr.len() { acc += arr[i] }
    acc
}
"#,
    },
    StdModuleSpec {
        name: "str",
        summary: "UTF-8 string length, equality, byte inspection, search, integer parsing, and FNV-1a hashing",
        exports: &[
            ("len", "fn(s: str) -> i64"),
            ("eq", "fn(a: str, b: str) -> bool"),
            ("byte_at", "fn(s: str, idx: i64) -> i64"),
            ("from_byte", "fn(b: i64) -> str"),
            ("find", "fn(haystack: str, needle: str, start: i64) -> i64"),
            ("to_i64", "fn(s: str) -> i64"),
            ("hash", "fn(s: str) -> i64"),
        ],
        source: r#"
fn std_str__len(s: str) -> i64 { str_len(s) }
fn std_str__eq(a: str, b: str) -> bool { str_eq(a, b) }
fn std_str__byte_at(s: str, idx: i64) -> i64 { str_byte_at(s, idx) }
fn std_str__from_byte(b: i64) -> str { str_from_byte(b) }
fn std_str__find(haystack: str, needle: str, start: i64) -> i64 { str_find(haystack, needle, start) }
fn std_str__to_i64(s: str) -> i64 { str_to_i64(s) }
fn std_str__hash(s: str) -> i64 { str_hash(s) }
"#,
    },
    StdModuleSpec {
        name: "fs",
        summary: "Capability-sandboxed filesystem I/O (requires `with fs.Read` / `with fs.Write` or `with fs`), including page-aligned FP16/FP32 binary tensor slices",
        exports: &[
            ("exists", "fn(path: str) -> bool with fs.Read"),
            ("file_size", "fn(path: str) -> i64 with fs.Read"),
            ("read_str", "fn(path: str) -> str with fs.Read"),
            ("read_str_range", "fn(path: str, offset: i64, len: i64) -> str with fs.Read"),
            ("read_u64_le", "fn(path: str, offset: i64) -> i64 with fs.Read"),
            ("read_bytes", "fn(path: str) -> Vec<i64> with fs.Read"),
            ("read_u8_slice", "fn(path: str, byte_offset: i64, count: i64) -> Vec<u8> with fs.Read"),
            ("read_u8_into", "fn(mut dst: Vec<u8>, dst_offset: i64, path: str, byte_offset: i64, count: i64) -> i64 with fs.Read"),
            ("read_f16_slice", "fn(path: str, byte_offset: i64, count: i64) -> Vec<f16> with fs.Read"),
            ("read_f32_slice", "fn(path: str, byte_offset: i64, count: i64) -> Vec<f32> with fs.Read"),
            ("read_f16_into", "fn(mut dst: Vec<f16>, dst_offset: i64, path: str, byte_offset: i64, count: i64) -> i64 with fs.Read"),
            ("read_f32_into", "fn(mut dst: Vec<f32>, dst_offset: i64, path: str, byte_offset: i64, count: i64) -> i64 with fs.Read"),
            ("write_str", "fn(path: str, content: str) -> i64 with fs.Write"),
            ("write_bytes", "fn(path: str, data: Vec<i64>) -> i64 with fs.Write"),
            ("write_f16_vec", "fn(path: str, data: Vec<f16>) -> i64 with fs.Write"),
            ("write_f32_vec", "fn(path: str, data: Vec<f32>) -> i64 with fs.Write"),
        ],
        source: r#"
fn std_fs__exists(path: str) -> bool with fs.Read { fs_exists(path) }
fn std_fs__file_size(path: str) -> i64 with fs.Read { fs_file_size(path) }
fn std_fs__read_str(path: str) -> str with fs.Read { fs_read_str(path) }
fn std_fs__read_str_range(path: str, offset: i64, len: i64) -> str with fs.Read { fs_read_str_range(path, offset, len) }
fn std_fs__read_u64_le(path: str, offset: i64) -> i64 with fs.Read { fs_read_u64_le(path, offset) }
fn std_fs__read_bytes(path: str) -> Vec<i64> with fs.Read { fs_read_bytes(path) }
fn std_fs__read_u8_slice(path: str, byte_offset: i64, count: i64) -> Vec<u8> with fs.Read { fs_read_u8_slice(path, byte_offset, count) }
fn std_fs__read_u8_into(mut dst: Vec<u8>, dst_offset: i64, path: str, byte_offset: i64, count: i64) -> i64 with fs.Read { fs_read_u8_into(dst, dst_offset, path, byte_offset, count) }
fn std_fs__read_f16_slice(path: str, byte_offset: i64, count: i64) -> Vec<f16> with fs.Read { fs_read_f16_slice(path, byte_offset, count) }
fn std_fs__read_f32_slice(path: str, byte_offset: i64, count: i64) -> Vec<f32> with fs.Read { fs_read_f32_slice(path, byte_offset, count) }
fn std_fs__read_f16_into(mut dst: Vec<f16>, dst_offset: i64, path: str, byte_offset: i64, count: i64) -> i64 with fs.Read { fs_read_f16_into(dst, dst_offset, path, byte_offset, count) }
fn std_fs__read_f32_into(mut dst: Vec<f32>, dst_offset: i64, path: str, byte_offset: i64, count: i64) -> i64 with fs.Read { fs_read_f32_into(dst, dst_offset, path, byte_offset, count) }
fn std_fs__write_str(path: str, content: str) -> i64 with fs.Write { fs_write_str(path, content) }
fn std_fs__write_bytes(path: str, data: Vec<i64>) -> i64 with fs.Write { fs_write_bytes(path, data) }
fn std_fs__write_f16_vec(path: str, data: Vec<f16>) -> i64 with fs.Write { fs_write_f16_vec(path, data) }
fn std_fs__write_f32_vec(path: str, data: Vec<f32>) -> i64 with fs.Write { fs_write_f32_vec(path, data) }
"#,
    },
    StdModuleSpec {
        name: "json",
        summary: "Fast RFC 8259 JSON validation, key counting, field extraction, and string escaping",
        exports: &[
            ("validate", "fn(s: str) -> bool"),
            ("count_keys", "fn(s: str) -> i64"),
            ("get_str", "fn(json: str, key: str) -> str"),
            ("get_i64", "fn(json: str, key: str, default: i64) -> i64"),
            ("escape", "fn(s: str) -> str"),
        ],
        source: r#"
fn std_json__validate(s: str) -> bool { json_validate(s) }
fn std_json__count_keys(s: str) -> i64 { json_count_keys(s) }
fn std_json__get_str(json: str, key: str) -> str { json_get_str(json, key) }
fn std_json__get_i64(json: str, key: str, default: i64) -> i64 { json_get_i64(json, key, default) }
fn std_json__escape(s: str) -> str { json_escape(s) }
"#,
    },
    StdModuleSpec {
        name: "http",
        summary: "Capability-sandboxed localhost HTTP/1.1 server & client (requires `with net.Listen` / `with net.Connect` or `with net`)",
        exports: &[
            ("listen", "fn(port: i64) -> i64 with net.Listen"),
            ("local_port", "fn(server_fd: i64) -> i64 with net.Listen"),
            ("accept", "fn(server_fd: i64) -> i64 with net.Listen"),
            ("req_method", "fn(conn_id: i64) -> str with net.Listen"),
            ("req_path", "fn(conn_id: i64) -> str with net.Listen"),
            ("req_body", "fn(conn_id: i64) -> str with net.Listen"),
            ("respond", "fn(conn_id: i64, status: i64, content_type: str, body: str) -> i64 with net.Listen"),
            ("sse_begin", "fn(conn_id: i64) -> i64 with net.Listen"),
            ("sse_send", "fn(conn_id: i64, data: str) -> i64 with net.Listen"),
            ("sse_end", "fn(conn_id: i64) -> i64 with net.Listen"),
            ("close", "fn(server_fd: i64) -> i64 with net.Listen"),
            ("post_local", "fn(port: i64, path: str, body: str) -> str with net.Connect"),
        ],
        source: r#"
fn std_http__listen(port: i64) -> i64 with net.Listen { http_listen(port) }
fn std_http__local_port(server_fd: i64) -> i64 with net.Listen { http_local_port(server_fd) }
fn std_http__accept(server_fd: i64) -> i64 with net.Listen { http_accept(server_fd) }
fn std_http__req_method(conn_id: i64) -> str with net.Listen { http_req_method(conn_id) }
fn std_http__req_path(conn_id: i64) -> str with net.Listen { http_req_path(conn_id) }
fn std_http__req_body(conn_id: i64) -> str with net.Listen { http_req_body(conn_id) }
fn std_http__respond(conn_id: i64, status: i64, content_type: str, body: str) -> i64 with net.Listen { http_respond(conn_id, status, content_type, body) }
fn std_http__sse_begin(conn_id: i64) -> i64 with net.Listen { http_sse_begin(conn_id) }
fn std_http__sse_send(conn_id: i64, data: str) -> i64 with net.Listen { http_sse_send(conn_id, data) }
fn std_http__sse_end(conn_id: i64) -> i64 with net.Listen { http_sse_end(conn_id) }
fn std_http__close(server_fd: i64) -> i64 with net.Listen { http_close(server_fd) }
fn std_http__post_local(port: i64, path: str, body: str) -> str with net.Connect { http_post_local(port, path, body) }
"#,
    },
    StdModuleSpec {
        name: "io",
        summary: "Capability-tracked stdout helpers (requires `with io`)",
        exports: &[
            ("println_i64", "fn(v: i64) -> void with io"),
            ("println_f64", "fn(v: f64) -> void with io"),
            ("println_str", "fn(s: str) -> void with io"),
        ],
        source: r#"
fn std_io__println_i64(v: i64) with io { println_i64(v) }
fn std_io__println_f64(v: f64) with io { println_f64(v) }
fn std_io__println_str(s: str) with io { println_str(s) }
"#,
    },
];

pub fn find_std_module(name: &str) -> Option<&'static StdModuleSpec> {
    STD_MODULES.iter().find(|m| m.name == name)
}
