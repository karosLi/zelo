/// Embedded Zelo Standard Library (`std.*`).
///
/// Pure Zelo implementations + capability-sandboxed runtime bindings across 15 modules (13 externalized under `std/*.zl` including `std.rt`):
/// `std.math`, `std.bits`, `std.hash`, `std.crypto`, `std.sort`, `std.tensor`,
/// `std.collections`, `std.str`, `std.fs`, `std.json`, `std.http`, `std.io`.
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
        source: include_str!("../../../std/math.zl"),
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
        source: include_str!("../../../std/bits.zl"),
    },
    StdModuleSpec {
        name: "hash",
        summary: "Non-cryptographic hashes over scalars & byte slices (splitmix64, fnv1a_i64, wyhash64, fnv1a_bytes, crc32c_bytes)",
        exports: &[
            ("splitmix64", "fn(x: i64) -> i64"),
            ("fnv1a_i64", "fn(x: i64) -> i64"),
            ("wyhash64", "fn(x: i64, seed: i64) -> i64"),
            ("fnv1a_bytes", "fn(data: Slice<u8>) -> i64"),
            ("crc32c_bytes", "fn(data: Slice<u8>) -> u32"),
        ],
        source: include_str!("../../../std/hash.zl"),
    },
    StdModuleSpec {
        name: "crypto",
        summary: "Pure-Zelo FIPS 180-4 SHA-256 over arbitrary byte slices (`sha256_into`, `sha256_hex`)",
        exports: &[
            ("sha256_into", "fn(data: Slice<u8>, mut out32: Slice<u8>) -> i64"),
            ("sha256_hex", "fn(data: Slice<u8>) -> str"),
            ("mix_round", "fn(a: i64, b: i64) -> i64"),
        ],
        source: include_str!("../../../std/crypto.zl"),
    },
    StdModuleSpec {
        name: "sort",
        summary: "Generic in-place Introsort, hardware-fast `sort_i64`, and Octagon-verified binary search",
        exports: &[
            ("sort_slice", "fn<T: Ord>(mut s: Slice<T>) -> void"),
            ("sort_i64", "fn(mut s: Slice<i64>) -> void"),
            ("sort_u32", "fn(mut s: Slice<u32>) -> void"),
            ("par_sort_i64", "fn(mut s: Slice<i64>) -> void"),
            ("par_sort_u32", "fn(mut s: Slice<u32>) -> void"),
            ("binary_search_slice", "fn<T: Ord>(s: Slice<T>, target: T) -> i64"),
            ("is_sorted_slice", "fn<T: Ord>(s: Slice<T>) -> bool"),
            ("binary_search", "fn(arr: Vec<i64>, target: i64) -> i64"),
            ("is_sorted", "fn(arr: Vec<i64>) -> bool"),
        ],
        source: include_str!("../../../std/sort.zl"),
    },
    StdModuleSpec {
        name: "tensor",
        summary: "Zero-copy 2D & 3D strided slice views (`View2D<T>`, `View3D<T>`) with Octagon/DBM bounds verification",
        exports: &[
            ("view2d", "fn<T>(data: Slice<T>, rows: i64, cols: i64) -> View2D<T>"),
            ("view3d", "fn<T>(data: Slice<T>, d0: i64, d1: i64, d2: i64) -> View3D<T>"),
            ("idx2d", "fn(rows: i64, cols: i64, r: i64, c: i64) -> i64"),
            ("get2d", "fn<T>(data: Slice<T>, rows: i64, cols: i64, r: i64, c: i64) -> T"),
            ("set2d", "fn<T>(mut data: Slice<T>, rows: i64, cols: i64, r: i64, c: i64, val: T) -> void"),
            ("idx3d", "fn(d0: i64, d1: i64, d2: i64, i: i64, j: i64, k: i64) -> i64"),
            ("get3d", "fn<T>(data: Slice<T>, d0: i64, d1: i64, d2: i64, i: i64, j: i64, k: i64) -> T"),
            ("set3d", "fn<T>(mut data: Slice<T>, d0: i64, d1: i64, d2: i64, i: i64, j: i64, k: i64, val: T) -> void"),
        ],
        source: include_str!("../../../std/tensor.zl"),
    },
    StdModuleSpec {
        name: "collections",
        summary: "Zero-overhead collection reductions and generic 4-ary `BinaryHeap<T: Ord>`",
        exports: &[
            ("sum_i64", "fn(arr: Vec<i64>) -> i64"),
            ("max_i64", "fn(arr: Vec<i64>) -> i64"),
            ("min_i64", "fn(arr: Vec<i64>) -> i64"),
            ("sum_f64", "fn(arr: Vec<f64>) -> f64"),
            ("heap_new", "fn<T: Ord>() -> BinaryHeap<T>"),
            ("heap_with_capacity", "fn<T: Ord>(cap: i64) -> BinaryHeap<T>"),
        ],
        source: include_str!("../../../std/collections.zl"),
    },
    StdModuleSpec {
        name: "str",
        summary: "UTF-8 string length, equality, byte inspection, byte buffer conversion, search, integer parsing, and FNV-1a hashing",
        exports: &[
            ("len", "fn(s: str) -> i64"),
            ("eq", "fn(a: str, b: str) -> bool"),
            ("byte_at", "fn(s: str, idx: i64) -> i64"),
            ("from_byte", "fn(b: i64) -> str"),
            ("copy_bytes", "fn(s: str, mut dst: Slice<u8>) -> i64"),
            ("find", "fn(haystack: str, needle: str, start: i64) -> i64"),
            ("to_i64", "fn(s: str) -> i64"),
            ("hash", "fn(s: str) -> i64"),
        ],
        source: include_str!("../../../std/str.zl"),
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
        source: include_str!("../../../std/fs.zl"),
    },
    StdModuleSpec {
        name: "enc",
        summary: "ARM64 NEON strict RFC 4648 Base64 & hex encoding/decoding (`base64_encode`, `base64_decode`, `hex_encode`, `hex_decode`)",
        exports: &[
            ("base64_encode", "fn(data: Slice<u8>) -> Vec<u8>"),
            ("base64_decode", "fn(data: Slice<u8>) -> Vec<u8>"),
            ("hex_encode", "fn(data: Slice<u8>) -> str"),
            ("hex_decode", "fn(s: str) -> Vec<u8>"),
        ],
        source: r#"
fn std_enc__base64_encode(data: Slice<u8>) -> Vec<u8> {
    __rt_base64_encode_slice(data)
}
fn std_enc__base64_decode(data: Slice<u8>) -> Vec<u8> {
    __rt_base64_decode_slice(data)
}
fn std_enc__hex_nibble(ch: i64) -> i64 {
    if ch >= 48 && ch <= 57 { return ch - 48 }
    if ch >= 97 && ch <= 102 { return ch - 87 }
    if ch >= 65 && ch <= 70 { return ch - 55 }
    -1
}
fn std_enc__hex_encode(data: Slice<u8>) -> str {
    var out = ""
    let n = data.len()
    for i in 0..n {
        let bv = data[i] as i64
        let hi = (bv >> 4) & 15
        let lo = bv & 15
        let chi = if hi < 10 { 48 + hi } else { 87 + hi }
        let clo = if lo < 10 { 48 + lo } else { 87 + lo }
        out = out + str_from_byte(chi) + str_from_byte(clo)
    }
    out
}
fn std_enc__hex_decode(s: str) -> Vec<u8> {
    let n = str_len(s)
    if (n & 1) != 0 { return Vec<u8>::new() }
    let out_len = n / 2
    var out = Vec<u8>::zeroed(out_len)
    for i in 0..out_len {
        let hi = std_enc__hex_nibble(str_byte_at(s, i * 2))
        let lo = std_enc__hex_nibble(str_byte_at(s, i * 2 + 1))
        if hi < 0 || lo < 0 { return Vec<u8>::new() }
        out[i] = ((hi << 4) | lo) as u8
    }
    out
}
"#,
    },
    StdModuleSpec {
        name: "json",
        summary: "ARM64 NEON strict RFC 8259 flat-tape JSON DOM parser (`JsonDoc`, `JsonVal`), unescaping, and serialization",
        exports: &[
            ("parse_bytes", "fn(data: Slice<u8>) -> JsonDoc"),
            ("parse_owned", "fn(take raw: Vec<u8>) -> JsonDoc"),
            ("parse", "fn(s: str) -> JsonDoc"),
            ("validate", "fn(s: str) -> bool"),
            ("count_keys", "fn(s: str) -> i64"),
            ("get_str", "fn(json: str, key: str) -> str"),
            ("get_i64", "fn(json: str, key: str, default: i64) -> i64"),
            ("escape", "fn(s: str) -> str"),
            ("query_str", "fn(data: Slice<u8>, path: str) -> str"),
            ("query_i64", "fn(data: Slice<u8>, path: str, default: i64) -> i64"),
            ("stream_sum_i64", "fn(data: Slice<u8>, array_path: str, sum_key: str) -> i64"),
            ("stream_sum_f64", "fn(data: Slice<u8>, array_path: str, sum_key: str) -> f64"),
            ("stream_count_eq", "fn(data: Slice<u8>, array_path: str, filter_key: str, filter_val: str) -> i64"),
            ("stream_filter_sum_i64", "fn(data: Slice<u8>, array_path: str, filter_key: str, filter_val: str, sum_key: str) -> i64"),
            ("par_ndjson_filter_sum_i64", "fn(data: Slice<u8>, filter_key: str, filter_val: str, sum_key: str) -> i64"),
        ],
        source: include_str!("../../../std/json.zl"),
    },
    StdModuleSpec {
        name: "regex",
        summary: "Linear-time Thompson NFA / Byte-DFA regex engine with ARM64 NEON SIMD prefilters and parallel mmap grep",
        exports: &[
            ("compile", "fn(pattern: str) -> Regex"),
            ("is_match", "fn(pattern: str, text: str) -> bool"),
            ("find", "fn(pattern: str, text: str) -> i64"),
            ("count_matches", "fn(pattern: str, text: str) -> i64"),
            ("count_lines", "fn(pattern: str, data: Slice<u8>) -> i64"),
            ("par_count_lines", "fn(pattern: str, data: Slice<u8>) -> i64"),
            ("grep_file_count", "fn(pattern: str, path: str) -> i64 with fs.Read"),
        ],
        source: r#"
struct Regex {
    id: i64,
}
impl Regex {
    fn is_valid(self) -> bool { self.id > 0 }
    fn is_match_bytes(self, data: Slice<u8>) -> bool { __rt_regex_is_match_slice(self.id, data) }
    fn is_match(self, text: str) -> bool {
        let v = __rt_str_to_u8_vec(text)
        __rt_regex_is_match_slice(self.id, v[0..v.len()])
    }
    fn find_bytes(self, data: Slice<u8>) -> i64 {
        let sp = __rt_regex_find_span_slice(self.id, data)
        if sp < 0 { -1 } else { sp >> 32 }
    }
    fn find_end_bytes(self, data: Slice<u8>) -> i64 {
        let sp = __rt_regex_find_span_slice(self.id, data)
        if sp < 0 { -1 } else { sp & 0xffffffff }
    }
    fn find(self, text: str) -> i64 {
        let v = __rt_str_to_u8_vec(text)
        self.find_bytes(v[0..v.len()])
    }
    fn count_matches_bytes(self, data: Slice<u8>) -> i64 { __rt_regex_count_matches_slice(self.id, data) }
    fn count_matches(self, text: str) -> i64 {
        let v = __rt_str_to_u8_vec(text)
        __rt_regex_count_matches_slice(self.id, v[0..v.len()])
    }
    fn count_lines(self, data: Slice<u8>) -> i64 { __rt_regex_count_lines_slice(self.id, data) }
    fn par_count_lines(self, data: Slice<u8>) -> i64 { __rt_regex_par_count_lines_slice(self.id, data) }
    fn grep_file_count(self, path: str) -> i64 with fs.Read { __rt_regex_grep_file_count(self.id, path) }
    fn free(self) {
        if self.id > 0 { __rt_regex_free(self.id) }
    }
}
fn std_regex__compile(pattern: str) -> Regex {
    Regex { id: __rt_regex_compile(pattern) }
}
fn std_regex__is_match(pattern: str, text: str) -> bool {
    let re = std_regex__compile(pattern)
    let ok = re.is_match(text)
    re.free()
    ok
}
fn std_regex__find(pattern: str, text: str) -> i64 {
    let re = std_regex__compile(pattern)
    let pos = re.find(text)
    re.free()
    pos
}
fn std_regex__count_matches(pattern: str, text: str) -> i64 {
    let re = std_regex__compile(pattern)
    let n = re.count_matches(text)
    re.free()
    n
}
fn std_regex__count_lines(pattern: str, data: Slice<u8>) -> i64 {
    let re = std_regex__compile(pattern)
    let n = re.count_lines(data)
    re.free()
    n
}
fn std_regex__par_count_lines(pattern: str, data: Slice<u8>) -> i64 {
    let re = std_regex__compile(pattern)
    let n = re.par_count_lines(data)
    re.free()
    n
}
fn std_regex__grep_file_count(pattern: str, path: str) -> i64 with fs.Read {
    let re = std_regex__compile(pattern)
    let n = re.grep_file_count(path)
    re.free()
    n
}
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
        source: include_str!("../../../std/http.zl"),
    },
    StdModuleSpec {
        name: "io",
        summary: "Capability-tracked stdout helpers (requires `with io`)",
        exports: &[
            ("println_i64", "fn(v: i64) -> void with io"),
            ("println_f64", "fn(v: f64) -> void with io"),
            ("println_str", "fn(s: str) -> void with io"),
        ],
        source: include_str!("../../../std/io.zl"),
    },
    StdModuleSpec {
        name: "rt",
        summary: "Pure-Zelo freestanding runtime foundation (RtByteBuf, RtI64Buf, POSIX file/stdio/argv via direct libc externs)",
        exports: &[
            ("buf_new", "fn(cap: i64) -> RtByteBuf with ffi"),
            ("buf_free", "fn(mut b: RtByteBuf) -> void with ffi"),
            ("buf_clear", "fn(mut b: RtByteBuf) -> void with ffi"),
            ("buf_push_u8", "fn(mut b: RtByteBuf, v: u8) -> void with ffi"),
            ("buf_push_u32_le", "fn(mut b: RtByteBuf, v: u32) -> void with ffi"),
            ("buf_push_i64_le", "fn(mut b: RtByteBuf, v: i64) -> void with ffi"),
            ("buf_push_cstr", "fn(mut b: RtByteBuf, s: Ptr<u8>) -> void with ffi"),
            ("buf_push_str", "fn(mut b: RtByteBuf, s: str) -> void with ffi"),
            ("buf_push_i64_dec", "fn(mut b: RtByteBuf, v: i64) -> void with ffi"),
            ("buf_get_u8", "fn(b: RtByteBuf, idx: i64) -> u8 with ffi"),
            ("ibuf_new", "fn(cap: i64) -> RtI64Buf with ffi"),
            ("ibuf_free", "fn(mut b: RtI64Buf) -> void with ffi"),
            ("ibuf_push", "fn(mut b: RtI64Buf, v: i64) -> void with ffi"),
            ("ibuf_get", "fn(b: RtI64Buf, idx: i64) -> i64 with ffi"),
            ("ibuf_set", "fn(mut b: RtI64Buf, idx: i64, v: i64) -> void with ffi"),
            ("write_stdout", "fn(p: Ptr<u8>, len: i64) -> void with ffi"),
            ("print_cstr", "fn(s: Ptr<u8>) -> void with ffi"),
            ("print_s", "fn(s: str) -> void with ffi"),
            ("println_s", "fn(s: str) -> void with ffi"),
            ("println_int", "fn(v: i64) -> void with ffi"),
            ("read_file_into", "fn(path: Ptr<u8>, mut dst: RtByteBuf) -> i64 with ffi"),
            ("write_file_buf", "fn(path: Ptr<u8>, src: RtByteBuf) -> i64 with ffi"),
            ("argc", "fn() -> i64 with ffi"),
            ("argv_cstr", "fn(idx: i64) -> Ptr<u8> with ffi"),
            ("cstr_len", "fn(s: Ptr<u8>) -> i64 with ffi"),
        ],
        source: include_str!("../../../std/rt.zl"),
    },
    StdModuleSpec {
        name: "ui",
        summary: "Zero-HTML-string declarative binary DOM/CSSOM/SVG/Canvas Wasm32 UI library (14 compact 32-bit opcodes in linear memory)",
        exports: &[
            ("ui_cmd_reset", "fn(base_addr: i32) -> void"),
            ("ui_cmd_len", "fn(base_addr: i32) -> i32"),
            ("ui_cmd_ptr", "fn(base_addr: i32) -> i32"),
            ("ui_create_el", "fn(base_addr: i32, tag_code: i32) -> i32"),
            ("ui_create_svg", "fn(base_addr: i32, tag_code: i32) -> i32"),
            ("ui_append", "fn(base_addr: i32, parent_id: i32, child_id: i32) -> void"),
            ("ui_set_text", "fn(base_addr: i32, node_id: i32, text_ptr: i32, text_len: i32) -> void"),
            ("ui_set_attr", "fn(base_addr: i32, node_id: i32, k_ptr: i32, k_len: i32, v_ptr: i32, v_len: i32) -> void"),
            ("ui_css_rule", "fn(base_addr: i32, sel_ptr: i32, sel_len: i32, decl_ptr: i32, decl_len: i32) -> void"),
            ("ui_on_event", "fn(base_addr: i32, node_id: i32, evt_code: i32, handler_id: i32) -> void"),
            ("ui_canvas_blit", "fn(base_addr: i32, node_id: i32, fb_ptr: i32, w: i32, h: i32) -> void"),
            ("ui_patch_text", "fn(base_addr: i32, node_id: i32, text_ptr: i32, text_len: i32) -> void"),
            ("ui_patch_style", "fn(base_addr: i32, node_id: i32, prop_ptr: i32, prop_len: i32, val_ptr: i32, val_len: i32) -> void"),
            ("ui_commit_frame", "fn(base_addr: i32) -> void"),
        ],
        source: include_str!("../../../std/ui.zl"),
    },
];

pub const BUILTIN_ORD_PRELUDE: &str = r#"
trait Ord {
    fn cmp(self, other: Self) -> i64
    fn lt(self, other: Self) -> bool { self.cmp(other) < 0 }
    fn le(self, other: Self) -> bool { self.cmp(other) <= 0 }
    fn gt(self, other: Self) -> bool { self.cmp(other) > 0 }
    fn ge(self, other: Self) -> bool { self.cmp(other) >= 0 }
}
impl Ord for i64 {
    fn cmp(self, other: i64) -> i64 {
        if self < other { -1 } else if self > other { 1 } else { 0 }
    }
}
impl Ord for i32 {
    fn cmp(self, other: i32) -> i64 {
        if self < other { -1 } else if self > other { 1 } else { 0 }
    }
}
impl Ord for u8 {
    fn cmp(self, other: u8) -> i64 {
        let a = (self as i64) & 255
        let b = (other as i64) & 255
        if a < b { -1 } else if a > b { 1 } else { 0 }
    }
}
impl Ord for u32 {
    fn cmp(self, other: u32) -> i64 {
        let a = (self as i64) & 0xffffffff
        let b = (other as i64) & 0xffffffff
        if a < b { -1 } else if a > b { 1 } else { 0 }
    }
}
impl Ord for u64 {
    fn cmp(self, other: u64) -> i64 {
        let flip: i64 = 0x8000000000000000
        let a = (self as i64) ^ flip
        let b = (other as i64) ^ flip
        if a < b { -1 } else if a > b { 1 } else { 0 }
    }
}
impl Ord for f64 {
    fn cmp(self, other: f64) -> i64 {
        if self < other { -1 } else if self > other { 1 } else { 0 }
    }
}
impl Ord for f32 {
    fn cmp(self, other: f32) -> i64 {
        if self < other { -1 } else if self > other { 1 } else { 0 }
    }
}
impl Ord for str {
    fn cmp(self, other: str) -> i64 {
        let na = str_len(self)
        let nb = str_len(other)
        let n = if na < nb { na } else { nb }
        for i in 0..n {
            let ba = str_byte_at(self, i)
            let bb = str_byte_at(other, i)
            if ba < bb { return -1 }
            if ba > bb { return 1 }
        }
        if na < nb { -1 } else if na > nb { 1 } else { 0 }
    }
}
"#;

pub const BUILTIN_EQ_PRELUDE: &str = r#"
trait Eq {
    fn eq(self, other: Self) -> bool
    fn ne(self, other: Self) -> bool { !self.eq(other) }
}
impl Eq for i64 { fn eq(self, other: i64) -> bool { self == other } }
impl Eq for i32 { fn eq(self, other: i32) -> bool { self == other } }
impl Eq for u64 { fn eq(self, other: u64) -> bool { self == other } }
impl Eq for u32 { fn eq(self, other: u32) -> bool { self == other } }
impl Eq for u8 { fn eq(self, other: u8) -> bool { self == other } }
impl Eq for bool { fn eq(self, other: bool) -> bool { self == other } }
impl Eq for f64 { fn eq(self, other: f64) -> bool { self == other } }
impl Eq for f32 { fn eq(self, other: f32) -> bool { self == other } }
impl Eq for str { fn eq(self, other: str) -> bool { str_eq(self, other) } }
"#;

pub const BUILTIN_HASH_PRELUDE: &str = r#"
trait Hash {
    fn hash(self) -> i64
}
impl Hash for i64 { fn hash(self) -> i64 { splitmix64(self) } }
impl Hash for i32 { fn hash(self) -> i64 { splitmix64(self as i64) } }
impl Hash for u64 { fn hash(self) -> i64 { splitmix64(self as i64) } }
impl Hash for u32 { fn hash(self) -> i64 { splitmix64((self as i64) & 0xffffffff) } }
impl Hash for u8 { fn hash(self) -> i64 { splitmix64((self as i64) & 255) } }
impl Hash for bool { fn hash(self) -> i64 { splitmix64(if self { 1 } else { 0 }) } }
impl Hash for str { fn hash(self) -> i64 { str_hash(self) } }
"#;

pub fn find_std_module(name: &str) -> Option<&'static StdModuleSpec> {
    STD_MODULES.iter().find(|m| m.name == name)
}

pub fn load_std_module_source(name: &str) -> Option<String> {
    let filename = format!("{}.zl", name);
    if let Some(dir) = std::env::var_os("ZELO_STDLIB_DIR") {
        let candidate = std::path::PathBuf::from(dir).join(&filename);
        if let Ok(content) = std::fs::read_to_string(&candidate) {
            return Some(content);
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let candidate = cwd.join("std").join(&filename);
        if let Ok(content) = std::fs::read_to_string(&candidate) {
            return Some(content);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors().skip(1) {
            let candidate = anc.join("std").join(&filename);
            if let Ok(content) = std::fs::read_to_string(&candidate) {
                return Some(content);
            }
        }
    }
    find_std_module(name).map(|m| m.source.to_string())
}
