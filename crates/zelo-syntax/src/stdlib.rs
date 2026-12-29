/// Embedded Zelo Standard Library (`std.*`).
///
/// Pure Zelo implementations + capability-sandboxed runtime bindings across 12 modules:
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
        summary: "Non-cryptographic hashes over scalars & byte slices (splitmix64, fnv1a_i64, wyhash64, fnv1a_bytes, crc32c_bytes)",
        exports: &[
            ("splitmix64", "fn(x: i64) -> i64"),
            ("fnv1a_i64", "fn(x: i64) -> i64"),
            ("wyhash64", "fn(x: i64, seed: i64) -> i64"),
            ("fnv1a_bytes", "fn(data: Slice<u8>) -> i64"),
            ("crc32c_bytes", "fn(data: Slice<u8>) -> u32"),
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
fn std_hash__fnv1a_bytes(data: Slice<u8>) -> i64 {
    var h: i64 = 0xcbf29ce484222325
    let n = data.len()
    for i in 0..n {
        let b = (data[i] as i64) & 255
        h = (h ^ b) * 0x100000001b3
    }
    h
}
fn std_hash__crc32c_bytes(data: Slice<u8>) -> u32 {
    var crc: i64 = 0xffffffff
    let n = data.len()
    for i in 0..n {
        let b = (data[i] as i64) & 255
        crc = crc ^ b
        for bit in 0..8 {
            let mask = -(crc & 1)
            crc = (crc >> 1) ^ (0x82f63b78 & mask)
        }
    }
    ((crc ^ 0xffffffff) & 0xffffffff) as u32
}
"#,
    },
    StdModuleSpec {
        name: "crypto",
        summary: "Pure-Zelo FIPS 180-4 SHA-256 over arbitrary byte slices (`sha256_into`, `sha256_hex`)",
        exports: &[
            ("sha256_into", "fn(data: Slice<u8>, mut out32: Slice<u8>) -> i64"),
            ("sha256_hex", "fn(data: Slice<u8>) -> str"),
            ("mix_round", "fn(a: i64, b: i64) -> i64"),
        ],
        source: r#"
fn std_crypto__rotr32(x: i64, n: i64) -> i64 {
    let u = x & 0xffffffff
    ((u >> n) | ((u << (32 - n)) & 0xffffffff)) & 0xffffffff
}
fn std_crypto__padded_byte(data: Slice<u8>, msg_len: i64, total_len: i64, pos: i64) -> i64 {
    if pos < msg_len {
        return (data[pos] as i64) & 255
    }
    if pos == msg_len {
        return 128
    }
    if pos >= total_len - 8 {
        let bit_len = msg_len * 8
        let shift = (total_len - 1 - pos) * 8
        return (bit_len >> shift) & 255
    }
    0
}
fn std_crypto__k(t: i64) -> i64 {
    if t < 16 {
        if t == 0 { return 0x428a2f98 }
        if t == 1 { return 0x71374491 }
        if t == 2 { return 0xb5c0fbcf }
        if t == 3 { return 0xe9b5dba5 }
        if t == 4 { return 0x3956c25b }
        if t == 5 { return 0x59f111f1 }
        if t == 6 { return 0x923f82a4 }
        if t == 7 { return 0xab1c5ed5 }
        if t == 8 { return 0xd807aa98 }
        if t == 9 { return 0x12835b01 }
        if t == 10 { return 0x243185be }
        if t == 11 { return 0x550c7dc3 }
        if t == 12 { return 0x72be5d74 }
        if t == 13 { return 0x80deb1fe }
        if t == 14 { return 0x9bdc06a7 }
        return 0xc19bf174
    }
    if t < 32 {
        if t == 16 { return 0xe49b69c1 }
        if t == 17 { return 0xefbe4786 }
        if t == 18 { return 0x0fc19dc6 }
        if t == 19 { return 0x240ca1cc }
        if t == 20 { return 0x2de92c6f }
        if t == 21 { return 0x4a7484aa }
        if t == 22 { return 0x5cb0a9dc }
        if t == 23 { return 0x76f988da }
        if t == 24 { return 0x983e5152 }
        if t == 25 { return 0xa831c66d }
        if t == 26 { return 0xb00327c8 }
        if t == 27 { return 0xbf597fc7 }
        if t == 28 { return 0xc6e00bf3 }
        if t == 29 { return 0xd5a79147 }
        if t == 30 { return 0x06ca6351 }
        return 0x14292967
    }
    if t < 48 {
        if t == 32 { return 0x27b70a85 }
        if t == 33 { return 0x2e1b2138 }
        if t == 34 { return 0x4d2c6dfc }
        if t == 35 { return 0x53380d13 }
        if t == 36 { return 0x650a7354 }
        if t == 37 { return 0x766a0abb }
        if t == 38 { return 0x81c2c92e }
        if t == 39 { return 0x92722c85 }
        if t == 40 { return 0xa2bfe8a1 }
        if t == 41 { return 0xa81a664b }
        if t == 42 { return 0xc24b8b70 }
        if t == 43 { return 0xc76c51a3 }
        if t == 44 { return 0xd192e819 }
        if t == 45 { return 0xd6990624 }
        if t == 46 { return 0xf40e3585 }
        return 0x106aa070
    }
    if t == 48 { return 0x19a4c116 }
    if t == 49 { return 0x1e376c08 }
    if t == 50 { return 0x2748774c }
    if t == 51 { return 0x34b0bcb5 }
    if t == 52 { return 0x391c0cb3 }
    if t == 53 { return 0x4ed8aa4a }
    if t == 54 { return 0x5b9cca4f }
    if t == 55 { return 0x682e6ff3 }
    if t == 56 { return 0x748f82ee }
    if t == 57 { return 0x78a5636f }
    if t == 58 { return 0x84c87814 }
    if t == 59 { return 0x8cc70208 }
    if t == 60 { return 0x90befffa }
    if t == 61 { return 0xa4506ceb }
    if t == 62 { return 0xbef9a3f7 }
    0xc67178f2
}
fn std_crypto__store_u32_be(mut out32: Slice<u8>, off: i64, word: i64) {
    out32[off] = ((word >> 24) & 255) as u8
    out32[off + 1] = ((word >> 16) & 255) as u8
    out32[off + 2] = ((word >> 8) & 255) as u8
    out32[off + 3] = (word & 255) as u8
}
fn std_crypto__sha256_into(data: Slice<u8>, mut out32: Slice<u8>) -> i64 {
    if out32.len() < 32 {
        return -1
    }
    let msg_len = data.len()
    let blocks = (msg_len + 72) / 64
    let total_len = blocks * 64

    var h0: i64 = 0x6a09e667
    var h1: i64 = 0xbb67ae85
    var h2: i64 = 0x3c6ef372
    var h3: i64 = 0xa54ff53a
    var h4: i64 = 0x510e527f
    var h5: i64 = 0x9b05688c
    var h6: i64 = 0x1f83d9ab
    var h7: i64 = 0x5be0cd19

    var w = Vec<i64>::zeroed(64)
    for blk in 0..blocks {
        let base = blk * 64
        for t in 0..16 {
            let p = base + t * 4
            let b0 = std_crypto__padded_byte(data, msg_len, total_len, p)
            let b1 = std_crypto__padded_byte(data, msg_len, total_len, p + 1)
            let b2 = std_crypto__padded_byte(data, msg_len, total_len, p + 2)
            let b3 = std_crypto__padded_byte(data, msg_len, total_len, p + 3)
            w[t] = ((b0 << 24) | (b1 << 16) | (b2 << 8) | b3) & 0xffffffff
        }
        for t in 16..64 {
            let w15 = w[t - 15]
            let w2 = w[t - 2]
            let s0 = std_crypto__rotr32(w15, 7) ^ std_crypto__rotr32(w15, 18) ^ ((w15 & 0xffffffff) >> 3)
            let s1 = std_crypto__rotr32(w2, 17) ^ std_crypto__rotr32(w2, 19) ^ ((w2 & 0xffffffff) >> 10)
            w[t] = (w[t - 16] + s0 + w[t - 7] + s1) & 0xffffffff
        }

        var a = h0
        var b = h1
        var c = h2
        var d = h3
        var e = h4
        var f = h5
        var g = h6
        var h = h7

        for t in 0..64 {
            let big_s1 = std_crypto__rotr32(e, 6) ^ std_crypto__rotr32(e, 11) ^ std_crypto__rotr32(e, 25)
            let ch = (e & f) ^ (((~e) & 0xffffffff) & g)
            let temp1 = (h + big_s1 + ch + std_crypto__k(t) + w[t]) & 0xffffffff
            let big_s0 = std_crypto__rotr32(a, 2) ^ std_crypto__rotr32(a, 13) ^ std_crypto__rotr32(a, 22)
            let maj = (a & b) ^ (a & c) ^ (b & c)
            let temp2 = (big_s0 + maj) & 0xffffffff

            h = g
            g = f
            f = e
            e = (d + temp1) & 0xffffffff
            d = c
            c = b
            b = a
            a = (temp1 + temp2) & 0xffffffff
        }

        h0 = (h0 + a) & 0xffffffff
        h1 = (h1 + b) & 0xffffffff
        h2 = (h2 + c) & 0xffffffff
        h3 = (h3 + d) & 0xffffffff
        h4 = (h4 + e) & 0xffffffff
        h5 = (h5 + f) & 0xffffffff
        h6 = (h6 + g) & 0xffffffff
        h7 = (h7 + h) & 0xffffffff
    }

    std_crypto__store_u32_be(mut out32, 0, h0)
    std_crypto__store_u32_be(mut out32, 4, h1)
    std_crypto__store_u32_be(mut out32, 8, h2)
    std_crypto__store_u32_be(mut out32, 12, h3)
    std_crypto__store_u32_be(mut out32, 16, h4)
    std_crypto__store_u32_be(mut out32, 20, h5)
    std_crypto__store_u32_be(mut out32, 24, h6)
    std_crypto__store_u32_be(mut out32, 28, h7)
    32
}
fn std_crypto__sha256_hex(data: Slice<u8>) -> str {
    var digest = Vec<u8>::zeroed(32)
    let nw = std_crypto__sha256_into(data, mut digest[0..32])
    if nw < 0 { return "" }
    var out = ""
    for i in 0..32 {
        let byte_val = (digest[i] as i64) & 255
        let hi = (byte_val >> 4) & 15
        let lo = byte_val & 15
        let chi = if hi < 10 { 48 + hi } else { 87 + hi }
        let clo = if lo < 10 { 48 + lo } else { 87 + lo }
        out = out + str_from_byte(chi) + str_from_byte(clo)
    }
    out
}
fn std_crypto__mix_round(a: i64, b: i64) -> i64 { splitmix64(a ^ b) }
"#,
    },
    StdModuleSpec {
        name: "sort",
        summary: "Generic in-place O(n log n) slice sort & Octagon-verified binary search (`sort_slice`, `binary_search_slice`, `is_sorted_slice`)",
        exports: &[
            ("sort_slice", "fn<T: Ord>(mut s: Slice<T>) -> void"),
            ("binary_search_slice", "fn<T: Ord>(s: Slice<T>, target: T) -> i64"),
            ("is_sorted_slice", "fn<T: Ord>(s: Slice<T>) -> bool"),
            ("binary_search", "fn(arr: Vec<i64>, target: i64) -> i64"),
            ("is_sorted", "fn(arr: Vec<i64>) -> bool"),
        ],
        source: r#"
fn std_sort__sort_slice<T: Ord>(mut s: Slice<T>) {
    let n = s.len()
    if n <= 1 {
        return
    }
    var start = (n - 2) / 2
    while start >= 0 {
        var root = start
        while root * 2 + 1 < n {
            let left = root * 2 + 1
            var swap_idx = root
            if Ord::cmp(s[swap_idx], s[left]) < 0 {
                swap_idx = left
            }
            if left + 1 < n && Ord::cmp(s[swap_idx], s[left + 1]) < 0 {
                swap_idx = left + 1
            }
            if swap_idx == root {
                break
            }
            let tmp = s[root]
            s[root] = s[swap_idx]
            s[swap_idx] = tmp
            root = swap_idx
        }
        start -= 1
    }
    var end = n - 1
    while end > 0 {
        let tmp0 = s[0]
        s[0] = s[end]
        s[end] = tmp0
        var root: i64 = 0
        while root * 2 + 1 < end {
            let left = root * 2 + 1
            var swap_idx = root
            if Ord::cmp(s[swap_idx], s[left]) < 0 {
                swap_idx = left
            }
            if left + 1 < end && Ord::cmp(s[swap_idx], s[left + 1]) < 0 {
                swap_idx = left + 1
            }
            if swap_idx == root {
                break
            }
            let tmp = s[root]
            s[root] = s[swap_idx]
            s[swap_idx] = tmp
            root = swap_idx
        }
        end -= 1
    }
}
fn std_sort__binary_search_slice<T: Ord>(s: Slice<T>, target: T) -> i64 {
    var lo: i64 = 0
    var hi: i64 = s.len()
    while lo < hi {
        let mid = lo + (hi - lo) / 2
        let c = Ord::cmp(s[mid], target)
        if c == 0 { return mid }
        if c < 0 { lo = mid + 1 } else { hi = mid }
    }
    -1
}
fn std_sort__is_sorted_slice<T: Ord>(s: Slice<T>) -> bool {
    let n = s.len()
    if n <= 1 { return true }
    for i in 0..(n - 1) {
        if Ord::cmp(s[i], s[i + 1]) > 0 { return false }
    }
    true
}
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
"#,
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
        source: r#"
struct View2D<T> {
    data: Slice<T>,
    rows: i64,
    cols: i64,
}
struct View3D<T> {
    data: Slice<T>,
    d0: i64,
    d1: i64,
    d2: i64,
}
impl<T> View2D<T> {
    fn get(self, r: i64, c: i64) -> T
        requires 0 <= r && r < self.rows && 0 <= c && c < self.cols && self.rows <= 3037000499 && self.cols <= 3037000499 && self.data.len() >= self.rows * self.cols
    {
        self.data[r * self.cols + c]
    }
    fn set(mut self, r: i64, c: i64, val: T)
        requires 0 <= r && r < self.rows && 0 <= c && c < self.cols && self.rows <= 3037000499 && self.cols <= 3037000499 && self.data.len() >= self.rows * self.cols
    {
        var d = self.data
        d[r * self.cols + c] = val
    }
    fn row(self, r: i64) -> Slice<T>
        requires 0 <= r && r < self.rows && self.cols >= 0 && self.rows <= 3037000499 && self.cols <= 3037000499 && self.data.len() >= self.rows * self.cols
    {
        let start = r * self.cols
        let d = self.data
        d[start..(start + self.cols)]
    }
    fn len(self) -> i64 {
        self.rows * self.cols
    }
}
impl<T> View3D<T> {
    fn get(self, i: i64, j: i64, k: i64) -> T
        requires 0 <= i && i < self.d0 && 0 <= j && j < self.d1 && 0 <= k && k < self.d2 && self.d0 <= 2097151 && self.d1 <= 2097151 && self.d2 <= 2097151 && self.data.len() >= self.d0 * self.d1 * self.d2
    {
        self.data[(i * self.d1 + j) * self.d2 + k]
    }
    fn set(mut self, i: i64, j: i64, k: i64, val: T)
        requires 0 <= i && i < self.d0 && 0 <= j && j < self.d1 && 0 <= k && k < self.d2 && self.d0 <= 2097151 && self.d1 <= 2097151 && self.d2 <= 2097151 && self.data.len() >= self.d0 * self.d1 * self.d2
    {
        var d = self.data
        d[(i * self.d1 + j) * self.d2 + k] = val
    }
    fn len(self) -> i64 {
        self.d0 * self.d1 * self.d2
    }
}
fn std_tensor__view2d<T>(data: Slice<T>, rows: i64, cols: i64) -> View2D<T>
    requires rows >= 0 && cols >= 0 && rows <= 3037000499 && cols <= 3037000499 && data.len() >= rows * cols
{
    View2D<T> { data: data, rows: rows, cols: cols }
}
fn std_tensor__view3d<T>(data: Slice<T>, d0: i64, d1: i64, d2: i64) -> View3D<T>
    requires d0 >= 0 && d1 >= 0 && d2 >= 0 && d0 <= 2097151 && d1 <= 2097151 && d2 <= 2097151 && data.len() >= d0 * d1 * d2
{
    View3D<T> { data: data, d0: d0, d1: d1, d2: d2 }
}
fn std_tensor__idx2d(rows: i64, cols: i64, r: i64, c: i64) -> i64
    requires 0 <= r && r < rows && 0 <= c && c < cols && rows <= 3037000499 && cols <= 3037000499
{
    r * cols + c
}
fn std_tensor__get2d<T>(data: Slice<T>, rows: i64, cols: i64, r: i64, c: i64) -> T
    requires 0 <= r && r < rows && 0 <= c && c < cols && rows <= 3037000499 && cols <= 3037000499 && data.len() >= rows * cols
{
    data[r * cols + c]
}
fn std_tensor__set2d<T>(mut data: Slice<T>, rows: i64, cols: i64, r: i64, c: i64, val: T)
    requires 0 <= r && r < rows && 0 <= c && c < cols && rows <= 3037000499 && cols <= 3037000499 && data.len() >= rows * cols
{
    data[r * cols + c] = val
}
fn std_tensor__idx3d(d0: i64, d1: i64, d2: i64, i: i64, j: i64, k: i64) -> i64
    requires 0 <= i && i < d0 && 0 <= j && j < d1 && 0 <= k && k < d2 && d0 <= 2097151 && d1 <= 2097151 && d2 <= 2097151
{
    (i * d1 + j) * d2 + k
}
fn std_tensor__get3d<T>(data: Slice<T>, d0: i64, d1: i64, d2: i64, i: i64, j: i64, k: i64) -> T
    requires 0 <= i && i < d0 && 0 <= j && j < d1 && 0 <= k && k < d2 && d0 <= 2097151 && d1 <= 2097151 && d2 <= 2097151 && data.len() >= d0 * d1 * d2
{
    data[(i * d1 + j) * d2 + k]
}
fn std_tensor__set3d<T>(mut data: Slice<T>, d0: i64, d1: i64, d2: i64, i: i64, j: i64, k: i64, val: T)
    requires 0 <= i && i < d0 && 0 <= j && j < d1 && 0 <= k && k < d2 && d0 <= 2097151 && d1 <= 2097151 && d2 <= 2097151 && data.len() >= d0 * d1 * d2
{
    data[(i * d1 + j) * d2 + k] = val
}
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
        source: r#"
fn std_str__len(s: str) -> i64 { str_len(s) }
fn std_str__eq(a: str, b: str) -> bool { str_eq(a, b) }
fn std_str__byte_at(s: str, idx: i64) -> i64 { str_byte_at(s, idx) }
fn std_str__from_byte(b: i64) -> str { str_from_byte(b) }
fn std_str__copy_bytes(s: str, mut dst: Slice<u8>) -> i64 {
    let n = str_len(s)
    if dst.len() < n { return -1 }
    for i in 0..n {
        dst[i] = (str_byte_at(s, i) & 255) as u8
    }
    n
}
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

pub fn find_std_module(name: &str) -> Option<&'static StdModuleSpec> {
    STD_MODULES.iter().find(|m| m.name == name)
}
