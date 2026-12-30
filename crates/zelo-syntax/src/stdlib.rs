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
    __rt_crc32c_slice(data)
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
    __rt_sha256_into(data, mut out32)
}
fn std_crypto__sha256_hex(data: Slice<u8>) -> str {
    __rt_sha256_hex(data)
}
fn std_crypto__mix_round(a: i64, b: i64) -> i64 { splitmix64(a ^ b) }
"#,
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
        source: r#"
fn std_sort__insertion<T: Ord>(mut s: Slice<T>, lo: i64, hi: i64) {
    var i = lo + 1
    while i <= hi {
        let key = s[i]
        var j = i - 1
        while j >= lo && Ord::cmp(s[j], key) > 0 {
            s[j + 1] = s[j]
            j -= 1
        }
        s[j + 1] = key
        i += 1
    }
}
fn std_sort__heapsort<T: Ord>(mut s: Slice<T>, lo: i64, hi: i64) {
    let n = hi - lo + 1
    if n <= 1 { return }
    var start = (n - 2) / 2
    while start >= 0 {
        var root = start
        while root * 2 + 1 < n {
            let left = root * 2 + 1
            var swap_idx = root
            if Ord::cmp(s[lo + swap_idx], s[lo + left]) < 0 {
                swap_idx = left
            }
            if left + 1 < n && Ord::cmp(s[lo + swap_idx], s[lo + left + 1]) < 0 {
                swap_idx = left + 1
            }
            if swap_idx == root { break }
            let tmp = s[lo + root]
            s[lo + root] = s[lo + swap_idx]
            s[lo + swap_idx] = tmp
            root = swap_idx
        }
        start -= 1
    }
    var end = n - 1
    while end > 0 {
        let tmp0 = s[lo]
        s[lo] = s[lo + end]
        s[lo + end] = tmp0
        var root: i64 = 0
        while root * 2 + 1 < end {
            let left = root * 2 + 1
            var swap_idx = root
            if Ord::cmp(s[lo + swap_idx], s[lo + left]) < 0 {
                swap_idx = left
            }
            if left + 1 < end && Ord::cmp(s[lo + swap_idx], s[lo + left + 1]) < 0 {
                swap_idx = left + 1
            }
            if swap_idx == root { break }
            let tmp = s[lo + root]
            s[lo + root] = s[lo + swap_idx]
            s[lo + swap_idx] = tmp
            root = swap_idx
        }
        end -= 1
    }
}
fn std_sort__median3_idx<T: Ord>(s: Slice<T>, lo: i64, mid: i64, hi: i64) -> i64 {
    let a = s[lo]
    let b = s[mid]
    let c = s[hi]
    if Ord::cmp(a, b) < 0 {
        if Ord::cmp(b, c) < 0 { return mid }
        if Ord::cmp(a, c) < 0 { return hi }
        return lo
    } else {
        if Ord::cmp(a, c) < 0 { return lo }
        if Ord::cmp(b, c) < 0 { return hi }
        return mid
    }
}
fn std_sort__introsort<T: Ord>(mut s: Slice<T>, lo0: i64, hi0: i64, depth0: i64) {
    var lo = lo0
    var hi = hi0
    var depth = depth0
    while hi - lo > 24 {
        if depth <= 0 {
            std_sort__heapsort(mut s, lo, hi)
            return
        }
        depth -= 1
        let mid = lo + ((hi - lo) >> 1)
        let pidx = std_sort__median3_idx(s, lo, mid, hi)
        if pidx != mid {
            let ptmp = s[mid]
            s[mid] = s[pidx]
            s[pidx] = ptmp
        }
        let pivot = s[mid]
        var i = lo
        var j = hi
        while i <= j {
            while Ord::cmp(s[i], pivot) < 0 { i += 1 }
            while Ord::cmp(s[j], pivot) > 0 { j -= 1 }
            if i <= j {
                let tmp = s[i]
                s[i] = s[j]
                s[j] = tmp
                i += 1
                j -= 1
            }
        }
        if j - lo < hi - i {
            if lo < j { std_sort__introsort(mut s, lo, j, depth) }
            lo = i
        } else {
            if i < hi { std_sort__introsort(mut s, i, hi, depth) }
            hi = j
        }
    }
    if lo < hi {
        std_sort__insertion(mut s, lo, hi)
    }
}
fn std_sort__sort_slice<T: Ord>(mut s: Slice<T>) {
    let n = s.len()
    if n <= 1 { return }
    var dlimit: i64 = 0
    var tmp = n
    while tmp > 1 {
        tmp = tmp >> 1
        dlimit += 2
    }
    std_sort__introsort(mut s, 0, n - 1, dlimit)
}
fn std_sort__sort_i64(mut s: Slice<i64>) {
    __rt_sort_i64_slice(mut s)
}
fn std_sort__sort_u32(mut s: Slice<u32>) {
    __rt_sort_u32_slice(mut s)
}
fn std_sort__par_sort_i64(mut s: Slice<i64>) {
    __rt_par_sort_i64_slice(mut s)
}
fn std_sort__par_sort_u32(mut s: Slice<u32>) {
    __rt_par_sort_u32_slice(mut s)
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
        summary: "Zero-overhead collection reductions and generic 4-ary `BinaryHeap<T: Ord>`",
        exports: &[
            ("sum_i64", "fn(arr: Vec<i64>) -> i64"),
            ("max_i64", "fn(arr: Vec<i64>) -> i64"),
            ("min_i64", "fn(arr: Vec<i64>) -> i64"),
            ("sum_f64", "fn(arr: Vec<f64>) -> f64"),
            ("heap_new", "fn<T: Ord>() -> BinaryHeap<T>"),
            ("heap_with_capacity", "fn<T: Ord>(cap: i64) -> BinaryHeap<T>"),
        ],
        source: r#"
struct BinaryHeap<T> {
    data: Vec<T>,
    size: i64,
}
impl<T: Ord> BinaryHeap<T> {
    fn len(self) -> i64 {
        self.size
    }
    fn is_empty(self) -> bool {
        self.size <= 0
    }
    fn clear(mut self) {
        self.size = 0
    }
    fn push(mut self, val: T) {
        var idx = self.size
        if idx < self.data.len() {
            self.data[idx] = val
        } else {
            self.data.push(val)
        }
        self.size = idx + 1
        while idx > 0 {
            let parent = (idx - 1) >> 2
            let pv = self.data[parent]
            if Ord::cmp(val, pv) <= 0 {
                break
            }
            self.data[idx] = pv
            idx = parent
        }
        self.data[idx] = val
    }
    fn peek(self) -> Option<T> {
        if self.size <= 0 {
            return None
        }
        Some(self.data[0])
    }
    fn pop_or(mut self, default_val: T) -> T {
        let dlen = self.data.len()
        if self.size <= 0 || self.size > dlen {
            return default_val
        }
        let top = self.data[0]
        let new_len = self.size - 1
        self.size = new_len
        if new_len <= 0 {
            return top
        }
        let last = self.data[new_len]
        var idx: i64 = 0
        let full_limit = (new_len - 1) >> 2
        while idx < full_limit {
            let c0 = (idx << 2) + 1
            let gc = (c0 << 2) + 1
            if gc < new_len {
                __rt_prefetch_vec(self.data, gc)
                __rt_prefetch_vec(self.data, gc + 8)
            }
            let v0 = self.data[c0]
            let v1 = self.data[c0 + 1]
            let v2 = self.data[c0 + 2]
            let v3 = self.data[c0 + 3]
            let b01 = if Ord::cmp(v1, v0) > 0 { c0 + 1 } else { c0 }
            let m01 = if Ord::cmp(v1, v0) > 0 { v1 } else { v0 }
            let b23 = if Ord::cmp(v3, v2) > 0 { c0 + 3 } else { c0 + 2 }
            let m23 = if Ord::cmp(v3, v2) > 0 { v3 } else { v2 }
            let best = if Ord::cmp(m23, m01) > 0 { b23 } else { b01 }
            let best_v = if Ord::cmp(m23, m01) > 0 { m23 } else { m01 }
            self.data[idx] = best_v
            idx = best
        }
        let c0 = (idx << 2) + 1
        if c0 < new_len {
            var best = c0
            var best_v = self.data[c0]
            let c1 = c0 + 1
            if c1 < new_len {
                let v1 = self.data[c1]
                if Ord::cmp(v1, best_v) > 0 { best = c1; best_v = v1 }
                let c2 = c0 + 2
                if c2 < new_len {
                    let v2 = self.data[c2]
                    if Ord::cmp(v2, best_v) > 0 { best = c2; best_v = v2 }
                }
            }
            self.data[idx] = best_v
            idx = best
        }
        while idx > 0 {
            let parent = (idx - 1) >> 2
            let pv = self.data[parent]
            if Ord::cmp(last, pv) <= 0 {
                break
            }
            self.data[idx] = pv
            idx = parent
        }
        self.data[idx] = last
        top
    }
    fn pop(mut self) -> Option<T> {
        let dlen = self.data.len()
        if self.size <= 0 || self.size > dlen {
            return None
        }
        let top = self.data[0]
        let new_len = self.size - 1
        self.size = new_len
        if new_len <= 0 {
            return Some(top)
        }
        let last = self.data[new_len]
        var idx: i64 = 0
        let full_limit = (new_len - 1) >> 2
        while idx < full_limit {
            let c0 = (idx << 2) + 1
            let gc = (c0 << 2) + 1
            if gc < new_len {
                __rt_prefetch_vec(self.data, gc)
                __rt_prefetch_vec(self.data, gc + 8)
            }
            let v0 = self.data[c0]
            let v1 = self.data[c0 + 1]
            let v2 = self.data[c0 + 2]
            let v3 = self.data[c0 + 3]
            let b01 = if Ord::cmp(v1, v0) > 0 { c0 + 1 } else { c0 }
            let m01 = if Ord::cmp(v1, v0) > 0 { v1 } else { v0 }
            let b23 = if Ord::cmp(v3, v2) > 0 { c0 + 3 } else { c0 + 2 }
            let m23 = if Ord::cmp(v3, v2) > 0 { v3 } else { v2 }
            let best = if Ord::cmp(m23, m01) > 0 { b23 } else { b01 }
            let best_v = if Ord::cmp(m23, m01) > 0 { m23 } else { m01 }
            self.data[idx] = best_v
            idx = best
        }
        let c0 = (idx << 2) + 1
        if c0 < new_len {
            var best = c0
            var best_v = self.data[c0]
            let c1 = c0 + 1
            if c1 < new_len {
                let v1 = self.data[c1]
                if Ord::cmp(v1, best_v) > 0 { best = c1; best_v = v1 }
                let c2 = c0 + 2
                if c2 < new_len {
                    let v2 = self.data[c2]
                    if Ord::cmp(v2, best_v) > 0 { best = c2; best_v = v2 }
                }
            }
            self.data[idx] = best_v
            idx = best
        }
        while idx > 0 {
            let parent = (idx - 1) >> 2
            let pv = self.data[parent]
            if Ord::cmp(last, pv) <= 0 {
                break
            }
            self.data[idx] = pv
            idx = parent
        }
        self.data[idx] = last
        Some(top)
    }
}
fn std_collections__heap_new<T: Ord>() -> BinaryHeap<T> {
    BinaryHeap<T> { data: Vec<T>::new(), size: 0 }
}
fn std_collections__heap_with_capacity<T: Ord>(cap: i64) -> BinaryHeap<T> {
    BinaryHeap<T> { data: Vec<T>::with_capacity(cap), size: 0 }
}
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
        source: r#"
fn std_json__next_idx(tape: Slice<i64>, idx: i64) -> i64 {
    if idx < 0 || idx >= tape.len() { return tape.len() }
    let entry = tape[idx]
    let tag = (entry >> 56) & 255
    if tag == 1 || tag == 2 {
        (entry >> 28) & 0x0fffffff
    } else {
        idx + 1
    }
}
struct JsonVal {
    tape: Slice<i64>,
    raw: Slice<u8>,
    idx: i64,
}
impl JsonVal {
    fn is_valid(self) -> bool {
        self.idx >= 0 && self.idx < self.tape.len()
    }
    fn kind(self) -> i64 {
        if self.idx < 0 || self.idx >= self.tape.len() { return 0 }
        (self.tape[self.idx] >> 56) & 255
    }
    fn is_arr(self) -> bool { self.kind() == 1 }
    fn is_obj(self) -> bool { self.kind() == 2 }
    fn is_str(self) -> bool { self.kind() == 3 }
    fn is_bool(self) -> bool {
        let k = self.kind()
        k == 4 || k == 5
    }
    fn is_null(self) -> bool { self.kind() == 6 }
    fn is_num(self) -> bool { self.kind() == 7 }
    fn len(self) -> i64 {
        let k = self.kind()
        if k == 1 || k == 2 {
            self.tape[self.idx] & 0x0fffffff
        } else {
            0
        }
    }
    fn at(self, target: i64) -> JsonVal {
        let n = self.len()
        if self.kind() != 1 || target < 0 || target >= n {
            return JsonVal { tape: self.tape, raw: self.raw, idx: -1 }
        }
        var cur = self.idx + 1
        var i: i64 = 0
        while i < target {
            cur = std_json__next_idx(self.tape, cur)
            i += 1
        }
        JsonVal { tape: self.tape, raw: self.raw, idx: cur }
    }
    fn get(self, key: str) -> JsonVal {
        let n = self.len()
        if self.kind() != 2 || n <= 0 {
            return JsonVal { tape: self.tape, raw: self.raw, idx: -1 }
        }
        var cur = self.idx + 1
        var i: i64 = 0
        while i < n && cur + 1 < self.tape.len() {
            let key_off = self.tape[cur] & 0x00ffffffffffffff
            let val_idx = cur + 1
            if __rt_json_tape_key_eq(self.raw, key_off, key) {
                return JsonVal { tape: self.tape, raw: self.raw, idx: val_idx }
            }
            cur = std_json__next_idx(self.tape, val_idx)
            i += 1
        }
        JsonVal { tape: self.tape, raw: self.raw, idx: -1 }
    }
    fn key_at(self, target: i64) -> str {
        let n = self.len()
        if self.kind() != 2 || target < 0 || target >= n { return "" }
        var cur = self.idx + 1
        var i: i64 = 0
        while i < target && cur + 1 < self.tape.len() {
            cur = std_json__next_idx(self.tape, cur + 1)
            i += 1
        }
        if cur >= self.tape.len() { return "" }
        let key_off = self.tape[cur] & 0x00ffffffffffffff
        __rt_json_tape_unescape(self.raw, key_off)
    }
    fn val_at(self, target: i64) -> JsonVal {
        let n = self.len()
        if self.kind() != 2 || target < 0 || target >= n {
            return JsonVal { tape: self.tape, raw: self.raw, idx: -1 }
        }
        var cur = self.idx + 1
        var i: i64 = 0
        while i < target && cur + 1 < self.tape.len() {
            cur = std_json__next_idx(self.tape, cur + 1)
            i += 1
        }
        let val_idx = cur + 1
        if val_idx >= self.tape.len() {
            return JsonVal { tape: self.tape, raw: self.raw, idx: -1 }
        }
        JsonVal { tape: self.tape, raw: self.raw, idx: val_idx }
    }
    fn as_bool_or(self, def: bool) -> bool {
        let k = self.kind()
        if k == 4 { return true }
        if k == 5 { return false }
        def
    }
    fn as_i64_or(self, def: i64) -> i64 {
        if self.kind() != 7 { return def }
        let off = self.tape[self.idx] & 0x00ffffffffffffff
        __rt_json_tape_i64(self.raw, off, def)
    }
    fn as_f64_or(self, def: f64) -> f64 {
        if self.kind() != 7 { return def }
        let off = self.tape[self.idx] & 0x00ffffffffffffff
        __rt_json_tape_f64(self.raw, off, def)
    }
    fn as_str_or(self, def: str) -> str {
        if self.kind() != 3 { return def }
        let off = self.tape[self.idx] & 0x00ffffffffffffff
        __rt_json_tape_unescape(self.raw, off)
    }
    fn get_str(self, key: str, def: str) -> str { self.get(key).as_str_or(def) }
    fn get_i64(self, key: str, def: i64) -> i64 { self.get(key).as_i64_or(def) }
    fn get_f64(self, key: str, def: f64) -> f64 { self.get(key).as_f64_or(def) }
    fn get_bool(self, key: str, def: bool) -> bool { self.get(key).as_bool_or(def) }
    fn stringify(self) -> str {
        if !self.is_valid() { return "" }
        __rt_json_tape_stringify(self.tape, self.raw, self.idx)
    }
}
struct JsonDoc {
    tape: Vec<i64>,
    view: Slice<u8>,
    owned: Vec<u8>,
}
impl JsonDoc {
    fn is_valid(self) -> bool {
        self.tape.len() > 0
    }
    fn kind(self) -> i64 {
        if self.tape.len() == 0 { return 0 }
        (self.tape[0] >> 56) & 255
    }
    fn len(self) -> i64 {
        if self.tape.len() == 0 { return 0 }
        let k = (self.tape[0] >> 56) & 255
        if k == 1 || k == 2 {
            self.tape[0] & 0x0fffffff
        } else {
            0
        }
    }
    fn root(self) -> JsonVal {
        let raw_view = if self.owned.len() > 0 { self.owned[0..self.owned.len()] } else { self.view }
        let root_idx: i64 = if self.tape.len() > 0 { 0 } else { -1 }
        JsonVal { tape: self.tape[0..self.tape.len()], raw: raw_view, idx: root_idx }
    }
    fn at(self, target: i64) -> JsonVal { self.root().at(target) }
    fn get(self, key: str) -> JsonVal { self.root().get(key) }
    fn get_str(self, key: str, def: str) -> str { self.root().get_str(key, def) }
    fn get_i64(self, key: str, def: i64) -> i64 { self.root().get_i64(key, def) }
    fn get_f64(self, key: str, def: f64) -> f64 { self.root().get_f64(key, def) }
    fn get_bool(self, key: str, def: bool) -> bool { self.root().get_bool(key, def) }
    fn stringify(self) -> str { self.root().stringify() }
}
fn std_json__parse_bytes(data: Slice<u8>) -> JsonDoc {
    JsonDoc { tape: __rt_json_parse_tape(data), view: data, owned: Vec<u8>::new() }
}
fn std_json__parse_owned(take raw: Vec<u8>) -> JsonDoc {
    let t = __rt_json_parse_tape(raw[0..raw.len()])
    JsonDoc { tape: t, view: __rt_empty_u8_slice(), owned: raw }
}
fn std_json__parse(s: str) -> JsonDoc {
    std_json__parse_owned(__rt_str_to_u8_vec(s))
}
fn std_json__validate(s: str) -> bool {
    let n = str_len(s)
    var depth: i64 = 0
    var in_str = false
    var esc = false
    var seen = false
    for i in 0..n {
        let c = str_byte_at(s, i)
        if in_str {
            if esc {
                esc = false
            } else if c == 92 {
                esc = true
            } else if c == 34 {
                in_str = false
            }
        } else if c == 32 || c == 9 || c == 10 || c == 13 {
        } else {
            seen = true
            if c == 34 {
                in_str = true
            } else if c == 123 || c == 91 {
                depth += 1
            } else if c == 125 || c == 93 {
                depth -= 1
                if depth < 0 { return false }
            }
        }
    }
    seen && !in_str && depth == 0
}
fn std_json__count_keys(s: str) -> i64 {
    let n = str_len(s)
    var keys: i64 = 0
    var in_str = false
    var esc = false
    for i in 0..n {
        let c = str_byte_at(s, i)
        if in_str {
            if esc {
                esc = false
            } else if c == 92 {
                esc = true
            } else if c == 34 {
                in_str = false
            }
        } else if c == 34 {
            in_str = true
        } else if c == 58 {
            keys += 1
        }
    }
    keys
}
fn std_json__get_str(json: str, key: str) -> str { json_get_str(json, key) }
fn std_json__get_i64(json: str, key: str, default: i64) -> i64 { json_get_i64(json, key, default) }
fn std_json__escape(s: str) -> str { json_escape(s) }
fn std_json__query_str(data: Slice<u8>, path: str) -> str { __rt_json_query_path_str(data, path) }
fn std_json__query_i64(data: Slice<u8>, path: str, default: i64) -> i64 { __rt_json_query_path_i64(data, path, default) }
fn std_json__stream_sum_i64(data: Slice<u8>, array_path: str, sum_key: str) -> i64 { __rt_json_stream_sum_i64(data, array_path, sum_key) }
fn std_json__stream_sum_f64(data: Slice<u8>, array_path: str, sum_key: str) -> f64 { __rt_json_stream_sum_f64(data, array_path, sum_key) }
fn std_json__stream_count_eq(data: Slice<u8>, array_path: str, filter_key: str, filter_val: str) -> i64 { __rt_json_stream_count_eq_str(data, array_path, filter_key, filter_val) }
fn std_json__stream_filter_sum_i64(data: Slice<u8>, array_path: str, filter_key: str, filter_val: str, sum_key: str) -> i64 { __rt_json_stream_filter_sum_i64(data, array_path, filter_key, filter_val, sum_key) }
fn std_json__par_ndjson_filter_sum_i64(data: Slice<u8>, filter_key: str, filter_val: str, sum_key: str) -> i64 { __rt_json_par_ndjson_filter_sum_i64(data, filter_key, filter_val, sum_key) }
"#,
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
