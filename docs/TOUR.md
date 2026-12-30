# A 15-Minute Tour of Zelo

Welcome to **Zelo** (`.zl`, CLI `zelo`) — a compiled, zero-GC, capability-tracked systems and Apple Silicon Metal 4 GPU programming language written in Rust with **zero external Cargo dependencies**.

By the end of this tour you will have written, verified, tested, formatted, benchmarked, and accelerated Zelo code on both CPU NEON SIMD and Apple Silicon Metal 4 GPU.

---

## 1. Hello World & Zero-LLVM Instant Compile

Create `hello.zl`:

```zelo
fn main() -> i64 with io {
    let name = "Zelo"
    let version = 1
    println(f"Hello, {name} v{version}.0!")
    0
}
```

Run it directly in-process via Apple Silicon ARM64 `MAP_JIT` — or build a self-signed native ARM64 Mach-O binary in **< 0.5 ms** with zero `clang`, `ld`, `codesign`, or LLVM:

```sh
zelo run --jit hello.zl
zelo build --dev hello.zl -o hello && ./hello
```

For peak CPU multicore and Metal 4 GPU codegen, pass `--release` (in-process LLVM 22 `-O3` + Metal 4 AOT):

```sh
zelo build --release hello.zl -o hello_opt && ./hello_opt
```

---

## 2. Values, Immutability, and Control Flow

- `let` declares an immutable binding; `var` declares a mutable binding.
- Primitive numeric types: `i64`, `i32`, `u64`, `u32`, `u8`, `f64`, `f32`, `f16` (native IEEE 754 half precision), `bool`, `str`.
- Short-circuit `&&` and `||`, `while`, `for i in 0..n` (exclusive) and `for i in 0..=n` (inclusive), tail-call `become`, and `f"..."` string interpolation.

```zelo
fn sum_squares(n: i64) -> i64 {
    var acc: i64 = 0
    for i in 1..=n {
        acc += i * i
    }
    acc
}
```

---

## 3. Structs, Generics, and `impl` Method Blocks

Zelo supports monomorphized generic structs and first-class `impl` blocks with value receivers (`self`), mutable receivers (`mut self`), and static associated functions (`Type::new(...)`):

```zelo
struct Vec2 {
    x: f64,
    y: f64,
}

impl Vec2 {
    fn new(x: f64, y: f64) -> Vec2 {
        Vec2 { x: x, y: y }
    }

    fn scale(mut self, k: f64) {
        self.x = self.x * k
        self.y = self.y * k
    }

    fn norm_sq(self) -> f64 {
        self.x * self.x + self.y * self.y
    }
}

fn main() -> i64 with io {
    var v = Vec2::new(3.0, 4.0)
    v.scale(2.0)
    println_f64(v.norm_sq()) // 100.0
    0
}
```

Generic `impl<T> Box<T>` works identically across both Direct ARM64 (`--dev` / `--jit`) and LLVM 22 (`--release`).

---

## 4. Enums, Exhaustive `match`, Built-in `Option`/`Result`, and `?`

Every Zelo file automatically has generic `Option<T>` (`Some(T)` | `None`) and `Result<T, E>` (`Ok(T)` | `Err(E)`) in scope, along with postfix `?` error propagation:

```zelo
fn parse_port(raw: str) -> Result<i64, str> {
    let p = str_to_i64(raw)
    if p <= 0 || p > 65535 {
        return Result<i64, str>::Err(f"invalid port: {raw}")
    }
    Result<i64, str>::Ok(p)
}

fn next_port(raw: str) -> Result<i64, str> {
    let base = parse_port(raw)?
    Result<i64, str>::Ok(base + 1)
}

fn main() -> i64 with io {
    match next_port("8080") {
        Result::Ok(port) => {
            println(f"listening on {port}")
            0
        },
        Result::Err(msg) => {
            println(f"error: {msg}")
            1
        },
    }
}
```

---

## 5. Collections: `Vec<T>`, `Map<K, V>`, and SoA `table`

### Contiguous `Vec<T>` & Auto-NEON
`Vec<T>` allocates contiguous storage (16 KiB VM-page-aligned for `>= 256 B` allocations so Metal 4 shares it zero-copy over Apple Silicon Unified Memory):

```zelo
fn dot_demo() -> f64 {
    var a = Vec<f64>::zeroed(4)
    var b = Vec<f64>::zeroed(4)
    for i in 0..4 {
        a[i] = (i + 1) as f64
        b[i] = 2.0
    }
    var sum: f64 = 0.0
    for i in 0..4 {
        sum += a[i] * b[i]
    }
    sum
}
```

Dynamic growth via `Vec<T>::new()`, `Vec<T>::with_capacity(n)`, and `.push(x)` is equally supported on both Direct ARM64 and LLVM 22.

### Polymorphic `Map<K, V>`
Open-addressing hash map supporting `i64` and `str` keys with 70% auto-rehash and tombstones on both Direct ARM64 and LLVM 22:

```zelo
var scores = Map<str, i64>::new()
scores.insert("alice", 95)
scores.insert("bob", 88)
if scores.has("alice") {
    let s = scores.get("alice")
}
```

### Structure-of-Arrays `table`
Declare column-oriented tables so SIMD vectorization and cache lines never load unused fields:

```zelo
table Particles {
    x: f64,
    y: f64,
    vx: f64,
    vy: f64,
}
```

---

## 6. Static Octagon/DBM Proofs (Zero-Overhead Safety)

Zelo runs a real **Miné Octagon / Difference-Bound Matrix (DBM)** abstract interpreter at compile time (`crates/zelo-verify`) to prove array bounds and non-zero divisors statically (`x - y <= c` and `x + y <= c`), eliminating runtime bounds checks with mathematical witnesses:

```zelo
fn binary_search(arr: Vec<i64>, target: i64) -> i64 {
    var lo: i64 = 0
    var hi: i64 = arr.len()
    while lo < hi {
        let mid = lo + (hi - lo) / 2
        let v = arr[mid] // statically proved: 0 <= mid < arr.len()
        if v == target {
            return mid
        }
        if v < target {
            lo = mid + 1
        } else {
            hi = mid
        }
    }
    -1
}
```

Inspect every proved site directly from the CLI:

```sh
zelo proofs examples/octagon_generics.zl
```

If an invariant is broken (e.g. `lo <= hi` or unguarded division by zero), Zelo emits a compile-time diagnostic (`E0501` / `E0502`) rather than failing silently at runtime.

---

## 7. Capabilities & Least-Privilege Sandboxing

Side effects are explicitly tracked in function signatures via `with ...`:

- `io` / `io.Stdout` — terminal output (`println`, `print`, etc.)
- `env` — command-line arguments (`arg_count`, `arg_i64`, `arg_str`)
- `clock` / `time.Clock` — monotonic nanosecond clock (`clock_ns`)
- `fs.Read` / `fs.Write` / `fs` — filesystem access (`use std.fs as fs`)
- `net.Listen` / `net.Connect` / `net` — TCP/HTTP sockets (`use std.http as http`)
- `ffi` — outbound `extern "C" fn` calls and raw pointer extraction (`.as_ptr()`, `.as_mut_ptr()`, `Ptr<T>::null()`)

Pure functions (no `with` clause) cannot perform I/O, mutate disk, open sockets, or call effectful functions. `gpu for` bodies are strictly enforced as pure — side-effecting calls inside GPU kernels are rejected at compile time.

---

## 8. Multicore CPU (`par`) & Apple Silicon Metal 4 GPU (`gpu`)

### Multicore Work-Stealing CPU Loops
```zelo
par for i in 0..n {
    out[i] = a[i] * b[i] + c[i]
}
```

### Metal 4 GPU 1D/2D Kernels & On-Chip `shared` SRAM Tiles
```zelo
gpu for (r, c) in 1..(n - 1), 1..(n - 1) {
    shared tile: [i64; 18, 18]
    let lr = gpu_local_r()
    let lc = gpu_local_c()
    tile[lr + 1, lc + 1] = src[r * n + c]
    gpu_barrier()
    dst[r * n + c] = (tile[lr, lc + 1] + tile[lr + 2, lc + 1]
                    + tile[lr + 1, lc] + tile[lr + 1, lc + 2]) / 4
}
```

### Metal 4 Simdgroup Row-Parallel `gpu for` & FP16 / Q8_0 / Q4_0 Matrix Multiply
1D `gpu for` loops with inner `Sum`, `Max`, or `Min` reductions automatically lower to 256-thread (8-simdgroup) hardware-shuffled `zl_gpu_rowpar_*` kernels, while matrix intrinsics operate directly on zero-copy 16 KiB-aligned Unified Memory `Vec<f16>` / `Vec<f32>` / `Vec<u8>` buffers:
- `gpu_matmul_f16(c, a, b, m, n, k)` / `gpu_matmul_f16_off(...)` — 128×128 8-simdgroup `mpp::tensor_ops::matmul2d` Prefill + high-occupancy Split-K=32 / `simd_shuffle_down` Decode GEMV (`M == 1`).
- `gpu_matmul_q8_off(...)` & `gpu_matmul_q4_off(...)` — 32-element Q8_0 (8-bit) and Q4_0 (4-bit) block-quantized cooperative `simdgroup_float8x8` Prefill GEMM + Decode GEMV.

See [`examples/transformer_metal4.zl`](../examples/transformer_metal4.zl) and [`examples/llm/openai_server.zl`](../examples/llm/openai_server.zl) for full end-to-end pure-Zelo Transformer and OpenAI-compatible HTTP LLM server implementations.

---

## 9. Multi-File Modules, Outbound `extern "C"` FFI, Host Bindings & 12 `std.*` Modules

Import local files or any of the **12 embedded `std.*` modules** (`math`, `bits`, `hash`, `crypto`, `sort`, `tensor`, `collections`, `str`, `fs`, `json`, `http`, `io`):

```zelo
use ./math_helpers as mh
use std.tensor as tensor
use std.crypto as crypto
use std.sort as sort
```

Call C libraries or Apple frameworks under the explicit `with ffi` capability firewall:

```zelo
@link("z")
@link_name("compress")
extern "C" fn z_compress(dest: MutPtr<u8>, mut dest_len: u64, src: Ptr<u8>, src_len: u64) -> i32 with ffi
```

Or export Zelo CPU/GPU kernels to C, Rust, Python (`UnifiedArray`), and Swift (`ZeloUnifiedBuffer<T>`) with zero-copy 16 KiB Unified Memory bindings and DWARF v4 `.dSYM` debug symbols:

```sh
ZELO_DSYM=1 zelo build --lib --release examples/c_abi_embed/kernel.zl \
  -o /tmp/libzelo_embed.dylib --emit-python /tmp/zelo_embed.py --emit-swift /tmp/zelo_swift
```

List all 12 built-in standard library modules:

```sh
zelo pkg std
```

---

## 10. All-in-One Developer CLI

```sh
zelo new my_app                              # Scaffold project with zelo.toml
zelo fix my_app.zl [--dry-run] [--json]      # Auto-apply compiler E0401 capability patches
zelo test                                    # Run @test functions in parallel/isolated mode
zelo bench benches/micro_bench.zl            # Run @bench functions (min/median/p95/ops/s)
zelo fmt --check examples tests benches      # Comment-preserving canonical formatter
zelo doc examples --std -o docs/api          # Generate Markdown + searchable HTML API docs
zelo proofs examples/octagon_generics.zl     # Print Octagon/DBM proof report + counterexamples
zelo lsp                                     # Start Language Server for VS Code / editors
```

---

## 11. Higher-Order Stream Fusion, SIMD/Static Regex & Algebraic Effects (`v1.7.0`–`v1.8.0`)

- **Zero-Alloc Stream Fusion**: Chain `.iter()` / `.bytes()` / `0..n` with `.map`, `.filter`, `.skip`, `.take`, `.enumerate`, `.inspect` into `.fold`, `.sum`, `.count`, `.min_or`, `.max_or`, `.any`, `.all`, `.for_each`, `.collect`, or multi-core `.par_sum`/`.par_count`/`.par_min`/`.par_max`. HIR deforestation eliminates intermediate `Vec` allocations and feeds closed-form loop detection.
- **NEON SIMD Regex & Compile-Time Static Regex DFAs (`std.regex`)**: Constant regex patterns compile directly at Zelo compile time into pure HIR byte DFAs (`crates/zelo-opt/src/static_regex.rs`) with byte-range compression and single-byte prefilters; dynamic patterns run on ARM64 NEON Teddy/two-byte prefiltered Byte-DFA + parallel `mmap` line scanning.
- **Zero-Alloc Streaming JSON (`std.json`)**: On-demand RFC 8259 streaming path queries, array aggregation, and multi-core NDJSON filter-sums without DOM allocation.
- **Zero-Cost Algebraic Effects**: Declare `effect Ask { fn ask() -> i64 }`, invoke `perform Ask.ask()`, and handle via `handle { ... } with Ask { ask() => ... }`. Monomorphized at compile time with zero heap closures or dynamic dispatch.
- **Direct ARM64 `--dev` / `--jit` Dynamic Runtime & `sret`**: Direct ARM64 supports `x8` (`sret`) aggregate returns (`Vec`/`Slice`/`Struct`) plus `__DATA,__got` + `LC_DYLD_INFO_ONLY` linkage to cached `libzelo_rt.dylib`, `libSystem`, and scalar/pointer `extern "C" fn`.
- **Self-Healing Diagnostics (`zelo fix`)**: Octagon DBM extracts concrete counterexample variable assignments for `E0501`–`E0504` and unproved sites in `zelo proofs --json`, while `zelo fix` deterministically coalesces and applies `E0401` capability patches.
- **Zero-Conversion Direct `.gguf` Metal 4 LLM Loader**: `examples/llm/qwen_metal4.zl` and `examples/llm/openai_server.zl` natively load `.gguf` v2/v3 weights (`F32`, `F16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q6_K`) and embedded GPT-2 BPE tokenizers directly without `convert_hf.py` or `tokenizer.txt`.

Next read: [Architecture & Compiler Internals (`docs/ARCHITECTURE.md`)](ARCHITECTURE.md).
