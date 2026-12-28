# Zelo v0.4

**199× faster direct ARM64 compilation. 1,598× Apple Silicon Metal 4 Neural Accelerator GPU compute. True Octagon static proofs.**

Repository: [`https://github.com/kiln-sh/Zelo`](https://github.com/kiln-sh/Zelo)

Zelo (`.zl`, CLI `zelo`) is a compiled, zero-GC, capability-tracked, data-oriented systems & GPU programming language written in Rust (**zero external Cargo dependencies**) with a dual-tier Direct ARM64 + Apple Silicon Metal 4 GPU architecture:

- **Fast Tier (`--dev` / `--jit` / `--supercompile`) — Zero External Toolchain**:
  - Directly emits AArch64 + **128-bit NEON SIMD (`FMLA.2D`/`FADD.2D`/`FMUL.4S`/`ADD.2D`)** machine code with zero `clang`, `ld`, `codesign`, `wasm-ld`, or LLVM!
  - Natively compiles **`enum` / exhaustive `match`**, **`f"..."` string interpolation**, **`s[a..b]` slicing**, **`str` concat/eq/len/I/O** (pure zero-libc Darwin `SYS_write`), **`Vec<T>`** (`::new`/`::with_capacity`/`::zeroed`/`.len()`/`.push()` via zero-libc `SYS_mmap`, auto-NEON over `Vec`), **monomorphized `struct`s**, and **SoA `table`** into Apple Silicon `MAP_JIT` or self-signed ARM64 Mach-O (embedded SHA-256 `LC_CODE_SIGNATURE`), **139 B+** Linux x86-64 ELF, and Wasm32 1.0 in **0.24–0.56 ms/file**.
- **Peak CPU & Metal 4 GPU Tier (`--release`)**:
  - Lazily `dlopen`s LLVM 22 (`libLLVM.dylib`) in-process with `ptr noalias align 64` vectorization for SoA `table` + `par for` / `par reduce` across heterogeneous P+E CPU cores (work-stealing pool).
  - First-class **`f16`** half-precision type (`Vec<f16>`, LLVM `half`, Metal `half` — zero-copy Unified Memory layout).
  - **1D `gpu for` / `gpu reduce`**, **2D `gpu for (r, c) in r0..r1, c0..c1`** (with Octagon 2D stride bounds proofs), and **user-programmable on-chip `shared` threadgroup tiles** (`shared tile: [T; R, C]`, `gpu_local_r/c()`, `gpu_barrier()`).
  - **Apple Silicon Metal 4 Neural Accelerator GEMM** (`mpp::tensor_ops::matmul2d` on macOS 26+ with Metal 3 `simdgroup_float8x8` fallback): `gpu_matmul_f16` (`128×128` 8-simdgroup FP16→FP32) and `gpu_matmul_f32` (`64×64` 4-simdgroup FP32), backed by zero-copy Unified Memory + **persistent `MTLBinaryArchive` disk cache** + embedded AIR64 `.metallib`.
- **Full Developer Tooling**:
  - `zelo lsp`: Zero-dependency LSP 3.17 JSON-RPC 2.0 server with live Octagon/DBM diagnostics, hover proof witnesses, `/* DBM proved */` inlay hints, completions, and document symbols.
  - `zelo new` / `zelo pkg`: Manifest (`zelo.toml`) with per-dependency capability allowlist sandboxing and deterministic SHA-256 `zelo.lock`.
  - **9 Embedded Standard Library Modules (`use std.*`)**: `std.math`, `std.bits`, `std.hash`, `std.crypto`, `std.sort`, `std.collections`, `std.str`, `std.json`, `std.io`.

## Verified Head-to-Head Results vs Official Grace `0.2.11` (Apple M5 Pro, 15-Core CPU + 16-Core Metal 4 GPU)

Full raw JSON report: [`benchmarks/results_m5pro.json`](benchmarks/results_m5pro.json) (all runtime `argv` compute checksums verified bit-exact or within `2.6e-6` FP32-vs-FP64 tolerance).

| Suite / Benchmark | Grace `0.2.11` | Zelo `0.4.0` | Speedup / Advantage |
|---|---:|---:|---:|
| **Dev Compile (`tail_lcg`, direct Mach-O/file)** | 48.19 ms | **0.242 ms** | **199.1×** (zero LLVM/clang/ld) |
| **Dev Compile (`enum`+`match`+`f"..."`+`slice`/file)** | 48.19 ms | **0.391 ms** | **123.2×** (zero LLVM!) |
| **Dev Compile (generics+`Vec`+`struct`+7 proofs/file)** | 48.19 ms | **0.559 ms** | **86.2×** (zero LLVM!) |
| **15-Core CPU Suite B (6/6 wins, 100% EXACT)** | geomean 1.00× | **5.39× geomean** | Peak `physics_f64_50m`: **20.78×** |
| **Metal 4 GPU End-to-End Suite E (5/5 wins, incl. init)** | geomean 1.00× | **7.81× geomean** | `gpu_physics_400m`: **26.89×**, `gpu_gemm_1024`: **13.02×** |
| **Metal 4 `shared [i64; 18, 18]` SRAM 2D Stencil (`2048²×20`)** | 115.06 ms | **44.20 ms** | **2.6×** (100% EXACT, user-written SRAM tile) |
| **Metal 4 GPU Steady-State Physics (`100M × 32`)** | 2,695.81 ms | **12.09 ms** | **223.0×** |
| **Metal 4 Neural Accel FP16 GEMM (`1024×1024`, EXACT)** | 566.70 ms | **0.628 ms** | **902.4×** (**3.42 TFLOP/s**) |
| **Metal 4 Neural Accel FP32 GEMM (`2048×2048`, EXACT)** | 4,615.59 ms | **3.50 ms** | **1,319.1×** (**4.91 TFLOP/s**) |
| **Metal 4 Neural Accel FP16 GEMM (`2048×2048`, EXACT)** | 4,615.59 ms | **2.889 ms** | **1,597.6×** (**5.95 TFLOP/s**, peak **12.83 TFLOP/s**) |
| **Static Bounds Proofs (Suite C)** | 1 / 9 | **9 / 9** | True Miné Octagon/DBM (`18–111 µs`) |
| **Supercompile Linux x86-64 ELF** | 142 B+ | **150 B** (139 B base) | + macOS ARM64 signed Mach-O (16,640 B) & Wasm32 (61 B) |

## Quick Start

```sh
cargo build --release
cargo test --release

# Direct ARM64 Mach-O (< 0.5 ms, ZERO LLVM) for enum/match/f-string/slice, Vec<T>.push(), struct & NEON SIMD
./target/release/zelo build --dev examples/direct_enum_str_match.zl -o /tmp/enum_demo && /tmp/enum_demo
./target/release/zelo run --jit examples/direct_vec_struct_neon.zl
./target/release/zelo run --jit examples/octagon_generics.zl

# Metal 4 Neural Accelerator FP16 GEMM + User-Programmable `shared` SRAM 2D Stencil
./target/release/zelo build --release examples/gpu_fp16_shared.zl -o /tmp/gpu_fp16 && /tmp/gpu_fp16 2048
./target/release/zelo proofs examples/gpu_gemm_2d.zl

# Embedded Standard Library, Package Manager & LSP Server
./target/release/zelo build --release examples/stdlib_showcase.zl -o /tmp/stdlib_demo && /tmp/stdlib_demo
./target/release/zelo pkg std
./target/release/zelo new my_app
./target/release/zelo lsp

# Reproducible Apple Silicon Head-to-Head Benchmarks vs Official Grace 0.2.11
python3 benchmarks/vs_grace.py
```
