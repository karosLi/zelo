# Zelo v1.2 (Experimental)

**An experimental, zero-GC, data-oriented compute & GPU kernel language for Apple Silicon — featuring embeddable C ABI zero-copy libraries, Miné Octagon static bounds verification, algebraic capabilities, and a dual-tier Direct ARM64 + LLVM 22 / Metal 4 backend.**

Repository: [`https://github.com/kiln-sh/Zelo`](https://github.com/kiln-sh/Zelo) · [15-Minute Tour](docs/TOUR.md) · [Architecture](docs/ARCHITECTURE.md) · [Security Model](SECURITY.md) · [Changelog](CHANGELOG.md)

> **Project Maturity & Realistic Scope**: Zelo is an early-stage experimental compiler written in Rust with **zero external Cargo dependencies**. Its practical sweet spot is **embeddable Apple Silicon batch compute kernels** (SoA `table`, zero-copy `Slice<T>`, 16 KiB VM-page-aligned Unified Memory, Metal 4 compute/GEMM) invoked from C or Rust hosts via `zelo build --lib`. It is **not** a general-purpose replacement for Rust/C++ or a desktop UI framework (it has no Objective-C/AppKit/CoreText/IME bindings, no Metal render/swapchain pipeline, and no async runtime).

---

## Core Architecture

- **Embeddable C ABI (`zelo build --lib`) — Zero-Copy Host Integration**:
  - Compiles `pub fn` kernels into a self-contained `.dylib` / `.a` plus a generated C99/C++ `.h` header (`ZeloSlice_<T>`, `ZeloTable_<Name>`, `ZeloStruct_<Name>`).
  - Exports 16 KiB Apple Silicon VM-page-aligned Unified Memory helpers (`zelo_alloc_unified`, `zelo_free_unified`) and `zelo_gpu_sync()`, with `@llvm.global_ctors` auto-registration for embedded AOT Metal `.metallib` shaders.
  - Verified end-to-end from both C (`clang -O3 -Wall -Wextra -Werror`) and Rust (`rustc -O`) hosts in [`examples/c_abi_embed/`](examples/c_abi_embed/).
- **Static Verification & Differential Fuzzing Oracle**:
  - **Miné Octagon / DBM Verifier**: Statically proves loop/slice bounds and divisor safety (`requires` / `ensures` contracts checked statically + O(1) runtime traps).
  - **Algebraic Capabilities & Ownership**: Compile-time least-privilege effects (`with io`, `with fs.Read`, `with net.Listen`), affine `take`, static `par` data-race checking (`E0304`), zero-copy `Slice<T>` escape/immutability/borrow safety (`E0302`/`E0305`), and deterministic RAII Drop + scoped string arena.
  - **`--no-proof-elision` Oracle & Differential Fuzzer**: [`crates/zelo-cli/tests/differential_fuzz.rs`](crates/zelo-cli/tests/differential_fuzz.rs) tests **76 randomized cases** (66 valid kernels + 10 dynamic-trapping programs; 430 elided bounds + 55 elided div0) across `--dev`, `--release`, and `--release --no-proof-elision` (full runtime checks), asserting bit-exact parity.
- **Dual-Tier Compilation (`--dev` Direct ARM64 + `--release` LLVM 22 / Metal 4)**:
  - **Fast Tier (`--dev` / `--jit`)**: Directly emits self-signed ARM64 + 128-bit NEON Mach-O (`16.6 KB`, ~3–4 ms CLI / < 1 ms in-process) for the core scalar/`table`/`Vec`/`Slice`/`struct`/`enum`/closure/trait subset, and automatically falls back to in-process LLVM 22 `-O1` for GPU, `par`, CLI-arg, HTTP, FS, and math-runtime programs.
  - **Release Tier (`--release`)**: Lazily `dlopen`s LLVM 22 (`libLLVM.dylib`) in-process (`default<O3>` + `-mcpu=native`) with 1D/2D `gpu for`, on-chip `shared` threadgroup SRAM tiles, and Metal 4 Neural Accelerator FP16/FP32/Q8_0/Q4_0 GEMM/GEMV.
- **Core Language & Tooling**:
  - `trait` & `impl Trait for Type` (including default methods, `Self`, primitives, `Vec<T>`, conditional generic bounds, concrete specializations), zero-cost monomorphized closures (`|x| ...`, `fn(...) -> ...`), zero-copy `Slice<T>`, `enum`/`match`, `Option`/`Result`/`?`, `Map<K, V>`, SoA `table`, multi-file modules, SHA-256 build cache, `zelo test`, `zelo bench`, `zelo fmt`, `zelo doc`, `zelo lsp`, `zelo pkg`, and 11 embedded `std.*` modules.

---

## Honest Benchmarks on Apple M5 Pro (Zero-Hype Industry Baselines)

All measurements below were collected on **Apple M5 Pro (15 cores, 48 GiB Unified Memory, macOS 26.7.3)** via [`benchmarks/serious_baselines.py`](benchmarks/serious_baselines.py) (raw JSON + bit-exact checksums in [`benchmarks/results_serious_m5pro.json`](benchmarks/results_serious_m5pro.json)). Both wins and losses are reported as measured.

### 1. Compiler Speed & Runtime vs Apple Clang 21 & Rustc 1.90

| Workload | Toolchain / Mode | Cold Compile (ms) | Warm Cache (ms) | Binary Size | Runtime Median (ms) | Honest Notes |
|---|---|---:|---:|---:|---:|---|
| **`lcg_loop`** (50M integer iters) | `zelo --dev` (Direct ARM64) | **3.09** | 3.10 | **16.7 KB** | 318.63 | ~15× faster compile than `clang -O0`, ~5× slower runtime vs `-O3` |
| | `zelo --release` (LLVM 22 `-O3`) | 47.80 | 3.85 | 50.9 KB | **62.12** | Parity with Clang/Rustc `-O3` |
| | `clang -O0` / `-O3 -mcpu=native` | 47.15 / 49.98 | n/a | 33.5 KB | 62.74 / 63.16 | |
| | `rustc -O0` / `-O3 -C target-cpu=native` | 72.62 / 91.43 | n/a | 460 KB | 127.52 / 63.12 | |
| **`soa_physics`** (10M FP64 SoA × 5) | `zelo --dev` (Direct ARM64 NEON) | **3.36** | 2.96 | **16.7 KB** | 124.67 | 1 auto-NEON loop (8.2× faster than `rustc -O0`, 1.5× slower than `clang -O0`) |
| | `zelo --release` (LLVM 22 `-O3`) | 55.94 | 3.64 | 34.4 KB | **27.21** | Ahead of `clang -O3` (35.04 ms) & `rustc -O3` (32.21 ms) via Octagon + aligned SoA |
| | `clang -O0` / `-O3 -mcpu=native` | 49.44 / 60.11 | n/a | 33.6 KB | 82.72 / 35.04 | |
| | `rustc -O0` / `-O3 -C target-cpu=native` | 80.85 / 108.76 | n/a | 460 KB | 1,020.88 / 32.21 | |
| **`vec_struct_hash`** (2M `Vec::push` + struct) | `zelo --dev` (Direct ARM64) | **3.53** | 3.16 | **16.7 KB** | 22.93 | Faster than `rustc -O0` (32.56 ms), slower than `clang -O0` (10.18 ms) |
| | `zelo --release` (LLVM 22 `-O3`) | 49.12 | 3.17 | 51.3 KB | 17.54 | **2.1×–2.4× slower** than `clang -O3` (8.41 ms) & `rustc -O3` (7.43 ms) due to dynamic `Vec::push` growth overhead |
| | `clang -O0` / `-O3 -mcpu=native` | 47.94 / 52.71 | n/a | 33.6 KB | 10.18 / 8.41 | |
| | `rustc -O0` / `-O3 -C target-cpu=native` | 73.99 / 98.35 | n/a | 460 KB | 32.56 / **7.43** | |

- **Direct ARM64 Coverage Disclosure**: Across all **14 executable examples** in `examples/` (`examples/c_abi_embed/kernel.zl`, `safetensors.zl`, and `tokenizer.zl` are library modules), **5 / 14 (35.7%)** compile natively via Direct ARM64 Mach-O (`3.3–4.1 ms` CLI, `16.6 KB`), while **9 / 14 (64.3%)** fall back to in-process LLVM 22 `-O1` (`47–195 ms`) due to Metal GPU, `par`, CLI `arg_*`, HTTP/FS/JSON, or C-math runtime builtins.

### 2. Apple Silicon GPU GEMM vs Apple Native `MPSMatrixMultiplication` & `Accelerate` AMX

Bit-exact verified against independent reference checksums (`benchmarks/mps_gemm_bench.m`, `benchmarks/accelerate_gemm_bench.c`):

| Shape & Precision | Backend | 1× Sync (ms) | 1× Sync (TFLOP/s) | 10× Batched (ms) | 10× Batched (TFLOP/s) |
|---|---|---:|---:|---:|---:|
| **`1024×1024` FP16→FP32** | **Zelo Metal 4 (`mpp::matmul2d`)** | 0.321 | 6.68 | **0.107** | **20.06** |
| | Apple native MPS (FP16→FP32) | **0.262** | **8.20** | 0.116 | 18.47 |
| **`2048×2048` FP16→FP32** | **Zelo Metal 4 (`mpp::matmul2d`)** | 0.921 | 18.66 | 0.739 | 23.26 |
| | Apple native MPS (FP16→FP32) | **0.841** | **20.43** | **0.709** | **24.23** |
| **`1024×1024` FP32** | **Zelo Metal 4 (`mpp::matmul2d`)** | **0.545** | **3.94** | **0.370** | **5.80** |
| | Apple native MPS (FP32) | 0.638 | 3.37 | 0.389 | 5.52 |
| | Apple `Accelerate` AMX (`cblas_sgemm`) | 1.267 | 1.70 | n/a | n/a |
| **`2048×2048` FP32** | **Zelo Metal 4 (`mpp::matmul2d`)** | **2.935** | **5.85** | **2.759** | **6.23** |
| | Apple native MPS (FP32) | 3.092 | 5.56 | 2.861 | 6.01 |
| | Apple `Accelerate` AMX (`cblas_sgemm`) | 10.024 | 1.71 | n/a | n/a |

Zelo's Metal 4 MPP GEMM stands within **~4%** of Apple's own `MPSMatrixMultiplication` at `2048×2048` FP16 batched (`23.26` vs `24.23 TFLOP/s`) and slightly edges MPS on `1024` FP16 batched and FP32.

### 3. Real Open-Source LLM (`SmolLM2-135M-Instruct`, 30 layers, vocab 49,152) vs `llama.cpp`

Head-to-head `pp=64, tg=64` on **real HuggingFace `SmolLM2-135M-Instruct`** (`bartowski/SmolLM2-135M-Instruct-GGUF` for `llama-bench` build 13018 Metal 4 vs `examples/llm/qwen_metal4.zl` converted via `examples/llm/convert_hf.py`; identical greedy outputs across F16/Q8_0/Q4_0):

| Quant | Engine | Size (MiB) | Load (ms) | Prefill (tok/s) | Decode (tok/s) | Gap vs `llama.cpp` |
|---|---|---:|---:|---:|---:|---|
| **F16** | Zelo Metal 4 (`qwen_metal4.zl`) | 256.66 | 393 | 2,235 | 72.5 | 4.2× slower prefill / 5.6× slower decode |
| | `llama.cpp` (`llama-bench` MTL) | 258.34 | — | **9,283** | **405.1** | baseline |
| **Q8_0** | Zelo Metal 4 (`qwen_metal4.zl`) | 161.76 | 403 | 1,003 | 72.8 | 10.4× slower prefill / 6.9× slower decode |
| | `llama.cpp` (`llama-bench` MTL) | 138.10 | — | **10,422** | **501.7** | baseline |
| **Q4_0** | Zelo Metal 4 (`qwen_metal4.zl`) | 111.14 | 401 | 964 | 71.6 | 11.1× slower prefill / 8.1× slower decode |
| | `llama.cpp` (`llama-bench` MTL) | 87.64 | — | **10,719** | **578.2** | baseline |

**Known Engineering Bottlenecks (Why Zelo currently trails `llama.cpp` by 5.6×–8.1× on 135M decode)**:
1. ~540 unfused micro-kernel dispatches per token across 30 layers (making 135M decode dispatch-bound rather than DRAM bandwidth-bound, hence flat ~72 tok/s across F16/Q8_0/Q4_0).
2. Single-thread GPU RMSNorm (`gpu for row in 0..1`) instead of simdgroup-parallel reduction.
3. Per-dispatch MSL string hashing and ObjC allocations in `runtime/zelo_metal.m` for user `gpu for` kernels.
4. 3-pass unfused GQA over FP32 KV-cache instead of fused FlashDecoding over FP16 KV-cache.
5. Tied FP16 LM head (~54 MiB) + Split-K barrier GEMV instead of barrier-free `simd_sum` matvec; lazy PSO warmup currently timed inside prefill.

---

## Embedding Zelo Kernels in C and Rust (`zelo build --lib`)

```sh
# 1. Compile Zelo CPU SoA + Metal 4 GPU kernels into a C ABI dylib + header
./target/release/zelo build --lib --release examples/c_abi_embed/kernel.zl -o /tmp/libzelo_embed.dylib
# Emits: /tmp/libzelo_embed.dylib + /tmp/libzelo_embed.h

# 2. Link & run from C (16 KiB unified zero-copy buffers, CPU -> Metal 4 GPU -> CPU)
clang -O3 -Wall -Wextra -Werror examples/c_abi_embed/host.c \
  -I/tmp -L/tmp -lzelo_embed -Wl,-rpath,/tmp -o /tmp/zelo_c_host && /tmp/zelo_c_host

# 3. Link & run the exact same dylib from Rust (zero Cargo deps)
rustc -O examples/c_abi_embed/rust_host.rs \
  -L native=/tmp -l dylib=zelo_embed -C link-arg=-Wl,-rpath,/tmp -o /tmp/zelo_rust_host && /tmp/zelo_rust_host
```

Verified on Apple M5 Pro (`n = 8192` `f32`, `zero_copy=1`, `aligned_16k=1`, `max_err=0.000000`): CPU SoA step **7.0 µs**, CPU dot over GPU-written unified slice **1.0 µs**, bit-exact `dot=20484.125000` across C and Rust hosts.

---

## Install

### From Source (Zero External Cargo Dependencies)

```sh
git clone https://github.com/kiln-sh/Zelo.git && cd Zelo
cargo build --release
cargo test --release --workspace
```

### Homebrew (macOS / Linux)

```sh
brew install --formula packaging/homebrew/zelo.rb
```

### VS Code Extension (`.vsix`)

```sh
python3 scripts/package_vsix.py --out zelo-vscode-v1.2.0.vsix
code --install-extension zelo-vscode-v1.2.0.vsix
```

---

## Documentation

- [**15-Minute Tour (`docs/TOUR.md`)**](docs/TOUR.md) — language tour covering `trait`, closures, `Slice<T>`, `impl`, `Option`/`Result`/`?`, `Vec`/`Map`/`table`, Octagon proofs, capabilities, Metal 4 GPU, and CLI workflows.
- [**Compiler & Runtime Architecture (`docs/ARCHITECTURE.md`)**](docs/ARCHITECTURE.md) — 6-crate workspace, Dual-Tier Direct ARM64 + LLVM 22, Miné Octagon DBM, Metal 4 Neural Accelerator + Q8_0/Q4_0 GEMV, C ABI, and SHA-256 build cache.
- [**Security Model & Hardening (`SECURITY.md`)**](SECURITY.md) — memory safety, race-free `par`, sound contracts, deterministic RAII Drop + scoped string arena, Metal 4 GPU bounds, hardened HTTP/SSE, and `zelo.toml` supply-chain sandboxing.
- [**Changelog (`CHANGELOG.md`)**](CHANGELOG.md) — complete release history from `v0.4.0` to `v1.2.0`.

## Quick Start & Verification

```sh
# Full test suite + 76-case dual-backend & proof-elision differential fuzzer + C/Rust FFI embedding
cargo test --release --workspace

# Run reproducible Clang / Rustc / Apple MPS / Accelerate / llama.cpp baseline suite
python3 benchmarks/serious_baselines.py

# Pure-Zelo Metal 4 LLM & OpenAI-compatible SSE `/v1/chat/completions` server (Q4_0/Q8_0/FP16)
python3 examples/llm/export_test_model.py --out /tmp/zelo_llm --preset tiny --quant q4_0 --verify
./target/release/zelo build --release examples/llm/openai_server.zl -o /tmp/zelo_srv
/tmp/zelo_srv /tmp/zelo_llm/model.safetensors /tmp/zelo_llm/tokenizer.txt 8080 0
```
