# Zelo v1.6 (Experimental)

**An experimental, zero-GC, data-oriented compute & GPU kernel language for Apple Silicon — featuring embeddable C / Rust / Python / Swift zero-copy libraries, capability-gated outbound C FFI, Miné Octagon static bounds verification, recursive RAII Drop + DWARF v4 debuggability, and a dual-tier Direct ARM64 + LLVM 22 / Metal 4 backend.**

Repository: [`https://github.com/kiln-sh/Zelo`](https://github.com/kiln-sh/Zelo) · [15-Minute Tour](docs/TOUR.md) · [Architecture](docs/ARCHITECTURE.md) · [Security Model](SECURITY.md) · [Changelog](CHANGELOG.md)

> **Project Maturity & Realistic Scope**: Zelo is an early-stage experimental compiler written in Rust with **zero external Cargo dependencies**. Its practical sweet spot is **embeddable Apple Silicon batch compute & GPU kernels** (SoA `table`, zero-copy `Slice<T>`, `View2D<T>`/`View3D<T>`, 16 KiB VM-page-aligned Unified Memory, Metal 4 simdgroup compute/GEMM) invoked from C, Rust, Python, or Swift hosts via `zelo build --lib`. It is **not** a general-purpose replacement for Rust/C++ or a desktop UI framework (it has no Objective-C/AppKit/CoreText/IME bindings, no Metal render/swapchain pipeline, and no async runtime).

---

## Core Architecture

- **Embeddable C ABI & Zero-Copy Host Bindings (`zelo build --lib [--emit-python] [--emit-swift]`)**:
  - Compiles `pub fn` kernels into a self-contained `.dylib` / `.a` plus a C99/C++ `.h` header (`ZeloSlice_<T>`, `ZeloTable_<Name>`, `ZeloStruct_<Name>`), an ergonomic zero-copy Python `ctypes` module (`UnifiedArray` with `memoryview` & `weakref.finalize`), and a Swift wrapper (`ZeloUnifiedBuffer<T>` with ARC `deinit` & `withExtendedLifetime`).
  - Exports 16 KiB Apple Silicon VM-page-aligned Unified Memory helpers (`zelo_alloc_unified`, `zelo_free_unified`), `zelo_gpu_sync()`, and thread-local `zelo_try_call` trap recovery so host processes can catch contract/OOB/div0 traps without aborting.
  - Verified end-to-end from C, Rust, Python, and Swift hosts on Apple Silicon Metal 4 in [`examples/c_abi_embed/`](examples/c_abi_embed/).
- **Capability-Gated Outbound C FFI (`extern "C" fn ... with ffi`)**:
  - Direct C ABI interop with `@link("...")`, `@link_framework("...")`, `@link_name("...")`, `Ptr<T>` / `MutPtr<T>` (`.as_ptr()`, `.as_mut_ptr()`, `.is_null()`, `.addr()`, `Ptr<T>::null()`), and Apple Silicon AArch64 HFA / register / `sret` struct lowering (verified against `libc`, `libz`, Apple `Accelerate` `cblas`/`vDSP`, and `CoreGraphics`), gated by `with ffi` (`E0401`) and `zelo.toml` `capabilities` allowlists (`E0402`).
- **Static Verification, Recursive RAII Drop, DWARF v4 & Differential Fuzzing**:
  - **Miné Octagon / DBM Verifier**: Statically proves 1D/2D/3D loop/slice bounds (with 64-bit stride overflow guards) and divisor safety (`requires` / `ensures` checked statically + O(1) runtime traps with `<file>:<line>:<col>` + backtraces).
  - **Recursive RAII Drop & Scoped String Arena**: Synthesizes recursive `@__zelo_drop_<ty>`, `@__zelo_clone_<ty>`, and `@__zelo_disarm_<ty>` across `Struct`, `Enum`/`Option`/`Result`, `Vec<Vec<T>>`, `Table`, and refcounted `Map` with O(1) dead-local moves (`zelo_live_alloc_count() == 0`) and escape-fixpoint scoped string arenas (`zelo_str_arena_depth() == 0`).
  - **DWARF v4 Debug Info**: Emits `!DICompileUnit`, `!DISubprogram`, and per-instruction `!DILocation` metadata (`ZELO_DSYM=1` runs `dsymutil` so `lldb`, `dwarfdump`, and Instruments resolve `.zl` filenames and line numbers).
  - **`--no-proof-elision` Differential Fuzzer**: [`crates/zelo-cli/tests/differential_fuzz.rs`](crates/zelo-cli/tests/differential_fuzz.rs) verifies **76 randomized cases** across `--dev`, `--release`, and `--release --no-proof-elision` with bit-exact parity.
- **Dual-Tier Compilation (`--dev` Direct ARM64 + `--release` LLVM 22 / Metal 4)**:
  - **Fast Tier (`--dev` / `--jit`)**: Emits self-signed ARM64 + 128-bit NEON Mach-O (`16.7 KB`, ~3–4 ms CLI / < 0.5 ms in-process) for the core subset, falling back automatically to in-process LLVM 22 `-O1` for GPU, `par`, FFI, CLI-arg, HTTP, FS, and C-math programs.
  - **Release Tier (`--release`)**: In-process LLVM 22 (`default<O3>` + `-mcpu=native` + inline `Vec::push` fast path), automatic 256-thread (8-simdgroup) row-parallel `gpu for` lowering (`zl_gpu_rowpar_*` for `Sum`/`Max`/`Min` reductions with cross-simdgroup WAR barrier fencing), O(1) `__TEXT` pointer-identity Metal PSO caching, cooperative on-chip SRAM `simdgroup_float8x8` Q8_0/Q4_0 GEMM, and Metal 4 Neural Accelerator FP16/FP32 GEMM/GEMV.
- **Multi-File Language Server (`zelo lsp`) & 12 Embedded `std.*` Modules**:
  - Workspace-aware `zelo lsp` resolves `use ./mod`, `zelo.toml` sandboxes, unsaved editor buffer overlays, cross-file `textDocument/definition`, cursor-aware `.` / `::` completion, and DBM proof hover/inlay hints.
  - 12 embedded `std.*` modules including pure-Zelo NIST `std.crypto` (`sha256_into`, `sha256_hex`), byte-slice `std.hash` (`fnv1a_bytes`, `crc32c_bytes`), generic `std.sort.{sort_slice<T: Ord>, sort_i64, sort_u32, par_sort_i64, par_sort_u32}`, zero-copy flat-tape `std.json.JsonDoc` / `JsonVal` DOM, generic `Map<K: Hash + Eq, V>`, and Octagon-verified 2D/3D `std.tensor` (`View2D<T>`, `View3D<T>`).
- **General `Vec<T>` Loop Fusion, Algebraic Closed-Forms & Linux ARM64 Micro-ELF**:
  - Non-escaping `Vec<T>` producer-consumer fusion (`vec_fusion`) paired with tail-call normalization, `O(log N)` `affine_pow`, `O(1)` `arith_sum`, and `O(log M)` guarded Euclidean `floor_sum` (`churn`: **1.82–2.08 ms / 1.41 MiB**, **429–470× faster** than Grace 0.2.11).
  - `--target linux-arm64` emits static zero-libc ARM64 ELF binaries (`132 B` / `152+N B` clean; `120 B` / `132+N B` `--elf-compact`).

---

## Honest Benchmarks on Apple M5 Pro (Zero-Hype Industry Baselines)

All measurements below were collected on **Apple M5 Pro (15 cores, 48 GiB Unified Memory, macOS 26.7.3)** via [`benchmarks/serious_baselines.py`](benchmarks/serious_baselines.py) with `zelo 1.6.0` (raw JSON + bit-exact checksums in [`benchmarks/results_serious_m5pro.json`](benchmarks/results_serious_m5pro.json)). Both wins and losses are reported as measured.

### 1. Compiler Speed & Runtime vs Apple Clang 21 & Rustc 1.90

| Workload | Toolchain / Mode | Cold Compile (ms) | Warm Cache (ms) | Binary Size | Runtime Median (ms) | Honest Notes |
|---|---|---:|---:|---:|---:|---|
| **`lcg_loop`** (50M integer iters) | `zelo --dev` (Direct ARM64) | **5.40** | 4.29 | **16.7 KB** | 309.48 | ~9× faster compile than `clang -O0`, ~5.3× slower runtime vs `-O3` |
| | `zelo --release` (LLVM 22 `-O3`) | 43.34 | 3.87 | 51.0 KB | 62.84 | Parity with `clang -O3` (58.43 ms) & `rustc -O3` (58.96 ms) |
| | `clang -O0` / `-O3 -mcpu=native` | 48.33 / 49.52 | n/a | 33.5 KB | 61.30 / **58.43** | |
| | `rustc -O0` / `-O3 -C target-cpu=native` | 69.32 / 80.96 | n/a | 460 KB | 124.26 / 58.96 | |
| **`soa_physics`** (10M FP64 SoA × 5) | `zelo --dev` (Direct ARM64 NEON) | **5.14** | 4.22 | **16.7 KB** | 100.51 | 1 auto-NEON loop (9.9× faster than `rustc -O0`, 1.3× slower than `clang -O0`) |
| | `zelo --release` (LLVM 22 `-O3`) | 51.92 | 4.25 | 52.8 KB | **24.56** | Ahead of `clang -O3` (28.90 ms) & `rustc -O3` (31.89 ms) via Octagon + aligned SoA |
| | `clang -O0` / `-O3 -mcpu=native` | 43.78 / 57.93 | n/a | 33.6 KB | 78.87 / 28.90 | |
| | `rustc -O0` / `-O3 -C target-cpu=native` | 74.86 / 119.52 | n/a | 460 KB | 999.74 / 31.89 | |
| **`vec_struct_hash`** (2M `Vec::push` + struct) | `zelo --dev` (Direct ARM64) | **5.53** | 4.93 | **16.7 KB** | 23.30 | Faster than `rustc -O0` (33.26 ms), slower than `clang -O0` (10.32 ms) |
| | `zelo --release` (LLVM 22 `-O3`) | 51.67 | 4.94 | 52.7 KB | **8.38** | Parity with `clang -O3` (7.95 ms) & ahead of `rustc -O3` (10.29 ms) |
| | `clang -O0` / `-O3 -mcpu=native` | 48.11 / 52.11 | n/a | 33.6 KB | 10.32 / **7.95** | |
| | `rustc -O0` / `-O3 -C target-cpu=native` | 73.23 / 111.98 | n/a | 460 KB | 33.26 / 10.29 | |

- **Direct ARM64 Coverage Disclosure**: Across all **14 executable examples** in `examples/` (`examples/c_abi_embed/kernel.zl`, `safetensors.zl`, and `tokenizer.zl` are library modules), **8 / 14 (57.1%)** total — **8 / 8 (100%) of all CPU examples** — compile natively via Direct ARM64 Mach-O (`5.0–6.8 ms` CLI, `16.6 KB`), while the **6 / 14 (42.9%)** Metal GPU examples fall back to in-process LLVM 22 `-O1`.

### 2. Apple Silicon GPU GEMM vs Apple Native `MPSMatrixMultiplication` & `Accelerate` AMX

Bit-exact verified against independent reference checksums (`benchmarks/mps_gemm_bench.m`, `benchmarks/accelerate_gemm_bench.c`):

| Shape & Precision | Backend | 1× Sync (ms) | 1× Sync (TFLOP/s) | 10× Batched (ms) | 10× Batched (TFLOP/s) |
|---|---|---:|---:|---:|---:|
| **`1024×1024` FP16→FP32** | **Zelo Metal 4 (`mpp::matmul2d`)** | **0.249** | **8.64** | **0.106** | **20.25** |
| | Apple native MPS (FP16→FP32) | 0.271 | 7.92 | 0.120 | 17.85 |
| **`2048×2048` FP16→FP32** | **Zelo Metal 4 (`mpp::matmul2d`)** | 0.883 | 19.46 | 0.773 | 22.22 |
| | Apple native MPS (FP16→FP32) | **0.875** | **19.63** | **0.739** | **23.26** |
| **`1024×1024` FP32** | **Zelo Metal 4 (`mpp::matmul2d`)** | **0.514** | **4.18** | 0.400 | 5.37 |
| | Apple native MPS (FP32) | 0.543 | 3.96 | **0.394** | **5.45** |
| | Apple `Accelerate` AMX (`cblas_sgemm`) | 1.491 | 1.44 | n/a | n/a |
| **`2048×2048` FP32** | **Zelo Metal 4 (`mpp::matmul2d`)** | **3.017** | **5.69** | **2.943** | **5.84** |
| | Apple native MPS (FP32) | 3.154 | 5.45 | 3.043 | 5.65 |
| | Apple `Accelerate` AMX (`cblas_sgemm`) | 10.146 | 1.69 | n/a | n/a |

Zelo's Metal 4 MPP GEMM stands within **~5%** of Apple's own `MPSMatrixMultiplication` at `2048×2048` FP16 batched (`22.22` vs `23.26 TFLOP/s`) and edges MPS on `1024×1024` FP16 (`20.25` vs `17.85 TFLOP/s`) and `2048×2048` FP32 (`5.84` vs `5.65 TFLOP/s`).

### 3. Real Open-Source LLM (`SmolLM2-135M-Instruct`, 30 layers, vocab 49,152) vs `llama.cpp`

Head-to-head `pp=64, tg=64` on **real HuggingFace `SmolLM2-135M-Instruct`** (`bartowski/SmolLM2-135M-Instruct-GGUF` for `llama-bench` Metal 4 vs `examples/llm/qwen_metal4.zl` converted via `examples/llm/convert_hf.py` with `kv_f16=1` and `quant_tied_lm_head=1`):

| Quant | Engine | Size (MiB) | Load (ms) | Prefill (tok/s) | Decode (tok/s) | vs `llama.cpp` |
|---|---|---:|---:|---:|---:|---|
| **F16** | Zelo Metal 4 (`qwen_metal4.zl`) | 256.66 | 383 | 8,423.3 | **433.2** | **1.10× faster decode** / 1.1× slower prefill |
| | `llama.cpp` (`llama-bench` MTL) | 258.34 | — | **9,683.0** | 393.3 | baseline |
| **Q8_0** | Zelo Metal 4 (`qwen_metal4.zl`) | 161.76 | 428 | 4,369.2 | 463.5 | **95% decode** / 2.4× slower prefill |
| | `llama.cpp` (`llama-bench` MTL) | 138.10 | — | **10,564.2** | **488.5** | baseline |
| **Q4_0** | Zelo Metal 4 (`qwen_metal4.zl`) | 111.14 | 430 | 4,866.9 | **560.6** | **1.03× faster decode** / 2.2× slower prefill |
| | `llama.cpp` (`llama-bench` MTL) | 87.64 | — | **10,747.7** | 545.9 | baseline |

**What Changed in v1.6.0**:
1. FP16 KV-cache (`kv_f16=1`), on-load GPU Q8_0/Q4_0 quantization of tied `lm_head` (`quant_tied_lm_head=1`), 256-thread SRAM-cached wide GEMV (`a_sh[2048]`), precomputed GPU RoPE tables, branchless `head_dim==64` GQA FlashAttention, and GPU block-256 greedy argmax lifted **F16 and Q4_0 decode past `llama.cpp`** (`433.2` vs `393.3` and `560.6` vs `545.9 tok/s`).
2. **Remaining Honest Gap**: Q8_0/Q4_0 prefill dipped from ~8k to `4.4k–4.9k tok/s` (`2.2×–2.4×` behind `llama.cpp`), and ~273 discrete Metal dispatches/token remain versus `llama.cpp`'s fused compute graph.

---

## Embedding Zelo Kernels in C, Rust, Python, and Swift (`zelo build --lib`)

```sh
# 1. Compile Zelo CPU SoA + Metal 4 GPU kernels into a C ABI dylib + C/Python/Swift bindings
./target/release/zelo build --lib --release examples/c_abi_embed/kernel.zl \
  -o /tmp/libzelo_embed.dylib \
  --emit-python /tmp/zelo_embed.py \
  --emit-swift /tmp/zelo_swift

# 2. Link & run from C (16 KiB unified zero-copy buffers, CPU -> Metal 4 GPU -> CPU)
clang -O3 -Wall -Wextra -Werror examples/c_abi_embed/host.c \
  -I/tmp -L/tmp -lzelo_embed -Wl,-rpath,/tmp -o /tmp/zelo_c_host && /tmp/zelo_c_host

# 3. Link & run from Rust (zero Cargo deps)
rustc -O examples/c_abi_embed/rust_host.rs \
  -L native=/tmp -l dylib=zelo_embed -C link-arg=-Wl,-rpath,/tmp -o /tmp/zelo_rust_host && /tmp/zelo_rust_host

# 4. Run zero-copy Unified Memory bindings from Python (`UnifiedArray`) and Swift (`ZeloUnifiedBuffer<T>`)
python3 examples/c_abi_embed/host.py /tmp/zelo_embed.py
swiftc -O -I /tmp/zelo_swift -L /tmp -lzelo_embed -Xlinker -rpath -Xlinker /tmp \
  /tmp/zelo_swift/ZeloBindings.swift examples/c_abi_embed/host.swift -o /tmp/zelo_swift_host && /tmp/zelo_swift_host
```

Verified on Apple M5 Pro (`n = 8192` `f32`, `zero_copy=1`, `aligned_16k=1`, `max_err=0.000000`, bit-exact `dot=20484.125000` across C, Rust, Python, and Swift hosts).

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
python3 scripts/package_vsix.py --out zelo-vscode-v1.6.0.vsix
code --install-extension zelo-vscode-v1.6.0.vsix
```

---

## Documentation

- [**15-Minute Tour (`docs/TOUR.md`)**](docs/TOUR.md) — language tour covering `extern "C" fn` (`with ffi`), Python/Swift zero-copy `--lib` embedding, `std.tensor`, `trait`, closures, `Slice<T>`, `impl`, `Option`/`Result`/`?`, Octagon proofs, Metal 4 GPU, and DWARF debugging.
- [**Compiler & Runtime Architecture (`docs/ARCHITECTURE.md`)**](docs/ARCHITECTURE.md) — 6-crate workspace, Dual-Tier Direct ARM64 + LLVM 22, recursive RAII Drop + DWARF v4, Miné Octagon DBM, Metal 4 row-parallel lowering & `simdgroup_float8x8` Q8_0/Q4_0 GEMM, and C/Python/Swift ABI.
- [**Security Model & Hardening (`SECURITY.md`)**](SECURITY.md) — memory safety, 64-bit stride overflow proofs, `with ffi` capability firewall, race-free `par`, recursive RAII Drop + string-arena escape fixpoint, recoverable `zelo_try_call`, and `zelo.toml` sandboxing.
- [**Changelog (`CHANGELOG.md`)**](CHANGELOG.md) — complete release history from `v0.4.0` to `v1.6.0`.

## Quick Start & Verification

```sh
# Full test suite (78 workspace tests + 76-case differential fuzzer + C/Rust/Python/Swift FFI + Metal 4 + DWARF)
cargo test --release --workspace

# Run reproducible Clang / Rustc / Apple MPS / Accelerate / llama.cpp baseline suite
python3 benchmarks/serious_baselines.py

# Pure-Zelo Metal 4 LLM & OpenAI-compatible SSE `/v1/chat/completions` server (Q4_0/Q8_0/FP16)
python3 examples/llm/export_test_model.py --out /tmp/zelo_llm --preset tiny --quant q4_0 --verify
./target/release/zelo build --release examples/llm/openai_server.zl -o /tmp/zelo_srv
/tmp/zelo_srv /tmp/zelo_llm/model.safetensors /tmp/zelo_llm/tokenizer.txt 8080 0
```
