# Zelo v1.3 (Experimental)

**An experimental, zero-GC, data-oriented compute & GPU kernel language for Apple Silicon — featuring embeddable C / Rust / Python / Swift zero-copy libraries, capability-gated outbound C FFI, Miné Octagon static bounds verification, recursive RAII Drop + DWARF v4 debuggability, and a dual-tier Direct ARM64 + LLVM 22 / Metal 4 backend.**

Repository: [`https://github.com/kiln-sh/Zelo`](https://github.com/kiln-sh/Zelo) · [15-Minute Tour](docs/TOUR.md) · [Architecture](docs/ARCHITECTURE.md) · [Security Model](SECURITY.md) · [Changelog](CHANGELOG.md)

> **Project Maturity & Realistic Scope**: Zelo is an early-stage experimental compiler written in Rust with **zero external Cargo dependencies**. Its practical sweet spot is **embeddable Apple Silicon batch compute & GPU kernels** (SoA `table`, zero-copy `Slice<T>`, `View2D<T>`/`View3D<T>`, 16 KiB VM-page-aligned Unified Memory, Metal 4 simdgroup compute/GEMM) invoked from C, Rust, Python, or Swift hosts via `zelo build --lib`. It is **not** a general-purpose replacement for Rust/C++ or a desktop UI framework (it has no Objective-C/AppKit/CoreText/IME bindings, no Metal render/swapchain pipeline, and no async runtime).

---

## Core Architecture

- **Embeddable C ABI & Zero-Copy Host Bindings (`zelo build --lib [--bindings-py] [--bindings-swift]`)**:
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
  - 12 embedded `std.*` modules including pure-Zelo NIST `std.crypto` (`sha256_into`, `sha256_hex`), byte-slice `std.hash` (`fnv1a_bytes`, `crc32c_bytes`), generic `std.sort.sort_slice<T: Ord>`, and Octagon-verified 2D/3D `std.tensor` (`View2D<T>`, `View3D<T>`).

---

## Honest Benchmarks on Apple M5 Pro (Zero-Hype Industry Baselines)

All measurements below were collected on **Apple M5 Pro (15 cores, 48 GiB Unified Memory, macOS 26.7.3)** via [`benchmarks/serious_baselines.py`](benchmarks/serious_baselines.py) with `zelo 1.3.0` (raw JSON + bit-exact checksums in [`benchmarks/results_serious_m5pro.json`](benchmarks/results_serious_m5pro.json)). Both wins and losses are reported as measured.

### 1. Compiler Speed & Runtime vs Apple Clang 21 & Rustc 1.90

| Workload | Toolchain / Mode | Cold Compile (ms) | Warm Cache (ms) | Binary Size | Runtime Median (ms) | Honest Notes |
|---|---|---:|---:|---:|---:|---|
| **`lcg_loop`** (50M integer iters) | `zelo --dev` (Direct ARM64) | **4.29** | 3.87 | **16.7 KB** | 311.39 | ~11× faster compile than `clang -O0`, ~5.1× slower runtime vs `-O3` |
| | `zelo --release` (LLVM 22 `-O3`) | 49.17 | 3.51 | 34.1 KB | 61.33 | Parity with `clang -O3` (60.47 ms) & `rustc -O3` (62.29 ms) |
| | `clang -O0` / `-O3 -mcpu=native` | 46.28 / 46.18 | n/a | 33.5 KB | 62.08 / **60.47** | |
| | `rustc -O0` / `-O3 -C target-cpu=native` | 67.49 / 83.43 | n/a | 460 KB | 124.02 / 62.29 | |
| **`soa_physics`** (10M FP64 SoA × 5) | `zelo --dev` (Direct ARM64 NEON) | **4.26** | 3.61 | **16.7 KB** | 100.62 | 1 auto-NEON loop (9.9× faster than `rustc -O0`, 1.3× slower than `clang -O0`) |
| | `zelo --release` (LLVM 22 `-O3`) | 53.57 | 3.58 | 52.2 KB | **24.57** | Ahead of `clang -O3` (27.87 ms) & `rustc -O3` (30.73 ms) via Octagon + aligned SoA |
| | `clang -O0` / `-O3 -mcpu=native` | 43.40 / 53.68 | n/a | 33.6 KB | 75.00 / 27.87 | |
| | `rustc -O0` / `-O3 -C target-cpu=native` | 71.83 / 106.87 | n/a | 460 KB | 996.72 / 30.73 | |
| **`vec_struct_hash`** (2M `Vec::push` + struct) | `zelo --dev` (Direct ARM64) | **4.23** | 4.33 | **16.7 KB** | 24.78 | Faster than `rustc -O0` (32.64 ms), slower than `clang -O0` (9.87 ms) |
| | `zelo --release` (LLVM 22 `-O3`) | 51.50 | 4.53 | 52.1 KB | **7.48** | **Full `-O3` parity** with `rustc -O3` (7.54 ms) & `clang -O3` (8.22 ms) via inline `Vec::push` fast path |
| | `clang -O0` / `-O3 -mcpu=native` | 49.47 / 51.20 | n/a | 33.6 KB | 9.87 / 8.22 | |
| | `rustc -O0` / `-O3 -C target-cpu=native` | 74.16 / 100.94 | n/a | 460 KB | 32.64 / 7.54 | |

- **Direct ARM64 Coverage Disclosure**: Across all **14 executable examples** in `examples/` (`examples/c_abi_embed/kernel.zl`, `safetensors.zl`, and `tokenizer.zl` are library modules), **5 / 14 (35.7%)** compile natively via Direct ARM64 Mach-O (`5.0–7.5 ms` CLI, `16.6 KB`), while **9 / 14 (64.3%)** fall back to in-process LLVM 22 `-O1` (`59–247 ms`) due to Metal GPU, `par`, FFI, CLI `arg_*`, HTTP/FS/JSON, or C-math runtime builtins.

### 2. Apple Silicon GPU GEMM vs Apple Native `MPSMatrixMultiplication` & `Accelerate` AMX

Bit-exact verified against independent reference checksums (`benchmarks/mps_gemm_bench.m`, `benchmarks/accelerate_gemm_bench.c`):

| Shape & Precision | Backend | 1× Sync (ms) | 1× Sync (TFLOP/s) | 10× Batched (ms) | 10× Batched (TFLOP/s) |
|---|---|---:|---:|---:|---:|
| **`1024×1024` FP16→FP32** | **Zelo Metal 4 (`mpp::matmul2d`)** | **0.253** | **8.50** | **0.110** | **19.45** |
| | Apple native MPS (FP16→FP32) | 0.255 | 8.42 | 0.120 | 17.84 |
| **`2048×2048` FP16→FP32** | **Zelo Metal 4 (`mpp::matmul2d`)** | 0.911 | 18.85 | 0.763 | 22.52 |
| | Apple native MPS (FP16→FP32) | **0.885** | **19.41** | **0.726** | **23.65** |
| **`1024×1024` FP32** | **Zelo Metal 4 (`mpp::matmul2d`)** | **0.504** | **4.26** | **0.372** | **5.78** |
| | Apple native MPS (FP32) | 0.535 | 4.01 | 0.390 | 5.51 |
| | Apple `Accelerate` AMX (`cblas_sgemm`) | 1.795 | 1.20 | n/a | n/a |
| **`2048×2048` FP32** | **Zelo Metal 4 (`mpp::matmul2d`)** | **2.975** | **5.78** | **2.792** | **6.15** |
| | Apple native MPS (FP32) | 3.045 | 5.64 | 2.886 | 5.95 |
| | Apple `Accelerate` AMX (`cblas_sgemm`) | 9.582 | 1.79 | n/a | n/a |

Zelo's Metal 4 MPP GEMM stands within **~5%** of Apple's own `MPSMatrixMultiplication` at `2048×2048` FP16 batched (`22.52` vs `23.65 TFLOP/s`) and slightly edges MPS on `1024×1024` FP16 and both FP32 shapes.

### 3. Real Open-Source LLM (`SmolLM2-135M-Instruct`, 30 layers, vocab 49,152) vs `llama.cpp`

Head-to-head `pp=64, tg=64` on **real HuggingFace `SmolLM2-135M-Instruct`** (`bartowski/SmolLM2-135M-Instruct-GGUF` for `llama-bench` Metal 4 vs `examples/llm/qwen_metal4.zl` converted via `examples/llm/convert_hf.py`; 100% bit-identical greedy token IDs across F16/Q8_0/Q4_0):

| Quant | Engine | Size (MiB) | Load (ms) | Prefill (tok/s) | Decode (tok/s) | Gap vs `llama.cpp` |
|---|---|---:|---:|---:|---:|---|
| **F16** | Zelo Metal 4 (`qwen_metal4.zl`) | 256.66 | 407 | 8,141.5 | 316.3 | **1.2×** slower prefill / **1.3×** slower decode |
| | `llama.cpp` (`llama-bench` MTL) | 258.34 | — | **10,061.5** | **424.1** | baseline |
| **Q8_0** | Zelo Metal 4 (`qwen_metal4.zl`) | 161.76 | 399 | 8,189.4 | 356.6 | **1.3×** slower prefill / **1.4×** slower decode |
| | `llama.cpp` (`llama-bench` MTL) | 138.10 | — | **10,561.3** | **510.9** | baseline |
| **Q4_0** | Zelo Metal 4 (`qwen_metal4.zl`) | 111.14 | 400 | 7,747.2 | 381.0 | **1.4×** slower prefill / **1.6×** slower decode |
| | `llama.cpp` (`llama-bench` MTL) | 87.64 | — | **10,808.9** | **593.2** | baseline |

**Remaining Engineering Gap vs `llama.cpp` (`1.2×–1.6×`, improved from `4.2×–11.1×` in v1.2.0)**:
1. ~272 discrete Metal dispatches/token across 30 layers (down from ~542 in v1.2.0) versus `llama.cpp`'s hand-fused C++/MSL compute graph.
2. Tied `576×49,152` LM head (~54 MiB) kept in FP16 when `tie_word_embeddings=true`, whereas GGUF quantizes the output projection in Q8_0/Q4_0 (`111.14 MiB` vs `87.64 MiB` GGUF Q4_0).
3. Compiler-lowered 256-thread row-parallel `decode_gqa_to_f16` over an FP32 KV-cache versus `llama.cpp`'s hand-written Metal FlashDecoding over an FP16 KV-cache.

---

## Embedding Zelo Kernels in C, Rust, Python, and Swift (`zelo build --lib`)

```sh
# 1. Compile Zelo CPU SoA + Metal 4 GPU kernels into a C ABI dylib + C/Python/Swift bindings
./target/release/zelo build --lib --release examples/c_abi_embed/kernel.zl \
  -o /tmp/libzelo_embed.dylib \
  --bindings-py /tmp/zelo_embed.py \
  --bindings-swift /tmp/zelo_swift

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
python3 scripts/package_vsix.py --out zelo-vscode-v1.3.0.vsix
code --install-extension zelo-vscode-v1.3.0.vsix
```

---

## Documentation

- [**15-Minute Tour (`docs/TOUR.md`)**](docs/TOUR.md) — language tour covering `extern "C" fn` (`with ffi`), Python/Swift zero-copy `--lib` embedding, `std.tensor`, `trait`, closures, `Slice<T>`, `impl`, `Option`/`Result`/`?`, Octagon proofs, Metal 4 GPU, and DWARF debugging.
- [**Compiler & Runtime Architecture (`docs/ARCHITECTURE.md`)**](docs/ARCHITECTURE.md) — 6-crate workspace, Dual-Tier Direct ARM64 + LLVM 22, recursive RAII Drop + DWARF v4, Miné Octagon DBM, Metal 4 row-parallel lowering & `simdgroup_float8x8` Q8_0/Q4_0 GEMM, and C/Python/Swift ABI.
- [**Security Model & Hardening (`SECURITY.md`)**](SECURITY.md) — memory safety, 64-bit stride overflow proofs, `with ffi` capability firewall, race-free `par`, recursive RAII Drop + string-arena escape fixpoint, recoverable `zelo_try_call`, and `zelo.toml` sandboxing.
- [**Changelog (`CHANGELOG.md`)**](CHANGELOG.md) — complete release history from `v0.4.0` to `v1.3.0`.

## Quick Start & Verification

```sh
# Full test suite (66 workspace tests + 76-case differential fuzzer + C/Rust/Python/Swift FFI + Metal 4 + DWARF)
cargo test --release --workspace

# Run reproducible Clang / Rustc / Apple MPS / Accelerate / llama.cpp baseline suite
python3 benchmarks/serious_baselines.py

# Pure-Zelo Metal 4 LLM & OpenAI-compatible SSE `/v1/chat/completions` server (Q4_0/Q8_0/FP16)
python3 examples/llm/export_test_model.py --out /tmp/zelo_llm --preset tiny --quant q4_0 --verify
./target/release/zelo build --release examples/llm/openai_server.zl -o /tmp/zelo_srv
/tmp/zelo_srv /tmp/zelo_llm/model.safetensors /tmp/zelo_llm/tokenizer.txt 8080 0
```
