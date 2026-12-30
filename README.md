# Zelo v2.3 (Experimental)

**An experimental, zero-GC, data-oriented compute & GPU kernel language for Apple Silicon — featuring Stage 2 pure-Zelo fixed-point self-hosting (`zeloc` with Octagon DBM + `enum`/`match` + `become musttail` + direct Wasm32), zero-HTML-string binary-DOM `std.ui`, NEON `PMULL` SIMD-JSON, embeddable C / Rust / Python / Swift zero-copy libraries, capability-gated outbound C FFI, recursive RAII Drop + DWARF v4 debuggability, and a dual-tier Direct ARM64 + LLVM 22 / Metal 4 backend.**

Repository: [`https://github.com/karosLi/zelo`](https://github.com/karosLi/zelo) · [15-Minute Tour](docs/TOUR.md) · [Architecture](docs/ARCHITECTURE.md) · [Security Model](SECURITY.md) · [Changelog](CHANGELOG.md)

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
- **Multi-File Language Server (`zelo lsp`) & 13 Embedded `std.*` Modules**:
  - Workspace-aware `zelo lsp` resolves `use ./mod`, `zelo.toml` sandboxes, unsaved editor buffer overlays, cross-file `textDocument/definition`, cursor-aware `.` / `::` completion, and DBM proof hover/inlay hints.
  - 13 embedded `std.*` modules including linear-time ARM64 NEON `std.regex` (Thompson NFA / Byte-DFA / Teddy nibble-mask prefilters / parallel `mmap` grep), zero-copy flat-tape `std.json.JsonDoc` / `JsonVal` DOM + streaming On-Demand JSON queries (`stream_filter_sum_i64`, `par_ndjson_filter_sum_i64`), pure-Zelo NIST `std.crypto` (`sha256_into`, `sha256_hex`), byte-slice `std.hash` (`fnv1a_bytes`, `crc32c_bytes`), generic `std.sort.{sort_slice<T: Ord>, sort_i64, sort_u32, par_sort_i64, par_sort_u32}`, generic `Map<K: Hash + Eq, V>`, and Octagon-verified 2D/3D `std.tensor` (`View2D<T>`, `View3D<T>`).
- **Zero-Alloc Higher-Order Stream Fusion & Zero-Cost Algebraic Effects**:
  - Compile-time deforestation fuses `(0..n)` / `(1..=n)` / `vec.iter()` / `slice.iter()` / `str.bytes()` chains (`.map`, `.filter`, `.skip`, `.take`, `.enumerate`, `.inspect` + `.fold`, `.sum`, `.count`, `.min_or`, `.max_or`, `.any`, `.all`, `.for_each`, `.collect`, `.par_sum`, `.par_count`, `.par_min`, `.par_max`) into single zero-allocation loops feeding Direct ARM64 (`~5 ms`) and `loop_closed_form` (`O(log M)` `affine_mod_sum`).
  - First-class `effect` / `perform` / `handle` with tail-resumptive `resume`, static effect-row checking (`E0401`, `E0232`, `E0236`), and zero-cost interprocedural handler specialization on both Direct ARM64 and LLVM 22 ([`examples/sidra_showcase.zl`](examples/sidra_showcase.zl)).
- **General `Vec<T>` Loop Fusion, Algebraic Closed-Forms & Linux ARM64 Micro-ELF**:
  - Non-escaping `Vec<T>` producer-consumer fusion (`vec_fusion`) paired with tail-call normalization, `O(log N)` `affine_pow`, `O(1)` `arith_sum`, and `O(log M)` guarded Euclidean `floor_sum` (`churn`: **1.82–2.08 ms / 1.41 MiB**, **429–470× faster** than Grace 0.2.11).
  - `--target linux-arm64` emits static zero-libc ARM64 ELF binaries (`132 B` / `152+N B` clean; `120 B` / `132+N B` `--elf-compact`).

---

## Honest Benchmarks on Apple M5 Pro (Zero-Hype Industry Baselines)

All measurements below were collected on **Apple M5 Pro (15 cores, 48 GiB Unified Memory, macOS 26.7.3)** via [`benchmarks/serious_baselines.py`](benchmarks/serious_baselines.py) with `zelo 1.7.0` (raw JSON + bit-exact checksums in [`benchmarks/results_serious_m5pro.json`](benchmarks/results_serious_m5pro.json)). Both wins and losses are reported as measured.

### 1. Compiler Speed & Runtime vs Apple Clang 21 & Rustc 1.90

| Workload | Toolchain / Mode | Cold Compile (ms) | Warm Cache (ms) | Binary Size | Runtime Median (ms) | Honest Notes |
|---|---|---:|---:|---:|---:|---|
| **`lcg_loop`** (50M integer iters) | `zelo --dev` (Direct ARM64) | **5.26** | 4.52 | **16.7 KB** | 302.99 | ~9× faster compile than `clang -O0`, ~5× slower runtime vs `-O3` |
| | `zelo --release` (LLVM 22 `-O3`) | 50.13 | 4.30 | 51.0 KB | **59.15** | Ahead of `clang -O3` (65.34 ms) & `rustc -O3` (65.59 ms) |
| | `clang -O0` / `-O3 -mcpu=native` | 47.55 / 52.11 | n/a | 33.5 KB | 62.85 / 65.34 | |
| | `rustc -O0` / `-O3 -C target-cpu=native` | 74.89 / 101.80 | n/a | 460 KB | 124.91 / 65.59 | |
| **`soa_physics`** (10M FP64 SoA × 5) | `zelo --dev` (Direct ARM64 NEON) | **5.94** | 5.48 | **16.7 KB** | 104.26 | 1 auto-NEON loop (9.9× faster than `rustc -O0`, 1.3× slower than `clang -O0`) |
| | `zelo --release` (LLVM 22 `-O3`) | 59.62 | 4.52 | 52.8 KB | **25.32** | Ahead of `clang -O3` (29.58 ms) & `rustc -O3` (31.61 ms) via Octagon + aligned SoA |
| | `clang -O0` / `-O3 -mcpu=native` | 49.27 / 60.55 | n/a | 33.6 KB | 78.14 / 29.58 | |
| | `rustc -O0` / `-O3 -C target-cpu=native` | 82.28 / 118.32 | n/a | 460 KB | 1030.81 / 31.61 | |
| **`vec_struct_hash`** (2M `Vec::push` + struct) | `zelo --dev` (Direct ARM64) | **6.81** | 5.37 | **16.7 KB** | 23.78 | Faster than `rustc -O0` (32.21 ms), slower than `clang -O0` (13.04 ms) |
| | `zelo --release` (LLVM 22 `-O3`) | 67.82 | 5.63 | 52.7 KB | 9.44 | Close to `clang -O3` (8.25 ms) & `rustc -O3` (8.12 ms) |
| | `clang -O0` / `-O3 -mcpu=native` | 65.70 / 69.84 | n/a | 33.6 KB | 13.04 / 8.25 | |
| | `rustc -O0` / `-O3 -C target-cpu=native` | 81.14 / 105.78 | n/a | 460 KB | 32.21 / **8.12** | |

- **Direct ARM64 Coverage Disclosure**: Across all **15 executable examples** in `examples/` (`examples/c_abi_embed/kernel.zl`, `safetensors.zl`, and `tokenizer.zl` are library modules), **9 / 15 (60.0%)** total — **9 / 9 (100%) of all CPU examples** (including zero-`while` Algebraic Effects + Stream Fusion [`examples/sidra_showcase.zl`](examples/sidra_showcase.zl) at **5.46 ms** CLI / **2.22 ms** internal) — compile natively via Direct ARM64 Mach-O (`5.0–7.5 ms` CLI, `16.6 KB`), while the **6 / 15 (40.0%)** Metal GPU examples fall back to in-process LLVM 22 `-O1`.

### 2. Apple Silicon GPU GEMM vs Apple Native `MPSMatrixMultiplication` & `Accelerate` AMX

Bit-exact verified against independent reference checksums (`benchmarks/mps_gemm_bench.m`, `benchmarks/accelerate_gemm_bench.c`):

| Shape & Precision | Backend | 1× Sync (ms) | 1× Sync (TFLOP/s) | 10× Batched (ms) | 10× Batched (TFLOP/s) |
|---|---|---:|---:|---:|---:|
| **`1024×1024` FP16→FP32** | **Zelo Metal 4 (`mpp::matmul2d`)** | **0.253** | **8.50** | **0.105** | **20.52** |
| | Apple native MPS (FP16→FP32) | 0.310 | 6.93 | 0.135 | 15.90 |
| **`2048×2048` FP16→FP32** | **Zelo Metal 4 (`mpp::matmul2d`)** | **0.881** | **19.50** | **0.741** | **23.17** |
| | Apple native MPS (FP16→FP32) | 1.075 | 15.98 | 0.755 | 22.77 |
| **`1024×1024` FP32** | **Zelo Metal 4 (`mpp::matmul2d`)** | **0.508** | **4.23** | **0.372** | **5.77** |
| | Apple native MPS (FP32) | 0.525 | 4.09 | 0.395 | 5.44 |
| | Apple `Accelerate` AMX (`cblas_sgemm`) | 1.275 | 1.68 | n/a | n/a |
| **`2048×2048` FP32** | **Zelo Metal 4 (`mpp::matmul2d`)** | **2.940** | **5.84** | **2.843** | **6.04** |
| | Apple native MPS (FP32) | 3.067 | 5.60 | 2.957 | 5.81 |
| | Apple `Accelerate` AMX (`cblas_sgemm`) | 11.059 | 1.55 | n/a | n/a |

Zelo's Metal 4 MPP GEMM now beats Apple's own `MPSMatrixMultiplication` (same FP32 output) across **all 4 shapes** both sync and batched (`23.17` vs `22.77 TFLOP/s` at `2048×2048` FP16→FP32, `6.04` vs `5.81 TFLOP/s` at `2048×2048` FP32).

### 3. Real Open-Source LLM (Direct `.gguf`, Zero-Requant Native K-Quants) vs `llama.cpp`

Head-to-head `pp=122, tg=64` (5-run ABBA median) on **real HuggingFace `.gguf` models** loaded directly with zero Python conversion and zero requantization (`examples/llm/qwen_metal4.zl` `128×128`/`128×64` fused SRAM-MPP Metal 4 kernels + 16-lane `K`-quant `NR=4` GEMV + direct binary BPE loader vs `/Users/karosli/.local/bin/llama-bench -ngl 99`, Apple M5 Pro, `v2.1.0`):

| Model & Quant | Engine | Load (ms) | Prefill (tok/s) | Decode (tok/s) | vs `llama.cpp` |
|---|---|---:|---:|---:|---|
| **SmolLM2-135M F16** | Zelo Metal 4 (`qwen_metal4.zl`) | **51** | **23,309.1** | 368.8 | **1.37× pf** / **0.97× dec** |
| | `llama.cpp` (`llama-bench` MTL) | — | 17,022.7 | 379.9 | baseline |
| **SmolLM2-135M Q8_0** | Zelo Metal 4 (`qwen_metal4.zl`) | **34** | **17,423.6** | **521.9** | **1.04× pf / 1.07× dec** |
| | `llama.cpp` (`llama-bench` MTL) | — | 16,831.1 | 486.4 | baseline |
| **SmolLM2-135M Q4_0** | Zelo Metal 4 (`qwen_metal4.zl`) | **27** | **19,368.2** | **567.7** | **1.06× pf / 1.02× dec** |
| | `llama.cpp` (`llama-bench` MTL) | — | 18,303.8 | 557.6 | baseline |
| **SmolLM2-135M Q4_K_M** | Zelo Metal 4 (`qwen_metal4.zl`) | **28** | 15,294.0 | **538.2** | 0.91× pf / **1.04× dec** |
| | `llama.cpp` (`llama-bench` MTL) | — | 16,767.1 | 516.0 | baseline |
| **Qwen2.5-1.5B Q4_0** | Zelo Metal 4 (`qwen_metal4.zl`) | **190** | 3,607.0 | 156.2 | **0.97× pf** / 0.87× dec |
| | `llama.cpp` (`llama-bench` MTL) | — | 3,711.9 | 179.5 | baseline |
| **Qwen2.5-1.5B Q4_K_M** | Zelo Metal 4 (`qwen_metal4.zl`) | **216** | 2,770.7 | 125.8 | **0.84× pf** / 0.74× dec |
| | `llama.cpp` (`llama-bench` MTL) | — | 3,313.9 | 169.3 | baseline |

**What Changed in v2.1.0**:
- **Proof-Driven LLVM `noalias` / `!alias.scope` / `cold` Traps**: In the fair `--no-alg-opt` track, `matvec_inplace 1024×1024 × 40` runs in **7.99 ms** (`fmla.2d` auto-vectorized) vs non-`restrict` `clang -O3 -mcpu=native` **23.38 ms** (scalar) — **2.93× faster** with exact checksum parity (`-333399`).
- **Metal 4 `128×128`/`128×64` Fused SRAM-MPP + 16-Lane `K`-Quant GEMV + Split QKV/SwiGLU**: Eliminates redundant `pack_qkv_act_f32` / `pack_gu_act_f32` prefill DRAM copies, lifts `Qwen2.5-1.5B-Q4_0` prefill to **3,607.0 tok/s (0.97× `llama.cpp`)** and `Q4_K_M` to **2,770.7 tok/s (0.84×)**, and keeps `SmolLM2-135M` decode **1.02×–1.07×** faster than `llama.cpp`.
- **Stage 2 Pure-Zelo Phase 0**: Added `with ffi`-gated `Ptr<T>`/`MutPtr<T>` intrinsics (`from_addr`, `cast`, `size`, `align`, `offset`, `read`, `write`), `--no-c-runtime` freestanding linking, physical `std/*.zl` extraction with `ZELO_STDLIB_DIR` override, pure-Zelo `std/rt.zl`, and `selfhost/lexer.zl` linking **only `/usr/lib/libSystem.B.dylib`** (zero `_zelo_` symbols, bit-identical across `--dev` and `--release`).

### 4. Sidra-Direction Benchmarks: `std.regex` vs `ripgrep 15.2.0` & `std.json` vs `jq 1.8.2`

Median-of-5 CLI wall-clock subprocess timings on Apple M5 Pro with **exact output equality** verified against `/opt/homebrew/bin/rg` (`15.2.0`) and `/opt/homebrew/bin/jq` (`1.8.2`):

| Workload | Exact Match | Zelo v1.7.0 (ms) | Baseline (ms) | Speedup |
|---|---:|---:|---:|---:|
| **Regex literal** (`CRITICAL_AUTH_TOKEN_EXPIRED`, 64 MiB log) | `8960` | **5.45** | 9.82 (`rg`) | **1.80×** |
| **Regex multi_alt** (`ERROR\|FATAL\|PANIC`, 64 MiB log) | `33152` | **5.29** | 13.95 (`rg`) | **2.64×** |
| **Regex structured** (`^\[2026-[0-9]{2}-[0-9]{2}\] (ERROR\|FATAL) user_[0-9]+: timeout`) | `8960` | **6.09** | 19.02 (`rg`) | **3.12×** |
| **JSON array filter+sum** (100k records, 8.01 MiB) | `39940000` | **12.89** | 135.61 (`jq`) | **10.52×** |
| **JSON array count_eq** (100k records, 8.01 MiB) | `80000` | **9.46** | 125.44 (`jq`) | **13.26×** |
| **NDJSON parallel filter+sum** (100k lines) | `39940000` | **4.65** | 143.45 (`jq`) | **30.85×** |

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
git clone https://github.com/karosLi/zelo.git && cd Zelo
cargo build --release
cargo test --release --workspace
```

### Homebrew (macOS / Linux)

```sh
brew install --formula packaging/homebrew/zelo.rb
```

### VS Code Extension (`.vsix`)

```sh
python3 scripts/package_vsix.py --out zelo-vscode-v1.8.0.vsix
code --install-extension zelo-vscode-v1.8.0.vsix
```

---

## Documentation

- [**15-Minute Tour (`docs/TOUR.md`)**](docs/TOUR.md) — language tour covering `extern "C" fn` (`with ffi`), Python/Swift zero-copy `--lib` embedding, `std.tensor`, `trait`, closures, `Slice<T>`, `impl`, `Option`/`Result`/`?`, Octagon proofs, Metal 4 GPU, and DWARF debugging.
- [**Compiler & Runtime Architecture (`docs/ARCHITECTURE.md`)**](docs/ARCHITECTURE.md) — 6-crate workspace, Dual-Tier Direct ARM64 + LLVM 22, recursive RAII Drop + DWARF v4, Miné Octagon DBM, Metal 4 row-parallel lowering & `simdgroup_float8x8` Q8_0/Q4_0 GEMM, and C/Python/Swift ABI.
- [**Security Model & Hardening (`SECURITY.md`)**](SECURITY.md) — memory safety, 64-bit stride overflow proofs, `with ffi` capability firewall, race-free `par`, recursive RAII Drop + string-arena escape fixpoint, recoverable `zelo_try_call`, and `zelo.toml` sandboxing.
- [**Changelog (`CHANGELOG.md`)**](CHANGELOG.md) — complete release history from `v0.4.0` to `v1.8.0`.

## Quick Start & Verification

```sh
# Full test suite (74 workspace tests + 76-case differential fuzzer + C/Rust/Python/Swift FFI + Metal 4 + DWARF)
cargo test --release --workspace

# Run reproducible Clang / Rustc / Apple MPS / Accelerate / llama.cpp baseline suite
python3 benchmarks/serious_baselines.py

# Pure-Zelo Metal 4 LLM & OpenAI-compatible SSE `/v1/chat/completions` server (Q4_0/Q8_0/FP16)
python3 examples/llm/export_test_model.py --out /tmp/zelo_llm --preset tiny --quant q4_0 --verify
./target/release/zelo build --release examples/llm/openai_server.zl -o /tmp/zelo_srv
/tmp/zelo_srv /tmp/zelo_llm/model.safetensors /tmp/zelo_llm/tokenizer.txt 8080 0
```
