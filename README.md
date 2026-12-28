# Zelo v1.1

**Memory-safe. Data-race-free. Capability-sandboxed. 199× faster direct ARM64 compilation & 1,598× Apple Silicon Metal 4 GPU compute.**

Repository: [`https://github.com/kiln-sh/Zelo`](https://github.com/kiln-sh/Zelo) · [15-Minute Tour](docs/TOUR.md) · [Architecture](docs/ARCHITECTURE.md) · [Security Model](SECURITY.md) · [Changelog](CHANGELOG.md)

Zelo (`.zl`, CLI `zelo`) is a compiled, zero-GC, capability-tracked, data-oriented systems & GPU programming language written in Rust (**zero external Cargo dependencies**) with a dual-tier Direct ARM64 + Apple Silicon Metal 4 GPU architecture:

- **Fast Tier (`--dev` / `--jit` / `--supercompile`) — Zero External Toolchain**:
  - Directly emits AArch64 + **128-bit NEON SIMD (`FMLA.2D`/`FADD.2D`/`FMUL.4S`/`ADD.2D`)** machine code with zero `clang`, `ld`, `codesign`, `wasm-ld`, or LLVM!
  - Natively compiles **multi-file local modules (`use ./mod as alias`)**, **`impl` method blocks (`self` / `mut self` / generic `impl<T>`)**, **built-in `Option<T>` & `Result<T, E>` + `?` error propagation**, **polymorphic `Map<K, V>` hash tables** (auto-rehash + tombstones), **`enum` / exhaustive `match`**, **`f"..."` string interpolation**, **`s[a..b]` slicing**, **`str` concat/eq/len/byte_at/find/to_i64/hash/I/O** (pure zero-libc Darwin `SYS_write`), **`Vec<T>`** (`::new`/`::with_capacity`/`::zeroed`/`.len()`/`.push()` via zero-libc `SYS_mmap`, auto-NEON over `Vec`), **monomorphized `struct`s**, and **SoA `table`** into Apple Silicon `MAP_JIT` or self-signed ARM64 Mach-O (embedded SHA-256 `LC_CODE_SIGNATURE`), **139 B+** Linux x86-64 ELF, and Wasm32 1.0 in **0.24–0.85 ms/file**.
- **Peak CPU & Metal 4 GPU Tier (`--release`)**:
  - Lazily `dlopen`s LLVM 22 (`libLLVM.dylib`) in-process with `ptr noalias align 64` vectorization for SoA `table` + `par for` / `par reduce` across heterogeneous P+E CPU cores (work-stealing pool).
  - First-class **`f16`** half-precision type (`Vec<f16>`, LLVM `half`, Metal `half` — zero-copy Unified Memory layout) and `exp`/`exp_f32`/`sin`/`cos`/`sqrt`/`sqrt_f32` GPU-native math builtins.
  - **1D `gpu for` / `gpu reduce`**, **2D `gpu for (r, c) in r0..r1, c0..c1`** (with Octagon 2D stride bounds proofs), and **user-programmable on-chip `shared` threadgroup tiles** (`shared tile: [T; R, C]`, `gpu_local_r/c()`, `gpu_barrier()`).
  - **Apple Silicon Metal 4 Neural Accelerator GEMM & Split-K Decode GEMV**: `gpu_matmul_f16` / `gpu_matmul_f16_off` (`128×128` 8-simdgroup `mpp::tensor_ops::matmul2d` for Prefill + 256-thread coalesced `half4` Split-K=8 GEMV fast path for single-token `M == 1` autoregressive LLM Decode) and `gpu_matmul_f32` (`64×64` 4-simdgroup), backed by zero-copy 16 KiB VM-page-aligned Unified Memory + **persistent `MTLBinaryArchive` disk cache** + embedded AIR64 `.metallib`.
- **End-to-End Developer Tooling**:
  - **Multi-File Local Modules & Persistent SHA-256 Build Cache**: `use ./utils`, `use ./sub/math as m`, `use "path/mod"` with transitive content-addressed artifact caching (`zelo build` cache hits restore compiled binaries in **~1.5 ms**, `--no-cache` to bypass).
  - **First-Class Generic `Map<K, V>` & Capability-Sandboxed `std.fs`**: Polymorphic open-addressing `Map<K, V>` across Direct ARM64 and LLVM 22; `std.fs` with compile-time least-privilege `with fs.Read` / `with fs.Write` firewall plus 16 KiB page-aligned binary FP16/FP32 tensor slice I/O (`fs.read_f16_slice`, `fs.read_f32_slice`, `fs.read_u64_le`, `fs.read_str_range`).
  - **`zelo test` & `zelo bench`**: Native isolated `@test` runner (`--filter`, `--release`, `--json`) and `@bench` microbenchmark suite (`min`/`median`/`p95`/`mean` `ns/op` + `ops/s`, `--iters`, `--samples`, `--json`).
  - **`zelo doc` & `zelo fmt`**: Automatic Markdown + interactive searchable HTML API documentation generator (`--std`) and comment-preserving idempotent formatter (`--check`).
  - **VS Code Extension (`editors/vscode/`)**: Ready-to-use `.zl` TextMate grammar, language configuration, and live `zelo lsp` client (Octagon proof hover witnesses & `/* DBM proved */` inlay hints).
  - **`zelo new` / `zelo pkg`**: Manifest (`zelo.toml`) with per-dependency capability allowlist sandboxing and deterministic SHA-256 `zelo.lock`.
  - **11 Embedded Standard Library Modules (`use std.*`)**: `std.math`, `std.bits`, `std.hash`, `std.crypto`, `std.sort`, `std.collections`, `std.str`, `std.fs`, `std.http` (`with net.Listen` / `with net.Connect`), `std.json` (`validate`, `count_keys`, `get_str`, `get_i64`, `escape`), `std.io`.

## Pure-Zelo Metal 4 End-to-End LLM Inference Engine (`examples/llm/`)

A complete, modular, zero-Python/zero-C++ autoregressive LLM inference engine written 100% in Zelo across three modules:
- [`examples/llm/safetensors.zl`](examples/llm/safetensors.zl): Parses standard HuggingFace `model.safetensors` headers and streams FP16/FP32 weights directly into 16 KiB VM-page-aligned Unified Memory (`with fs.Read`).
- [`examples/llm/tokenizer.zl`](examples/llm/tokenizer.zl): Zero-allocation-inner-loop Byte-Level BPE Tokenizer (`Map<str, i64>`, packed 64-bit `(left << 32) | right` merge table in `Map<i64, i64>`, `Vec<str>`).
- [`examples/llm/qwen_metal4.zl`](examples/llm/qwen_metal4.zl): Multi-layer Qwen2.5/SmolLM2/Llama-3 GQA Prefill & Decode engine supporting **FP16** (`gpu_matmul_f16_off`) AND **Q8_0 Block Quantization** (`gpu_matmul_q8_off`, 32-element block `int8 + f16 scale`, 1.82–1.88× smaller), optional Qwen2.5 Q/K/V attention biases, GPU-transposed `tie_word_embeddings`, incremental RoPE, multi-layer KV-Cache, Temperature + Top-P nucleus sampling, and live token streaming.
- [`examples/llm/openai_server.zl`](examples/llm/openai_server.zl): Pure-Zelo single-binary **OpenAI-Compatible Local Metal 4 LLM HTTP Server** (`GET /health`, `POST /v1/completions`) combining `impl`, `Result<T, E>` + `?`, `std.http` (`with net.Listen`), `std.json`, and Q8_0/FP16 Metal 4 GQA KV-Cache inference.
- [`examples/llm/convert_hf.py`](examples/llm/convert_hf.py): Zero-dependency HuggingFace `config.json` + `model.safetensors` (BF16/F16/F32) + `tokenizer.json` converter (`--quant f16|q8_0`).
- [`examples/llm/export_test_model.py`](examples/llm/export_test_model.py): Exports spec-compliant FP16/Q8_0 Safetensors + BPE tokenizer and cross-verifies **100% token-for-token exact parity** (`prompt_ids`, `gen_ids`, `gen_text`).

Verified on **Apple M5 Pro** (4-layer GQA `d=512`, `heads=8/4`, `ff=1536`, `vocab=1024`, QKV bias):
- **FP16** (`26.66 MiB`, 5 ms load): Decode **510 tok/s**, Prefill **772–2,242 tok/s**
- **Q8_0** (`14.67 MiB`, 1.82× smaller, 4 ms load): Decode **578 tok/s** (**+13% faster**), Prefill **861 tok/s** (and **717 tok/s** on 2L `d=128`)

## Pure-Zelo Metal 4 FP16 Transformer Prefill Block (`examples/transformer_metal4.zl`)

A complete Qwen/Llama-style Transformer block (2× RMSNorm + 7× Metal 4 Neural Accelerator FP16 `gpu_matmul_f16` + RoPE + 3-stage Causal Multi-Head Attention + SwiGLU MLP + residual connections) written in ~230 lines of 100% pure Zelo (zero PyTorch/MLX/C++/hand-written shaders), numerically cross-checked to 6 significant digits against an independent Python reference and timed on **Apple M5 Pro** (warm AOT compile: **88 ms**):

| Sequence Length (`d=512`, `ff=1536`, `heads=8`) | Median Latency / Layer | Throughput / Layer | Deterministic `l2_norm_sq` (5 layers) |
|---|---:|---:|---:|
| `seq = 256` | **1.255 ms** (best 1.129 ms) | **203,984 tok/s** | `308688.136353` |
| `seq = 512` | **2.070 ms** | **247,342 tok/s** | `532090.603882` |
| `seq = 1024` | **6.336 ms** | **161,616 tok/s** | `943683.795166` |

## Verified Head-to-Head Results vs Official Grace `0.2.11` (Apple M5 Pro, 15-Core CPU + 16-Core Metal 4 GPU)

Full raw JSON report: [`benchmarks/results_m5pro.json`](benchmarks/results_m5pro.json) (all runtime `argv` compute checksums verified bit-exact or within `2.6e-6` FP32-vs-FP64 tolerance).

| Suite / Benchmark | Grace `0.2.11` | Zelo | Speedup / Advantage |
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

## Install

### Prebuilt Binary (macOS Apple Silicon & Linux x86-64)

```sh
curl -fsSL https://raw.githubusercontent.com/kiln-sh/Zelo/main/install.sh | sh
```

### Homebrew (macOS / Linux)

```sh
brew install --formula packaging/homebrew/zelo.rb
# Or once published to kiln-sh/homebrew-tap:
# brew install kiln-sh/tap/zelo
```

### From Source (Zero External Cargo Dependencies)

```sh
git clone https://github.com/kiln-sh/Zelo.git && cd Zelo
sh install.sh --from-source
```

### VS Code Extension (`.vsix`)

Download `zelo-vscode-v1.0.0.vsix` from GitHub Releases or package locally with zero Node/npm dependencies:

```sh
python3 scripts/package_vsix.py --out zelo-vscode-v1.0.0.vsix
code --install-extension zelo-vscode-v1.0.0.vsix
```

## Documentation

- [**15-Minute Tour (`docs/TOUR.md`)**](docs/TOUR.md) — syntax, `impl`, `Option`/`Result`/`?`, `Vec`/`Map`/`table`, Octagon proofs, capabilities, Metal 4 GPU, and CLI workflows.
- [**Compiler & Runtime Architecture (`docs/ARCHITECTURE.md`)**](docs/ARCHITECTURE.md) — 6-crate workspace, Dual-Tier Direct ARM64 + LLVM 22, Miné Octagon DBM, Metal 4 Neural Accelerator + Q8_0 Split-K=8 GEMV, and SHA-256 build cache.
- [**Security Model & Hardening (`SECURITY.md`)**](SECURITY.md) — P0/P1/P2 memory safety, race-free `par`, sound contracts, deterministic RAII Drop + scoped string arena, Metal 4 GPU bounds, hardened HTTP/HashDoS, and `zelo.toml` supply-chain sandboxing.
- [**Changelog (`CHANGELOG.md`)**](CHANGELOG.md) — complete release notes from `v0.4.0` to `v1.1.0`.

## Quick Start

```sh
cargo build --release
cargo test --release

# Native Zelo test runner, microbenchmark suite, API docs & formatter
./target/release/zelo test
./target/release/zelo bench benches/micro_bench.zl
./target/release/zelo doc examples tests benches --std -o docs/api
./target/release/zelo fmt --check examples tests benches

# Direct ARM64 Mach-O (< 0.5 ms, ZERO LLVM) for enum/match/f-string/slice, Vec<T>.push(), struct & NEON SIMD
./target/release/zelo build --dev examples/direct_enum_str_match.zl -o /tmp/enum_demo && /tmp/enum_demo
./target/release/zelo run --jit examples/direct_vec_struct_neon.zl
./target/release/zelo run --jit examples/octagon_generics.zl

# Pure-Zelo Metal 4 End-to-End LLM Engine (Safetensors + BPE + KV-Cache GQA Decode)
python3 examples/llm/export_test_model.py --out /tmp/zelo_llm --preset tiny --verify --prompt "Hello Zelo Metal 4 GPU!" --max-new 8
./target/release/zelo build --release examples/llm/qwen_metal4.zl -o /tmp/zelo_llm_bin
/tmp/zelo_llm_bin /tmp/zelo_llm/model.safetensors /tmp/zelo_llm/tokenizer.txt "Hello Zelo Metal 4 GPU!" 8

# Pure-Zelo Metal 4 FP16 Transformer Prefill Block & Shared-SRAM 2D Stencil
./target/release/zelo build --release examples/transformer_metal4.zl -o /tmp/tf_m4 && /tmp/tf_m4 512
./target/release/zelo build --release examples/gpu_fp16_shared.zl -o /tmp/gpu_fp16 && /tmp/gpu_fp16 2048
./target/release/zelo proofs examples/gpu_gemm_2d.zl

# Embedded Standard Library, Package Manager, LSP & VS Code Extension (`editors/vscode/`)
./target/release/zelo build --release examples/stdlib_showcase.zl -o /tmp/stdlib_demo && /tmp/stdlib_demo
./target/release/zelo pkg std
./target/release/zelo new my_app
./target/release/zelo lsp

# Reproducible Apple Silicon Head-to-Head Benchmarks vs Official Grace 0.2.11
python3 benchmarks/vs_grace.py
```
