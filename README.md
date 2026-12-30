# Zelo (100% Pure-Zelo Self-Hosted)

**A zero-GC, data-oriented systems & Apple Silicon Metal 4 GPU programming language — written 100% in Zelo (`.zl`). Zero Rust, zero C, zero Objective-C `.m`, zero Python.**

Repository: [`https://github.com/karosLi/zelo`](https://github.com/karosLi/zelo) · [15-Minute Tour](docs/TOUR.md) · [Architecture](docs/ARCHITECTURE.md) · [Security Model](SECURITY.md) · [Changelog](CHANGELOG.md)

> **Historical Stage 0 Archive**: The earlier Rust/C/Objective-C Stage 0 toolchain (up through `v2.4.0`) is preserved intact on the `stage0-archive` branch and tag `v2.4.0`. The `main` branch contains exclusively the pure-Zelo self-hosted compiler (`selfhost/*.zl`), zero-C/zero-`.m` standard library & Metal 4 runtime (`std/*.zl`), pure-Zelo bootstrapper (`bootstrap/bootstrap.zl` + portable LLVM IR seed `bootstrap/zeloc_stage2.ll.gz`), examples, benchmarks, and test suites.

---

## Pure-Zelo Architecture

- **Self-Hosted Compiler (`selfhost/*.zl`)**:
  - Lexer, parser, generics monomorphizer (`mono.zl`), semantic checker (`sema.zl`), Antoine Miné Octagon DBM static bounds/contract verifier (`verify.zl`), LLVM 22 IR emitter (`ir_emit.zl`), ARM64 NEON/Crypto/CRC32C intrinsic emitter (`simd_ir.zl`), MSL kernel emitter (`msl_emit.zl`), direct Wasm32 binary emitter (`wasm_emit.zl`), and `zeloc fmt`/`test` (`tools.zl`).
  - Verified **three-stage byte-for-byte fixed point**: `Stage-2 (build/zeloc) == Stage-3 (build/s3/zeloc)`.
- **Zero-C CPU Runtime & Stdlib (`std/*.zl`)**:
  - Hardware-accelerated pure-Zelo `std/runtime.zl` (16 KiB VM-page-aligned allocator, O(1)-header `str`, 16B-aligned NEON SwissTable `Map`, CRC32C, SHA-256, RFC 4648 Base64, JSON tape parser, sort, POSIX fs, CLI `arg_*`, `clock_gettime`, `-lm` math prelude, and Darwin POSIX socket HTTP/1.1 + SSE server/client).
  - Pure-Zelo `mmap` GGUF v2/v3 loader (`std/gguf_rt.zl`) supporting `F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q6_K` and direct BPE tokenizer loading.
- **Zero-`.m` Apple Silicon Metal 4 GPU Engine (`std/metal.zl` + `std/metal_msl.zl`)**:
  - Direct Objective-C runtime ABI (`sel_registerName`, `objc_getClass`, typed `objc_msgSend`) with 16-slot `MTLLibrary` cache, 256-slot PSO cache, persistent `MTLCommandBuffer` / `MTLComputeCommandEncoder` batching, 64-slot zero-copy 16 KiB `newBufferWithBytesNoCopy:` cache, and embedded Metal 4 MSL kernels (`mpp::matmul2d`, fused SRAM-MPP GGUF prefill, FlashAttention GQA, quantized GEMV, RMSNorm, RoPE, SwiGLU, Argmax, EmbedOne).
  - Binaries link **only** macOS system libraries (`Metal.framework`, `Foundation.framework`, `libobjc.A.dylib`, `libSystem.B.dylib`).

---

## Quick Start (Zero Rust / Zero C / Zero Python)

Requires macOS Apple Silicon and Homebrew `llvm` (`libLLVM.dylib`).

```sh
# 1. Three-stage clean-room self-hosting bootstrap & fixed-point verification
sh bootstrap/bootstrap.sh --verify

# 2. Run pure-Zelo unit & integration tests (including Metal 4 GEMM)
./build/zeloc test tests/smoke.zl
./build/zeloc test tests/stage2_full.zl

# 3. Run pure-Zelo CPU + Metal 4 GPU benchmark suite
./build/zeloc run --release benches/pure_zelo_bench.zl

# 4. Run end-to-end pure-Zelo Metal 4 LLM inference (no Python needed)
./build/zeloc run --release examples/llm/gen_tiny_model.zl
./build/zeloc build --release examples/llm/qwen_metal4.zl -o /tmp/zl_qwen
/tmp/zl_qwen /tmp/zelo_tiny.safetensors /tmp/zelo_tiny_tok.txt "AB" 6 0 0 0

# 5. Direct WebAssembly 1.0 binary output
./build/zeloc build --target wasm32 examples/wasm_ui_showcase.zl -o /tmp/ui.wasm
```

---

## Verified Apple M5 Pro Benchmarks (100% Pure Zelo `v2.5`)

All measurements below were run on **Apple M5 Pro** (macOS / Metal 4) with binaries compiled exclusively by the self-hosted `build/zeloc` compiler (**0% Rust, 0% C, 0% Objective-C `.m`**, linking only macOS system frameworks/`libSystem.B.dylib`).

### 1. CPU Track 2 — Standard Library Suite vs `Ichor 0.3.2`

7 alternating ABBA rounds, median wall-clock latency (`ms`), peak RSS (`MiB`), **9/9 bit-exact checksums**. **Track 2 Geomean (8 standard workloads): `3.14×` faster than `Ichor 0.3.2`.**

| Workload | Pure Zelo `v2.5` (ms / RSS) | `Ichor 0.3.2` (ms / RSS) | Speedup | Checksum |
|---|---:|---:|---:|---|
| `crc32c` (100M B) | **`10.80 ms`** / `96.81 MiB` | `15.83 ms` / `96.81 MiB` | **`1.47×`** | `2380675165` |
| `sha256` (64 MiB) | **`25.72 ms`** / `65.44 MiB` | `513.74 ms` / `65.44 MiB` | **`19.97×`** | `c46af5af…dde43fc11` |
| `base64` (32 MiB roundtrip) | **`17.45 ms`** / `108.12 MiB` | `77.28 ms` / `108.19 MiB` | **`4.43×`** | `33595392` |
| `sort` (2M `i64`) | **`18.46 ms`** / `16.83 MiB` | `25.61 ms` / `16.86 MiB` | **`1.39×`** | `529663518` |
| `mapint` (1M SwissTable) | **`20.51 ms`** / `18.47 MiB` | `32.03 ms` / `19.97 MiB` | **`1.56×`** | `1500006000000` |
| `heap` (1M `BinaryHeap`) | **`31.31 ms`** / `9.08 MiB` | `169.46 ms` / `9.09 MiB` | **`5.41×`** | `1701327552` |
| `json` (100k-obj tape) | **`7.54 ms`** / `9.69 MiB` | `11.96 ms` / `9.80 MiB` | **`1.59×`** | `100000` |
| `churn` (500 × 1M `Vec`) | **`180.30 ms`** / **`1.39 MiB`** | `703.45 ms` / `9.11 MiB` | **`3.90×`** | `248999187750` |
| *Geomean (8 stdlib)* | — | — | **`3.14×`** | **8/8 exact** |
| `json_strict` (100k field sum) | **`9.77 ms`** / `9.69 MiB` | `16.83 ms` / `9.80 MiB` | **`1.72×`** | `499950000` |

### 2. CPU Track 1 — Pure Scalar Codegen & Static Proofs vs `Ichor 0.3.2`

7 alternating ABBA rounds, median wall-clock latency (`ms`), peak RSS (`MiB`), **6/6 bit-exact checksums**. **Track 1 Geomean (5 scalar workloads): `2.27×` faster than `Ichor 0.3.2`.**

| Workload | Pure Zelo `v2.5` (ms / RSS) | `Ichor 0.3.2` (ms / RSS) | Speedup | Checksum |
|---|---:|---:|---:|---|
| `collatz` (1M) | **`93.35 ms`** / `1.39 MiB` | `169.05 ms` / `1.41 MiB` | **`1.81×`** | `131434424` |
| `vec_sum` (500 × 1M) | **`39.31 ms`** / `9.08 MiB` | `236.43 ms` / `9.08 MiB` | **`6.01×`** | `248998078500` |
| `sieve_50m` (50M) | **`133.43 ms`** / `49.11 MiB` | `179.75 ms` / `49.11 MiB` | **`1.35×`** | `72619546875435` |
| `quicksort_2m` (2M `i64`) | **`106.45 ms`** / `16.70 MiB` | `225.85 ms` / `16.69 MiB` | **`2.12×`** | `529663518` |
| `tail_lcg` (50M `become`) | **`60.99 ms`** / `1.38 MiB` | `118.50 ms` / `1.39 MiB` | **`1.94×`** | `1042931114` |
| *Geomean (5 scalar)* | — | — | **`2.27×`** | **5/5 exact** |
| `sum_proved` (100M fused) | **`12.18 ms`** / **`1.38 MiB`** | `204.97 ms` / `764.39 MiB` | **`16.83×`** | `12750000000` |

### 3. Apple Silicon Metal 4 GGUF LLM Inference vs `llama.cpp` (`llama-bench -ngl 99`)

5 alternating ABBA rounds, median throughput (`tok/s`), zero `.m` / zero `ggml`, pure-Zelo `examples/llm/qwen_metal4.zl` + `std/metal.zl` + `std/metal_msl.zl`. `tg` is short-prompt steady-state decode (`64` tokens); `after_pp` is decode immediately after the `pp` prompt.

| Model | `pp` | Load | Zelo PF (`tok/s`) | `llama.cpp` PF | PF Ratio | Zelo TG (`tok/s`) | `llama.cpp` TG | TG Ratio (`after_pp`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `SmolLM2-135M-Instruct-F16` | `122` | `54 ms` | **`22,246.5`** | `16,319.0` | **`1.36×`** | **`456.8`** | `400.9` | **`1.14×`** (`418.4`, `1.04×`) |
| `SmolLM2-135M-Instruct-Q8_0` | `122` | `47 ms` | **`21,049.0`** | `16,985.4` | **`1.24×`** | **`603.7`** | `498.8` | **`1.21×`** (`551.2`, `1.11×`) |
| `SmolLM2-135M-Instruct-Q4_0` | `122` | `32 ms` | **`22,250.6`** | `17,977.8` | **`1.24×`** | **`665.6`** | `566.3` | **`1.18×`** (`612.3`, `1.08×`) |
| `SmolLM2-135M-Instruct-Q4_K_M` | `122` | `31 ms` | **`20,178.6`** | `16,724.9` | **`1.21×`** | **`613.2`** | `525.0` | **`1.17×`** (`543.2`, `1.03×`) |
| `Qwen2.5-1.5B-Instruct-Q4_0` | `117` | `283 ms` | **`3,819.7`** | `3,759.6` | **`1.02×`** | `191.1` | `197.6` | `0.97×` (`186.6`, `0.94×`) |
| `Qwen2.5-1.5B-Instruct-Q4_K_M` | `117` | `267 ms` | `3,505.7` | `3,629.0` | `0.97×` | `165.2` | `186.1` | `0.89×` (`164.3`, `0.88×`) |

### 4. Pure-Zelo `std.toml` (TOML v1.0.0) & `std.yaml` (YAML 1.2) — `7.16 MiB · 50,000 services`

Two-tier **100% pure-Zelo** parsers (`std/toml.zl`, `std/yaml.zl`) combining a 64-byte ARM64 NEON (`@__zl_hw_scan_nl_ctrl64` with 128-bit vector control-char detection) strictly-validated 8-byte lazy block-span tape (`~400 KiB` for 50,000 items), SWAR 8-byte scanners, 16-byte whole-line-prefix schema templates, zero-copy `mmap(MADV_WILLNEED)` RAII file loading, and a full-spec Tier-2 arena DOM (`6/6` spec & anti-cheat mutation tests passing in `tests/toml_yaml_test.zl`).

7 alternating ABBA rounds via isolated C `wait4()` harness (`ms` / peak RSS `MiB`) on **Apple M5 Pro**, **12/12 bit-exact checksums** verified across `50,000` (`7.16 MiB`) and perturbed `33,333` inputs:

| Format / Track | Pure Zelo `v2.5` (ms / RSS) | `Sidra 0.9` (ref card, M5) | `Grace 0.2.17` (M5 Pro live) | `Rust` (M5 Pro live) |
|---|---:|---:|---:|---:|
| **TOML** — Pure in-memory (strided) | **`3.195 ms` (`2.35 GB/s`)** | `3.60 ms` (`2.09 GB/s`) | — | — |
| **TOML** — E2E Track 0 (`idx0`) | **`5.425 ms` / `9.22 MiB`** | `5.63 ms` / `13.9 MiB` | `10.420 ms` / `16.75 MiB` (**`1.92×`**) | — |
| **TOML** — E2E Track 1 (16 strided) | **`6.308 ms` / `9.20 MiB`** | — | `19.719 ms` / `16.75 MiB` (**`3.13×`**) | `168.108 ms` / `241.80 MiB` (`toml 0.8`, **`26.65×`**, **`26.3×` less RAM**) |
| **TOML** — E2E Track 2 (full 50k sum) | **`7.226 ms` / `9.20 MiB`** (`4.40 ms` pure) | — | — | `161.933 ms` / `239.38 MiB` (`toml 0.8`, **`22.41×`**, **`26.0×` less RAM**) |
| **YAML** — Pure in-memory (strided) | **`3.501 ms` (`2.15 GB/s`)** | `4.58 ms` (`1.64 GB/s`) | — | — |
| **YAML** — E2E Track 1 (16 strided) | **`6.817 ms` / `9.19 MiB`** | `6.84 ms` / `13.9 MiB` | `25.254 ms` / `16.77 MiB` (**`3.70×`**) | *(card: `166.54 ms` / `114.4 MiB` `yaml-rust2`)* |
| **YAML** — E2E Track 0 (`idx0`) | **`7.142 ms` / `9.19 MiB`** | — | `16.635 ms` / `16.78 MiB` (**`2.33×`**) | — |
| **YAML** — E2E Track 2 (full 50k sum) | **`7.813 ms` / `9.19 MiB`** (`5.30 ms` pure) | — | — | — |

### 5. Local Self-Contained Smoke Benchmarks (`benches/pure_zelo_bench.zl`)

All numbers below are produced directly by `./build/zeloc run --release benches/pure_zelo_bench.zl`:

| Workload | Time | Verification |
|---|---:|---|
| `tail_lcg(50M)` | `71 ms` | `sum=1042931114` |
| `collatz(200k)` | `17 ms` | `sum=22938602` |
| `crc32c(16MiB)` | **`1 ms`** | `crc=2730246460` |
| `sha256(8MiB)` | **`2 ms`** | `c568ff27e8009ca4...` |
| `sort(500k)` | **`3 ms`** | `min=955 max=2147479349` |
| `mapint(200k)` | **`12 ms`** | `sum=19999900000` |
| `metal4_gemm_f16(1024×1024 ×10)` | **`4 ms`** (`0.4 ms/call`) | Metal 4 `mpp::matmul2d` |
| `examples/gpu_gemm_2d.zl` | `2.27 ms` | `checksum=251920384` (exact match) |
| `examples/llm/qwen_metal4.zl` (tiny F16) | `pf 3699 tok/s`, `dec 1341 tok/s` | `gen_text=AAYSSY` (rc=0) |
