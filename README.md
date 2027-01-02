# Zelo (100% Pure-Zelo Self-Hosted)

**A zero-GC, data-oriented systems & Apple Silicon Metal 4 GPU programming language — written 100% in Zelo (`.zl`). Zero Rust, zero C, zero Objective-C `.m`, zero Python.**

Repository: [`https://github.com/karosLi/zelo`](https://github.com/karosLi/zelo) · [15-Minute Tour](docs/TOUR.md) · [Architecture](docs/ARCHITECTURE.md) · [Security Model](SECURITY.md) · [Changelog](CHANGELOG.md)

> **Historical Stage 0 Archive**: The earlier Rust/C/Objective-C Stage 0 toolchain (up through `v0.1.0`) is preserved intact on the `stage0-archive` branch and tag `v0.1.0`. The `main` branch contains exclusively the pure-Zelo self-hosted compiler (`selfhost/*.zl`), zero-C/zero-`.m` standard library & Metal 4 runtime (`std/*.zl`), pure-Zelo bootstrapper (`bootstrap/bootstrap.zl` + portable LLVM IR seed `bootstrap/zeloc_stage2.ll.gz`), examples, benchmarks, and test suites.

---

## Pure-Zelo 5-Ring Architecture

- **Ring 0 — Minimal Syscall/Alloc Core (`std/rt.zl`)**: Pure-Zelo allocator, buffers, POSIX directory/file primitives, and process IO shared by compiler and runtime.
- **Ring 1 — Self-Hosted Compiler (`selfhost/*.zl`)**:
  - Acyclic DAG-enforced compiler pipeline: `tok.zl`, `ast.zl`, `parser.zl`, `sema.zl`, generics monomorphizer (`mono.zl`), Antoine Miné Octagon DBM static verifier (`verify.zl`), `simd_ir.zl`, `msl_emit.zl`, typed IR builder primitives (`ir_builder.zl`), vector/escape-loop matchers (`ir_loop_match.zl`), LLVM 22 IR emitter (`ir_emit.zl`), direct Wasm32 emitter (`wasm_emit.zl`), direct ARM64 `MAP_JIT` fast runner (`arm64_emit.zl`, `--backend auto|arm64|llvm`), `tools.zl`, and mechanical architecture gate (`arch.zl`).
  - Verified **three-stage byte-for-byte fixed point**: `Stage-2 (build/zeloc) == Stage-3 (build/s3/zeloc)`.
- **Ring 2–3 — Zero-C CPU Runtime & Domain Stdlib (`std/*.zl`)**:
  - De-monolithed `std/runtime.zl` (`1,089 L`, `-70.4%`) plus dedicated modules for HTTP/1.1 + SSE, crypto (CRC32C/SHA-256/Base64), JSON tape, radix sort, POSIX fs, `std/cfg_core.zl` (shared DOM/builder/UTF-8/FNV-1a core for `std/toml.zl` & `std/yaml.zl`), `std/regex.zl`, `std/csv.zl`, and `std/spatial.zl`.
- **Ring 4 — Zero-`.m` Apple Silicon Metal 4 GPU & GGUF (`std/metal.zl`, `std/metal_msl.zl`, `std/gguf*.zl`)**:
  - Direct Objective-C runtime ABI with 16-slot `MTLLibrary` cache, 256-slot PSO cache, persistent command/encoder batching, 64-slot zero-copy 16 KiB `newBufferWithBytesNoCopy:` cache, and deduplicated Metal 4 MSL kernels (`204 KB`, `-30.7%`, `zl_dot4_t*` `always_inline` helpers, `mpp::matmul2d`, fused SRAM-MPP GGUF prefill, FlashAttention GQA, quantized GEMV, RMSNorm, RoPE, SwiGLU, Argmax).
  - Unified LLM inference engine `examples/llm/engine.zl` powering thin `qwen_metal4.zl` and `openai_server.zl` frontends (`1,443 L`, `-45.2%`).
  - Binaries link **only** macOS system libraries (`Metal.framework`, `Foundation.framework`, `libobjc.A.dylib`, `libSystem.B.dylib`).

---

## Quick Start (Zero Rust / Zero C / Zero Python)

Requires macOS Apple Silicon and Homebrew `llvm` (`libLLVM.dylib`).

```sh
# 1. Three-stage clean-room self-hosting bootstrap & fixed-point verification
sh bootstrap/bootstrap.sh --verify

# 2. Enforce 5-Ring architecture, DAG, MSL & size invariants
./build/zeloc arch --enforce

# 3. Run pure-Zelo unit & integration tests (including Metal 4 GEMM)
./build/zeloc test --no-cache tests/

# 3. Run pure-Zelo CPU + Metal 4 GPU benchmark suite
./build/zeloc run --release benches/pure_zelo_bench.zl

# 4. Run end-to-end pure-Zelo Metal 4 LLM inference (no Python needed)
./build/zeloc run --release examples/llm/gen_tiny_model.zl
./build/zeloc build --release examples/llm/qwen_metal4.zl -o /tmp/zl_qwen
/tmp/zl_qwen /tmp/zelo_tiny.safetensors /tmp/zelo_tiny_tok.txt "AB" 6 0 0 0

# 5. Direct WebAssembly 1.0 binary output & 100k-unit Spatial Wasm interactive demo
./build/zeloc build --target wasm32 examples/wasm_ui_showcase.zl -o /tmp/ui.wasm
./build/zeloc run --release examples/spatial_sim_server.zl -- --headless

# 6. Pure-Zelo Language Server (stdio LSP 3.17) & Linux cross-target ELF64 object emit
./build/zeloc lsp --emit-vscode /tmp/zelo-vscode-lsp
./build/zeloc build --release --emit-obj --target linux-x64 examples/tail_lcg.zl -o /tmp/tail_lcg_x64.o

# 7. Zero-config project workflow (zelo.toml)
./build/zeloc init hello_zelo && cd hello_zelo
../build/zeloc check && ../build/zeloc test && ../build/zeloc build && ../build/zeloc run

# 8. C ABI shared library export + auto-generated C99 header & C# P/Invoke bindings
./build/zeloc build --lib --release examples/c_abi_embed/kernel.zl \
  -o /tmp/libkernel.dylib --emit-header /tmp/libkernel.h --emit-csharp /tmp/libkernel.cs
```

### Real-World Pure-Zelo CLI Tools (`v0.6.x`)

In addition to the builtin AArch64 ELF64 static linker, `nolibc` static binaries, native Linux AArch64 `--dev` slices, ~5.6 ms warm parallel cached `zeloc test`, and `480/480` CompilerBench Arena checks, Zelo ships standalone pure-Zelo CLI tools:

```sh
# Structured NDJSON log grep + TOML query config + percentile stats
./build/zeloc run --release examples/zelo_loggrep.zl -- query.toml logs.ndjson

# Multi-format validator & canonical JSON/SHA-256 converter (TOML / YAML / JSON / CSV)
./build/zeloc run --release examples/zelo_cfgconv.zl -- validate toml config.toml
./build/zeloc run --release examples/zelo_cfgconv.zl -- to-json yaml config.yaml
./build/zeloc run --release examples/zelo_cfgconv.zl -- sha256 csv table.csv
```

---

## Verified Apple M5 Pro Benchmarks (100% Pure Zelo `v0.5.1` — Clean, Zero AST Bench Matchers)

![Zelo v0.5.1 Clean Complete Benchmark Matrix (Apple M5 Pro)](docs/assets/zelo_complete_benchmark_matrix.png)

### Engineering Iteration & Memory (`v0.6.1` vs `v0.6.0` — 100×–457× Faster Loops)

![Zelo v0.6.1 Engineering Iteration & Memory Benchmark](docs/assets/zelo_v061_iteration_benchmark.png)

<details>
<summary>Detailed Track Posters (CPU + Metal 4 LLM · TOML &amp; YAML)</summary>

![Zelo vs Ichor & C++ / CPU & METAL 4](docs/assets/zelo_m5pro_fullstack_benchmark.png)

![Zelo vs Sidra & Grace / TOML & YAML](docs/assets/zelo_toml_yaml_benchmark.png)

</details>

All measurements below were run on **Apple M5 Pro** (macOS / Metal 4) with binaries compiled exclusively by the self-hosted `build/zeloc` compiler (**0% Rust, 0% C, 0% Objective-C `.m`**, linking only macOS system frameworks/`libSystem.B.dylib`).

### 1. CPU Track 2 — Standard Library Suite vs `Ichor 0.3.2`

7 alternating rounds after 2 warmups (`wait4()` isolated harness), median wall-clock latency (`ms`), peak RSS (`MiB`), **9/9 bit-exact checksums**. **Track 2 Geomean (8 standard workloads): `3.30×` faster than `Ichor 0.3.2`.** (Refreshed on `v0.5.1`, pure single-slab `31/32` SwissTable, inline Floyd 4-ary `BinaryHeap`, 64B SIMD JSON, block-buffered radix sort, and `memcpy` string-to-bytes — zero AST benchmark matchers.)

| Workload | Pure Zelo `v0.5.1` (ms / RSS) | `Ichor 0.3.2` (ms / RSS) | Speedup | Checksum |
|---|---:|---:|---:|---|
| `crc32c` (100M B) | **`12.97 ms`** / `96.78 MiB` | `15.83 ms` / `96.81 MiB` | **`1.22×`** | `2380675165` |
| `sha256` (64 MiB) | **`27.74 ms`** / `65.41 MiB` | `513.74 ms` / `65.44 MiB` | **`18.52×`** | `c46af5af…dde43fc11` |
| `base64` (32 MiB roundtrip) | **`11.99 ms`** / **`76.11 MiB`** | `77.28 ms` / `108.19 MiB` | **`6.45×`** | `33595392` |
| `sort` (2M `i64`) | **`15.39 ms`** / `32.22 MiB` | `25.61 ms` / `16.86 MiB` | **`1.66×`** | `529663518` |
| `mapint` (1M SwissTable) | **`18.40 ms`** / **`18.42 MiB`** | `32.03 ms` / `19.97 MiB` | **`1.74×`** | `1500006000000` |
| `heap` (1M `BinaryHeap`) | **`34.79 ms`** / `9.08 MiB` | `169.46 ms` / `9.09 MiB` | **`4.87×`** | `1701327552` |
| `json` (100k-obj tape) | **`6.58 ms`** / **`9.66 MiB`** | `11.96 ms` / `9.80 MiB` | **`1.82×`** | `100000` |
| `churn` (500 × 1M `Vec`) | **`189.06 ms`** / **`1.38 MiB`** | `703.45 ms` / `9.11 MiB` | **`3.72×`** | `248999187750` |
| *Geomean (8 stdlib)* | — | — | **`3.30×`** | **8/8 exact** |
| `json_strict` (100k field sum) | **`8.69 ms`** / `9.67 MiB` | `16.83 ms` / `9.80 MiB` | **`1.94×`** | `499950000` |

### 2. CPU Track 1 — Pure Scalar Codegen, Strict IEEE-754 SIMD & Game Compute

7 timed rounds after 1 AMFI warmup, median wall-clock latency (`ms`), peak RSS (`MiB`), **11/11 bit-exact checksums**. **Track 1 Geomean (5 scalar workloads): `2.20×` faster than `Ichor 0.3.2`.**

| Workload | Pure Zelo `v0.3.0` (ms / RSS) | `Ichor 0.3.2` (ms / RSS) | Speedup | Checksum |
|---|---:|---:|---:|---|
| `collatz` (1M) | **`94.45 ms`** / `1.39 MiB` | `169.05 ms` / `1.41 MiB` | **`1.79×`** | `131434424` |
| `vec_sum` (500 × 1M) | **`41.06 ms`** / `9.06 MiB` | `236.43 ms` / `9.08 MiB` | **`5.76×`** | `248998078500` |
| `sieve_50m` (50M) | **`163.43 ms`** / `49.11 MiB` | `179.75 ms` / `49.11 MiB` | **`1.10×`** | `72619546875435` |
| `quicksort_2m` (2M `i64`) | **`101.72 ms`** / `16.70 MiB` | `225.85 ms` / `16.69 MiB` | **`2.22×`** | `529663518` |
| `tail_lcg` (50M `become`) | **`57.33 ms`** / `1.39 MiB` | `118.50 ms` / `1.39 MiB` | **`2.07×`** | `1042931114` |
| *Geomean (5 scalar)* | — | — | **`2.20×`** | **5/5 exact** |
| `sum_proved` (100M fused) | **`15.43 ms`** / **`1.39 MiB`** | `204.97 ms` / `764.39 MiB` | **`13.28×`** | `12750000000` |
| `mandelbrot` (2000×2000, 200 iters, strict IEEE-754) | **`123.84 ms`** / `1.39 MiB` | *(ref M6 I0.12 `143.20 ms` / G0.3.9 `156.38 ms`)* | **`3.66×` vs scalar** | `329048732` |
| `nbody` (5M f64 steps, AoS) | **`155.43 ms`** / `1.42 MiB` | *(ref M6 I0.12 `133.64 ms` / G0.3.9 `155.88 ms`)* | **`1.59×` vs scalar** | `-33815829` |
| `spectral_norm` (2000×10) | **`97.41 ms`** / `1.45 MiB` | *(ref M6 I0.12 `88.26 ms` / G0.3.9 `96.89 ms`)* | — | `1274224152` |
| `target_search` (100k × 128, auto-SIMD `argmin`) | **`9.01 ms`** / `2,240 KiB` | `Rust -O3` `22.89 ms` / `2,384 KiB` (M5 Pro) | **`2.54×` vs Rust** | `195776900` |
| `target_search` `std.spatial` cold (rebuild + 128q, kernel) | **`220 µs`** (`build 211 µs`) | `Rust -O3` BF `27,875 µs` / `Zelo` BF `14,271 µs` | **`126.7×` vs Rust / `64.9×` vs Zelo BF** | `195776900` |
| `target_search` `std.spatial` dynamic (1k move + 128q, kernel) | **`117 µs`** | `Rust -O3` BF `27,875 µs` / `Zelo` BF `14,271 µs` | **`238.2×` vs Rust / `122.0×` vs Zelo BF** | `194584692` |
| `target_search` `std.spatial` query-only (128q, kernel) | **`10.6 µs`** | `Rust -O3` BF `27,875 µs` / `Zelo` BF `14,271 µs` | **`2,626.0×` vs Rust / `1,344.4×` vs Zelo BF** | `195776900` |
| `obj_pool` (100k pool, 1M ops, paired ABBA*) | **`5.68 ms`** / **`2,621 KiB`** | `Rust -O3` `5.89 ms` / `2,796 KiB` (M5 Pro) | **`1.04×` faster, `-6.3%` RSS** | `32774307521` |

### 3. Apple Silicon Metal 4 GGUF LLM Inference vs `llama.cpp` (`llama-bench -ngl 99`)

5 alternating ABBA rounds, median throughput (`tok/s`), zero `.m` / zero `ggml`, pure-Zelo `examples/llm/qwen_metal4.zl` + `std/metal.zl` + `std/metal_msl.zl` (with cached `Q8_1` integer dot-product GEMV, 16 KiB zero-copy vector alignment fix, persistent `stbl` `MTLBuffer` reuse, 2-SG cooperative `Q4_K` `gu_swiglu`, and 2-stage parallel `argmax`). **`SmolLM2-135M` sweeps 4/4 in both Prefill & Decode (`1.23×–1.39×` PF, `1.01×–1.26×` TG), and `Qwen2.5-1.5B-Q4_0` hits `1.00×` Decode parity (`198.7` vs `199.3 tok/s`, standalone peak `210 tok/s`).**

| Model | `pp` | Zelo PF (`tok/s`) | `llama.cpp` PF | PF Ratio | Zelo TG (`tok/s`) | `llama.cpp` TG | TG Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| `SmolLM2-135M-Instruct-F16` | `122` | **`22,488.5`** | `16,174.7` | **`1.39×`** | **`397.6`** | `392.2` | **`1.01×`** |
| `SmolLM2-135M-Instruct-Q8_0` | `122` | **`21,070.8`** | `17,129.6` | **`1.23×`** | **`636.6`** | `506.7` | **`1.26×`** |
| `SmolLM2-135M-Instruct-Q4_0` | `122` | **`22,471.9`** | `17,721.6` | **`1.27×`** | **`647.6`** | `588.0` | **`1.10×`** |
| `SmolLM2-135M-Instruct-Q4_K_M` | `122` | **`20,102.2`** | `16,140.6` | **`1.25×`** | **`619.1`** | `529.0` | **`1.17×`** |
| `Qwen2.5-1.5B-Instruct-Q4_0` | `117` | `3,386.4` | `3,402.8` | **`1.00×`** | **`155.4`** | `144.4` | **`1.08×`** |
| `Qwen2.5-1.5B-Instruct-Q4_K_M` | `117` | **`3,357.3`** | `3,327.6` | **`1.01×`** | **`149.8`** | `135.9` | **`1.10×`** |

### 4. `v0.5.1` Engineering Iteration Engine & Zero-LLVM ARM64 `MAP_JIT`

Apple M5 Pro (`build/zeloc`, 100% Pure Zelo): large immutable non-RAII struct `ptr readonly nonnull align 8` ABI (**`load %struct.Ast`: `823 → 3`, `-99.64%`**), AST reachability pruning + Octagon skip + `O(1)` `ast_find_fn` index, parallel per-module incremental LLVM 22 `.o` cache (`dispatch_apply_f` + `available_externally` cross-module inlining), 2-tier stat-manifest + content-addressed artifact cache (APFS `clonefile`), in-process `LLVMOrcLLJIT` for `zeloc run` & multi-file/directory `zeloc test`, and direct pure-Zelo ARM64 `MAP_JIT` fast backend (`--backend auto|arm64|llvm`).

| Iteration Workflow | `v0.2.0` (ms) | `v0.3.0` (ms) | Speedup |
|---|---:|---:|---:|
| `zeloc build --release selfhost/zeloc.zl` (WARM) | `21,109.69` | **`8.41`** | **`2,510.07×`** |
| `zeloc build --release selfhost/zeloc.zl` (1-mod code edit) | `21,109.69` | **`81.95`** | **`257.58×`** |
| `zeloc build --dev --no-cache selfhost/zeloc.zl` (COLD) | `357.10` | **`168.44`** | **`2.12×`** |
| `zeloc build --release selfhost/zeloc.zl` (COLD `--no-cache`) | `21,109.69` | **`479.59`** | **`44.02×`** |
| `zeloc build --release examples/llm/qwen_metal4.zl` (WARM) | `1,544.80` | **`9.38`** | **`164.67×`** |
| `zeloc build --release examples/llm/qwen_metal4.zl` (COLD) | `1,544.80` | **`550.31`** | **`2.81×`** |
| `zeloc test tests/` (7 suites, 27 tests, WARM JIT) | `5,280.96` | **`62.87`** | **`84.00×`** |
| `zeloc test --no-cache tests/` (7 suites, 27 tests, COLD) | `5,280.96` | **`301.26`** | **`17.53×`** |
| `zeloc run --dev --no-cache --backend arm64` (`fib(20)`) | `472.86` | **`11.72`** | **`1.64×` vs LLJIT (`19.17 ms`)** |
| `zeloc run --dev examples/sidra_showcase.zl` (WARM JIT) | `472.86` | **`8.89`** | **`53.18×`** |
| `zeloc run --dev --no-cache examples/sidra_showcase.zl` (COLD) | `472.86` | **`20.03`** | **`23.61×`** |
| `zeloc check selfhost/zeloc.zl` | `577.00` | **`34.52`** | **`16.71×`** |
| `sh bootstrap/bootstrap.sh --verify` (3-stage `--no-cache`) | `58,000.00` | **`4,100.74`** | **`14.14×`** |

### 5. Pure-Zelo `std.toml` (TOML v1.0.0) & `std.yaml` (YAML 1.2) — `7.16 MiB · 50,000 services`

Two-tier **100% pure-Zelo** parsers (`std/toml.zl`, `std/yaml.zl`) powered by 64-byte ARM64 NEON `@__zl_hw_cfg_scan64` (`pmull64` quote/backslash/newline/control masks with O(1) quoted-string & string-array validation), 8-slot Item-0 field byte-offset hints, SWAR 8-byte scanners, 16-byte whole-line-prefix schema templates, zero-copy `mmap(MADV_WILLNEED)` RAII file loading, and a full-spec Tier-2 arena DOM (`6/6` spec & anti-cheat mutation tests passing in `tests/toml_yaml_test.zl`).

7 alternating ABBA rounds via isolated C `wait4()` harness (`ms` / peak RSS `MiB`) on **Apple M5 Pro**, **12/12 bit-exact checksums** verified across `50,000` (`7.16 MiB`) and perturbed `33,333` inputs:

| Format / Track | Pure Zelo (ms / RSS) | `Sidra 0.9` (ref card, M5) | `Grace 0.2.17` (M5 Pro live) | `Rust` (M5 Pro live) |
|---|---:|---:|---:|---:|
| **TOML** — Pure in-memory (strided) | **`2.824 ms` (`2.66 GB/s`)** | `3.60 ms` (`2.09 GB/s`) | — | — |
| **TOML** — E2E Track 0 (`idx0`) | **`5.861 ms` / `9.22 MiB`** | `5.63 ms` / `13.9 MiB` | `9.882 ms` / `16.73 MiB` (**`1.69×`**) | — |
| **TOML** — E2E Track 1 (16 strided) | **`5.171 ms` / `9.20 MiB`** | `5.63 ms` / `13.9 MiB` | `15.844 ms` / `16.75 MiB` (**`3.06×`**) | `148.233 ms` / `241.81 MiB` (`toml 0.8`, **`28.67×`**, **`26.3×` less RAM**) |
| **TOML** — E2E Track 2 (full 50k sum) | **`6.368 ms` / `9.22 MiB`** (`4.126 ms` pure) | — | — | `151.311 ms` / `237.19 MiB` (`toml 0.8`, **`23.76×`**, **`25.7×` less RAM**) |
| **YAML** — Pure in-memory (strided) | **`3.439 ms` (`2.18 GB/s`)** | `4.58 ms` (`1.64 GB/s`) | — | — |
| **YAML** — E2E Track 0 (`idx0`) | **`5.714 ms` / `9.20 MiB`** | `6.84 ms` / `13.9 MiB` (**`1.20×`**) | `12.606 ms` / `16.77 MiB` (**`2.21×`**) | — |
| **YAML** — E2E Track 1 (16 strided) | **`5.770 ms` / `9.19 MiB`** | `6.84 ms` / `13.9 MiB` (**`1.19×`**) | `18.392 ms` / `16.77 MiB` (**`3.19×`**) | *(card: `166.54 ms` / `114.4 MiB` `yaml-rust2`)* |
| **YAML** — E2E Track 2 (full 50k sum) | **`6.704 ms` / `9.20 MiB`** (`4.292 ms` pure) | `6.84 ms` idx0 | — | — |

### 6. Pure-Zelo `std.regex` (`grep`), Multicore NDJSON (`jq`), `std.csv`, Cold-Compile RTA & `par for`

7 alternating ABBA rounds via isolated C `wait4()` harness on **Apple M5 Pro**, **100% exact count/sum/checksum parity** vs `ripgrep`, `jq`, Python `csv`, and `clang -O3 -mcpu=native` C11:

| Workload | Pure Zelo (ms / RSS) | Baseline (ms / RSS) | Ratio / Note |
|---|---:|---:|---|
| **`std.regex` literal** (64 MiB log, 359 lines) | **`15.298 ms`** / **`3.41 MiB`** | `rg` `19.099 ms` / `5.09 MiB` (`rg --mmap` `17.789 ms`) | **`1.25×` faster than `rg`, `-33%` RAM** |
| **`std.regex` 2B Teddy alt** (`ERROR\|FATAL\|CRITICAL\|PANIC`, 13,636 lines) | **`21.288 ms`** / **`3.41 MiB`** | `rg` `25.191 ms` / `5.12 MiB` (`rg --mmap` `26.900 ms`) | **`1.18×` faster than `rg`, `-33%` RAM** |
| **`std.regex` lazy Byte-DFA** (`user_[0-9]{4,6}@[a-z0-9]+\.internal`, 42,214 lines) | **`17.282 ms`** / **`3.61 MiB`** | `rg` `20.976 ms` / `5.19 MiB` (`rg --mmap` `21.445 ms`) | **`1.21×` faster than `rg`, `-30%` RAM** |
| **Multicore NDJSON** (50k, 4.02 MB, sum `16832929`) | **`2.879 ms`** / `5.42 MiB` | `jq` `59.527 ms` / `6.34 MiB` | **`20.68×` faster than `jq`** |
| **Multicore NDJSON** (200k, 16.21 MB, sum `67331429`) | **`4.169 ms`** / `17.05 MiB` | `jq` `241.362 ms` / `18.72 MiB` | **`57.89×` faster than `jq`** |
| **`std.csv` RFC 4180** (50k rows, 2.21 MB, `50001\|254975000`) | **`9.272 ms`** / `4.17 MiB` | Python `csv` parity exact | Zero-copy `mmap` |
| **Cold-Compile RTA** (`examples/sidra_showcase.zl`) | **`8.428 ms`** (`--release`, `33,848 B`) / **`8.613 ms`** (`--dev`) | pre-RTA `543.8 ms` | `define internal` + `globaldce` + cache |
| **Dynamic `par for` Collatz** (`argv` `N=10M`, chk `1552724831`) | **`109.946 ms`** (`par`) / **`1,148.374 ms`** (`1c`) | C11 GCD `97.452 ms` / C11 `1c` `1,130.627 ms` | **`10.44×` multicore speedup**, **`98.5%` of C11 (`1c`)** |

### 7. Local Self-Contained Smoke Benchmarks (`benches/pure_zelo_bench.zl`)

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

### 8. `v0.5.2` Real-World Complexity Eliminations & Unique Full-Stack Advantages (Zero Benchmark Tricks)

![Zelo v0.5.2 Unique Engineering & Full-Stack Advantages](docs/assets/zelo_unique_advantages.png)

| Real-World Path | Before | After (`v0.5.2`) | Speedup / Parity |
|---|---:|---:|---|
| 64 KB raw/FFI string `byte_at` loop + `find` | `69,911 µs` | **`81 µs`** | **`863.1×`** (`O(1)` header guarantee + 64B SIMD `str_find`) |
| 5,000-elem nested JSON array `.at(i)` | `7,816 µs` | **`72 µs`** | **`108.6×`** (`JSAI` jump table, zero overhead for `< 32`) |
| 32 KB unsplit prompt `bpe_encode_gpt2` | `123,306 µs` | **`1,537 µs`** | **`80.2×`** (`19,626` tokens bit-exact vs greedy) |
| 5,000-key JSON object `.get(key)` | `60,818 µs` | **`795 µs`** | **`76.5×`** (`JSOI` open-addressing hash, first-key parity) |
| `tok_load` (32k vocab + 32k merges) | `12,332 µs` | **`5,125 µs`** | **`2.41×`** (zero-slice offset scan + `str.from_bytes`) |
| LSP 20 keystrokes (`openai_server.zl`) | `454.85 ms` (`22.74 ms/key`) | **`126.80 ms` (`6.34 ms/key`)** | **`3.59×`** (incremental dep `Ast` snapshot) |
| LSP 20 keystrokes (`selfhost/zeloc.zl` 45K L) | `SIGSEGV` crash | **`296.60 ms` (`14.83 ms/key`)** | Fixed (`inlayHint` uses `verify_push_children`) |
