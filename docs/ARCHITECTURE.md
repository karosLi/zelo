# Zelo Compiler & Runtime Architecture

> **Current `main` Branch (100% Pure-Zelo 5-Ring Clean Architecture)**: The repository `main` branch contains **0% Rust, 0% C, 0% Objective-C `.m`, and 0% Python**, organized into 5 acyclic rings enforced by `./build/zeloc arch --enforce`: Ring 0 (`std/rt.zl`), Ring 1 (`selfhost/*.zl`, incl. `ir_builder.zl`, `ir_loop_match.zl`, `arch.zl`; zero non-`rt` stdlib imports, zero `needs_gguf` hooks), Ring 2 (`std/runtime.zl` `1,082 L` + core stdlib), Ring 3 (`std/cfg_core.zl` + `std/toml.zl` + `std/yaml.zl` + `std/regex.zl` + `std/csv.zl` + `std/spatial.zl`), and Ring 4 (`std/metal.zl` + `std/metal_msl.zl` `204 KB` + `std/gguf*.zl`). Total `.zl` footprint: `~39.8K L / ~1.75 MB` (`38 B/line` non-MSL, zero code golf). On **Apple M5 Pro** (verified ABBA, exact checksums):
> - **CPU vs `Ichor 0.3.2` (7 rounds, 15/15 exact)**: Track 2 Stdlib Geomean **`3.14×`** (`sha256` `19.97×`, `heap` `5.41×`, `base64` `4.43×`, `churn` `3.90×` @ `1.39 MiB`, `json` `1.59×`, `mapint` `1.56×`, `crc32c` `1.47×`, `sort` `1.39×`); Track 1 Scalar Codegen Geomean **`2.27×`** (`vec_sum` `6.01×`, `quicksort_2m` `2.12×`, `tail_lcg` `1.94×`, `collatz` `1.81×`, `sieve_50m` `1.35×`); `sum_proved` **`16.83×`** @ `1.38 MiB` vs `764.39 MiB`.
> - **`std.toml` & `std.yaml` (`7.16 MiB · 50k`, 7 rounds, 12/12 exact)**: TOML **`2.824 ms (2.66 GB/s)`** pure / **`5.171 ms · 9.20 MiB`** strided (**`3.06×`** Grace, **`28.67×`** Rust `toml 0.8`) / **`6.368 ms`** full 50k; YAML **`3.439 ms (2.18 GB/s)`** pure / **`5.714–5.770 ms · 9.19–9.20 MiB`** E2E (**`1.19×–1.20×`** Sidra, **`2.21×–3.19×`** Grace).
> - **`std.regex`, Multicore NDJSON, `std.csv`, RTA & `par for`**: 64 MiB log literal **`6.255 ms`** (**`1.48×`** `rg`), Teddy alt **`12.774 ms`** (**`1.09×–1.15×`** `rg`); NDJSON 50k **`3.413 ms`** (**`18.95×`** `jq`), 200k **`5.051 ms`** (**`52.80×`** `jq`); CSV 50k **`11.740 ms`**; cold `--release` RTA **`78.433 ms`** (**`6.93×`** faster); dynamic `par for` Collatz `N=10M` **`113.381 ms`** vs `1,226.069 ms` (`1c`, **`10.81×`** multicore speedup).
> - **Metal 4 GGUF LLM vs `llama.cpp` (`llama-bench -ngl 99`, 5 rounds)**: **6/6 Prefill wins** (`1.01×–1.35×`: `SmolLM2-135M` `20.8k–22.5k tok/s`, `Qwen2.5-1.5B-Q4_0` `3,667.0 tok/s`, `Qwen2.5-1.5B-Q4_K_M` `3,531.0 tok/s`); `SmolLM2-135M` Decode **`514.0–702.0 tok/s`** (`1.15×–1.22×`).
> - **Engineering Iteration Engine (`v2.8.0`, Apple M5 Pro)**: Large immutable non-RAII struct `ptr readonly nonnull align 8` ABI (`load %struct.Ast`: `823 → 3`, `-99.64%`), `O(1)` `ast_find_fn` + BFS reachability pruning + Octagon fast-skip, parallel per-module incremental LLVM 22 slice cache (`dispatch_apply_f` + `available_externally`), 2-tier stat-manifest + content-addressed cache (`clonefile`), and in-process `LLVMOrcLLJIT` (`zeloc run` & multi-file/dir `zeloc test`). Self-build `--release`: **`8.01 ms` warm (`2,635.72×`)**, **`81.95 ms` 1-mod code edit (`257.58×`)**, **`412.39 ms` cold (`51.19×`)**; `qwen_metal4.zl`: **`9.38 ms` warm (`164.67×`)**; `zeloc test tests/` (25 tests): **`62.87 ms` warm (`84.00×`)**; `zeloc run --dev`: **`8.89 ms` warm (`53.18×`)** / **`20.03 ms` cold (`23.61×`)**; `zeloc check`: **`20.13 ms` (`28.66×`)**; `bootstrap.sh --verify` (3-stage `--no-cache`): **`4.10 s` (`14.14×`)**.
> - **Self-Hosted `v2.9.0` Additions (Apple M5 Pro, `Stage-2 == Stage-3` bit-identical)**: Strict IEEE-754 8-pixel (`4 × <2 x double>`) NEON escape-time vectorizer (`mandelbrot` **`123.84 ms`**, exact `329048732`), 100% general 32-wide block-filter SIMD `argmin` (`target_search` **`9.01 ms`**, `2.54×` faster than Rust `22.89 ms`), rare-literal dual-byte NEON anchor + 128-state lazy Byte-DFA streaming `std.regex` (64 MiB `nfa_email` **`8.38 ms @ 3.62 MiB`**, `1.23×` faster than `rg`), Metal 4 `Q8_1` decode + 16 KiB `__zl_vec_alloc_zeroed` zero-copy fix (`Qwen2.5-1.5B-Q4_0` TG **`198.7 tok/s`** parity, peak `210 tok/s`; `SmolLM2-135M-Q8_0` TG **`636.6 tok/s`, `1.26×`**), and pure-Zelo zero-LLVM direct ARM64 `MAP_JIT` backend (`selfhost/arm64_emit.zl`, `--backend auto|arm64|llvm`, cold `--no-cache` `11.72 ms` vs `19.17 ms` `LLVMOrcLLJIT`).
> - See [`README.md`](../README.md) for the full benchmark tables. The sections below describe the archived Stage 0 (`stage0-archive` / `v2.4.0`) Rust/C/ObjC bootstrap lineage whose algorithms and invariants were ported into `selfhost/*.zl` and `std/*.zl`.

Zelo is designed around three engineering invariants:

1. **Zero external Cargo dependencies**: Every frontend, abstract interpreter, optimizer, AArch64/NEON assembler, Mach-O/ELF/Wasm emitter, SHA-256 coder, formatter, doc generator, and LSP server is implemented in pure Rust (`std` only) across 6 workspace crates.
2. **Dual-Tier Compilation**: Sub-millisecond zero-LLVM Direct ARM64 (`MAP_JIT` & self-signed Mach-O) for instant dev/test feedback, paired seamlessly with an in-process LLVM 22 + Apple Silicon Metal 4 GPU backend for peak runtime throughput.
3. **Compile-Time Mathematical & Effect Soundness**: Miné Octagon/DBM static bounds & div-by-zero verification, alias/ownership checks, and least-privilege capability firewalls run on the same monomorphized HIR for both tiers.

---

## High-Level Compilation Pipeline

```mermaid
flowchart TD
    SRC[".zl Source Files + use ./mod + use std.*"] --> LEX["zelo-syntax: Lexer & Recursive-Descent Parser"]
    LEX --> LOAD["Multi-file Module Loader + 12 Embedded std.*"]
    LOAD --> HIR["HIR Lowering, impl/Try/? Desugar & Monomorphization"]
    HIR --> VER["zelo-verify: Octagon/DBM Proofs + Ownership + Capabilities"]
    VER --> OPT["zelo-opt: E-Graph Saturation + @specialize + Pure Eval"]

    OPT -->|--dev / --jit / zelo test| NATIVE["zelo-codegen-native"]
    OPT -->|--supercompile| SUPER["Closed Pure Evaluator -> 139B ELF / Signed Mach-O"]
    OPT -->|--release / GPU / table| LLVM["zelo-codegen-llvm"]

    NATIVE --> JIT["Apple Silicon MAP_JIT (in-process)"]
    NATIVE --> MACHO["Direct ARM64 + NEON Mach-O + SHA-256 LC_CODE_SIGNATURE"]
    NATIVE --> WASM["Direct Wasm32 1.0 Module"]

    LLVM --> IR["LLVM IR (noalias align 64, DBM bounds elided)"]
    LLVM --> MSL["msl_gen: Metal Shading Language 4.0 Kernels"]
    IR --> DL["Lazy dlopen(libLLVM.dylib) In-Process -O3"]
    MSL --> METAL["runtime/zelo_metal.m: Metal 4 Neural Accel + Binary Archive"]
    DL --> BIN["Native Executable + runtime/zelo_rt.c"]
    METAL --> BIN
```

---

## Workspace Crate Breakdown

| Crate | Key Modules | Responsibility |
|---|---|---|
| [`crates/zelo-syntax`](../crates/zelo-syntax) | `lexer.rs`, `parser.rs`, `ast.rs`, `loader.rs`, `stdlib.rs`, `hir.rs`, `cache.rs`, `diag.rs` | Lexing, parsing (`extern "C" fn`, `@link*`, `Ptr<T>`/`MutPtr<T>`), multi-file module loading, 12 embedded `std.*` sources (`std.tensor`, NIST `std.crypto`, `std.sort`, `std.hash`), `impl` & `Option`/`Result`/`?` desugaring, generic monomorphization, function-level incremental hashing (`IncrementalCache`). |
| [`crates/zelo-verify`](../crates/zelo-verify) | `octagon.rs`, `verifier.rs`, `ownership.rs`, `effects.rs` | Miné Octagon/DBM relational abstract domain (`±x ± y <= c`, Floyd-Warshall strong closure, 64-bit stride overflow guards, sub-path mutation invalidation), bounds & div-by-zero proof witnesses, move/mutability/aliasing checks, `with ffi` capability & GPU purity firewalls. |
| [`crates/zelo-opt`](../crates/zelo-opt) | `egraph.rs`, `partial_eval.rs`, `pure_eval.rs` | Equality saturation (algebraic & trap-preserving strength-reduction rewrites, `extern "C"` side-effect preservation), `@specialize` partial evaluation, deterministic closed-program evaluator for `--supercompile`. |
| [`crates/zelo-codegen-native`](../crates/zelo-codegen-native) | `arm64.rs`, `jit.rs`, `macho.rs`, `elf_x64.rs`, `wasm.rs`, `sha256.rs` | Zero-LLVM AArch64 + 128-bit NEON SIMD code generator, Apple Silicon `MAP_JIT` executor, self-signed Mach-O (`LC_CODE_SIGNATURE` with embedded SHA-256 CodeDirectory), minimal Linux x86-64 ELF, and Wasm32 emitter. |
| [`crates/zelo-codegen-llvm`](../crates/zelo-codegen-llvm) | `ir_gen.rs`, `drop_gen.rs`, `dwarf_gen.rs`, `ffi_gen.rs`, `llvm_api.rs`, `msl_gen.rs`, `lib.rs` | HIR -> LLVM IR with `noalias align 64`, inline `Vec::push` fast path, recursive RAII Drop/Clone/Disarm glue, DWARF v4 debug metadata, AArch64 C ABI / HFA `extern "C"` lowering, dynamic `dlopen` of LLVM 22 (`libLLVM.dylib`), and HIR -> Metal Shading Language (MSL) compiler with automatic 256-thread simdgroup row-parallel lowering (`zl_gpu_rowpar_*`). |
| [`crates/zelo-cli`](../crates/zelo-cli) | `main.rs`, `bindings_gen.rs`, `test_runner.rs`, `bench_runner.rs`, `doc_gen.rs`, `fmt.rs`, `lsp.rs`, `pkg.rs` | CLI driver, zero-copy Python (`--emit-python`) & Swift (`--emit-swift`) `--lib` binding generators, SHA-256 artifact cache, `@test` & `@bench` runners, doc generator, formatter, multi-file workspace stdio LSP server, and `zelo.toml`/`zelo.lock` package manager. |

---

## Key Subsystems in Depth

### 1. Direct ARM64 + NEON Backend (`zelo-codegen-native`)

In `--dev`, `--jit`, and default `zelo test` runs on Apple Silicon macOS, Zelo bypasses LLVM, `clang`, `ld`, and Apple's `codesign` completely:

- **Zero-libc Darwin syscalls**: Memory (`Vec<T>`, `Map<K, V>`, string formatting buffers) is allocated directly via `SYS_mmap`, and stdout writes use `SYS_write` directly (`svc #0x80`).
- **Auto-NEON Vectorization**: Simple counted reduction and elementwise loops over `table` and `Vec<f64>`/`Vec<f32>`/`Vec<i64>` emit 128-bit AArch64 NEON instructions (`FMLA.2D`, `FADD.2D`, `FMUL.4S`, `ADD.2D`) with scalar epilogues.
- **Self-Signed Mach-O**: `macho.rs` computes SHA-256 page hashes (`sha256.rs`) and writes an Apple Silicon-compliant ad-hoc `LC_CODE_SIGNATURE` directly into the binary, letting macOS execute freshly emitted binaries immediately in **0.24–0.85 ms**.
- **Cross-Platform Behavior**: On Linux x86-64 hosts, `zelo build`, `zelo run`, and `zelo test` automatically default to the native host target (`linux-x64`) and LLVM backend while still supporting explicit `--target macos-arm64` and `--target wasm32` cross-emission.

### 2. Miné Octagon / DBM Static Verifier (`zelo-verify`)

Each integer variable `v` is represented by two signed nodes (`2v` for `+v`, `2v+1` for `-v`) in a `2N × 2N` Difference-Bound Matrix storing constraints `u - v <= c`:

- Tracks relational invariants (`lo < hi`, `mid = lo + (hi - lo) / 2`, `i + 1 <= n`, 2D strides `r * cols + c < rows * cols`, non-zero divisors) across `if`/`else`, `while`, `for`, and `requires` clauses using widening and Floyd-Warshall strong closure.
- Emits a `ProofSet` mapping every proved array index and division AST/HIR site to its mathematical witness.
- Both `zelo-codegen-native` and `zelo-codegen-llvm` consume `ProofSet` to omit runtime bounds/div0 traps wherever statically proved; `zelo lsp` exposes the same witnesses via hover tooltips and `/* DBM proved */` inlay hints.

### 3. Metal 4 GPU Runtime & Unified Memory Zero-Copy (`runtime/zelo_metal.m` + `runtime/zelo_rt.c`)

- **16 KiB VM-Page-Aligned Unified Memory**: In `runtime/zelo_rt.c`, `zelo_alloc_aligned` and `zelo_alloc_zeroed` page-align allocations `>= 256 B` (`posix_memalign(..., 16384, ...)` rounded up to 16 KiB). This covers not only multi-megabyte weight tensors but also small single-token LLM decode activation vectors (`1–3 KiB`), enabling `MTLDevice newBufferWithBytesNoCopy:` with an internal pointer-to-`MTLBuffer` cache and **zero CPU↔GPU copies**.
- **Embedded AIR64 `.metallib` + O(1) `__TEXT` Pointer-Identity PSO Cache + Persistent `MTLBinaryArchive`**: `runtime/zelo_metal.m` verifies Mach-O `__TEXT` read-only segment membership (`zelo_is_ro_image_ptr`) for O(1) MRU + `(name_ptr, msl_ptr)` pipeline lookup (falling back to `zl_fnv1a` + `strcmp` for dynamic strings), uses stack-allocated buffer binding tables + encoder state caching, and persists compiled Metal pipelines on disk.
- **Automatic 256-Thread Simdgroup Row-Parallel Lowering (`msl_gen.rs`)**: 1D `gpu for` bodies containing inner `Sum` (including E-graph `fma`/`fma_f32`), `Max`, or `Min` reductions and unit-stride injective writes automatically lower to 256-thread (8-simdgroup) `zl_gpu_rowpar_<id>` kernels (`simd_sum`/`simd_max`/`simd_min` + 64-bit `zl_simd_*_i64` shuffles + `zl_red_sh[8]` + WAR-fenced `mem_device | mem_threadgroup` barriers), soundly falling back to sequential `zl_gpu_for_<id>` on loop-carried RAW/WAR recurrences or non-associative folds.
- **Matrix Compute Kernels**:
  - **FP16 Prefill GEMM (`gpu_matmul_f16` / `gpu_matmul_f16_off`)**: `128×128` 8-simdgroup `mpp::tensor_ops::matmul2d` leveraging Apple Silicon Metal 4 Neural Accelerators (up to **22.52 TFLOP/s** batched at `2048×2048` on M5 Pro).
  - **FP16 / Q8_0 / Q4_0 Decode GEMV (`M == 1`)**: High-occupancy `Split-K=32` (`N <= 4096`) and barrier-free in-register `simd_shuffle_down` (`N > 4096`) GEMV kernels.
  - **Q8_0 & Q4_0 Prefill Dequant-GEMM (`gpu_matmul_q8_off`, `gpu_matmul_q4_off`)**: GPU-private FP16 scratchpad + coalesced `zl_dequant_q{8,4}_to_f16` feeding Metal 4 Neural Accelerator `mpp::tensor_ops::matmul2d` (`M >= 16`), reaching **10,944–12,312 tok/s** prefill and **523–598 tok/s** decode on `SmolLM2-135M-Instruct` on M5 Pro.
  - **Direct Zero-Conversion `.gguf` v2/v3 Loader (`runtime/zelo_rt.c` Section 15)**: `mmap`-backed multi-threaded GGUF loader supporting `F32`, `F16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, and `Q6_K`, with 32×32 L1-tiled transpose+requantization (converting GGUF split-16 nibbles to Zelo adjacent-pair nibbles) and embedded GPT-2 BPE tokenizer export.
  - **FP32 GEMM (`gpu_matmul_f32`)**: `64×64` 4-simdgroup hardware-accelerated FP32 matmul (**6.15 TFLOP/s** batched at `2048×2048`).

### 3.1 `v1.7.0`–`v1.8.0` Direct ARM64 Dynamic GOT, Static Regex DFAs & Self-Healing Verifier

- **Direct ARM64 `sret` (`x8`) & Dynamic Mach-O/JIT Linkage (`crates/zelo-codegen-native/src/{arm64,macho,jit}.rs`)**: Pure micro-binaries stay 3-segment zero-GOT Mach-Os; programs calling `libzelo_rt.dylib`, `libSystem`, or scalar/pointer `extern "C" fn` emit a 4-segment Mach-O with `__DATA,__got` + `LC_DYLD_INFO_ONLY` bind opcodes (or `dlopen`/`dlsym` patch table under `MAP_JIT`). Internal `Vec`/`Slice`/`Struct` returns use AAPCS64 `x8` (`sret`).
- **Compile-Time Static Regex DFAs (`crates/zelo-opt/src/static_regex.rs`)**: Compiles constant pattern calls to `std.regex.{is_match, find, count_matches, count_lines}` into subset-constructed pure HIR byte DFAs (`<= 32` states) with contiguous byte-range compression and optional single-byte literal prefilters.
- **Octagon Counterexamples & `zelo fix`**: `Octagon::extract_counterexample` attaches concrete variable assignments to `E0501`–`E0504` and unproved proof-report sites, while `effects.rs` attaches byte-accurate `FixEdit` patches to `E0401` consumed by the multi-pass `zelo fix` CLI.

### 4. Runtime Discovery & Content-Addressed Build Cache

- **Runtime Lookup (`find_runtime_c`)**: Searches `$ZELO_RUNTIME_C`, then walks ancestors of `current_exe()` checking both `<prefix>/runtime/zelo_rt.c` (source tree) and `<prefix>/share/zelo/runtime/zelo_rt.c` (Homebrew & `install.sh` installed layouts).
- **Artifact Cache**: `zelo build` hashes compiler version, build mode, target, all transitively loaded `.zl` files, and (`--release`) `zelo_rt.c` + `zelo_metal.m` with SHA-256. Cache hits restore binaries in **~1.5 ms** (`--no-cache` bypasses).
- **Incremental Front-End Cache (`--incremental`)**: Tracks per-function signature & body hashes so body-only edits trigger early cutoff and avoid re-checking unaffected callers.

### 5. Security, Deterministic Memory Reclamation & Supply-Chain Sandbox (`SECURITY.md`)

- **Sound Contracts & Dual-Backend Traps**: `requires` preconditions are checked statically at call sites (`E0503`) and enforced via O(1) runtime checks at callee entry on BOTH Direct ARM64 and LLVM 22; `ensures` postconditions are verified on every return path (`E0504`). Unproved bounds, `div/rem` by zero, `i64::MIN / -1`, negative allocations, and Metal 4 matmul buffer dimensions all trap deterministically.
- **Race-Free Parallelism (`E0304`)**: `ownership.rs` rejects outer scalar mutation, container resizing, Map mutation, and non-disjoint writes inside `par for` / `par reduce` at compile time.
- **Recursive RAII Drop, Move/Clone Semantics & Scoped String Arena (`drop_gen.rs` + `ir_gen.rs`)**: Synthesizes type-directed `@__zelo_drop_<ty>`, `@__zelo_clone_<ty>`, and `@__zelo_disarm_<ty>` functions across arbitrary nested `Struct`, `Enum`/`Option`/`Result`, `Vec<Vec<T>>`, `Table`, and refcounted `Map` values, combining `compute_dead_move_spans` O(1) dead-local moves with deep-clones on live copies (`zelo_live_alloc_count() == 0`) and Metal's `zelo_metal_on_free` cache-eviction hook. Non-escaping functions and loops reclaim temporary heap strings in O(k) via `zelo_str_mark` / `zelo_str_release` / `zelo_str_release_keep` guarded by a transitive `Slice<str>`/`Map`/`Ptr<u8>` escape fixpoint.
- **DWARF v4 Debug Info & Recoverable C ABI Traps (`dwarf_gen.rs` + `runtime/zelo_rt.c`)**: Emits `!DICompileUnit`, `!DISubprogram`, and `!DILocation` metadata (`ZELO_DSYM=1` generates `.dSYM` bundles for `lldb`/`dwarfdump`/Instruments), prints `<file>:<line>:<col>` + stack backtraces on runtime traps, and provides thread-local `sigsetjmp`/`siglongjmp` `zelo_try_call` recovery for embedded `--lib` hosts.
- **Capability-Gated Outbound C FFI (`ffi_gen.rs`)**: Lowers `extern "C" fn` (`with ffi`, `@link`, `@link_framework`, `@link_name`) with Apple Silicon AArch64 HFA (`[N x float]` / `[N x double]`), integer register packing, and `sret` indirect struct conventions, subject to `zelo.toml` capability allowlists (`E0402`) and linker flag sanitization (`E0403`).
- **Hardened Runtime & Anti-HashDoS**: `Map<K, V>` uses a per-process 128-bit random seed (`arc4random_buf` / `/dev/urandom`); `std.http` enforces loopback bind, mutex-protected slots, socket timeouts, 64 KiB header (`431`) / 16 MiB body (`413`) limits, strict `Content-Length` (`400`), and CRLF injection rejection.
- **Compile-Time Supply-Chain Sandbox (`E0402`)**: `loader.rs` discovers `zelo.toml` `[capabilities]` and `[dependencies] allow = [...]`, tagging every imported function so `effects.rs` rejects unauthorized capability requests at compile time; `zelo pkg verify` validates recursive `.zl` SHA-256 digests against `zelo.lock`.

See [`SECURITY.md`](../SECURITY.md) for the complete security specification.
