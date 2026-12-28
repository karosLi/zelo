# Zelo Compiler & Runtime Architecture

Zelo is designed around three engineering invariants:

1. **Zero external Cargo dependencies**: Every frontend, abstract interpreter, optimizer, AArch64/NEON assembler, Mach-O/ELF/Wasm emitter, SHA-256 coder, formatter, doc generator, and LSP server is implemented in pure Rust (`std` only) across 6 workspace crates.
2. **Dual-Tier Compilation**: Sub-millisecond zero-LLVM Direct ARM64 (`MAP_JIT` & self-signed Mach-O) for instant dev/test feedback, paired seamlessly with an in-process LLVM 22 + Apple Silicon Metal 4 GPU backend for peak runtime throughput.
3. **Compile-Time Mathematical & Effect Soundness**: Miné Octagon/DBM static bounds & div-by-zero verification, alias/ownership checks, and least-privilege capability firewalls run on the same monomorphized HIR for both tiers.

---

## High-Level Compilation Pipeline

```mermaid
flowchart TD
    SRC[".zl Source Files + use ./mod + use std.*"] --> LEX["zelo-syntax: Lexer & Recursive-Descent Parser"]
    LEX --> LOAD["Multi-file Module Loader + 11 Embedded std.*"]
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
| [`crates/zelo-syntax`](../crates/zelo-syntax) | `lexer.rs`, `parser.rs`, `ast.rs`, `loader.rs`, `stdlib.rs`, `hir.rs`, `cache.rs`, `diag.rs` | Lexing, parsing, multi-file module loading, 11 embedded `std.*` sources, `impl` & `Option`/`Result`/`?` desugaring, generic monomorphization, function-level incremental hashing (`IncrementalCache`). |
| [`crates/zelo-verify`](../crates/zelo-verify) | `octagon.rs`, `verifier.rs`, `ownership.rs`, `effects.rs` | Miné Octagon/DBM relational abstract domain (`±x ± y <= c`, Floyd-Warshall strong closure), bounds & div-by-zero proof witnesses, move/mutability/aliasing checks, capability & GPU purity firewalls. |
| [`crates/zelo-opt`](../crates/zelo-opt) | `egraph.rs`, `partial_eval.rs`, `pure_eval.rs` | Equality saturation (algebraic & strength-reduction rewrites), `@specialize` partial evaluation, deterministic closed-program evaluator for `--supercompile`. |
| [`crates/zelo-codegen-native`](../crates/zelo-codegen-native) | `arm64.rs`, `jit.rs`, `macho.rs`, `elf_x64.rs`, `wasm.rs`, `sha256.rs` | Zero-LLVM AArch64 + 128-bit NEON SIMD code generator, Apple Silicon `MAP_JIT` executor, self-signed Mach-O (`LC_CODE_SIGNATURE` with embedded SHA-256 CodeDirectory), minimal Linux x86-64 ELF, and Wasm32 emitter. |
| [`crates/zelo-codegen-llvm`](../crates/zelo-codegen-llvm) | `ir_gen.rs`, `llvm_api.rs`, `msl_gen.rs`, `lib.rs` | HIR -> LLVM IR with `noalias align 64` & Octagon check elision, dynamic `dlopen` of LLVM 22 C-API (`libLLVM.dylib`), and HIR -> Metal Shading Language (MSL) compiler for `gpu for` / `gpu reduce` / `shared` tiles. |
| [`crates/zelo-cli`](../crates/zelo-cli) | `main.rs`, `test_runner.rs`, `bench_runner.rs`, `doc_gen.rs`, `fmt.rs`, `lsp.rs`, `pkg.rs` | CLI driver, SHA-256 content-addressed artifact cache, `@test` & `@bench` runners, Markdown/HTML doc generator, comment-preserving formatter, stdio LSP server, and `zelo.toml`/`zelo.lock` package manager. |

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
- **Embedded AIR64 `.metallib` + Persistent `MTLBinaryArchive`**: Compiled Metal pipelines are cached across process invocations on disk so warm kernel startup is near-instant.
- **Matrix Compute Kernels**:
  - **FP16 Prefill GEMM (`gpu_matmul_f16` / `gpu_matmul_f16_off`)**: `128×128` 8-simdgroup `mpp::tensor_ops::matmul2d` leveraging Apple Silicon Metal 4 Neural Accelerators (up to **12.83 TFLOP/s** peak on M5 Pro).
  - **FP16 Decode GEMV (`M == 1` fast path)**: 256-thread coalesced `half4` Split-K=8 reduction kernel (`zl_gemv_f16_vec4`), avoiding tensor-tile underutilization during autoregressive single-token decode.
  - **Q8_0 Block Quantization (`gpu_matmul_q8_off`)**: 32-element block `int8` weights paired with `f16` scales; coalesced `char4` Split-K=8 GEMV and tiled GEMM reduce memory footprint by ~1.82–1.88× while improving decode throughput by ~13%.
  - **FP32 GEMM (`gpu_matmul_f32`)**: `64×64` 4-simdgroup hardware-accelerated FP32 matmul.

### 4. Runtime Discovery & Content-Addressed Build Cache

- **Runtime Lookup (`find_runtime_c`)**: Searches `$ZELO_RUNTIME_C`, then walks ancestors of `current_exe()` checking both `<prefix>/runtime/zelo_rt.c` (source tree) and `<prefix>/share/zelo/runtime/zelo_rt.c` (Homebrew & `install.sh` installed layouts).
- **Artifact Cache**: `zelo build` hashes compiler version, build mode, target, all transitively loaded `.zl` files, and (`--release`) `zelo_rt.c` + `zelo_metal.m` with SHA-256. Cache hits restore binaries in **~1.5 ms** (`--no-cache` bypasses).
- **Incremental Front-End Cache (`--incremental`)**: Tracks per-function signature & body hashes so body-only edits trigger early cutoff and avoid re-checking unaffected callers.

### 5. Security, Deterministic Memory Reclamation & Supply-Chain Sandbox (`SECURITY.md`)

- **Sound Contracts & Dual-Backend Traps**: `requires` preconditions are checked statically at call sites (`E0503`) and enforced via O(1) runtime checks at callee entry on BOTH Direct ARM64 and LLVM 22; `ensures` postconditions are verified on every return path (`E0504`). Unproved bounds, `div/rem` by zero, `i64::MIN / -1`, negative allocations, and Metal 4 matmul buffer dimensions all trap deterministically.
- **Race-Free Parallelism (`E0304`)**: `ownership.rs` rejects outer scalar mutation, container resizing, Map mutation, and non-disjoint writes inside `par for` / `par reduce` at compile time.
- **Deterministic Drop + Scoped String Arena**: Conservative escape analysis in `ir_gen.rs` emits LIFO RAII cleanup for non-escaping local `Vec<T>`, `table`, and `Map<K, V>` across all control-flow exits (`return`, `break`, `continue`, fallthrough), coordinated with Metal's `zelo_metal_on_free` cache-eviction hook (zero GPU UAF), while non-escaping loops reclaim temporary heap strings in O(k) via thread-local `zelo_str_mark` / `zelo_str_release`.
- **Hardened Runtime & Anti-HashDoS**: `Map<K, V>` uses a per-process 128-bit random seed (`arc4random_buf` / `/dev/urandom`); `std.http` enforces loopback bind, mutex-protected slots, socket timeouts, 64 KiB header (`431`) / 16 MiB body (`413`) limits, strict `Content-Length` (`400`), and CRLF injection rejection.
- **Compile-Time Supply-Chain Sandbox (`E0402`)**: `loader.rs` discovers `zelo.toml` `[capabilities]` and `[dependencies] allow = [...]`, tagging every imported function so `effects.rs` rejects unauthorized capability requests at compile time; `zelo pkg verify` validates recursive `.zl` SHA-256 digests against `zelo.lock`.

See [`SECURITY.md`](../SECURITY.md) for the complete security specification.
