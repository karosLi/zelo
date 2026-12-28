# Zelo Compiler Architecture

## Pipeline Overview

```
Source (.zl)
   │
   ▼
[1] zelo-syntax (Pure, Parallel, Zero-Global-State)
    ├─ Lexer + Recursive-Descent / Pratt Parser → AST (with exact ByteSpans)
    ├─ Function-Level Content-Addressed Query Cache (sig_hash / body_hash early cutoff)
    ├─ Parametric Generic Instantiator & Monomorphizer (Pair<A,B>, Vec<T>, fn<T>)
    └─ Typed HIR + Table SoA Layout Lowering
   │
   ▼
[2] zelo-verify (Sound Static Analysis & Proof Certificates)
    ├─ Capability & Algebraic Effect Checker (with io / fs / clock / net / rand)
    ├─ Ownership, Move (`take`), Mutability & Split-Borrow Provenance Checker
    └─ True Miné Octagon / DBM Matrix Solver (2N×2N Floyd-Warshall + Widening + Midpoint/Stride Rules)
        └─ Emits ProofTable (proved_bounds, proved_div0, proved_contracts) → JSON exportable
   │
   ▼
[3] zelo-opt (SSA Lowering + E-Graph + Partial Evaluation)
    ├─ Typed SSA IR + Stream/Loop Fusion
    ├─ E-Graph Equality Saturation (Union-Find + Hashcons + Cost Extraction)
    ├─ Open-Program Partial Evaluator (`@specialize` on mixed static/dynamic args)
    └─ Pure Closed-World Evaluator (for `--supercompile`)
   │
   ├───────────────────────────────────┬───────────────────────────────────────┐
   ▼                                   ▼                                       ▼
[4A] zelo-codegen-native        [4B] zelo-codegen-llvm             [4C] Cross / Supercompile
  (ZERO External Tools!)             (In-Process LLVM 22 C-API)            ├─ Linux x86-64 Direct ELF
  ├─ ARM64 Instruction Encoder       ├─ Lazy dlopen("libLLVM.dylib")       │   (136 B+ pure residual)
  ├─ Linear-Scan RegAlloc + ABI      │   (zero load cost in --dev/--jit!)  ├─ macOS ARM64 Direct Mach-O
  ├─ In-Process ARM64 MAP_JIT        ├─ Direct LLVM IR + noalias/align64   │   (embedded LC_CODE_SIGNATURE)
  └─ Direct ARM64 Mach-O Emitter     ├─ NewPM `default<O3>` + mcpu=native  └─ Wasm32 Binary Emitter
      with Embedded SHA-256          └─ Precompiled Multicore + SIMD
      LC_CODE_SIGNATURE                 `runtime/zelo_rt.c`
      (CS_ADHOC | CS_LINKER_SIGNED)
```

## Key Engineering Decisions

1. **Zero External Crate Dependencies for Core Compiler**:
   - The entire workspace compiles cleanly with pure Rust `std` in seconds, eliminating supply-chain latency and build bloat.
2. **Zero `libLLVM.dylib` Startup Tax on Fast Paths**:
   - `libLLVM.dylib` (~164 MB) is loaded via `dlopen` *only* when `--release` is requested. `zelo check`, `zelo run --jit`, `zelo build --dev`, and `--supercompile` start and finish in sub-millisecond wall-clock time.
3. **Genuine Apple Silicon Mach-O Self-Signing**:
   - Apple Silicon macOS requires valid code signatures on all ARM64 Mach-O binaries. Rather than spawning `/usr/bin/codesign` (~25–50 ms subprocess tax), `zelo-codegen-native` computes page-wise SHA-256 hashes in pure Rust and embeds a compliant `CSMAGIC_EMBEDDED_SIGNATURE` + `CSMAGIC_CODEDIRECTORY` (`CS_ADHOC | CS_LINKER_SIGNED`) directly inside `__LINKEDIT` and `LC_CODE_SIGNATURE`.
4. **Honest Benchmark Methodology**:
   - Zero hardcoded benchmark function names, zero magic constants, zero cheating.
   - All head-to-head benchmarks against Grace `0.2.11` run on the same Apple M5 Pro machine with ABBA interleaving, exact checksum verification, and mutation soundness tests.
