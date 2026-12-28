# Zelo Language Specification (v0.4)

**Tagline:** *Sub-millisecond direct ARM64 compilation. Metal 4 Neural Accelerator & shared-tile GPU compute. True Octagon verification.*

Zelo (`.zl`) is a compiled, zero-GC, capability-tracked, data-oriented systems language designed from first principles to resolve the four fundamental architectural bottlenecks exposed by auditing Grace `0.2.11` (`egoist/grace`):

| Dimension | Grace `0.2.11` Architectural Ceiling | Zelo `0.1` First-Principles Solution | Target Gain |
|---|---|---|---|
| **Dev Build & JIT Latency** | Emits textual LLVM IR to disk and shells out to `llc`/`clang`/`ld`; single-threaded global `static mut` frontend; module-level `.gmeta` cache. | Pure-Rust, thread-safe, function-level incremental frontend + **Direct In-Memory ARM64 Mach-O (with embedded SHA-256 ad-hoc `LC_CODE_SIGNATURE`) & ARM64 `MAP_JIT` & x86-64 ELF & Wasm32** — zero external compiler/linker/codesign subprocesses. | **50×–200×** faster compile/run turnaround |
| **User-Code Compute Throughput** | Fast stdlib relies on hand-written C SIMD kernels in `runtime/*.c`; language itself lacks generics (`Vec<T>`), SoA layouts, auto-SIMD, stream fusion, and multi-core data parallelism. | First-class **`table` (64B-aligned SoA)** + **`par for` / `par reduce` (persistent lock-free multi-core pool)** + **`noalias`/NEON/AVX2 auto-vectorization** + **E-graph deforestation/fusion**. | **50×–150×** faster user-written compute on Apple M5 Pro |
| **Static Verification & Type System** | 7 flat type tags (`TY_ANY..TY_NAMED`, no parametric generics); "DBM" is 4 bitflags + 2 string fields (cannot prove binary search, sliding windows, two-pointer, or 2D indices). | Real **monomorphized parametric generics** (`struct Pair<A, B>`, `fn<T>`, `Vec<T>`) + **True Floyd-Warshall Octagon/DBM matrix solver** + interval/stride domain + machine-readable JSON proof certificates (`--emit-proofs`). | **Order-of-magnitude** deeper, sounder proofs in `< 0.05ms` |
| **Supercompilation & Specialization** | `--supercompile` is Linux x86-64 only and only freezes 0-input closed programs by running an LLVM binary once. | **Open-program partial evaluation & E-graph equality saturation (`@specialize`)** for programs *with runtime inputs*, plus cross-platform pure residualization (**136 B+ Linux x86-64 ELF** & **direct macOS ARM64 Mach-O**). | Works on open programs + macOS ARM64 natively |

---

## 1. Lexical Structure & Primitive Types

- Bindings: `let x = expr` (immutable by default), `var x = expr` (mutable), `const N: i64 = 100`.
- Primitive types: `i64`, `i32`, `u64`, `u32`, `u8`, `f64`, `f32`, `bool`, `str`, `void`.
- Expressions: arithmetic (`+`, `-`, `*`, `/`, `%`), bitwise (`&`, `|`, `^`, `<<`, `>>`), comparisons (`==`, `!=`, `<`, `<=`, `>`, `>=`), logical (`&&`, `||`, `!`), casts (`x as f64`), `if ... else ...` expressions, `while`, `for i in a..b`, `for i in a..=b`, `par for i in a..b`, `par reduce(+, init) i in a..b { expr }`, `become fn(...)` (guaranteed O(1)-stack tail calls).

---

## 2. Parametric Generics & Monomorphization

Unlike Grace's fixed `i64`-only `Vec`, Zelo supports real parametric structs and functions monomorphized at compile time into zero-overhead unboxed layouts:

```zelo
struct Pair<A, B> {
    first: A,
    second: B,
}

fn clamp<T>(x: T, lo: T, hi: T) -> T {
    if x < lo { return lo }
    if x > hi { return hi }
    x
}

fn main() -> i64 {
    let p = Pair<i64, f64> { first: 42, second: 3.14 }
    let c = clamp<i64>(p.first, 0, 100)
    c
}
```

Built-in generic containers (`Vec<T>`) are monomorphized directly over unboxed `T` (`i64`, `f64`, `f32`, `i32`, `u8`, structs).

---

## 3. First-Class `table` (64-Byte-Aligned SoA) & Structured Data Parallelism

`table` declares a cache-line-aligned Structure-of-Arrays (SoA) columnar container directly in the language:

```zelo
table Particles {
    x: f64,
    y: f64,
    vx: f64,
    vy: f64,
    mass: f64,
}

fn step_and_energy(mut p: Particles, dt: f64) -> f64 {
    let n = p.len()
    par for i in 0..n {
        p.x[i] = p.x[i] + p.vx[i] * dt
        p.y[i] = p.y[i] + p.vy[i] * dt
    }
    par reduce(+, 0.0) i in 0..n {
        0.5 * p.mass[i] * (p.vx[i] * p.vx[i] + p.vy[i] * p.vy[i])
    }
}
```

### Memory & Vectorization Guarantees
1. Every column `p.col` is allocated on a **64-byte alignment boundary** as an independent contiguous buffer.
2. When lowering `par for` / `par reduce` / `for` loops over `table` columns to LLVM 22 IR, Zelo marks every column pointer `noalias align 64`, attaches `!llvm.loop.vectorize.enable`, elides statically-proved bounds checks via Octagon/DBM, and compiles for `-mcpu=native` (Apple Silicon NEON/FP SIMD or x86-64 AVX2).
3. `par for` and `par reduce` dispatch across a **persistent, zero-allocation lock-free pthread work pool** (`zelo_rt.c`) sized to physical cores — zero per-loop thread-creation overhead.

---

## 4. True Octagon / DBM Relational Static Verifier

Zelo implements an authentic **Miné Octagon & Difference-Bound Matrix (DBM)** abstract domain (`2N × 2N` potential matrix over signed variables `v⁺, v⁻`) with full **Floyd-Warshall strong closure**, loop widening, branch refinement, and non-linear stride/midpoint transfer rules:

- **Proves relational invariants Grace cannot prove:**
  - Binary search midpoint: `0 <= lo < hi <= arr.len()` and `mid = lo + (hi - lo) / 2` ⇒ `0 <= mid < arr.len()`.
  - Sliding windows & SIMD chunks: `for i in 0..(n - 3)` ⇒ `0 <= i + 3 < n`.
  - Two-pointer invariants: `0 <= i < j < n` ⇒ `0 <= i < n` and `j - i >= 1`.
  - 2D linearized strides: `0 <= r < rows && 0 <= c < cols` ⇒ `0 <= r * cols + c < rows * cols`.
  - Guarded & affine divisors: `d = a + 1` with `a >= 0`, or `if d != 0`, or `if d > 0` ⇒ `d != 0`.
- **Compile-time rejection & JSON proof certificates:**
  - Provably out-of-bounds indices or division-by-zero halt compilation with structured diagnostics (`--diag-format json`).
  - `--emit-proofs` exports every proved bounds-check elision and div-zero discharge with its exact DBM inequality witness.

---

## 5. Capabilities, Algebraic Effects, Ownership & Provenance

- **Zero Ambient Authority:** Functions are pure by default. Side effects require explicit `with` capability rows (`with io`, `with fs`, `with clock`, `with net`, `with rand`). Calling an effectful builtin from a pure function is a compile error (`E0401[missing_capability]`).
- **Affine Ownership & Parameter Modes:**
  - `x: T` (immutable read borrow), `mut x: T` (exclusive mutable borrow), `take x: T` (consuming move; post-move use rejected with `E0301[use_after_move]`).
  - Modular provenance (`ref T of(a, b)`) and disjoint split-borrow verification (`mut p.{x}` vs `mut p.{y}`).
  - Precondition / postcondition contracts (`requires cond`, `ensures cond`) verified by the Octagon solver.

---

## 6. E-Graph Optimization & Open-Program Specialization (`@specialize`)

- **E-Graph Equality Saturation (`zelo-opt`):** Applies sound algebraic identities, strength reduction (`x * 2^k -> x << k`, `x % 2^k -> x & (2^k - 1)`), constant folding, common-subexpression discovery, FMA recognition, and loop-invariant hoisting over Zelo's typed SSA IR.
- **Open-Program Partial Evaluation (`@specialize`):** Specializes functions when *some* arguments are compile-time constants while *other* arguments remain dynamic runtime inputs — folding branches, unrolling fixed-degree polynomials/kernels, and emitting specialized residual code.
- **Pure Closed-World Supercompilation (`--supercompile`):** For effect-verified closed pure programs (no `io.stdin`/`fs`/`clock`/`args`/`rand`), evaluates the IR directly in-process (zero LLVM subprocess!) and emits:
  - **Linux x86-64**: `136 B + payload` static zero-libc ELF-64.
  - **macOS ARM64**: direct ad-hoc signed Mach-O executable in `< 0.2 ms`.

---

## 7. Dual-Tier Compilation Model & Incremental Caching

| Mode | Command | Backend | Typical Latency | Use Case |
|---|---|---|---|---|
| **In-Process ARM64 JIT** | `zelo run --jit file.zl` | `zelo-codegen-native` (`MAP_JIT` ARM64) | **~0.1–0.3 ms** | Instant iteration, tests, REPL, live evaluation |
| **Direct Native Dev** | `zelo build --dev file.zl` | `zelo-codegen-native` (Direct ARM64 Mach-O + embedded SHA-256 `LC_CODE_SIGNATURE`, zero `clang`/`ld`/`codesign`) | **~0.2–0.8 ms** | Standalone debug/dev executable |
| **In-Process LLVM 22 Release** | `zelo build --release file.zl` | `zelo-codegen-llvm` (`dlopen(libLLVM.dylib)` → NewPM `default<O3>` + `-mcpu=native` + cached `zelo_rt.o`) | **~30–120 ms** | Peak production throughput (NEON/AVX2 + 15-core parallel) |
| **Cross / Web** | `--target linux-x64` / `--target wasm32` | Direct ELF-64 / Wasm 1.0 binary emitters | **~0.2–0.5 ms** | Zero-toolchain cross-target & WebAssembly |
| **Function-Level Cache** | Automatic (`.zelo-cache/`) | Per-function `(sig_hash, body_hash)` early-cutoff query DB | **< 0.1 ms** on hit | Zero-recheck of unaffected callers |
