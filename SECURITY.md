# Zelo Security Model & Hardening Architecture

Zelo (`karosLi/zelo`) is engineered as a **memory-safe, race-free, capability-sandboxed** systems and Apple Silicon Metal 4 GPU programming language.

---

## Defense-in-Depth Guarantees (Zelo v0.3.0)

### 1. Memory & Arithmetic Safety (Dual-Backend Soundness)
- **Miné Octagon/DBM Static Verification & 64-Bit Stride Overflow Guards**: Proves 1D/2D/3D array/view bounds (`Vec`, `Slice`, `table`, `std.tensor::View2D`/`View3D`) and non-zero divisors statically (`E0501` / `E0502`), enforcing 64-bit signed non-overflow guards (`guard_requires_mul_overflow` & `i128` product upper-bound gating) on strided index products (`r * cols + c`, `(i * d1 + j) * d2 + k`) and invalidating struct sub-paths (`v.*`, `$len(v.*)`) on mutation.
- **Guaranteed Runtime Bounds Traps (Both Direct ARM64 & LLVM 22)**:
  - Every `Vec[i]` and `table.col[i]` access not statically proved emits a runtime bounds trap (`zelo_bounds_trap` / `__zelo_trap_bounds`) on BOTH Direct ARM64 (`--dev` / `--jit`) and LLVM 22 (`--release`).
  - Auto-vectorized ARM64 NEON SIMD loops emit an O(1) hoisted loop-entry bounds check covering all touched containers, retaining full SIMD speed without risking OOB writes.
  - `table.push(...)` checks `len < cap` before writing; `Vec::zeroed(n)` / `Vec::with_capacity(n)` / `Table::zeroed(n)` trap on negative sizes (`n < 0`).
- **Zero-UB Integer Division & Remainder**: Unproved `div`/`rem`/`/=` emit runtime checks for BOTH division by zero (`rhs == 0`) AND signed overflow (`i64::MIN / -1`, `i32::MIN / -1`) on BOTH backends (`zelo_div0_trap` / `__zelo_trap_div0`).
- **Sound `requires` & `ensures` Contracts**:
  - `requires` preconditions are statically checked against callers' Octagon domains (`E0503` on provable violation) AND enforced by an O(1) runtime check at callee entry (`zelo_contract_trap` / `__zelo_trap_contract`) — eliminating any possibility of bypassing Octagon bounds elision via a false `requires`.
  - `ensures` postconditions are verified on every return path (`E0504` on provable violation) and checked at runtime whenever not statically proved across all paths.

### 2. Concurrency & Data-Race Freedom (`E0304`)
- **`par for` / `par reduce` Static Data-Race Prevention**:
  - Mutating outer scalar variables or fields, pushing to outer `Vec`/`table`, mutating outer `Map`, or passing outer bindings as `mut` / `take` inside `par` loops is rejected at compile time (`E0304`).
  - Writes to outer containers inside `par for` must index by the parallel loop variable and cannot issue conflicting indices to the same container/column within one iteration.
- **Affine Ownership & Loop Use-After-Move**: Moving an outer binding via `take` inside `while`/`for` is rejected at compile time (`E0301`).
- **GPU Effect Purity Firewall**: `gpu for` / `gpu for (r, c)` / `gpu reduce` bodies cannot perform host I/O, filesystem, or network operations (`E0401`).

### 3. Deterministic Memory Reclamation (Recursive RAII Drop + Scoped String Arena + Recoverable C ABI Traps)
- **Recursive RAII Drop & Move/Clone Soundness**: Synthesizes `@__zelo_drop_<ty>`, `@__zelo_clone_<ty>`, and `@__zelo_disarm_<ty>` across arbitrary nested `Struct`, `Enum`/`Option`/`Result`, `Vec<Vec<T>>`, `table`, and refcounted `Map<K, V>` values across all control-flow exits, combining `compute_dead_move_spans` O(1) moves with deep-clones on live bindings (`zelo_live_alloc_count() == 0`).
- **Zero-GPU-UAF Free Hook**: `zelo_free_aligned`, `zelo_realloc_aligned`, and `zelo_free_unified` notify `runtime/zelo_metal.m` (`zelo_metal_on_free`) to synchronize pending Metal GPU command buffers and evict cached `MTLBuffer` entries BEFORE calling `free()`.
- **Escape-Fixpoint Scoped String Arena**: Functions and loops release non-escaping temporary heap strings (`f"..."`, `str` concat/slice, `json.escape`, `json.get_str`) via `zelo_str_mark` / `zelo_str_release` / `zelo_str_release_keep` while a transitive `Slice<str>` / `Map` / `Ptr<u8>` taint fixpoint prevents premature reclamation across views, branches, loop back-edges, and shadowed names.
- **Source-Mapped Traps & Recoverable `--lib` Execution (`zelo_try_call`)**: Runtime traps report `<file>:<line>:<col>` + stack backtraces (backed by DWARF v4 debug info) and can be caught cleanly by C/Rust/Python/Swift hosts via thread-local `sigsetjmp`/`siglongjmp` `zelo_try_call`.

### 4. Runtime C, Metal 4 GPU, HashMap & HTTP Hardening
- **Checked Size Arithmetic**: `zelo_alloc_aligned`, `zelo_alloc_zeroed`, `zelo_fs_read_*_slice`, `zelo_fs_read_*_into`, `zelo_str_concat`, and `zelo_json_escape` use overflow-checked arithmetic; failed `fopen` returns an empty `len == 0` slice rather than fake zeros.
- **Metal 4 GPU Bounds, Simdgroup WAR Barriers & `__TEXT` PSO Verification**: `zelo_gpu_matmul_f16`, `f16_off`, `q8_off`, `q4_off`, `f32`, and `zelo_gpu_for*` validate non-null pointers, checked dimensions, block alignments, and `offset + rows * cols <= len` BEFORE dispatch (`zelo_gpu_bounds_trap`). Row-parallel 256-thread lowering (`msl_gen.rs`) fences cross-simdgroup WAR device-buffer reads before writes and rejects loop-carried hazards back to sequential execution; O(1) pointer-identity PSO caching verifies Mach-O `__TEXT` write-protected segment residency (`zelo_is_ro_image_ptr`).
- **Keyed Anti-HashDoS `Map<K, V>`**: Per-process randomized 128-bit hash seed (`arc4random_buf` / `/dev/urandom`) defends `Map<str, V>` and `Map<i64, V>` against algorithmic collision attacks while preserving deterministic `std.str.hash`.
- **Hardened `std.http`**: Loopback-only bind (`127.0.0.1`), mutex-protected connection table, `SO_RCVTIMEO`/`SO_SNDTIMEO` Slowloris timeouts, strict 64 KiB header (`431`) & 16 MiB body (`413`) caps, strict `Content-Length` validation (`400`), CRLF/control-byte header injection rejection, and full-write `zelo_send_all`.

### 5. Supply-Chain & Outbound C FFI Capability Sandboxing (`zelo.toml` + `zelo.lock`)
- **Zero Ambient Authority & `with ffi` Firewall (`E0401`)**: Every effectful function (and top-level `const` initializer) declares its capabilities via `with io / env / clock / fs.Read / fs.Write / net.Listen / net.Connect / ffi`. Calling `extern "C" fn` or extracting raw pointers (`.as_ptr()`, `.as_mut_ptr()`, `Ptr<T>::null()`) without `with ffi` is rejected at compile time (`E0401`).
- **Compile-Time Package Ceiling & Linker Sanitization (`E0402` / `E0403` / `E0233`)**: `zelo.toml` `[capabilities] allow = [...]` and per-dependency `[dependencies] dep = { path = "...", allow = [...] }` enforce capability ceilings across both Zelo functions and `extern "C"` declarations (including live `zelo lsp` workspace checks). `@link` / `@link_framework` names are strictly validated against flag injection (`E0403`), and conflicting `extern "C"` symbol signatures are rejected (`E0233`).
- **Deterministic Integrity Verification (`zelo pkg verify`)**: Recomputes recursive SHA-256 digests over all `.zl` sources and `zelo.toml` manifests and verifies them against `zelo.lock`.

---

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories at [`https://github.com/karosLi/zelo/security/advisories`](https://github.com/karosLi/zelo/security/advisories). Do not open public issues for undisclosed vulnerabilities.
