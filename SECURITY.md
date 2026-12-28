# Zelo Security Model & Hardening Architecture

Zelo (`kiln-sh/Zelo`) is engineered as a **memory-safe, race-free, capability-sandboxed** systems and Apple Silicon Metal 4 GPU programming language.

---

## Defense-in-Depth Guarantees (Zelo v1.1+)

### 1. Memory & Arithmetic Safety (Dual-Backend Soundness)
- **Miné Octagon/DBM Static Verification**: Proves array bounds (`Vec`, `table`) and non-zero divisors statically (`E0501` / `E0502`) to elide inner-loop runtime checks with zero cost.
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

### 3. Deterministic Memory Reclamation (RAII Drop + Scoped String Arena)
- **Escape-Aware Deterministic Drop**: Non-escaping local `Vec<T>`, `table`, and `Map<K, V>` handles are automatically freed at block/loop/function exits (`return`, `break`, `continue`, normal fallthrough) with zero GC pauses.
- **Zero-GPU-UAF Free Hook**: `zelo_free_aligned` / `zelo_realloc_aligned` notify `runtime/zelo_metal.m` (`zelo_metal_on_free`) to synchronize pending Metal GPU command buffers and evict cached `MTLBuffer` entries BEFORE calling `free()`.
- **Thread-Local Scoped String Arena**: Loops and functions whose strings do not escape release all temporary heap strings (`f"..."`, `str` concat/slice, `json.escape`, `json.get_str`) in O(k) via `zelo_str_mark` / `zelo_str_release` while never freeing `.rodata` literals.

### 4. Runtime C, Metal 4 GPU, HashMap & HTTP Hardening
- **Checked Size Arithmetic**: `zelo_alloc_aligned`, `zelo_alloc_zeroed`, `zelo_fs_read_*_slice`, `zelo_fs_read_*_into`, `zelo_str_concat`, and `zelo_json_escape` use overflow-checked arithmetic; failed `fopen` returns an empty `len == 0` slice rather than fake zeros.
- **Metal 4 GPU Buffer Bounds Validation**: `zelo_gpu_matmul_f16`, `f16_off`, `q8_off`, `f32`, and `zelo_gpu_for*` validate non-null pointers, checked dimensions, 32-element Q8_0 alignment, and strict `offset + rows * cols <= len` BEFORE dispatching to Metal (`zelo_gpu_bounds_trap`).
- **Keyed Anti-HashDoS `Map<K, V>`**: Per-process randomized 128-bit hash seed (`arc4random_buf` / `/dev/urandom`) defends `Map<str, V>` and `Map<i64, V>` against algorithmic collision attacks while preserving deterministic `std.str.hash`.
- **Hardened `std.http`**: Loopback-only bind (`127.0.0.1`), mutex-protected connection table, `SO_RCVTIMEO`/`SO_SNDTIMEO` Slowloris timeouts, strict 64 KiB header (`431`) & 16 MiB body (`413`) caps, strict `Content-Length` validation (`400`), CRLF/control-byte header injection rejection, and full-write `zelo_send_all`.

### 5. Supply-Chain Capability Sandboxing (`zelo.toml` + `zelo.lock`)
- **Zero Ambient Authority (`E0401`)**: Every effectful function declares its capabilities via `with io / env / clock / fs.Read / fs.Write / net.Listen / net.Connect`.
- **Compile-Time Package Ceiling (`E0402`)**: `zelo.toml` `[capabilities] allow = [...]` and per-dependency `[dependencies] dep = { path = "...", allow = [...] }` are enforced directly inside `zelo-syntax` + `zelo-verify`. A dependency restricted to `allow = []` (pure) cannot access disk, network, or stdout.
- **Deterministic Integrity Verification (`zelo pkg verify`)**: Recomputes recursive SHA-256 digests over all `.zl` sources and `zelo.toml` manifests and verifies them against `zelo.lock`.

---

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories at [`https://github.com/kiln-sh/Zelo/security/advisories`](https://github.com/kiln-sh/Zelo/security/advisories). Do not open public issues for undisclosed vulnerabilities.
