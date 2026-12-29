# Changelog

All notable changes to **Zelo** (`kiln-sh/Zelo`) are documented in this file.

---

## [1.2.0] - 2026-12-29

### Embeddable C ABI, Differential Fuzzing, Serious Industry Baselines, Core Expressiveness & Q4_0 Metal 4

#### Minimal Stable C ABI (`zelo build --lib`) & Zero-Copy C/Rust Host Embedding
- **Library & Header Emission (`zelo build --lib <file.zl> -o <out.dylib|out.a> [--header <out.h>]`)**: Exports `pub fn` kernels under C calling convention (`zl_<name>`, excluded from internal `fastcc`), auto-registers embedded AOT Metal `.metallib` via `@llvm.global_ctors` + explicit `zelo_lib_init()`, and generates a self-contained C99/C++ `.h` header with exact `ZeloSlice_<T>`, `ZeloTable_<Name>`, and `ZeloStruct_<Name>` ABI layouts.
- **16 KiB Unified Memory Helpers (`runtime/zelo_rt.c`)**: Added `zelo_alloc_unified(size_t)` (16 KiB Apple Silicon VM-page-aligned & zero-initialized for zero-copy Metal `newBufferWithBytesNoCopy:`), `zelo_free_unified(void*)` (evicts cached Metal buffer wrappers before `free`), and weak-stub `zelo_gpu_sync()` (overridden by `runtime/zelo_metal.m` on GPU builds).
- **Verified C & Rust Host Examples (`examples/c_abi_embed/`)**: `kernel.zl` + `host.c` (`clang -O3 -Wall -Wextra -Werror`) + `rust_host.rs` (`rustc -O`) run CPU SoA `Particles` + Metal 4 GPU SAXPY + CPU `Slice<f32>` dot product over the exact same host pointers (`zero_copy=1`, `aligned_16k=1`, `0.000000` max error).

#### Differential Fuzzing & Proof-Elision Reference Oracle (`--no-proof-elision`)
- **`--no-proof-elision` CLI Flag**: Runs static verification normally while disabling Octagon bounds/div0 check elision in codegen so full runtime checks serve as a ground-truth oracle.
- **Dual-Backend Differential Fuzzer (`crates/zelo-cli/tests/differential_fuzz.rs`)**: Deterministic `SplitMix64` generator executing **76 randomized cases** (66 valid kernels + 10 dynamic-trapping programs, 430 elided bounds + 55 elided div0) across `--dev`, `--release`, and `--release --no-proof-elision`, asserting 100% bit-exact exit code and checksum parity.

#### Core Language Expressiveness (Both Direct ARM64 & LLVM 22)
- **Traits & Bounded Generics**: `trait Name { ... }` with required & default methods, `Self` substitution in signatures and method bodies, `impl Trait for Type` (structs, primitives like `i64`, `Vec<T>`/`Slice<T>`/`Map<K, V>`, and concrete generic specializations like `impl Score for Box<i64>`), bounded generics `<T: TraitA + TraitB>`, conditional generic impl bounds (`impl<T: Bound> Trait for Wrap<T>`), `Trait::method(x)`, and `T::assoc()` (`E0227`–`E0230`).
- **Zero-Cost Monomorphized Closures**: `|x| expr`, `|x: T| -> R { ... }`, `|| expr`, `fn(A, B) -> R` parameter rewriting & call-site inference across free functions, `impl` methods, and static calls; immutable-by-value captures (`E0232`), owned-container capture rejection (`E0306`), named function `mut`/`take` rejection (`E0232`), branch/return type checks (`E0205`), and minimal leaf capability inference.
- **Zero-Copy `Slice<T>` Views**: `v[a..b]` and sub-slicing `s[a..b]` with Octagon DBM bounds proving, `$len(s)` invalidation/propagation on shadowing/reassignment, runtime OOB traps on both backends, `.push()` rejection (`E0210`), escape/active-borrow prevention (`E0305`), origin immutability enforcement (`E0302`), overlapping `par for` alias detection (`E0304`), safe LLVM `par` aliasing & `gpu for` length & `become` lowering, and safe Direct ARM64 scalar fallback on overlapping slices.

#### Metal 4 Q4_0 Quantization, SSE ChatML Streaming & Real Open-Source LLM
- **Metal 4 Q4_0 (`runtime/zelo_metal.m`)**: Added `gpu_matmul_q4_off` (`zl_gemv_q4_vec8`, `zl_gemm_q4_vec8`, 32-element symmetric 4-bit block quantization, 4-element alignment and checked slice bounds) plus O(1) static internal MSL pipeline fast-path.
- **HTTP SSE Streaming (`runtime/zelo_rt.c`, `std.http`)**: Added `http.sse_begin` / `http.sse_send` / `http.sse_end` (`with net.Listen`) with `STREAMING` / `STREAM_BUSY` slot state machine, `pthread_cleanup`, and CRLF rejection; upgraded `examples/llm/openai_server.zl` with `/v1/chat/completions`, multi-turn `system`+`user` extraction, RFC 8259 `"stream"` detection, UTF-8 boundary buffering, and prompt length HTTP 400 validation.
- **Real HuggingFace `SmolLM2-135M-Instruct` & Converters**: Upgraded `examples/llm/convert_hf.py` (multi-shard Safetensors, `--quant q4_0`, HF half-split `rope_neox`, `rms_norm_eps_e6`, ChatML special tokens) and `examples/llm/tokenizer.zl` (4 KiB chunked O(N) `tok_load`, 20× faster 49k-vocab load).

#### Honest Industry Baselines (`benchmarks/serious_baselines.py`) & Clean-Context Audit Hardening
- Replaced Grace-only comparisons in `README.md` with same-machine **Apple M5 Pro** benchmarks against **Apple Clang 21**, **rustc 1.90**, **Apple `MPSMatrixMultiplication`**, **Apple `Accelerate` AMX BLAS**, and **`llama.cpp` (`llama-bench`)** on real `SmolLM2-135M-Instruct`, plus honest Direct ARM64 fallback rate disclosure (5/14 executable examples = 35.7%).
- Resolved **31 concrete P0/P1 findings** across three rounds of clean-context compiler, runtime, and C ABI audits (`v12_adversarial_audit_regression_all_p0_p1` & `carbon_c_abi_egraph_and_musttail_regression`), including strict cross-platform C ABI export validation, read-only Metal staging write-back protection (`write_mask`), trap-preserving E-Graph rewrites, cross-arity `become` lowering, and hoisted `@zelo_gpu_sync()` (cutting C/Rust FFI CPU dot latency from `96 µs` to **`1.0 µs`**).

---

## [1.1.1] - 2026-12-29

### Deep Audit Security & Soundness Hardening (3-Round Clean-Context Codex Audit — All P0 / P1 / P2 / P3 Resolved)

#### Verifier, Effects, Ownership & Partial Evaluation
- **Contract Purity & Preservation**: `crates/zelo-verify/src/effects.rs` enforces pure effect checking inside `requires`/`ensures` clauses (including builtin tail calls); `crates/zelo-opt/src/partial_eval.rs` preserves contracts instead of specializing contracted functions away.
- **Function-Scoped Proof Keys & Complete Octagon Soundness**: `ProofKey = (fn_name, span.start, span.end)` with unproved-site revocation prevents nested/cross-file/monomorphized/unrolled span collisions (fixing `x / 3 / d` and `@specialize` unrolling); `Call` and loop mutation collectors invalidate Octagon facts for all `mut` args, lvalue indices, `Vec`/`table` pushes, and container rebindings; `Return`/`Become`/`Break`/`Continue` track reachable loop exits, conditional expression mutations (`&&`/`||`/`if`/`match`), and postcondition checks cleanly.
- **Affine `par` Race Checker & Branch/Loop Ownership**: Rewrote `par` E0304 analysis with normalized affine index expressions (rejecting zero-stride `v[i - i]`, `i64::MIN` stride overflow, narrowing casts like `as u8`, and cross-iteration outer read/write races like `v[i] = v[0]` while permitting disjoint affine strides like `v[2*i]` / `v[2*i+1]`). Fixed `E0301` fallthrough move merging across `if`/`match` arms, `continue` backedges before `break`, and `while` conditions.

#### Frontend, Module Loader & Package Integrity
- **HIR Exhaustiveness, Value Branches & `table.push` Type Checking**: Enforces `table.push` column arity (`E0204`) and column type compatibility/coercion (`E0205`), value-producing `int`/`bool` `match` exhaustiveness (`E0220`), and rejects non-diverging `void` branches in value `if`/`match` expressions.
- **Shared Strict Manifest Parser, Dependency Sandbox & Lockfile Integrity**: Unified quote- and comment-aware `zelo.toml` parsing (`parse_zelo_manifest_str`, decoding quoted section headers and keys) across `loader.rs` and `pkg.rs`; rejects duplicate keys across `[package]`, `[capabilities]`, and `[dependencies]` (`E0223`), root-name collisions, root/entry-overlapping dependency paths, and overlapping canonical dependency roots; enforces canonical boundary checks (`E0403`) on both named dependency entries (preventing symlink escapes) and transitive `../` imports; distinguishes restricted `allow = []` from unrestricted omitted `[capabilities]` in `zelo.lock`, rejects shadowed nested `zelo.toml` manifests, rolls back `pkg add` on lock failure, and binds selected `entry`, logical-to-canonical symlink maps, resolved import order, and all loaded files into `zelo.lock` SHA-256 digests while propagating loader/I/O errors cleanly.

#### Direct ARM64 & LLVM 22 Codegen Soundness
- **Direct ARM64 (`crates/zelo-codegen-native/src/arm64.rs`)**: Range-checks all branch (`B`/`Bl`/`BCond`/`Cbz`/`Cbnz`) and `ADR` fixups, routes every stack spill through `alloc_slots` with peak-slot frame estimation, fixes 1-byte `u8`/`bool` `Vec`/`table` load/store strides (`ldrb`/`strb`), stages `become` arguments before overwrite and enforces `ensures` on contracted tail calls, and traverses `Call` arguments (e.g. `fma`) in NEON loop container bounds hoisting.
- **LLVM 22 (`crates/zelo-codegen-llvm/src/ir_gen.rs`)**: Greatest-fixpoint freshness analysis (including recursive factories and nested expression `return`s) prevents double-free on aliased handles; string arena scoping skips pure scalar functions (preserving constant-stack `musttail` recursion) and tracks `TablePush`, `Ty::Table`, and `Become` escapes; `par` outlines forward pinned container lengths (including nested `par` and `.len()`) and keep unproved bounds traps active; `table.push` and `print*`/`println*` coerce integer/float widths cleanly; both-arms-returning `IfExpr` omits unreachable join labels.

#### C & Apple Silicon Metal 4 Runtime Hardening
- **C Runtime (`runtime/zelo_rt.c`)**: Publishes free hooks atomically and flushes GPU hooks *before* `memcpy` in `zelo_realloc_aligned`; sizes `zelo_f64_to_str`/`zelo_i64_to_str` dynamically via `snprintf(NULL, 0, ...)`; uses authoritative `pthread_getspecific` with thread-exit cleanup for scoped string arenas; locks `Map` key ownership at construction, duplicates owned string keys, and retries short/`EINTR` `/dev/urandom` reads; serializes `par` pool submissions (`pthread_once` + mutex + inline nested fallback + deferred cancellation during dispatch/wait + overflow-free unsigned CAS tile claiming + wrapping integer reductions); clamps `zelo_fs_read_str_range` to remaining file length before allocation, validates all `std.fs` sizes before opening, and checks short writes + `fclose()` errors.
- **Hardened `std.http`**: Non-blocking sockets (`O_NONBLOCK`) with `SIGPIPE` disabled (`SO_NOSIGPIPE` / `MSG_NOSIGNAL`), monotonic `poll()` deadlines across connect/send/recv, generation-tagged server listener handles (`zelo_http_listen`/`local_port`/`accept`/`close`) and connection IDs + `EMPTY`/`PARSING`/`READY` states + `zelo_http_discard` + thread-cancel cleanup across accept/respond/post_local, mutex-copied request fields, strict RFC 9110 token header parsing, rejection of duplicate `Content-Length` (`400`), `Transfer-Encoding` (`501`), early EOF (`400`), embedded NUL bodies, and `1xx` one-shot responses, `204`/`304`/`HEAD` bodyless rules, and incremental client `1xx` skipping + immediate stop at `Content-Length`.
- **Metal 4 Runtime (`runtime/zelo_metal.m`)**: Serializes Metal initialization, pipeline caching (keyed by source hash + Metal 4 mode with safe Foundation paths), encoding, synchronization (`MTLCommandBufferStatusCompleted` check), and range-overlap eviction (`malloc_size` interior slice coverage + verified 16 KiB `NoCopy` extent) under `g_metal_mu`; tracks unbounded in-flight `MTLBuffer` ranges and staged copybacks (flushing overlapping slices); validates 31-slot binding and 4 KiB `setBytes` limits, 32-bit shader dimensions/indices, byte-size/rounding overflows, `q_off`/`c_off` 4-element alignment, and wrapping `i64` GPU reductions.

---

## [1.1.0] - 2026-12-29

### Security & Safety Hardening (P0 + P1 + P2)

#### P0 — Language & Dual-Backend Soundness
- **Static Parallel Data-Race Prevention (`E0304`)**: `crates/zelo-verify/src/ownership.rs` rejects mutating outer scalars/fields, pushing to outer `Vec`/`table`, mutating outer `Map`, passing outer `mut`/`take` bindings, writing non-loop-indexed outer slots, or issuing conflicting cross-iteration indices inside `par for` / `par reduce`. Also rejects use-after-move across loop iterations (`E0301`).
- **Sound `requires` & `ensures` Contracts**: `crates/zelo-verify/src/verifier.rs` checks `requires` statically against caller Octagon domains (`E0503`) and verifies `ensures` across all return paths (`E0504`); both Direct ARM64 and LLVM 22 emit O(1) runtime entry/exit contract traps (`zelo_contract_trap` / `__zelo_trap_contract`), closing the precondition soundness bypass.
- **Dual-Backend Runtime Bounds, Div0 & `INT_MIN / -1` Traps**: Direct ARM64 (`crates/zelo-codegen-native/src/arm64.rs`) now emits runtime bounds traps on all unproved `Vec`/`table` accesses, O(1) hoisted loop-entry bounds checks on auto-NEON SIMD loops, negative allocation guards, and zero-UB integer div/rem/`i64::MIN / -1` traps (`compile_program_arm64_with_proofs`). LLVM 22 (`crates/zelo-codegen-llvm/src/ir_gen.rs`) adds runtime div0 & `INT_MIN / -1` traps, negative `Vec`/`table` allocation checks, and `table.push` capacity checks.

#### P1 — C Runtime, HTTP, HashMap & Metal 4 GPU Hardening
- **Metal 4 GPU Buffer Bounds Validation**: `runtime/zelo_metal.m` validates non-null pointers, checked dimensions, 32-element Q8_0 alignment, and `offset + rows * cols <= len` before dispatching `gpu_matmul_f16`, `f16_off`, `q8_off`, `f32`, or `gpu_for*` (`zelo_gpu_bounds_trap`).
- **Checked Size Arithmetic & Correct FS Errors**: `runtime/zelo_rt.c` eliminates allocation/slice integer wraparounds (`zelo_checked_mul_size`, `zelo_checked_add_size`, `zelo_checked_i64_range`) and fixes `fs_read_*_slice` to return `len == 0` when `fopen` fails.
- **Anti-HashDoS `Map<K, V>`**: Per-process randomized 128-bit hash seed (`arc4random_buf` / `/dev/urandom`) protects `Map<str, V>` and `Map<i64, V>` against collision DoS while keeping `std.str.hash` deterministic.
- **Hardened `std.http`**: Mutex-protected connection slots, `SO_RCVTIMEO`/`SO_SNDTIMEO` timeouts, strict 64 KiB header (`431`) & 16 MiB body (`413`) limits, strict `Content-Length` parsing (`400`), CRLF/control-byte header injection rejection, and full-write `zelo_send_all`.

#### P2 — Deterministic Memory Reclamation & Supply-Chain Sandboxing
- **Escape-Aware Deterministic Drop & Zero-GPU-UAF Hook**: Non-escaping local `Vec<T>`, `table`, and `Map<K, V>` handles are freed automatically at block/loop/function exits (`return`, `break`, `continue`, fallthrough). `zelo_free_aligned` notifies Metal (`zelo_metal_on_free`) to synchronize GPU work and evict cached `MTLBuffer` entries before `free()`.
- **Thread-Local Scoped String Arena (`zelo_str_mark` / `zelo_str_release`)**: Non-escaping loop/function string temporaries are released in O(k) without GC or touching `.rodata` literals (verified flat `< 64 MiB` peak RSS across `384 MiB` cumulative loop allocations).
- **`zelo.toml` Compile-Time Capability Sandbox (`E0402`) & `zelo pkg verify`**: `crates/zelo-syntax/src/loader.rs` resolves declared dependencies and enforces `[capabilities]` & `[dependencies] allow = [...]` ceilings in `zelo-verify/src/effects.rs`. Fixed recursive `.zl` SHA-256 lockfile hashing and added `zelo pkg verify` tamper detection.
- Added [`SECURITY.md`](SECURITY.md) and 5 new adversarial security integration tests (31/31 passing).

---

## [1.0.0] - 2026-12-29

### Added
- **Developer Documentation Suite**:
  - [`docs/TOUR.md`](docs/TOUR.md) — 15-minute hands-on language & tooling tour covering Direct ARM64, `impl`, `Option`/`Result`/`?`, `Map`/`Vec`/`table`, Octagon proofs, capabilities, Metal 4 GPU, and CLI workflows.
  - [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — full compiler & runtime architecture reference across all 6 workspace crates.
  - [`CHANGELOG.md`](CHANGELOG.md) — complete release history from `v0.4.0` to `v1.0.0`.
- **Distribution & Open-Source Release Automation**:
  - [`install.sh`](install.sh) — POSIX one-line installer for `macos-arm64` and `linux-x64` with SHA-256 verification and `--from-source` fallback.
  - [`packaging/homebrew/zelo.rb`](packaging/homebrew/zelo.rb) — Homebrew Formula (`brew install kiln-sh/tap/zelo`) installing `bin/zelo` and `share/zelo/runtime/`.
  - [`scripts/package_vsix.py`](scripts/package_vsix.py) — zero-dependency pure-Python VS Code `.vsix` packager (no Node/`npm`/`vsce` required).
  - [`.github/workflows/release.yml`](.github/workflows/release.yml) — automated multi-platform GitHub Release builder triggered on `v*` tags (`macos-arm64`, `linux-x64`, `zelo-vscode-vX.Y.Z.vsix`, `SHA256SUMS.txt`).

### Changed
- **Cross-Platform Native Target Defaults & Guards**:
  - `zelo build`, `zelo run`, and `zelo test` now automatically select the host target (`linux-x64` on Linux, `macos-arm64` on Apple Silicon macOS) and guard Apple Silicon `MAP_JIT` / Direct ARM64 Mach-O execution with `cfg!(all(target_os = "macos", target_arch = "aarch64"))`.
  - `find_runtime_c()` now automatically discovers installed `<prefix>/share/zelo/runtime/zelo_rt.c` (Homebrew & `install.sh` layouts) alongside source-tree `runtime/zelo_rt.c`.
- **VS Code Extension (`editors/vscode/`)**:
  - Bumped to `1.0.0`; updated TextMate grammar with `impl`, `@bench`, `Map`, `Option`, `Result`, `?`, `gpu_matmul_f16_off`, `gpu_matmul_q8_off`, `ln_f32`, `arg_str`, `str_*`, `fs_*`, `http_*`, and `json_*`.
  - `extension.js` now degrades gracefully to syntax-only mode when packaged offline without `node_modules`, while automatically activating full `zelo lsp` integration when `vscode-languageclient` is bundled.
- Expanded Linux x86-64 CI job to validate `zelo fmt --check`, `zelo doc --std`, `scripts/package_vsix.py`, and `install.sh` syntax.

---

## [0.9.0] - 2026-12-29

### Added
- **First-Class `impl` Method Blocks**: `impl Type { fn m(self / mut self, ...) }`, generic `impl<T> Type<T>`, and static associated calls `Type::new(...)` across both Direct ARM64 (`MAP_JIT` / Mach-O) and LLVM 22.
- **Built-in `Option<T>` & `Result<T, E>` + Postfix `?` Operator**: Auto-injected generic enums and exhaustive `Match` + early-return `?` propagation across both Direct ARM64 and LLVM 22.
- **Capability-Sandboxed `std.http` & Upgraded `std.json`**: POSIX TCP HTTP/1.1 server & localhost client guarded by `with net.Listen` / `with net.Connect` / `with net`, plus `json.get_str`, `json.get_i64`, `json.escape` (11 embedded `std.*` modules total).
- **Pure-Zelo OpenAI-Compatible Metal 4 LLM HTTP Server** ([`examples/llm/openai_server.zl`](examples/llm/openai_server.zl)): Single-binary `GET /health` and `POST /v1/completions` server combining `impl`, `Result` + `?`, `std.http`, `std.json`, and Q8_0/FP16 Metal 4 GQA KV-Cache inference.

---

## [0.8.0] - 2026-12-29

### Added
- **Q8_0 Metal 4 Block Quantization**: `gpu_matmul_q8_off` with 32-element `int8 + f16 scale` blocks, Split-K=8 coalesced `char4` Decode GEMV, and tiled `char4` Prefill GEMM (`1.82×` smaller weights, **578 tok/s** decode vs 510 tok/s FP16 on Apple M5 Pro 4L `d=512`).
- **Qwen2.5 / Llama Inference Enhancements**: Optional Q/K/V attention biases, GPU-transposed `tie_word_embeddings`, Temperature + Top-P nucleus sampling, live token streaming (`fflush(stdout)`), and `fs.read_u8_slice` / `fs.read_u8_into`.
- **HuggingFace Checkpoint Converter** ([`examples/llm/convert_hf.py`](examples/llm/convert_hf.py)): Zero-dependency BF16/F16/F32 Safetensors (`[out, in]` -> `[in, out]`, `--quant f16|q8_0`) + `tokenizer.json` converter.

---

## [0.7.0] - 2026-12-29

### Added
- **Pure-Zelo Metal 4 End-to-End LLM Inference Engine** ([`examples/llm/`](examples/llm)):
  - [`safetensors.zl`](examples/llm/safetensors.zl) — Safetensors header parser and 16 KiB page-aligned tensor loader.
  - [`tokenizer.zl`](examples/llm/tokenizer.zl) — Byte-Level BPE tokenizer using `Map<str, i64>` and packed 64-bit merge tables.
  - [`qwen_metal4.zl`](examples/llm/qwen_metal4.zl) — Multi-layer GQA Prefill & KV-Cache Decode engine verified to 100% token-for-token exact parity against Python.
- **Offset-Aware Metal 4 Decode GEMV**: `gpu_matmul_f16_off` with 256-thread coalesced `half4` Split-K=8 fast path for `M == 1` decode, plus lowered 16 KiB VM alignment threshold (`4096 B` -> `256 B`) for zero-copy single-token activation buffers (3.4×–4.9× decode speedup).
- **True Short-Circuit `&&` / `||`**: Implemented across both LLVM 22 and Direct ARM64 backends.

---

## [0.6.0] - 2026-12-29

### Added
- **Polymorphic Generic `Map<K, V>`**: Open-addressing hash tables (`i64`/`str` keys, 70% auto-rehash, tombstones) across both Direct ARM64 and LLVM 22, plus extended `std.str` (`byte_at`, `from_byte`, `find`, `to_i64`, `hash`) and `Vec<str>` support.
- **Capability-Sandboxed `std.fs`**: `with fs.Read` / `with fs.Write` / `with fs` text, range, `u64_le`, and 16 KiB page-aligned FP16/FP32 binary slice I/O, plus `arg_str`.
- **Persistent SHA-256 Artifact Build Cache**: Transitive source + runtime hashing in `zelo build` (~1.5 ms cache hits, `--no-cache`).
- **`zelo doc` & `zelo bench`**: Automatic Markdown + interactive searchable HTML API docs (`--std`) and `@bench` microbenchmark suite (`min`/`median`/`p95`/`mean` `ns/op`, `ops/s`, `--json`).

---

## [0.5.0] - 2026-12-28

### Added
- **Multi-File Local Modules**: `use ./mod as alias` and transitive dependency loading.
- **`@test` + `zelo test` & Comment-Preserving `zelo fmt`**: Native isolated test runner and idempotent canonical formatter (`--check`).
- **VS Code Extension (`editors/vscode/`)**: TextMate grammar, language config, and `zelo lsp` client.
- **Pure-Zelo Metal 4 FP16 Transformer Prefill Block** ([`examples/transformer_metal4.zl`](examples/transformer_metal4.zl)): 1.255–2.070 ms/layer (**247k tok/s/layer** at `seq=512` on Apple M5 Pro), 6-digit exact parity with Python.

---

## [0.4.0] - 2026-12-28

### Added
- **Initial Zelo Compiler Workspace (6 Crates, Zero External Cargo Dependencies)**:
  - Direct ARM64 + 128-bit NEON SIMD backend (`MAP_JIT`, self-signed Mach-O, 139 B+ Linux x86-64 ELF, Wasm32) compiling in **0.24–0.56 ms/file** (up to **199× faster** than Grace `0.2.11`).
  - Miné Octagon/DBM static verifier (9/9 bounds & div-by-zero proofs) + ownership & capability checks.
  - E-Graph equality saturation + `@specialize` partial evaluation + `--supercompile`.
  - In-process LLVM 22 (`libLLVM.dylib`) + work-stealing `par for`/`par reduce` + Metal 4 GPU (`f16`, 1D/2D `gpu for`, `shared` SRAM tiles, **12.83 TFLOP/s** peak FP16 Neural Accelerator GEMM, persistent `MTLBinaryArchive`).
  - Built-in `zelo lsp`, `zelo new`, `zelo pkg`, and 9 initial embedded `std.*` modules.
