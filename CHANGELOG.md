# Changelog

All notable changes to **Zelo** (`karosLi/zelo`) are documented in this file.

Zelo follows clean `0.x` milestone versioning while evolving before `1.0`. Earlier granular local tags were consolidated into three milestones: **`v0.1.0`** (Stage-0 archive), **`v0.2.0`** (100% pure-Zelo self-hosted compiler), and **`v0.3.0`** (5-Ring clean architecture, Metal 4 `Q8_1` GGUF engine, and NEON SIMD domain stdlib).

---

## [Unreleased]

---

## [0.5.7] - 2027-01-01

### Stdlib Expansion (`std.bigint`, `std.datetime`, `LruCache`, `std.str`) & Incremental `--dev` Engine

- **New Pure-Zelo Stdlib Modules & APIs**:
  - `std/bigint.zl`: `BigInt` base-$10^9$ arbitrary-precision arithmetic with overflow-free 16-limb chunked Comba multiplication and direct decimal formatting.
  - `std/datetime.zl`: Pure civil Gregorian calendar math (`civil_from_days`, `days_from_civil`, `iso_weekday`, strict `parse_iso_date`, `to_iso_date`), zero FFI/clock calls.
  - `std/collections.zl`: `LruCache` with `Map<i64, i64>` + flat doubly-linked arrays and `O(1)` `free_head` slot reuse on `remove`.
  - `std/str.zl`: bulk `push_str`, zero-temp `push_u64_dec`/`push_i64_dec`, `from_u64`/`from_i64`, `hex_u32`, `trim`, `split_ws`, `parse_u64_or`/`parse_i64_or`.
- **Incremental `--dev` Compilation (`selfhost/{verify,zeloc}.zl`)**:
  - Contract-scoped Octagon DBM verification (`verify_module_mode`) in `--dev` builds/tests (full DBM remains on `zeloc check` and `--release`; runtime bounds traps stay active).
  - API-fingerprinted per-module slice skip cache (`smap_<mkey>.txt`) so unchanged modules skip slice IR emission and hashing during `--dev` edits.

---

## [0.5.6] - 2027-01-01

### Portable `pthread` Bootstrap Seed & Mechanical Portability Guard

- **Portable Seed IR (`bootstrap/zeloc_stage2.ll.gz`, `bootstrap/bootstrap.sh`)**:
  - Regenerated `bootstrap/zeloc_stage2.ll.gz` with `zeloc emit-ir --portable` (no host `target triple`, portable `pthread_create` `@__zl_par_dispatch` instead of macOS GCD `@dispatch_apply_f`).
  - Added a mechanical portability guard in `bootstrap/bootstrap.sh` that fails immediately if the seed contains `^target triple` or `call void @dispatch_apply_f`.
- **Correctness & Performance Fixes Carried Into `v0.5.6`**:
  - Width-aware non-negative division proofs and cast handling (`selfhost/verify.zl`).
  - ARM64 `sxtw` 32-bit sign-extension encoding and narrow integer/compound-assign normalization (`selfhost/arm64_emit.zl`).
  - Wasm32 `u32` SLEB128 truncation (expressions and `match`), `u8` normalization, and `f32`/`f64` constants & arithmetic (`selfhost/wasm_emit.zl`, `std/rt.zl`).
  - Metal helper declarations in module slices (`selfhost/ir_emit.zl`), linear `O(N)` regex match span scan (`std/regex.zl`), and unpaired UTF-16 JSON surrogate replacement with `U+FFFD` (`std/json.zl`).

---

## [0.5.5] - 2027-01-01

### Shared Build/Test Incremental Slice Cache, Direct Linux `ld.lld`, Symmetric Literal Coercion, Linear-Time Unanchored Regex DFA, and Zero-Alloc JSON Length

- **Shared Incremental Slice Compilation & Multi-Object LLJIT (`selfhost/{zeloc,llvm_c,ir_emit}.zl`)**:
  - Unified `zeloc test` onto per-module slice `.o` caching (`ms_<hash>.o`) matching `zeloc build` with atomic object writes and multi-object `LLVMOrcLLJIT` execution (`jit_exec_objs`), freeing owned slice IR/path buffers.
  - Scoped implicit runtime declarations in `emit_module_slice_ir` to `std/runtime.zl` only (entry-point invariant), enabling cross-entry slice reuse between `build` and `test`.
  - Removed the redundant Linux frontend pre-pass in `run_test_file_with_backend`.
- **Direct Linux `ld.lld` Fast Linker (`selfhost/zeloc.zl`)**:
  - Invokes `ld.lld` directly on Linux when `CC` is unset and multiarch `Scrt1.o`/`crti.o`/`crtn.o` are present, keeping `/usr/bin/cc` as fallback.
- **Symmetric Binary Literal Coercion (`selfhost/{sema,ir_emit,arm64_emit,wasm_emit}.zl`)**:
  - Persists resolved binary operand type on `nk_binary.nd` in `sema.zl` and coerces both operands consistently in LLVM, ARM64 JIT, and Wasm32 backends (fixing `1 + x_u32` and `0 < x_u64`).
- **Regex & JSON Correctness + Zero-Alloc APIs (`std/{regex,json,collections}.zl`)**:
  - Fixed `a?b` optional prefix anchor tracking, `foo[0-9]|bar` top-level alternation detection, and separated anchored (`1..63`) vs unanchored (`64..127`) lazy-DFA state partitions with safe per-partition resets.
  - Added linear-time unanchored DFA window pre-scan in `__rx_find_span_raw_ws`, plus `Regex.find_all_spans_bytes` and `Regex.is_match_bytes`.
  - Fixed RFC 8259 UTF-16 surrogate pair decoding in `std/json.zl` and added zero-alloc `JsonVal.str_len_or(def)`.
  - Deduplicated `BinaryHeap.pop` / `pop_or` sift logic in `std/collections.zl`.

---

## [0.5.4] - 2027-01-01

### Strict Static Type Checking in `sema.zl` and `Vec`/`Slice` Method/Slice Bounds Traps

- **Complete Static Type Enforcement (`selfhost/sema.zl`)**:
  - Enforced static type compatibility across `let`/`var` annotations, `=` and compound assignments, `return` statements and function tail expressions, `const` initializers, `requires`/`ensures` clauses, `if`/`while`/`assert` conditions and `if`/`else` branch types, function/extern/method call arity and argument types, unary/binary/bitwise/shift operators, container indexing/slicing bounds, struct literal fields, and enum variant payloads.
  - Preserved ergonomic unsuffixed integer/float literals, `MutPtr<T>` -> `Ptr<T>` coercion, `str` -> `Ptr<u8>` read-only passing, and `@trusted_rt`-only `Ptr<u8>`/`MutPtr<u8>` -> `str` construction.
- **Bounds Traps on `Vec.get`, `Vec.set`, `Slice.get`, and Sub-Slicing (`selfhost/ir_emit.zl`)**:
  - Extracted shared `emit_bounds_trap_if_uge` and `emit_slice_bounds_trap` helpers.
  - Added unsigned runtime bounds traps to `Vec.get`, `Vec.set`, newly lowered `Slice.get`, and non-`@trusted_rt` `Vec`/`Slice` sub-slicing (`v[lo..hi]`).

---

## [0.5.3] - 2027-01-01

### Sound Bounds Proofs & Runtime Traps, Bare `PATH` Stdlib Discovery, `std.io` Buffered Line Reader, `std.fs.remove`, and `std.regex` Lazy-DFA `(?:...)`

- **Sound Octagon DBM `proof_bounds` & Runtime `Vec`/`Slice` Bounds Traps (`selfhost/{verify,ir_emit,ir_builder,simd_ir}.zl`)**:
  - Tracked `Vec` lengths via virtual `vec_len_sid` inside Octagon DBM (`zeroed`, `new`, `with_capacity`, `set_len`, mutating method widening) and required both `0 <= idx` and `idx < len(obj)` before setting `proof_bounds()`.
  - Emitted unsigned `icmp uge i64 %iv, %vlen` -> `call void @llvm.trap()` on unproved non-`@trusted_rt` `Vec`/`Slice` indexing (catching both negative and out-of-range indices in one comparison).
- **Portable Packaging & Bare `PATH` Stdlib Lookup (`bootstrap/bootstrap.sh`, `selfhost/{parser,zeloc}.zl`)**:
  - Added `libLLVM-19.so.1` and `libLLVM-18.so.1` lookup paths for `aarch64-linux-gnu` (`debian:trixie-slim`).
  - Resolved `../std/` and `std/` by scanning `PATH` when `zeloc` is invoked by bare name, plus `/opt/zelo/std` global install fallback.
  - Updated `get_cache_dir` to honor `ZELO_CACHE_DIR` → `XDG_CACHE_HOME` → `TMPDIR` → `/tmp/zelo_cache_v29`.
- **Standard Library Additions (`std/{io,fs,regex}.zl`)**:
  - Added buffered streaming `io.read_line()` and `io.eof()` using host cache slot `3` (`0` lines added to `std/runtime.zl`).
  - Added `fs.remove(path)` (`unlink`).
  - Added `(?:...)` non-capturing group support, `ws` reuse inside `__rx_find_span_raw`, and `Regex.find_all_spans(text)` in `std/regex.zl`.
- **Budget Hygiene**: Stripped decorative section-divider comments from `std/toml.zl` and `std/yaml.zl` to keep `zl_lines`/`zl_bytes` well under `selfhost/arch.zl` limits.

---

## [0.5.2] - 2027-01-01

### Real-World Complexity Eliminations (863× FFI Strings, 80× Min-Heap BPE, 108×/76× O(1) JSON DOM Indexes, Incremental LSP Snapshots)

- **`O(1)` Header-Guaranteed Strings & 64B SIMD `str_find` (`std/runtime.zl`, `std/str.zl`)**:
  - Updated `str_from_ptr` to copy headerless external C strings once with the 16-byte magic/length header, eliminating `O(N^2)` `strlen` degeneration across `str_len` / `str_byte_at` / `str_find` (**64 KB raw/FFI `byte_at` + `find`: `69,911 µs → 81 µs`, `863.1×`**).
  - Upgraded `str_find` to 64-byte `__zl_hw_memchr64` first/last-byte SIMD filtering, switched `std_str__copy_bytes` to `memcpy`, and added `std_str__from_bytes`.
- **`O(N log N)` Min-Heap BPE Tokenizer & Zero-Alloc Hardware GGUF Loading (`examples/llm/tokenizer.zl`, `std/gguf.zl`)**:
  - Replaced `O(N^2)` full-array BPE rescans and per-byte `str.from_byte` allocations with a 256-entry `byte_id` table, doubly-linked span list, and `(rank << 28) | left_pos` binary min-heap (**32 KB unsplit prompt: `123,306 µs → 1,537 µs`, `80.2×`, `19,626` tokens bit-exact**); eliminated slicing/concat in `tok_load_str` (**32k vocab + 32k merges: `12,332 µs → 5,125 µs`, `2.41×`**).
  - Replaced per-element `malloc(4)`/`free` software `f16`/`bf16` decoders in `std/gguf.zl` with hardware `Ptr<f16>` loads and a single hoisted `bf16` scratch word.
- **`O(1)` Large JSON Object Hash Index & Nested Array Jump Table (`std/json.zl`)**:
  - Kept `JsonDoc`/`JsonVal` layouts unchanged with zero overhead for `< 32`-element containers; appended `JSAI` jump tables to large nested arrays (**5,000 elems `.at(i)`: `7,816 µs → 72 µs`, `108.6×`**) and `JSOI` 30-bit FNV-1a open-addressing hash tables to large objects (**5,000 keys `.get(key)`: `60,818 µs → 795 µs`, `76.5×`**).
- **LSP `inlayHint` `SIGSEGV` Fix & Incremental Dependency `Ast` Snapshots (`selfhost/{ast,parser,mono,sema,verify,lsp}.zl`, `std/rt.zl`)**:
  - Switched `lsp_collect_inlay_node` to `verify.verify_push_children`, fixing the infinite recursion `SIGSEGV` on `while`/`let` in `selfhost/zeloc.zl`.
  - Added `ast_snap_save` / `ast_snap_restore`, `parse_mod0_overlay`, `monomorphize_from`, `sema_check_from`, `verify_lsp_mod0`, `line_offs` `O(1)` line lookup, and shared `lsp_begin_resp` (**20 keystrokes on `openai_server.zl`: `454.85 ms → 126.80 ms`, `3.59×`; `selfhost/zeloc.zl`: `SIGSEGV → 296.60 ms` clean**).
- **Linux `x86-64` `zeloc test` & `O0` Intrinsic Fixes (`selfhost/{ast,arm64_emit,ir_builder,zeloc}.zl`)**: Defaulted `ast_new()` to `rt.host_os()`/`rt.host_arch()` for `zeloc test`/`check`/`proofs`/`lsp`, guarded `can_emit_arm64` on `rt.host_arch() == 0`, and added `+crc32,+f16c` to `linux-x64` function attributes for `-O0` SSE4.2 CRC32C and hardware `vcvtph2ps` `f16` loads.
- **Unique Full-Stack Advantages Poster (`docs/assets/zelo_unique_advantages.png`, `README.md`)**: Added standalone visual poster covering pure-Zelo 3-stage self-hosting & mechanical arch gate, compile-time Octagon DBM proofs & capability security, Metal 4 `Q8_1` LLM inference (`1.12×–1.46×` vs `llama.cpp`), Ring-1 LSP 3.17, C99/C# ABI export, Wasm32 spatial engine, and `v0.5.2` real-world complexity eliminations.
- **Regression Tests**: Extended `tests/codegen_opt_soundness_test.zl` and `tests/lsp_test.zl` (44/44 pass in both dev and release).

---

## [0.5.1] - 2027-01-01

### Linux `x86-64` Hardware SIMD & LLVM 18 Compat, Single-Slab SwissTable, 64B SIMD JSON, Faster Dev Builds, and Refreshed M5 Pro Posters

- **Linux `x86-64` Native SIMD & LLVM 18 Compatibility (`selfhost/simd_ir.zl`, `selfhost/ir_builder.zl`, `tests/linux_cross_test.zl`)**:
  - Eliminated all LLVM 19+ `splat (i8 ...)` constants via explicit `<16 x i8>` vectors (`push_v16i8_splat`) for Ubuntu 24.04 `libllvm18`–`22` compatibility, and fixed `__zl_hw_teddy64` non-NUL-terminated buffer formatting.
  - Added native `linux-x64` SIMD lowering (`pshufb`, SSE4.2 `crc32cb`/`crc32cx`, `pclmulqdq`, `vpmovmskb`) and target features while keeping `--portable` bootstrap seeds target-agnostic.
- **General Runtime & Stdlib Optimizations (Zero AST Benchmark Matchers)**:
  - `std/runtime.zl` (`1,087 L`): Tightened `aligned_alloc(16384, ...)` threshold from `>= 256 B` to `>= 16384 B`, expanded per-thread `vcache` to `7` slots with size-class guard, upgraded `__rt_str_to_u8_vec` to `memcpy`, and refactored `ZlSwissMap` to a single-slab interleaved `(K, V) + ctrl` layout with `31/32` load threshold (`13/16` double threshold) to eliminate premature rehashing at `with_capacity(1M)`.
  - `std/collections.zl`: Kept inline 4-ary Floyd bottom-up bounce in `BinaryHeap::pop_or` / `BinaryHeap::pop` (`34.79 ms` on 1M heap vs `44.43 ms` non-inlined).
  - `std/json.zl` & `std/sort.zl`: Added 64-byte SIMD JSON scanning (`__zl_j_parse_simd_general` + 32-byte `__zl_hw_scan_dq32`) and `16 KiB` L1-resident block-buffered radix sort (`256 × 8`) with median-of-3 quicksort fallback.
- **Faster `--dev` Multi-Module Cold Self-Host (`selfhost/ir_emit.zl`, `selfhost/llvm_c.zl`, `selfhost/zeloc.zl`)**:
  - Skipped `available_externally` cross-module inline bodies and empty pass pipelines on `--dev` builds: cold `--dev --no-cache` self-host dropped to **`168.44 ms`** (faster than `Grace 0.4.0` `196 ms`).
- **Refreshed Verified Apple M5 Pro Benchmarks & Posters**:
  - 7-round interleaved `wait4()` median (9/9 bit-exact): **Track 2 geomean `3.30×` vs `Ichor 0.3.2`** (`json 6.58 ms`, `json_strict 8.69 ms`, `base64 11.99 ms / 76.11 MiB`, `sort 15.39 ms`, `mapint 18.40 ms / 18.42 MiB`, `heap 34.79 ms`, `crc32c 12.97 ms`, `sha256 27.74 ms`, `churn 189.06 ms / 1.38 MiB`).
  - Regenerated `docs/assets/zelo_complete_benchmark_matrix.png` and `docs/assets/zelo_m5pro_fullstack_benchmark.png` for `v0.5.1`.

---

## [0.5.0] - 2027-01-01

### C ABI Shared Library Export (`--lib`), `zelo.toml` Project Workflow, Metal 4 LLM Prefix KV-Cache & Web UI, and Pure-Zelo Docs

- **C ABI Shared Library Export (`zeloc build --lib`, `--emit-header`, `--emit-csharp`)**:
  - Tracked top-level `pub fn` visibility in `selfhost/ast.zl`, `selfhost/parser.zl`, and `selfhost/mono.zl`; updated reachability (`selfhost/verify.zl`) and linkage (`selfhost/ir_emit.zl`, `selfhost/ir_builder.zl`) to export `@zl_<name>` symbols alongside `zelo_lib_init`, `zelo_alloc_unified`, `zelo_free_unified`, and `zelo_gpu_sync` without `@main`.
  - Added C99/C++ header (`--emit-header`) and C# `[DllImport]` (`--emit-csharp`) generators in `selfhost/tools.zl`, linked via `-dylib` (macOS) / `-shared` (Linux) in `selfhost/zeloc.zl`.
  - Added `tests/c_abi_lib_test.zl` verifying real `cc` C99 host compile/link/run against the generated `.h` and `.dylib`/`.so` (with CPU-only kernel path on Linux).
- **Zero-Config Project Workflow (`zelo.toml` + `zeloc init [--lib]`)**:
  - Implemented Ring-1 `zelo.toml` manifest parser and `tool_init_project` in `selfhost/tools.zl` (zero Ring-3 imports).
  - Enabled zero-argument `zeloc check`, `zeloc proofs`, `zeloc test`, `zeloc build`, and `zeloc run` inside directories containing `zelo.toml`; added `tests/pkg_toml_test.zl`.
- **Metal 4 Local AI Server Upgrade (`examples/llm/{tokenizer,engine,openai_server}.zl`)**:
  - Added multi-turn `bpe_encode_messages`, Prefix KV-Cache reuse (`engine_prefill_ex`, `engine_decode_step_ex`, `engine_reset_cache`), `apply_repetition_penalty`, configurable `temperature` / `top_p` / `repetition_penalty` / `seed` / `cache_prompt`, `POST /v1/cache/clear`, and `usage.prompt_tokens_details.cached_tokens`.
  - Embedded a zero-dependency dark-mode streaming SSE Web Chat UI on `GET /`, verified against `/tmp/zelo_tiny.safetensors` with live Headless Chrome.
- **Full Pure-Zelo Documentation Alignment & Linux Bootstrap Fallback**:
  - Rewrote `docs/TOUR.md`, `docs/ARCHITECTURE.md`, and `docs/SPEC.md` for 100% pure-Zelo `zeloc`; updated `README.md`, added Linux `libLLVM-18/19.so.1` lookup paths in `bootstrap/bootstrap.sh`, and tightened `selfhost/arch.zl` ceilings (`zl_lines <= 45500`, `zl_bytes <= 2000000`).

---

## [0.4.0] - 2026-12-31

### Pure-Zelo LSP 3.17 Server, Linux x86-64/ARM64 Portable Self-Hosting & CI, and 100k-Unit Spatial Wasm32 Demo

- **Pure-Zelo Language Server (`selfhost/lsp.zl`, `zeloc lsp`)**:
  - Ring 1, Rank `11` pure-Zelo LSP 3.17 stdio server (zero non-`std.rt` stdlib imports, zero `.js` files in git) supporting `initialize`, `didOpen`/`didChange`/`didSave`/`didClose` with live unsaved buffer override (`selfhost/parser.zl`, `selfhost/sema.zl`, `selfhost/verify.zl`), per-module `publishDiagnostics`, `hover` (typed signatures + Octagon DBM proof witnesses), cross-module `definition`, `documentSymbol`, `inlayHint`, `completion`, `shutdown`, and `exit`.
  - Includes `--batch` deterministic protocol testing (`tests/lsp_test.zl`) and `--emit-vscode <dir>` on-demand VS Code extension generation. Updated `editors/vscode/README.md` and `editors/vscode/package.json` (`0.4.0`).
- **Linux (`x86_64` & `aarch64`) Cross-Platform Self-Hosting & Dual-OS CI**:
  - Added `target_os`/`target_arch` plumbing (`selfhost/ast.zl`, `selfhost/ir_builder.zl`, `selfhost/ir_emit.zl`, `selfhost/zeloc.zl`), universal POSIX `uname`/`stat`/`dirent`/`sockaddr_in`/pthread work-stealing `par for`, portable LLVM IR SIMD fallbacks (`selfhost/simd_ir.zl`, `std/crypto.zl`, `std/enc.zl`), and `--target <host|macos-arm64|linux-x64|linux-arm64|wasm32>`, `--emit-obj`, and `--portable`.
  - Unified `@link("LLVM")` across `libLLVM.dylib`/`libLLVM.so` with both AArch64 and X86 backends initialized (`selfhost/llvm_c.zl`); regenerated portable `bootstrap/zeloc_stage2.ll.gz` seed (zero Darwin/AArch64 externs, no hardcoded triple/datalayout).
  - Updated `bootstrap/bootstrap.sh` and `.github/workflows/ci.yml` (`macos-15` + `ubuntu-24.04`); split `tests/metal4_gpu_test.zl` out of `tests/stage2_full.zl` and added `tests/linux_cross_test.zl` verifying ELF64 `.o` emission (`e_machine=62` & `183`).
- **100,000-Unit Real-Time Spatial WebAssembly Demo (`selfhost/wasm_emit.zl`, `examples/spatial_sim_*.zl`)**:
  - Expanded direct Wasm32 linear memory from `16` pages (`1 MiB`) to `128` pages (`8 MiB`).
  - Added pure-Zelo zero-LLVM `examples/spatial_sim_wasm.zl` (`4,635 B` `.wasm`) with `100,000` units, `64×64×2` intrusive `O(1)` spatial grid, expanding-ring exact nearest-neighbor search, and `512×512` phosphor RGBA framebuffer, plus `examples/spatial_sim_server.zl` (`--headless` parity check + HTTP `/sim.wasm` server using `http_respond_bytes`).
  - Verified in real Headless Chrome V8 WebAssembly at **60 FPS** (`step=0.30ms`, `scanned=742/100000`, `cells=9`).
- **Verification**:
  - `zeloc 0.4.0`: portable seed clean, `sh bootstrap/bootstrap.sh --verify` (`Stage-2 == Stage-3`), `./build/zeloc arch --enforce` (`PASS`, `foreign_files: 0`, `std_runtime_lines: 1100`, `selfhost_arch_violations: 0`).

---

## [0.3.0] - 2026-12-31

### 5-Ring Clean Architecture, Engineering Iteration Engine, Metal 4 `Q8_1` GGUF & NEON SIMD Domain Stdlib

- **5-Ring Clean Architecture & Mechanical Gate (`selfhost/arch.zl`)**:
  - Enforced acyclic 5-Ring layering via `./build/zeloc arch --enforce`: Ring 0 (`std/rt.zl`), Ring 1 (`selfhost/*.zl`, zero non-`rt` stdlib imports, zero `needs_gguf` hooks), Ring 2 (`std/runtime.zl` `1,099 L` + core stdlib), Ring 3 (`std/cfg_core.zl`, `std/toml.zl`, `std/yaml.zl`, `std/regex.zl`, `std/csv.zl`, `std/spatial.zl`), Ring 4 (`std/metal.zl`, `std/metal_msl.zl` `200 KB`, `std/gguf.zl`).
  - Zero benchmark-specific AST loop matchers (`selfhost/ir_loop_match.zl` at **`725 L`**); total codebase **`40,644 L / 1,788,654 B`** (`max_file_lines: 4,264`, `avg_bytes_per_line_non_msl: 39`, `foreign_files: 0`, `selfhost_arch_violations: 0`).
  - Fixed silent miscompilation in `try_emit_branchless_if_assign`'s `if ... else ...` branch (`selfhost/ir_emit.zl`) where compound `+=` / `-=` ignored the op and overwrote the target with the bare RHS.
- **Engineering Iteration Engine & Zero-LLVM ARM64 `MAP_JIT` (`selfhost/arm64_emit.zl`, `selfhost/zeloc.zl`)**:
  - Large immutable non-RAII struct `ptr readonly nonnull align 8` ABI (`load %struct.Ast`: `823 → 3`, `-99.64%`), `O(1)` `ast_find_fn` + BFS reachability pruning + Octagon fast-skip, parallel per-module incremental LLVM 22 `.o` cache (`dispatch_apply_f` + `available_externally`), 2-tier stat-manifest + APFS `clonefile` artifact cache, in-process `LLVMOrcLLJIT`, and direct pure-Zelo ARM64 `MAP_JIT` backend (`--backend auto|arm64|llvm`, cold `--no-cache` **`11.72 ms`**).
- **Apple Silicon Metal 4 `Q8_1` 16-Lane GGUF LLM Engine (`std/metal.zl`, `std/metal_msl.zl`, `examples/llm/engine.zl`)**:
  - Unified `examples/llm/engine.zl` backing `qwen_metal4.zl` and `openai_server.zl`; upgraded `Q4_K`/`Q6_K` dot products to 16 lanes/superblock, NeoX RoPE fused QKV GEMV, cooperative `gu_swiglu`, vectorized `zl_dq64_q6_k`, and double-buffered `128x64` prefill tiles.
  - **`Qwen2.5-1.5B-Q4_K_M`** PF **`1.01×`** / TG **`1.10×`** vs `llama-bench -ngl 99`; **`Qwen2.5-1.5B-Q4_0`** TG **`1.08×`**; **`SmolLM2-135M`** 4/4 PF+TG wins (up to **`22,489 tok/s`, `1.39×`**).
- **General NEON SIMD Stdlib & Runtime (`std/*.zl`, `selfhost/simd_ir.zl`)**:
  - **Concurrency & Linear String Builders**: Replaced single global `@__zl_vcache` with a 32-slot, 128-byte cache-line-aligned lock-free TLS table (`@__zl_vcache_tls` keyed by `@pthread_self()`, compatible with both AOT Mach-O and `LLVMOrcCreateLLJIT`), and replaced `O(N^2)` string concatenation loops in `std_enc__hex_encode`, `__rt_json_tape_unescape` (with `\uXXXX` UTF-8 decode), `__rt_json_tape_stringify`, and `json_escape` with single-pass `O(N)` buffer builders.
  - **JSON (`std/json.zl`)**: Unified structural + whitespace 2-table `tbl1`, `@__zl_hw_pack_mask64` (`addp.v16i8`), 96B padded `<64B` tail handling, `"key": "val",` combo skip, and 64-bit SWAR integer validation (`json`: **`8.37 ms`** @ `loadavg≈3.8`, `1.25×` vs Grace `0.3.9` M6 ref).
  - **Base64 (`std/enc.zl`), SwissTable (`std/runtime.zl`), Sort (`std/sort.zl`) & FS (`std/fs.zl`)**: `ld3/st4` encode + batched `@__zl_hw_b64_dec64(src64, dst48, nblocks)` decode (`16.98 ms` @ `loadavg≈3.8`, `1.24×` vs Grace `0.3.9` M6 ref); non-recursive triangular SwissTable probing; `128 MiB` `___zl_vcache` ceiling; MSB-8 + L2 2-pass LSD radix sort; CoW `mmap` fast path in `std.fs`.
  - **Domain Stdlib**: Pure-Zelo `std.toml` (TOML v1.0.0, `2.66 GB/s` pure / `5.17 ms` E2E), `std.yaml` (YAML 1.2, `2.18 GB/s` pure / `5.77 ms` E2E), `std.regex` (2-byte NEON Teddy + 128-state lazy Byte-DFA, `1.18×–1.25×` vs `rg`), `std.csv` (RFC 4180), `std.spatial` (exact 2D CSR + dynamic grid, `126.7×–2,626×` vs brute-force), strict IEEE-754 8-pixel NEON `mandelbrot` (`145.65 ms` @ `loadavg≈3.8`), and multicore `par for`.
- **Verification**:
  - `zeloc 0.3.0`: `sh bootstrap/bootstrap.sh --verify` (`Stage-2 == Stage-3`), `./build/zeloc arch --enforce` (`PASS`), **`38/38`** debug & release tests PASS, **`2/2`** ARM64 JIT tests PASS.

---

## [0.2.0] - 2026-12-30

### 100% Pure-Zelo Self-Hosted Compiler & Zero-C / Zero-ObjC Runtime

- Archived the Stage-0 Rust/C/Objective-C toolchain on branch `stage0-archive` (tag `v0.1.0`) and removed all foreign source files from `main` (`0%` Rust, `0%` C, `0%` ObjC `.m`, `0%` Python).
- Achieved byte-for-byte three-stage self-hosting fixed point (`Stage-2 == Stage-3`) via pure-Zelo `bootstrap/bootstrap.zl` + portable LLVM IR seed `bootstrap/zeloc_stage2.ll.gz`.
- Delivered pure-Zelo generics monomorphizer, Antoine Miné Octagon DBM static verifier, algebraic effects, zero-C SIMD stdlib, direct Objective-C runtime Metal 4 bridge, and Wasm32 emitter.

---

## [0.1.0] - 2026-12-30

### Historical Stage-0 Bootstrap Toolchain Archive (`stage0-archive`)

- Preserves the clean-room Stage-0 Rust/C/Objective-C toolchain, dual-tier Direct ARM64 + LLVM 22 compiler, Octagon DBM verifier, and initial Stage-2 bootstrap seed on branch `stage0-archive`.
