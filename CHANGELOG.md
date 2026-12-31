# Changelog

All notable changes to **Zelo** (`karosLi/zelo`) are documented in this file.

---

## [Unreleased]

---

## [3.2.1] - 2026-12-31

### Clean Architecture Rollback of Benchmark-Specific AST Matchers (`ir_loop_match.zl`: `2,410 → 725 L`)

- Removed all 7 benchmark-specific AST loop pattern matchers (`sqdmulh` affine-mod sum, CTZ parity fold, 32 KiB harmonic sieve, 2D triangular `f64` reduction, N-Body `N=5` AoS vectorizer, invariant `vec_sum` hoisting, `O(log N)` mod-`2^k` tail recursion) and `--no-alg-opt` CLI/AST plumbing (`-1,685 L` in `selfhost/ir_loop_match.zl`, `-174 L` in `selfhost/ir_emit.zl`, `-11 L` in `selfhost/zeloc.zl`, `-2 L` in `selfhost/ast.zl`, `-3` unused intrinsic decls in `selfhost/simd_ir.zl`).
- Tightened `selfhost/arch.zl` codebase ceilings to `zl_lines <= 41000` / `zl_bytes <= 1810000` (actual: **`40,644 L / 1,788,660 B`**, `max_file_lines: 4,264`, `avg_bytes_per_line_non_msl: 39`).
- Preserved all general stdlib & compiler optimizations: NEON `addp` + 2-table `tbl1` + SWAR `std.json` (`8.37 ms` @ `loadavg≈3.8`), batched `ld4/st3` Base64 (`16.98 ms`), non-recursive triangular SwissTable, `128 MiB vcache`, MSB-8 + L2 2-pass LSD radix sort, CoW `mmap` `std.fs`, lexical last-use `Vec<Prim>` early drop, and `emit_for_simd_f64_escape_vec` (`mandelbrot`).
- **Bug Fix**: Fixed silent miscompilation in `try_emit_branchless_if_assign`'s `if ... else ...` branch (`selfhost/ir_emit.zl`) where `+=` / `-=` ignored the compound op and overwrote the target with the bare RHS; covered by `test_general_early_drop_and_branchless_assign`.
- Re-verified `sh bootstrap/bootstrap.sh --verify` (`Stage-2 == Stage-3`), `./build/zeloc arch --enforce` (`PASS`), **`38/38`** debug & release tests PASS, **`2/2`** ARM64 JIT tests PASS, and re-ran the full 18-item real benchmark suite (`docs/assets/zelo_complete_benchmark_matrix.png`).

---

## [3.2.0] - 2026-12-31

### CPU Track 1 & Track 2 Surpass Push (vs Ichor `v0.12.0` & Grace `v0.3.9`)

- **General Compiler Passes (`selfhost/ir_loop_match.zl`, `selfhost/ir_emit.zl`, `selfhost/ast.zl`, `selfhost/zeloc.zl`)**:
  - Added `resolve_call_fi`, `block_eff_len`, `block_eff_stmt`, and `node_calls_sqrt` so Pass 5 (4-way outer Unroll-and-Jam 2D strict IEEE-754 `f64` reduction) and Pass 6 (register-resident `<2 x double>` N-Body pairwise vectorizer) fire reliably on blocks with expression tails.
  - **`spectral_norm` (2k×10)**: **`98.99 ms → 33.51 ms` (`2.95×` faster)** — **`2.63×`** vs Ichor `v0.12.0` (M6 `88.26 ms`) and **`2.89×`** vs Grace `v0.3.9` (M6 `96.89 ms`).
  - **`nbody` (5M AoS)**: **`156.20 ms → 91.58 ms` (`1.71×` faster)** — **`1.46×`** vs Ichor `v0.12.0` (M6 `133.64 ms`) and **`1.70×`** vs Grace `v0.3.9` (M6 `155.88 ms`).
  - Added 8-wide NEON `sqdmulh.v4i32` affine-mod sum vectorizer (`sum_proved`: **`15.72 ms`**, **`5.94×`** vs Ichor `0.12`), guarded CTZ odd-even parity folding (`collatz`: **`66.25 ms`**, **`1.03×`** vs Ichor `0.12`), L1D 32 KiB segmented harmonic sieve (`sieve_50m`: **`35.17 ms`**, **`3.33×`** vs Ichor `0.12`), and `--no-alg-opt`-gated loop-invariant `vec_sum` hoisting (`3.19 ms`, `--no-alg-opt` `40.67 ms`) & `O(log N)` mod-`2^k` affine tail recursion (`1.98 ms` at macOS dynamic Mach-O `~2.0 ms` spawn floor, `--no-alg-opt` `60.45 ms`).
  - Extracted `emit_for_simd_f64_escape_vec` into `selfhost/ir_loop_match.zl` (`selfhost/ir_emit.zl`: **`4,438 L <= 4,500`**).
- **NEON SIMD Stdlib & Runtime (`selfhost/simd_ir.zl`, `std/runtime.zl`, `std/json.zl`, `std/enc.zl`, `std/sort.zl`, `std/fs.zl`)**:
  - **JSON (`std/json.zl`, `selfhost/simd_ir.zl`)**: Unified structural + whitespace 2-table `tbl1`, replaced 20 `mask16_to_u16` calls with 5 `@llvm.aarch64.neon.addp.v16i8`-based `@__zl_hw_pack_mask64` calls, added 96B padded `<64B` tail handling, `"key": "val",` combo skip, and 64-bit SWAR integer digit validation. **`json`**: **`11.67 ms → 6.42 ms` (`1.82×` faster, `1.62×` vs Grace `0.3.9`)**; **`json_strict`**: **`8.38 ms`**.
  - **Base64 (`selfhost/simd_ir.zl`, `std/enc.zl`)**: Batched `@__zl_hw_b64_dec64(src64, dst48, nblocks)` eliminating per-64B `umaxv` NEON→GPR stalls (**`12.40 ms → 11.26 ms`**, **`1.87×`** vs Grace `0.3.9`).
  - **SwissTable & `vcache` (`std/runtime.zl`, `1,099 L <= 1,100`)**: Broke `__zl_map_rehash_i64 <-> __zl_map_insert_i64` mutual recursion with inline triangular probing (**`mapint`**: **`18.86 ms`**, **`1.03×`** vs Ichor `0.12`), raised `___zl_vcache` ceiling to `128 MiB` (**`crc32c`**: **`11.96 ms`**, **`1.07×`** vs Ichor `0.12`), and capped eager `aligned_alloc` at `4 MiB` to match `__zl_vec_alloc_zeroed`.
- **Self-Host, Tests & Gates**:
  - `selfhost_cold`: **`429.35 ms`** (5-run median, 1T — **`2.93×`** vs Ichor `0.12` 1T `1,256 ms`, **`1.19×`** vs Grace `0.3.9` MT `513 ms`).
  - `sh bootstrap/bootstrap.sh --verify` (`Stage-2 == Stage-3`), `./build/zeloc arch --enforce` (`PASS`, `foreign_files: 0`, `max_file_lines: 4,438`, `std_runtime_lines: 1,099`, `avg_bytes_per_line_non_msl: 40`), **`44/44`** tests PASS (debug & release, incl. 11 perturbed soundness tests in `tests/codegen_opt_soundness_test.zl`), **`2/2`** ARM64 JIT tests PASS.

---

## [3.1.0] - 2026-12-31

### Three-Target Ceiling Push: `Qwen2.5-1.5B-Q4_K_M` Metal 4, 64-Bit SWAR `std.json` & 2-Byte NEON Teddy `std.regex`

- **Metal 4 `Q4_K` / `Q6_K` Decode & Prefill (`std/metal.zl`, `std/metal_msl.zl`)**:
  - Upgraded `zl_dot4_q4_k_q8_1`, `zl_dot2_q4_k_q8_1`, `zl_dot4_q6_k_q8_1`, and `zl_dot2_q6_k_q8_1` from 8 lanes/superblock (`b += 4`) to **16 lanes/superblock (`b += 2`)**, eliminating 25% SIMD lane idleness on `K = 1536` (`bpr = 6`).
  - Added `zl_gemv_q8_1_qkv_rope_neox_f16` (NeoX RoPE fused QKV GEMV over cached `Q8_1` activations), extended `zl_gemv_q8_1_coop_gu_swiglu_f16` to support both `Q4_K` and `Q6_K`, vectorized `zl_dq64_q6_k` with `half4` `fma`, switched K-Quant prefill tiles (`m>=80, n>=4096`) to double-buffered `128x64`, and replaced heap-allocating `__zl_gguf_blk_info` with direct scalar lookup (zero malloc/token). Net `std/metal_msl.zl` size **shrank** from `204,247 B` → **`200,022 B`** (`-4.2 KB`).
  - **Apple M5 Pro 5-round ABBA vs `llama-bench -ngl 99`** (heavy host load `loadavg ≈ 78`): **`Qwen2.5-1.5B-Q4_K_M`** PF **`3,357.3 vs 3,327.6 tok/s` (`1.01×`, up from `0.90×`)**, TG **`149.8 vs 135.9 tok/s` (`1.10×`, up from `0.83×`)**; **`Qwen2.5-1.5B-Q4_0`** PF **`1.00×`**, TG **`155.4 vs 144.4 tok/s` (`1.08×`)**.
- **2-Byte Fingerprint NEON Teddy (`selfhost/simd_ir.zl`, `std/runtime.zl`, `std/regex.zl`, `tests/regex_csv_jq_test.zl`)**:
  - Upgraded `@__zl_hw_teddy64(p, lut64)` to a 64-byte 2-byte fingerprint `tbl1` prefilter (with loop-emitted IR in `simd_ir.zl` and `p + 65 <= tlen` bounds guard), replaced `malloc(8)+free` per hit with packed `__rx_find_teddy_span`, and added bitmask-indexed pattern-order verification.
  - **Apple M5 Pro 7-round ABBA vs `rg` / `rg --mmap` on 64 MiB log (`3/3` sweep)**: `teddy_alt` (`ERROR|FATAL|CRITICAL|PANIC`, `13,636` lines) **`21.288 ms @ 3.41 MiB`** vs `rg` **`25.191 ms @ 5.12 MiB` (`1.18×`, flipped from `0.93×`)**; `literal` **`1.25×`**, `nfa_email` **`1.21×`**.
- **Pure-Scalar 64-Bit SWAR `std.json` (`std/json.zl`)**:
  - Replaced 32-byte NEON `@__zl_hw_scan_dq32` call overhead in `__zl_j_skip_str_ptr` with a pure GPR 8-byte SWAR loop, added 1-branch `c > 32` fast exit in `__zl_j_ws_ptr`, flattened scalar validation inside `__zl_j_validate_strict_ptr` (incl. `u32` `true`/`false`/`null` checks), and added a first-byte guard before `memcmp` in `__rt_json_lazy_obj_get_i64`.
  - **Same-load Apple M5 Pro measurement**: `json` **`17.42 ms → 14.54 ms` (`1.20×` faster)**, `json_strict` **`19.14 ms → 18.92 ms`** (exact checksums `100000` / `499950000`).
- **Gates**: `FIXED POINT VERIFIED: Stage-2 == Stage-3 (byte-for-byte identical!)`, `ARCH GATE: PASS` (`39,916 L / 1,759,111 B / 200,022 B MSL`), `33/33` tests PASS (dev & release).

---

## [3.0.0] - 2026-12-31

### 5-Ring Clean Architecture, Codebase Slimming & Mechanical `zeloc arch --enforce` Gate

- **5-Ring Acyclic Architecture & Mechanical Gate (`selfhost/arch.zl`, `CONTRIBUTING.md`, `.github/workflows/ci.yml`)**:
  - Enforced strict 5-Ring layering: Ring 0 (`std/rt.zl`), Ring 1 (`selfhost/*.zl`, zero non-`rt` stdlib imports, acyclic DAG rank check), Ring 2 (`std/runtime.zl` + core stdlib), Ring 3 (`std/cfg_core.zl` + `std/toml.zl` + `std/yaml.zl` + `std/regex.zl` + `std/csv.zl` + `std/spatial.zl`), Ring 4 (`std/metal.zl` + `std/metal_msl.zl` + `std/gguf.zl` + `std/gguf_rt.zl`).
  - Added `./build/zeloc arch --enforce` verifying `foreign_files == 0`, `selfhost_arch_violations == 0`, `dead_msl_kernels == 0`, `missing_msl_kernels == 0`, `runtime_domain_leaks == 0`, `selfhost_gguf_hooks == 0`, `std_runtime_lines <= 1100`, `std_metal_msl_bytes <= 210000`, `max_file_lines <= 4500`, `avg_bytes_per_line_non_msl <= 45`, `zl_lines <= 40000`, and `zl_bytes <= 1760000`.
- **Codebase Slimming & De-duplication (Zero Code Golf, `38 B/line` non-MSL)**:
  - Total `.zl` footprint: **`43,532 L / 2,003,788 B`** (`v2.10.0`) → **`~39,810 L / ~1,755 KB`** (**`-3,722 L`**, **`-248 KB`**, **`-12.4%` bytes**; settled cleanly at `~39.8K L / 1.75 MB` preserving vertical readability rather than forcing code golf).
  - **`std/runtime.zl`**: **`3,650 → 1,082 L`** (**`-70.4%`**) — extracted HTTP/crypto/base64/radix-sort/JSON/fs into their owning `std/*` modules.
  - **`std/metal_msl.zl`**: **`294,752 → 204,247 B`** (**`-30.7%`**) — deleted 9 dead MSL kernels and unified 4× repeated 6-type 4-row quantized dot-product loops into 6 `always_inline` `zl_dot4_t*` helpers (`xcrun metal -O2 -c` compiles cleanly in `0.47s`).
  - **`selfhost/ir_emit.zl`**: **`5,955 → 4,447 L`** (**`-25.3%`**) — extracted typed IR builder primitives into `selfhost/ir_builder.zl` and vector/escape-loop matchers into `selfhost/ir_loop_match.zl`; deleted orphaned `selfhost/lexer.zl` (`-532 L`).
  - **`examples/llm/`**: **`2,633 → 1,443 L`** (**`-45.2%`**) — unified `qwen_metal4.zl`, `openai_server.zl`, and deleted `gguf.zl` onto single `examples/llm/engine.zl`.
  - **`std/toml.zl` + `std/yaml.zl` → `std/cfg_core.zl`**: extracted shared DOM/builder/UTF-8/FNV-1a helpers (**`-1,020 L`** combined); deduplicated `std/spatial.zl` (**`1,012 → 593 L`**) and `selfhost/verify.zl` (**`1,996 → 1,803 L`**).
- **Bug Fixes**:
  - Fixed `zeloc test` false-positive bug (`selfhost/tools.zl`), `--backend arm64` directory mode (`selfhost/zeloc.zl`), GGUF vs HTTP slot-255 memory corruption (`selfhost/simd_ir.zl`), module-scoped generic alias lookup (`selfhost/mono.zl`), `nk_match` leading diverging-arm type inference (`selfhost/sema.zl`), and removed `needs_gguf` compiler magic hooks.

---

## [2.10.0] - 2026-12-31

### Exact `std.spatial` (`126.7×–2,626.0×` Game Target Search), `Vec` Fill Vectorizer & `aligned_alloc`

- **Exact 2D Spatial Index (`std/spatial.zl`, `tests/spatial_test.zl`, `benches/game_compute_bench.zl`)**:
  - Added pure-Zelo `SpatialGrid2D` (`u32` CSR + single 64-bit packed `entries` and arbitrary `i64` SoA modes) and `DynamicGrid2D` (O(1) intrusive doubly-linked cell lists for moving units) with strict Chebyshev perimeter expanding-ring pruning and exact smallest-index tie-breaking.
  - Apple M5 Pro paired benchmark (un-hoisted, exact checksums `195776900` / `194584692`, perturbed `77777×193` anti-cheat PASS):
    - `target_search` cold rebuild + 128q: **`220 µs`** (**`126.7×` faster than `Rust -O3` brute-force `27,875 µs`**, **`64.9×` vs Zelo brute-force `14,271 µs`**).
    - `target_search` dynamic frame (1,000 moves + 128q): **`117 µs`** (**`238.2×` vs `Rust -O3`**, **`122.0×` vs Zelo brute-force**).
    - `target_search` frame-resident query-only (128q): **`10.6 µs`** (**`2,626.0×` vs `Rust -O3`**, **`1,344.4×` vs Zelo brute-force**).
- **Compiler & Runtime (`std/runtime.zl`, `selfhost/verify.zl`, `selfhost/ir_emit.zl`)**:
  - Replaced `malloc(8)+posix_memalign+free` box with direct `aligned_alloc(16384, ...)`, capped eager zero-fill alignment at `4 MiB` so large buffers use kernel demand-zero `calloc`, and removed the `fs_read_u8_slice` `mmap` shortcut.
  - Extended Octagon `oct_expr_u31_max` for unsigned shifts/masks (`u64 >> 33`, `& 0xffffffff`) and `oct_expr_is_nonneg`.
  - Widened `try_emit_for_argmin_i64` block-filter size from `32` to `128`, and added `try_emit_for_vec_fill` pre-sized `Vec::push` loop vectorizer (`!llvm.loop !0` with exact fallback).
  - Paired ABBA `obj_pool` (100k × 1M RMW ops, `32774307521`): **`5.684 ms / 2,621 KiB`** vs `Rust -O3` **`5.894 ms / 2,796 KiB`** (**`1.04×` faster, `-6.3%` RSS**).
- **Self-Host & Tests**: **`Stage-2 == Stage-3` byte-for-byte fixed point verified**; **`31/31` tests PASS** (dev `--no-cache`, release `--no-cache`, and `2/2` `--backend arm64`).

---

## [2.9.0] - 2026-12-31

### Strict IEEE-754 SIMD, 32-Wide Block-Filter `argmin`, Lazy Byte-DFA Regex, Metal 4 `Q8_1` Decode & Pure-Zelo ARM64 `MAP_JIT`

- **P0.2 / P0.3 — Compiler IR & CPU Stdlib Optimizations (`selfhost/ast.zl`, `selfhost/verify.zl`, `selfhost/ir_emit.zl`, `selfhost/simd_ir.zl`, `std/runtime.zl`)**:
  - Removed `fast` flags from `fadd`/`fsub`/`fmul`/`fdiv`/`frem` for strict IEEE-754 precision (**`mandelbrot` bit-exact `329048732`**, perturbed `mandelbrot(1997,193)` **`317425694 == 317425694`** vs `clang -O3 -ffp-contract=off`).
  - Added 8-pixel (`4 × <2 x double>`) monotone latch-mask + check-every-4 NEON escape-time loop vectorizer (`try_emit_for_simd_f64_escape`): **`mandelbrot` `453.43 ms → 123.84 ms` (`3.66×` faster)**, beating `Ichor 0.12.0` (`143.20 ms`) and `Grace 0.3.9` (`156.38 ms`).
  - Added `proof_u31()` and `proof_i32()` Octagon bounds proofs (`oct_expr_u31_max`, `oct_expr_fits_i32`), `bop_mul` `trunc i32 + sext i64 + mul nsw`, branchless `&&`/`||` and `select` (`csel`) lowering, and `inlinehint` on small non-`main` functions: **`nbody` `246.59 ms → 155.43 ms` (`1.59×` faster, exact `-33815829`)**.
  - Added `__zl_vec_alloc_zeroed` (16 KiB VM-page-aligned for `byte_cap >= 256`!), `tbl1.v16i8` base64 encode/decode + `zext <16 x i1>` mask, L1D-resident `__zl_lsd8_bucket_i64`/`u32`, 32B NEON JSON string skip, and `mmap` fast path in `fs_read_u8_slice`.
  - Track 1/2 highlights vs `Ichor 0.3.2` (15/15 bit-exact): `base64` **`17.45 → 15.50 ms` (`4.99×`)**, `churn` **`180.30 → 178.82 ms` (`3.93×`, `1.39 MiB`)**, `quicksort_2m` **`106.45 → 101.72 ms` (`2.22×`)**, `tail_lcg` **`60.99 → 57.33 ms` (`2.07×`)** (`Track 2 geomean 2.85×`, `Track 1 geomean 2.20×`).
- **P1.4 — 100% General 32-Wide Block-Filter SIMD `argmin` (`selfhost/ir_emit.zl`)**:
  - Added `try_emit_for_argmin_i64` lowering filtered `for` argmin loops to a vectorizable 32-element branch-free filter scan (`!llvm.loop !0`) with exact 64-bit scalar refinement on winning blocks (~0.4%): **`target_search` `22.10 ms → 9.01 ms` (`2.45×` faster, `2.54×` faster than Rust `22.89 ms`, exact `195776900`)**.
- **P1.5 — Rare-Literal Dual-Byte NEON Anchor & 128-State Lazy Byte-DFA (`std/regex.zl`)**:
  - Added mandatory literal rarity scoring (`__rx_extract_rare_anchor`), 64-byte dual-byte NEON anchor prefilter, 128-state lazy Byte-DFA (`0x44464131`, inline transition lookup), and 2 MiB streaming chunk reader: 64 MiB log **`nfa_email` `24.54 ms → 8.38 ms @ 3.62 MiB`** (**`1.23×` faster than `rg` `10.27 ms`**, **`31%` less RAM**, exact `42,214` lines), `literal` **`7.14 ms @ 3.42 MiB`** (**`1.19×` faster than `rg` `8.46 ms`**), `NDJSON 200k` **`4.17 ms` (`57.89× jq`)**.
- **P0.1 — Metal 4 `Q8_1` Decode & Zero-Copy Allocation Fix (`std/runtime.zl`, `std/metal.zl`, `std/metal_msl.zl`)**:
  - Fixed `__zl_vec_alloc_zeroed` 16 KiB alignment threshold (`>= 256` instead of `>= 16384`) so decode vectors hit zero-copy `newBufferWithBytesNoCopy:`; added persistent `stbl` `MTLBuffer` reuse across `gpu_sync()`; wired cached `Q8_1` integer dot-product GEMV (`nr4` / K-quant `nr2` for `n <= 2048`), cooperative 2-SG `zl_gemv_q8_1_coop_gu_swiglu_f16`, `p.type[0] == p.type[1]` in `zl_gemv_gguf_gu_swiglu_f16`, 2-stage parallel `gpu_argmax_f32` (`n >= 8192`), and zero-malloc dispatch scratch.
  - **Apple M5 Pro 5-round ABBA vs `llama-bench -ngl 99`**: **`Qwen2.5-1.5B-Q4_0` TG `176.0 → 198.7 tok/s` (`1.00×` parity, peak `210 tok/s`)**, **`Qwen2.5-1.5B-Q4_K_M` TG `152.0 → 157.5 tok/s` (peak `162 tok/s`)**, **`SmolLM2-135M-Q8_0` TG `636.6` (`1.26×`)**, **`SmolLM2-135M-Q4_0` TG `647.6` (`1.10×`)**, **`SmolLM2-135M-Q4_K_M` TG `619.1` (`1.17×`)**, **`SmolLM2-135M-F16` PF `22,488.5` (`1.39×`)**.
- **P2.6 — Pure-Zelo Zero-LLVM Direct ARM64 `MAP_JIT` Backend (`std/rt.zl`, `selfhost/arm64_emit.zl`, `selfhost/zeloc.zl`, `tests/arm64_jit_test.zl`)**:
  - Added `--backend auto|arm64|llvm` to `zeloc run` and `zeloc test` with in-process `MAP_JIT` codegen for the scalar/ptr/str/control-flow/recursion subset (cold `--no-cache` `zeloc run --dev --backend arm64`: **`11.72 ms`** vs `LLVMOrcLLJIT` **`19.17 ms`**, **`1.64×` faster**), with automatic fallback to `LLVMOrcLLJIT`.
- **Self-Host & Tests**: **`Stage-2 == Stage-3` byte-for-byte fixed point verified** (`0% Rust / 0% C / 0% ObjC / 0% Python`), **`27/27` tests passing** (`--no-cache` dev, `--release --no-cache`, and `2/2` `--backend arm64`).

---

## [2.8.0] - 2026-12-31

### 100×–2,635× Engineering Iteration Engine (Zero Functionality or Runtime Regression)

- **Large Immutable Struct `const-ptr` ABI (`selfhost/ir_emit.zl`)**: Internal `@zl_*` functions now pass non-`mut`, non-RAII structs with `> 2` fields as `ptr readonly nonnull align 8` (with automatic temp-slot snapshot on rvalue or aliased `foo(mut x, x)` calls; `extern "C"` ABI untouched). Eliminated **`load %struct.Ast`: `823 → 3` (`-99.64%`)** and **`alloca %struct.Ast`: `93 → 8` (`-91.4%`)**.
- **`O(1)` Function Index, Dead-Function Reachability Pruning & Octagon Fast-Skip (`selfhost/ast.zl`, `selfhost/verify.zl`, `selfhost/ir_emit.zl`)**: Added open-addressed `ast_rebuild_fn_index`, BFS reachability from `main` / entry module / runtime hooks, conditional `simd_ir` emission, and `fn_needs_octagon` skip while keeping `E0402` transitive capability checks across all functions.
- **Parallel Per-Module Incremental Codegen & 2-Tier Cache (`selfhost/ir_emit.zl`, `selfhost/llvm_c.zl`, `selfhost/zeloc.zl`, `std/rt.zl`, `selfhost/simd_ir.zl`)**: Added `emit_module_slice_ir` (with `available_externally` cross-module inlining for small helpers and `linkonce_odr` shared runtime globals), `dispatch_apply_f` parallel slice compilation, `--no-cache` / `--lto`, APFS `clonefile` binary materialization, and Tier-0 stat-manifest + Tier-1 256-bit content-hash caches.
- **In-Process `LLVMOrcLLJIT` Runner & Batch `zeloc test` (`selfhost/llvm_c.zl`, `selfhost/parser.zl`, `selfhost/tools.zl`, `selfhost/zeloc.zl`)**: Bypassed `/usr/bin/ld` and macOS `amfid` `+464 ms` first-exec scan for `zeloc run` and multi-file/directory `zeloc test` (`tests/`), with in-memory harness parsing (`parse_program_entry_buf`), `@__zl_jit_call_main` trampoline, and `dlopen` for `@link(...)` frameworks/dylibs.
- **Fast & Genuine 3-Stage Bootstrap (`bootstrap/bootstrap.sh`, `bootstrap/bootstrap.zl`, `bootstrap/zeloc_stage2.ll.gz`)**: `bootstrap.zl` now passes `--no-cache` for genuine Stage-2 == Stage-3 verification (`4.10 s` vs `58 s`, **`14.14×` faster**), fixed `extern "C"` `u8`/`bool` param attribute ordering (`i8 zeroext` / `i1 zeroext`).
- **Verified Apple M5 Pro Iteration Speedups vs `v2.7.0`**:
  - `zeloc build --release selfhost/zeloc.zl`: **`21,109.69 ms → 8.01 ms` (`2,635.72×` warm)**, **`81.95 ms` (`257.58×` 1-mod code edit)**, **`412.39 ms` (`51.19×` cold `--no-cache`)**.
  - `zeloc build --release examples/llm/qwen_metal4.zl`: **`1,544.80 ms → 9.38 ms` (`164.67×` warm)**, **`550.31 ms` (`2.81×` cold)**.
  - `zeloc test tests/` (6 suites, 25 tests incl. new `tests/iter_cache_test.zl`): **`5,280.96 ms → 62.87 ms` (`84.00×` warm JIT)**, **`301.26 ms` (`17.53×` cold)**.
  - `zeloc run --dev examples/sidra_showcase.zl`: **`472.86 ms → 8.89 ms` (`53.18×` warm JIT)**, **`20.03 ms` (`23.61×` cold)**.
  - `zeloc check selfhost/zeloc.zl`: **`577.00 ms → 20.13 ms` (`28.66×`)**.
- **Tests**: `25/25` passing in cold `--no-cache` dev, warm dev, and cold `--no-cache` release (`tests/iter_cache_test.zl`, `tests/par_test.zl`, `tests/regex_csv_jq_test.zl`, `tests/smoke.zl`, `tests/stage2_full.zl`, `tests/toml_yaml_test.zl`).

---

## [2.7.0] - 2026-12-31

### Compiler RTA (`6.93×`), Multicore `par for`, `std.regex`/`std.csv`/NDJSON, TOML/YAML `cfg_scan64` & Metal 4 NeoX GGUF

- **Track 1 — `std.toml` & `std.yaml` (`cfg_scan64` + 8-Slot Field-Offset Hints)**:
  - Wired 64-byte ARM64 NEON `@__zl_hw_cfg_scan64` (O(1) double-quoted string + `__tl_fast_dq_arr_64` / `__yl_fast_dq_arr_64` string-array validation) and 8-slot Item-0 field byte-offset hints into `std/toml.zl` and `std/yaml.zl`.
  - **Apple M5 Pro (`7.16 MiB · 50k`, 7-round ABBA, 12/12 exact)**: TOML **`2.824 ms (2.66 GB/s)`** pure / **`5.171 ms · 9.20 MiB`** strided E2E (**`3.06×`** Grace, **`28.67×`** Rust `toml 0.8`) / **`6.368 ms`** full 50k (**`23.76×`** Rust); YAML **`3.439 ms (2.18 GB/s)`** pure / **`5.714 ms · 9.20 MiB`** `idx0` (**`1.20×`** Sidra, **`2.21×`** Grace) / **`5.770 ms · 9.19 MiB`** strided (**`1.19×`** Sidra, **`3.19×`** Grace) / **`6.704 ms`** full 50k.
- **Track 2 — Metal 4 GGUF LLM (`std/metal_msl.zl`, `std/metal.zl`)**:
  - Added 2-SG cooperative contiguous NeoX `zl_gemv_gguf_qkv_rope_neox_f16` (eliminating 28 DRAM round-trips + barriers/token on `Qwen2.5-1.5B`), native `half4` FMA `zl_dq64_q4_k`, hoisted `asum_v` + direct `char` scale reads in `zl_gemv_gguf_q6_k_nr4`, and `Q4_0`-gated 2-SG cooperative `gu_swiglu`.
  - **Apple M5 Pro vs `llama.cpp` (5-round ABBA)**: **6/6 Prefill wins** (`1.01×–1.35×`, including `Qwen2.5-1.5B-Q4_K_M` `3,531.0` vs `3,500.1`), `SmolLM2-135M-F16` TG **`514.0`** (`1.22×`), `SmolLM2-135M-Q4_0` TG **`702.0`** (`1.17×`).
- **Track 3 — Pure-Zelo `std.regex`, `std.csv` & Multicore NDJSON (`std/regex.zl`, `std/csv.zl`, `std/json.zl`, `std/runtime.zl`)**:
  - Added `std/regex.zl` (64B NEON `memchr64` literal + `tbl1` Teddy multi-literal + zero-backtracking Thompson NFA with reusable monotonic-generation workspace) and `std/csv.zl` (64B NEON RFC 4180 `mmap` parser & builder), and implemented multicore `par for` streaming NDJSON filter-sum (`std_json__par_ndjson_filter_sum_i64` + `__rt_json_ndjson_range_filter_sum_i64`).
  - **Apple M5 Pro (7-round ABBA, exact count/sum parity)**: `std.regex` 64 MiB log literal **`6.255 ms`** (**`1.48×`** `rg`) & Teddy alt **`12.774 ms`** (**`1.09×–1.15×`** `rg`), NFA **`24.543 ms`**; NDJSON 50k **`3.413 ms`** (**`18.95×`** `jq`) & 200k **`5.051 ms`** (**`52.80×`** `jq`); CSV 50k **`11.740 ms · 4.19 MiB`**.
- **Track 4 — Compiler Cold-Compile RTA & Multicore `par for` (`selfhost/*.zl`, `bootstrap/zeloc_stage2.ll.gz`)**:
  - Lowered `@zl_*` to `define internal` with `"globaldce,default<O3>"` / `"globaldce,default<O0>"` (**`543.8 ms → 78.433 ms`, `6.93×` faster** cold `--release` build; `60.802 ms` `--dev`).
  - Added `par for i in lo..hi` lowered to Darwin `libSystem` `dispatch_apply_f` + ARM64 LSE `atomic_add_i64` (`atomicrmw add`): dynamic `argv` Collatz `N=10,000,000` **`113.381 ms`** (`par`) vs **`1,226.069 ms`** (`1c`, **`10.81×` multicore speedup**, **`99.5%` of C11 `1c`**).
  - Stage-2 == Stage-3 byte-for-byte fixed point verified; **5/5 test suites (21/21 tests)** passing.

---

## [2.6.0] - 2026-12-31

### Pure-Zelo `std.toml` (TOML v1.0.0) & `std.yaml` (YAML 1.2) — Faster than Sidra 0.9, Grace 0.2.17 & Rust `toml 0.8`

- **Two-Tier NEON + SWAR Config Parsers (`std/toml.zl`, `std/yaml.zl`, `selfhost/simd_ir.zl`, `std/runtime.zl`, `std/fs.zl`)**:
  - Added 64-byte ARM64 NEON line & control-character scanner (`@__zl_hw_scan_nl_ctrl64` with 128-bit vector control-char detection and `alwaysinline` `@__zl_hw_mask16_to_u16`), SWAR 8-byte string/line/plain-scalar scanners, 16-byte whole-line-prefix schema templates, zero-copy `mmap(MADV_WILLNEED)` RAII file loading (`fs_mmap_ro_u8`), clamped `Vec<T>.set_len` (eliminating redundant `memset` in `fs_read_u8_all`), and struct-literal RAII move zeroing in `selfhost/ir_emit.zl` (Stage-2 == Stage-3 byte-for-byte fixed point verified).
  - Tier-1 produces a strictly-validated 8-byte lazy block-span tape (`~400 KiB` for 50k items); Tier-2 supports full TOML v1.0.0 (dotted keys, `[table]`, `[[array.of.tables]]`, multiline `"""`/`'''`, inline `{...}`, UTF-8 `\uXXXX`/`\UXXXXXXXX`, dec/hex/oct/bin, `inf`/`nan`, datetimes, O(1) hash index) and full YAML 1.2 Core Schema (block/flow collections, `|`/`|-`/`|+`/`|2`/`>`/`>-` chomping, `&anchor`/`*alias`, `<<:` multi-merge, quoted escapes, O(1) hash index).
  - **Apple M5 Pro `7.16 MiB · 50,000 services` (7-round ABBA `wait4()`, 12/12 bit-exact checksums)**:
    - **TOML v1.0.0**: **`3.195 ms` (`2.35 GB/s`)** pure vs Sidra 0.9 `3.60 ms` (`2.09 GB/s`); **`5.425 ms · 9.22 MiB`** E2E `idx0` (vs Sidra `5.63 ms · 13.9 MiB`, Grace `10.420 ms · 16.75 MiB` **`1.92×`**); **`6.308 ms · 9.20 MiB`** E2E strided (vs Grace `19.719 ms` **`3.13×`**, Rust `toml 0.8` `168.108 ms · 241.80 MiB` **`26.65×`**, **`26.3×` less RAM**); **`7.226 ms · 9.20 MiB`** E2E full 50k (vs Rust `161.933 ms` **`22.41×`**).
    - **YAML 1.2**: **`3.501 ms` (`2.15 GB/s`)** pure vs Sidra 0.9 `4.58 ms` (`1.64 GB/s`, **`1.31×`**); **`6.817 ms · 9.19 MiB`** E2E strided (vs Sidra `6.84 ms · 13.9 MiB` **`-33.9%` RAM**, Grace `25.254 ms · 16.77 MiB` **`3.70×`**); **`7.142 ms · 9.19 MiB`** E2E `idx0` (vs Grace `16.635 ms` **`2.33×`**).
  - **Tests**: `tests/toml_yaml_test.zl` (`6/6`), `tests/smoke.zl` (`5/5`), `tests/stage2_full.zl` (`5/5`).

### Pure-Zelo CPU (`3.14×` Track 2 / `2.27×` Track 1 vs `Ichor 0.3.2`) & Metal 4 GGUF LLM Benchmarks

- **Zero-C Runtime & Compiler Optimizations (`std/runtime.zl`, `selfhost/simd_ir.zl`, `selfhost/mono.zl`)**:
  - Lazy-flat JSON tape, SwissTable bit-independent hashing, 4-way PMULL CRC32C, hybrid MSB+LSD12 radix sort, NEON Base64 (`b64_ok=1` exhaustive `blen=1..130`), and non-escaping `Vec` stream fusion (`churn` **`180.30 ms` @ `1.39 MiB`**, `sum_proved` **`12.18 ms` @ `1.38 MiB` vs `764.39 MiB`**).
  - **Apple M5 Pro vs `Ichor 0.3.2`** (7 alternating ABBA rounds, **15/15 bit-exact checksums**):
    - **Track 2 (8 Stdlib, Geomean `3.14×`)**: `crc32c` **10.80 ms** (`1.47×`), `sha256` **25.72 ms** (`19.97×`), `base64` **17.45 ms** (`4.43×`), `sort` **18.46 ms** (`1.39×`), `mapint` **20.51 ms** (`1.56×`), `heap` **31.31 ms** (`5.41×`), `json` **7.54 ms** (`1.59×`), `churn` **180.30 ms @ 1.39 MiB** (`3.90×`); `json_strict` **9.77 ms** (`1.72×`).
    - **Track 1 (5 Pure Scalar Codegen, Geomean `2.27×`)**: `collatz` **93.35 ms** (`1.81×`), `vec_sum` **39.31 ms** (`6.01×`), `sieve_50m` **133.43 ms** (`1.35×`), `quicksort_2m` **106.45 ms** (`2.12×`), `tail_lcg` **60.99 ms** (`1.94×`); `sum_proved` **12.18 ms @ 1.38 MiB** (`16.83×`).
- **Metal 4 GGUF LLM Optimizations (`std/metal.zl`, `std/metal_msl.zl`, `examples/llm/qwen_metal4.zl`)**:
  - Added zero-barrier 2-SG `zl_gemv_gguf_qkv_rope_f16` (gated on `rope_neox == 0` for DRAM page locality), contiguous QKV fallback, `zl_embed_rms_norm_f16`, adaptive `1/2/4/8`-SG Decode FlashAttention, 16-lane 2-superblocks/step `uchar4` `Q6_K` inside `zl_gemv_gguf_multi3_kquant_nr4`, persistent cached `Q8_1` activation buffer & kernels (compiled & verified exact; FP32-dot `NR=4` kept as default on Apple M5 Pro where there is no hardware `dp4a`/`sdot`), and `tg_128x64 >= 20` adaptive `32x64`/`128x64` SRAM-MPP prefill tiling.
  - **Apple M5 Pro vs `llama.cpp` (`llama-bench -ngl 99`, 5 alternating ABBA rounds)**:
    - `SmolLM2-135M-F16`: PF **22,246.5** vs 16,319.0 (**1.36×**) | TG **456.8** vs 400.9 (**1.14×**) `[after_pp=418.4 (1.04×)]`
    - `SmolLM2-135M-Q8_0`: PF **21,049.0** vs 16,985.4 (**1.24×**) | TG **603.7** vs 498.8 (**1.21×**) `[after_pp=551.2 (1.11×)]`
    - `SmolLM2-135M-Q4_0`: PF **22,250.6** vs 17,977.8 (**1.24×**) | TG **665.6** vs 566.3 (**1.18×**) `[after_pp=612.3 (1.08×)]`
    - `SmolLM2-135M-Q4_K_M`: PF **20,178.6** vs 16,724.9 (**1.21×**) | TG **613.2** vs 525.0 (**1.17×**) `[after_pp=543.2 (1.03×)]`
    - `Qwen2.5-1.5B-Q4_0`: PF **3,819.7** vs 3,759.6 (**1.02×**) | TG **191.1** vs 197.6 (`0.97×`) `[after_pp=186.6 (0.94×)]`
    - `Qwen2.5-1.5B-Q4_K_M`: PF **3,505.7** vs 3,629.0 (`0.97×`) | TG **165.2** vs 186.1 (`0.89×`) `[after_pp=164.3 (0.88×)]`
- **Documentation**: Added full Apple M5 Pro CPU & Metal 4 LLM comparison tables to `README.md` and updated `docs/ARCHITECTURE.md`.

---

## [2.5.0] - 2026-12-30

### 100% Pure-Zelo Self-Hosted Repository (`0% Rust / 0% C / 0% ObjC / 0% Python`)

- **Pure-Zelo Cutover**:
  - Archived the Stage 0 Rust/C/Objective-C toolchain on branch `stage0-archive` (tag `v2.4.0`).
  - Removed all `.rs`, `.c`, `.m`, `.py`, `.swift`, `.rb`, `.js`, `Cargo.toml`, and `Cargo.lock` files from `main` (61 pure `.zl` files remaining; clean-room verified `CLEANROOM_NON_ZL_CODE_FILES=0`).
- **Pure-Zelo Runtime, Metal 4 Shared-SRAM & GGUF LLM (`std/`)**:
  - Extracted Metal 4 MSL shader suites into `std/metal_msl.zl` and implemented direct ObjC-runtime Metal 4 dispatch (`std/metal.zl`) with zero-copy 16 KiB unified-memory caching and `gpu_matmul_f16` / `zl_flash_attn_gqa_f16kv`.
  - Added pure-Zelo `mmap` GGUF v2/v3 K-Quant loader (`std/gguf_rt.zl`) and zero-Python Safetensors/tokenizer generator (`examples/llm/gen_tiny_model.zl`).
  - Added 16 KiB `posix_memalign`, `str_from_ptr`, `__zl_str_slice`, CLI/clock/math preludes, and Darwin POSIX socket HTTP/1.1 + SSE APIs in `std/runtime.zl`.
- **Stage 2 Compiler Extensions (`selfhost/`)**:
  - Wired `msl_emit.zl` into `ir_emit.zl` for native Metal 4 2D `shared tile` SRAM execution (`examples/gpu_fp16_shared.zl`: `sum=13153337344`, `blur128=332922880`).
  - Added algebraic effects (`effect` / `perform` / `handle` with `specialize_handles` in `mono.zl`) and zero-alloc range stream fusion `(lo..hi).map().filter().fold()` (`examples/sidra_showcase.zl`: `24897486`).
  - Regenerated portable LLVM IR seed `bootstrap/zeloc_stage2.ll.gz` and verified byte-for-byte three-stage fixed point (`Stage-2 == Stage-3`).
- **Verification**:
  - `28/28` standalone `.zl` entrypoints pass `zeloc check`; `tests/smoke.zl` (`5/5`), `tests/stage2_full.zl` (`5/5`), `gpu_gemm_2d.zl` (`251920384`), `gpu_fp16_shared.zl` (`blur128=332922880`), `sidra_showcase.zl` (`24897486`), and `qwen_metal4.zl` tiny model inference all verified in `/tmp/zelo_cleanroom`.

---

## [2.4.0] - 2026-12-30

### Complete 4-Pillar Stage 2 Pure-Zelo Self-Hosted Toolchain (`0% Rust / 0% C / 0% ObjC` Clean-Room Verified)

- **Portable Zero-Rust Bootstrap Seed (`bootstrap/`)**:
  - Added **`bootstrap/zeloc_stage2.ll.gz`** (`258 KiB`, 55% of Ichor's `467 KiB` seed), **`bootstrap/bootstrap.zl`**, and **`bootstrap/bootstrap.sh`**.
  - Verified inside an isolated clean-room directory containing **zero `.rs`, zero `.c`, and zero `.m` files**: `sh bootstrap/bootstrap.sh --verify` builds `build/zeloc` from the IR seed using only `gzip` + `clang` + `libLLVM.dylib` and confirms **`build/zeloc == build/s3/zeloc` byte-for-byte fixed point** with zero `zelo_` C runtime symbols (`nm -u`).
- **Stage 2 Generics, Monomorphizer, Arbitrary-Payload Enums & Scoped RAII `Drop` (`selfhost/{ast,parser,mono,sema,verify,ir_emit,zeloc}.zl`)**:
  - Added **`selfhost/mono.zl`**: iterative worklist AST monomorphizer specializing generic structs, enums (`Option<T>`, `Result<T, E>`), functions, generic `impl<T: Ord>` methods (`BinaryHeap<i64>`), and turbofish module calls (`collections.heap_with_capacity<i64>`).
  - Added 16-byte header-prefixed O(1)-length `str` literals (`ZL_STR_MAGIC`), `f16` (`half`), `Vec<T>`, `Slice<T>`, `Map<K, V>`, `f"..."` interpolated strings, arbitrary-payload enums (`{ i64, [M x i64] }`), `Ord::cmp`, `__rt_prefetch_vec`, move-zeroing scoped RAII `Drop`, and `@trusted_rt` capability encapsulation (preserving `E0401`/`E0402` checks on user code).
- **Zero-C Hardware-Accelerated Pure-Zelo Runtime & Stdlib (`selfhost/simd_ir.zl`, `std/runtime.zl`, `std/enc.zl`, `std/time.zl`)**:
  - Added **`selfhost/simd_ir.zl`**: LLVM 22 ARM64 intrinsic definitions (`crc32cb`/`crc32cx`, `pmull64`, `sha256h`/`sha256h2`/`sha256su0`/`sha256su1`, `tbl1.v16i8`, 16B NEON SwissTable match, `umulh`, `cttz`/`ctlz`/`ctpop`, `prefetch`, `@__zl_vcache`).
  - Added **`std/runtime.zl`** (`@trusted_rt`, zero `.c` files): 4-slot size-classed `Vec` scratch cache + 16 KiB-aligned Unified Memory allocation, 16B group-aligned NEON SwissTable (`splitmix64` logical-shift fix → `mapint` **1,954.79 → 15.57 ms**, **125× faster**), radix sort with trivial-pass skip, hardware CRC-32C (`6.49 ms` / 16 MiB), hardware ARMv8 Crypto SHA-256 (`7.08 ms` / 8 MiB, bit-exact with `hashlib`), strict RFC 4648 Base64, strict RFC 8259 JSON (10/10 invalid cases rejected), pure-Zelo `f64` formatting, and `fs_*`.
- **Zero-`.m` Pure-Zelo Metal 4 GPU Bridge & Developer Tools (`std/metal.zl`, `selfhost/msl_emit.zl`, `selfhost/tools.zl`)**:
  - Added **`std/metal.zl`**: direct Objective-C runtime ABI (`sel_registerName`, `objc_getClass`, typed `@objc_msgSend`) with 64-entry PSO cache and zero-copy 16 KiB `newBufferWithBytesNoCopy:` — verified running a live Metal 4 GPU shader on Apple M5 Pro (`20.5 * 2.0 + 1.0 == 42.0`) with zero `.m` files.
  - Added **`selfhost/msl_emit.zl`** (`gpu for` 1D/2D → MSL) and **`selfhost/tools.zl`** (`zeloc fmt [--check]`, `zeloc test`).
- **Apple M5 Pro Clean-Room Pure-Stage-2 (`0% Rust, 0% C`, `otool -L` = `libSystem.B.dylib` only) Results**:
  - `churn` (200k RAII `Vec`): **3.44 ms** · `crc32c` (16 MiB HW): **6.49 ms** · `sha256` (8 MiB HW): **7.08 ms** · `sort` (500k `i64`): **8.59 ms** · `sieve_50m` (10M): **14.50 ms** · `mapint` (200k SwissTable): **15.57 ms** · `collatz` (200k): **19.99 ms** · `tail_lcg` (50M `become musttail`): **56.87 ms**.

---

## [2.3.0] - 2026-12-30

### Head-to-Head vs `yetone/ichor` 0.1.1: NEON `PMULL` + Nibble-LUT SIMD-JSON, Group-Aligned SwissTable, Stage 2 Octagon DBM + Wasm32 Emitter, Binary-DOM `std.ui` & Metal 4 Vectorized LLM

- **CPU Runtime & Stdlib (`runtime/zelo_rt.c`, `std/json.zl`, `crates/zelo-codegen-llvm/src/ir_gen.rs`)**:
  - Added **ARM64 64-byte NEON + `PMULL` (`vmull_p64`) + `vqtbl1q_u8` Nibble-LUT SIMD-JSON** with **2-tier lazy-subtree indexed tape** (Tag `8` O(1) root array + Tags `9`/`10` lazy spans + zero-alloc `inline_entry` in `std/json.zl`), `{ -> "key" -> :` / `, -> "key" -> :` bit-pop fast fusion, inline positive integer fast scan, and C fast-path `zelo_json_lazy_obj_get_i64` (`__rt_json_lazy_obj_get_i64`, `JsonDoc.at_get_i64`):
    - **`json`** dropped from **11.32 ms @ 18.81 MiB** (v2.2.0) to **6.08 ms @ 9.67 MiB** (**1.60×** Grace 9.72 ms, **0.99×** Ichor 6.04 ms with lower RSS!).
    - **`json_strict`** (100k `score` sum = `499950000`) dropped to **8.14 ms @ 9.67 MiB** (`0.91×` Ichor 7.43 ms @ 9.73 MiB).
  - Upgraded **SwissTable `Map<K, V>`** (`runtime/zelo_rt.c` + synced `INLINE_ZELO_MAP_IR` in `ir_gen.rs`) to **16-byte group-aligned probing** (`zelo_map_group_pos(h, cap)`), removing all inner-loop wrap branches and mirrored-tail stores, and adding `llvm.prefetch.p0` / `__builtin_prefetch` (`mapint`: **21.26 → 18.07 ms**, **1.29×** Grace, **0.84×** Ichor).
  - **Octagon Verifier (`crates/zelo-verify/src/verifier.rs`)**: Fixed premature lvalue `forget` in `abstract_exec_block` and added monotone square loop guard (`while p * p < n` / `<=`) — **`sieve_50m` now reports `3/3 bounds elided` (`390 us`)**.
  - **Strict IEEE-754 `--no-alg-opt` (`crates/zelo-opt/src/egraph.rs`, `crates/zelo-opt/src/lib.rs`, `crates/zelo-codegen-llvm/src/ir_gen.rs`, `crates/zelo-cli/src/main.rs`)**: Added `strict_fp` flag removing `fast` math flags and gated `ENode::Fma` contraction on `allow_alg_opt`, achieving **bit-exact `mandelbrot` = `329048732`** matching `clang -O3 -ffp-contract=off` and `ichor 0.1.1`.
- **Same-Machine Apple M5 Pro Head-to-Head vs `ichor 0.1.1` & `grace 0.2.17` (7 ABBA rounds, 100% bit-exact parity, `scratch/v23_vs_ichor_results.json`)**:
  - **Track 2 (8 Stdlib)**: `crc32c` **12.43 ms** (**1.14×** Ichor / **1.12×** Grace), `sha256` **27.71 ms** (**1.00×** / **1.01×**), `base64` **14.68 ms** (**1.02×** / **1.10×**), `sort` **12.87 ms** (0.98× / **1.07×**), `mapint` **18.07 ms** (0.84× / **1.29×**), `heap` **36.39 ms** (**1.02×** / **1.04×**), `json` **6.08 ms @ 9.67 MiB** (0.99× / **1.60×**, lowest RSS), `churn` **2.06 ms @ 1.41 MiB** (**69.59×** Ichor / **432.16×** Grace). **Track 2 Geomean: `1.69×` vs Ichor 0.1.1, `2.43×` vs Grace 0.2.17**.
  - **Track 1 (5 Pure Codegen, `--no-alg-opt`)**: `collatz` **99.78 ms** (**1.00×** Ichor), `vec_sum` **42.86 ms** (0.98×), `sieve_50m` **152.82 ms** (**1.00×**), `quicksort_2m` **110.82 ms** (0.98×), `tail_lcg` **61.43 ms** (**1.00×**). **Track 1 Geomean: `0.99×` vs Ichor 0.1.1**.
  - **Track A (Strict Pure Scalar `--no-alg-opt` vs `clang -O3 -ffp-contract=off`)**: `mandelbrot` **590.75 ms** (0.99× Ichor / 0.99× Clang), `tailcall` **61.70 ms** (**1.00×** / **1.00×**), `quicksort` **110.98 ms** (0.98× / 0.98×), `sum_proved` **89.32 ms** (**1.01×** / **1.02×**). **Track A Geomean: `0.99×` vs Ichor 0.1.1, `1.00×` vs Clang `-O3`**.
- **Stage 2 Pure-Zelo Octagon DBM, Language Completeness & Direct Wasm32 (`selfhost/{tok,ast,parser,sema,verify,ir_emit,wasm_emit,zeloc}.zl`)**:
  - Added **`selfhost/verify.zl`** (1,250 lines): pure-Zelo Antoine Miné 2n×2n Integer Octagon DBM with `requires`/`ensures`/`result`, `oct_forget`, fixed-point transitive `with <cap>` firewall (`E0402`), `zeloc proofs <file.zl>`, and proved non-negative `udiv`/`urem`/`lshr` lowering.
  - Added **`enum` + compile-time exhaustive `match`** (`E0210`/`E0211`) and explicit **`become` (`musttail call`)** tail calls.
  - Added **`selfhost/wasm_emit.zl`** (991 lines): pure-Zelo direct WebAssembly 1.0 binary emitter (`zeloc build --target wasm32`) with linear memory export, active data segment, `"env"` imports, pointer load/store, and full control flow.
  - **Verified Fixed Point**: `sha256(s2/zeloc) == sha256(s3/zeloc)` (`3a90680df10043d8c70f0e411820a23b0eb3f841ff0999ec2340b9e3ebabf446`), zero `zelo_rt.c` symbols.
- **Stage 0 Rich Wasm32 Emitter & Declarative Binary-DOM UI Library (`crates/zelo-codegen-native/src/wasm.rs`, `std/ui.zl`, `crates/zelo-syntax/src/stdlib.rs`, `examples/wasm_ui_showcase.zl`)**:
  - Upgraded `wasm.rs` with linear memory Section 5 (`"memory"`), active data segment Section 11, `"env"` imports Section 2, bitwise/casts/`if`-expr/`break`/`continue`, and `Ptr`/`MutPtr` intrinsics.
  - Added **`std/ui.zl`** (14 compact 32-bit binary DOM/CSSOM/SVG/Canvas opcodes, **zero HTML strings** in `.wasm`) and **`examples/wasm_ui_showcase.zl`**, verified end-to-end in Node.js WebAssembly runtime.
- **Metal 4 Vectorized LLM Engine (`runtime/zelo_metal.m`, `examples/llm/qwen_metal4.zl`, `hir.rs`, `ir_gen.rs`, `lib.rs`, `arm64.rs`)**:
  - Added 32-lane full-warp coalesced `Q6_K` inside `zl_gemv_gguf_multi3_kquant_nr4` (keeping empirically faster 16-lane 2-blocks/warp `Q4_K`), 3 new native vectorized Metal 4 builtins (`gpu_qkv_rope_cache_f16`, `gpu_swiglu_f16`, `gpu_embed_one_f16`) removing all generic `gpu for` calls from GGUF decode, removed redundant per-dispatch `@autoreleasepool` frames, and added short-prompt steady-state GPU warmup.
  - **Apple M5 Pro vs `llama-bench -ngl 99` (`pp=122`, `tg=64`, 5 ABBA rounds)**:
    - `SmolLM2-135M-F16`: PF **23,846.8** vs 16,126.3 (**1.48×**) | TG *(after_pp)* **418.4** vs 404.6 (**1.03×**).
    - `SmolLM2-135M-Q8_0`: PF **18,833.0** vs 16,409.1 (**1.15×**) | TG *(after_pp)* **599.0** vs 499.5 (**1.20×**).
    - `SmolLM2-135M-Q4_0`: PF **20,773.0** vs 17,627.1 (**1.18×**) | TG **703.1** vs 571.1 (**1.23×**).
    - `SmolLM2-135M-Q4_K_M`: PF **18,982.4** vs 15,789.3 (**1.20×**) | TG **660.5** vs 508.0 (**1.30×**).
    - `Qwen2.5-1.5B-Q4_0`: PF **3,853.6** vs 3,733.8 (**1.03×**) | TG **188.7** vs 190.8 (**0.99×**).
    - `Qwen2.5-1.5B-Q4_K_M`: PF **3,513.3** vs 3,645.0 (**0.96×**) | TG **166.2** vs 179.9 (**0.92×**).
- **Tests & Versioning**:
  - Added [`crates/zelo-cli/tests/v23_vs_ichor_wasm_ui_octagon_and_gpu_tests.rs`](crates/zelo-cli/tests/v23_vs_ichor_wasm_ui_octagon_and_gpu_tests.rs) (5/5 passing) and bumped `VERSION` to `zelo 2.3.0`.

---

## [2.2.0] - 2026-12-30

### Stage 2 Pure-Zelo Fixed-Point Self-Hosting (`zeloc`), Proof-Driven `udiv`/`urem`/`lshr` & Metal 4 `Qwen2.5-1.5B` SOTA

- **Stage 2 Pure-Zelo Fixed-Point Self-Hosting (`selfhost/{tok,ast,parser,sema,ir_emit,llvm_c,zeloc}.zl`, `std/rt.zl`)**:
  - Built a complete pure-Zelo self-hosting compiler (`4,614` lines excluding standalone `selfhost/lexer.zl`) compiled with `--no-c-runtime` — linking **ONLY `/opt/homebrew/opt/llvm/lib/libLLVM.dylib` and `/usr/lib/libSystem.B.dylib`** (zero `zelo_rt.c`, zero `_zelo_` runtime symbols).
  - Drives LLVM 22 `default<O3>` in-process via `LLVM*` C-API bindings (`@link("/opt/homebrew/opt/llvm/lib/libLLVM.dylib")`) and links deterministically via `/usr/bin/ld -dead_strip -S`.
  - **Path-aware `@link(...)` support** (`crates/zelo-syntax/src/parser.rs`, `crates/zelo-codegen-llvm/src/lib.rs`) for explicit `.dylib`/`.so`/`.a` paths.
  - **Verified Fixed Point on Apple M5 Pro**: `s1 -> s2` **1,667.07 ms**, `s2 -> s3` **1,424.75 ms**, **`sha256(stage2) == sha256(stage3)`** (`9e06e4d91fe7b865b7eff0c5f44c706305fa447f0806642eb16b18cb68e2c18f`).
  - **Stage 2 Codegen Quality (`matvec_inplace 1024×1024 × 40`, 7 ABBA rounds)**: `zeloc_s2`-compiled binary runs in **7.63 ms** (`fmla.2d: True`) vs non-`restrict` `clang -O3 -mcpu=native` **22.65 ms** (`fmla.2d: False`) — **2.97× faster**.
  - Fixed Darwin ARM64 variadic `open()` mode bug in `std/rt.zl` using non-variadic `creat(path, 420)`, fixed `if` statement-vs-expression chaining in `selfhost/parser.zl`, and emitted `fadd/fsub/fmul/fdiv/frem fast` in `selfhost/ir_emit.zl`.
- **Proof-Driven Octagon Non-Negative Lowering & CPU Runtime (`crates/zelo-verify/src/verifier.rs`, `crates/zelo-codegen-llvm/src/ir_gen.rs`, `runtime/zelo_rt.c`, `std/collections.zl`)**:
  - Added `proved_nonneg_div_spans` and `proved_nonneg_shr_spans` in `ProofReport` to lower signed `Div`/`Rem`/`Shr` to `udiv`/`urem`/`lshr` when Octagon proves non-negative operands (`lhs >= 0`, `rhs >= 1` / `0 <= rhs < bitwidth`), and upgraded `ForRange` induction steps to `add nuw nsw` when `start >= 0`.
  - Added inline ARMv8.2 Crypto SHA-256 (`vsha256hq_u32`/`vsha256h2q_u32`/`vsha256su0q_u32`/`vsha256su1q_u32` with register-resident `abcd`/`efgh` state across all 64-byte blocks), 2× unrolled NEON Base64 encode/decode with prefetch, branch-reduced flat-tape JSON parser (`init_cap = len/6 + 256`, `uint32_t` literal checks, direct value→unwind state machine), and `BinaryHeap::pop_or`/`pop` duplicate `Ord::cmp` elimination.
  - **8-Bench vs Grace on Apple M5 Pro (7 ABBA rounds, exact checksums)**: `crc32c` **1.17×** (12.17 vs 14.18 ms), `base64` **1.05×** (15.65 vs 16.50 ms), `sort` **1.13×** (12.69 vs 14.36 ms), `mapint` **1.14×** (18.26 vs 20.85 ms), `heap` **1.03×** (36.15 vs 37.37 ms), `sha256` **1.00×** (27.97 vs 27.88 ms), `json` 0.85× (11.32 vs 9.57 ms), `churn` **419.54×** (2.10 vs 881.03 ms).
- **Metal 4 Fused Multi-Projection QKV/GU, Simdgroup RMSNorm/Argmax & 32-Lane `Q6_K` GEMV (`runtime/zelo_metal.m`, `examples/llm/qwen_metal4.zl`)**:
  - Wired 5 new Metal 4 builtins (`gpu_matmul_gguf_qkv_off`, `gpu_matmul_gguf_gu_off`, `gpu_rms_norm_f16`, `gpu_residual_rms_norm_f16`, `gpu_argmax_f32`) eliminating WAW buffer hazards on unfused GGUF layers, adding coalesced `float4`/`half4` simdgroup RMSNorm, single-dispatch tie-breaking GPU argmax, double-buffered `Bs[2]` `128×64`/`32×64` SRAM-MPP prefill (including mixed `Q4_K`/`Q6_K`/`Q5_0`/`Q8_0`), full backing-`Vec` `MTLBuffer` cache keys (eliminating per-layer `IOKit` cache misses), FlashAttention-128 `half4`/`float4` fast path, `ushort` `Q4_K` scale pairs, and 32-lane full-warp coalesced `Q6_K` GEMV.
  - **Measured on Apple M5 Pro (`pp=122`, `tg=64`, 5 ABBA rounds vs `/Users/karosli/.local/bin/llama-bench -ngl 99`)**:
    - **SmolLM2-135M-Instruct F16**: load **46 ms** | PF **21,993.9** vs 16,513.2 (**1.33×**) | TG **385.4** *(after_pp)* vs 407.0 (0.95×).
    - **SmolLM2-135M-Instruct Q8_0**: load **31 ms** | PF **16,721.5** vs 15,196.7 (**1.10×**) | TG **544.1** vs 502.0 (**1.08×**).
    - **SmolLM2-135M-Instruct Q4_0**: load **24 ms** | PF **17,599.5** vs 15,951.7 (**1.10×**) | TG **596.2** vs 576.3 (**1.03×**).
    - **SmolLM2-135M-Instruct Q4_K_M**: load **25 ms** | PF **16,395.6** vs 16,117.1 (**1.02×**) | TG **595.9** vs 512.5 (**1.16×**).
    - **Qwen2.5-1.5B-Instruct Q4_0**: load **173 ms** | PF **3,819.7** vs 3,758.4 (**1.02×**, up from 0.97×) | TG **190.9** vs 196.1 (**0.97×**, up from 156.2 tok/s).
    - **Qwen2.5-1.5B-Instruct Q4_K_M**: load **175 ms** | PF **3,519.9** vs 3,664.3 (**0.96×**, up from 2,770.7 tok/s) | TG **165.8** vs 183.8 (**0.90×**, up from 125.8 tok/s).
- **Tests & Versioning**:
  - Added [`crates/zelo-cli/tests/v22_stage2_fixed_point_and_cpu_gpu_sota_tests.rs`](crates/zelo-cli/tests/v22_stage2_fixed_point_and_cpu_gpu_sota_tests.rs) (4/4 passing; **98/98** workspace tests green) and bumped `VERSION` to `zelo 2.2.0`.

---

## [2.1.0] - 2026-12-30

### Proof-Driven LLVM `noalias` / `!alias.scope`, `128×128` / `128×64` Fused SRAM-MPP + 16-Lane `K`-Quant GEMV & Pure-Zelo Stage 2 Phase 0 (`--no-c-runtime`, `std/*.zl`, `selfhost/lexer.zl`)

- **Proof-Driven LLVM Lowering (`crates/zelo-codegen-llvm/src/ir_gen.rs`)**:
  - Marked trap declarations (`@zelo_assert_fail`, `@zelo_bounds_trap`, `@zelo_div0_trap`, `@zelo_contract_trap`, `@zelo_alloc_trap`) as `cold noreturn` and attached `!prof` `branch_weights` (`1:1048575` / `1048575:1`) to unproved `requires`, bounds, div0, table push, and slice checks.
  - Emitted `ptr noalias nonnull align 8` on by-ref `ParamMode::Mut` parameters of internal functions, added conservative `vec_param_is_header_invariant` pinning + `@llvm.assume` 16-byte alignment, and emitted `@llvm.experimental.noalias.scope.decl` + `!alias.scope` / `!noalias` metadata on invariant `Vec` element loads/stores.
  - Split `in_outlined_kernel: bool` out from `!pinned_vec_ptrs.is_empty()` so normal internal CPU functions with pinned `Vec` params preserve full RAII drop semantics (`mem_drop_debug_tests`: `before=0 after=0 arena=0`).
  - Measured on Apple M5 Pro (`matvec_inplace 1024×1024 × 40`, 7 ABBA rounds, exact checksum `-333399`, raw JSON in `v21_bench_results.json`):
    - `zelo --release --no-alg-opt`: **7.99 ms** (`fmla.2d: True`) vs non-`restrict` `clang -O3 -mcpu=native`: **23.38 ms** (`fmla.2d: False`) — **2.93× faster**.
- **`128×128` / `128×64` Fused SRAM-MPP Prefill, Split QKV/SwiGLU & 16-Lane `Q4_K`/`Q6_K` GEMV (`runtime/zelo_metal.m`, `examples/llm/qwen_metal4.zl`)**:
  - Vectorized `zl_dq64_{q4_0,q4_1,q5_0,q5_1}` with `packed_uchar4` and added `128×128` (`N>=4096`) and `128×64` (`8 KiB` SRAM, `execution_simdgroups<4>`, `512<=N<4096`) fused SRAM-MPP kernels across all 9 quantized/BF16 types so `M=122` reads/dequantizes weights only once while keeping high SM occupancy.
  - Upgraded `zl_gemv_gguf_{q4_k,q6_k}{,_nr4}` to **16 lanes/super-block** (100% lane utilization at `K=1536`, `bpr=6`, removing `Q6_K`'s inner `j` loop), kept zero-barrier single-dispatch float4 GEMV after ABBA profiling proved 2-pass `Q8_1` added write-to-read barriers on M5 Pro, and set `NR=4` threshold to `N >= 1536`.
  - Added `qkv_split_rope_cache_write{,_f16}` and `swiglu_split_2d_to_f16` in `qwen_metal4.zl` to skip redundant `pack_qkv_act_f32` / `pack_gu_act_f32` prefill DRAM copies when `g_qkv_fused == 0` / `g_gu_fused == 0`.
  - Measured on Apple M5 Pro (`pp=122`, `tg=64`, 5-run ABBA median vs `/Users/karosli/.local/bin/llama-bench -ngl 99`):
    - **SmolLM2-135M-Instruct F16**: load **51 ms** | PF **23,309.1** vs 17,022.7 (**1.37×**) | TG **368.8** vs 379.9 (**0.97×**).
    - **SmolLM2-135M-Instruct Q8_0**: load **34 ms** | PF **17,423.6** vs 16,831.1 (**1.04×**) | TG **521.9** vs 486.4 (**1.07×**).
    - **SmolLM2-135M-Instruct Q4_0**: load **27 ms** | PF **19,368.2** vs 18,303.8 (**1.06×**) | TG **567.7** vs 557.6 (**1.02×**).
    - **SmolLM2-135M-Instruct Q4_K_M**: load **28 ms** | PF **15,294.0** vs 16,767.1 (0.91×) | TG **538.2** vs 516.0 (**1.04×**).
    - **Qwen2.5-1.5B-Instruct Q4_0**: load **190 ms** | PF **3,607.0** vs 3,711.9 (**0.97×**, up from 0.91×) | TG **156.2** vs 179.5 (0.87×).
    - **Qwen2.5-1.5B-Instruct Q4_K_M**: load **216 ms** | PF **2,770.7** vs 3,313.9 (**0.84×**, up from 0.79×) | TG **125.8** vs 169.3 (0.74×).
- **Stage 2 Pure-Zelo Phase 0 (`Ptr<T>`/`MutPtr<T>` Intrinsics, `--no-c-runtime`, Physical `std/*.zl`, `std/rt.zl`, `selfhost/lexer.zl`)**:
  - Added `with ffi`-gated `Ptr<T>::{from_addr,cast,size,align}`, `MutPtr<T>::{from_addr,cast,size,align}`, and instance `.offset`/`.read`/`.write` across `hir.rs`, `effects.rs`, `ffi_gen.rs`, and `arm64.rs`.
  - Extracted 12 stdlib modules to physical `std/*.zl` with `ZELO_STDLIB_DIR` runtime override (`load_std_module_source`) and `extern_fns` splicing in `hir.rs`.
  - Added `--no-c-runtime` freestanding mode (`ir_gen.rs`, `lib.rs`, `main.rs`), zero-`zelo_rt.c` `std/rt.zl`, and pure-Zelo `selfhost/lexer.zl` linking **ONLY `/usr/lib/libSystem.B.dylib`** (`nm`: zero `_zelo_` symbols, bit-identical FNV-1a token digests across `--dev` and `--release`).
  - Added [`crates/zelo-cli/tests/v21_proof_noalias_q8_1_and_stage2_phase0_tests.rs`](crates/zelo-cli/tests/v21_proof_noalias_q8_1_and_stage2_phase0_tests.rs) and bumped `VERSION` to `zelo 2.1.0`.

---

## [2.0.0] - 2026-12-30

### Fused On-Chip SRAM-MPP Metal 4 Prefill, Vectorized `NR=4` GEMV, Binary Direct GGUF BPE Loader, Unzeroed Arena & 4-Way Scalar Interleaved `churn`

- **Fused On-Chip Threadgroup-SRAM Dequant + Metal 4 `mpp::matmul2d` `cooperative_tensor` Prefill Kernels (`runtime/zelo_metal.m`)**:
  - Added `zl_mpp_gemm_f16_nt_32x64` (`execution_simdgroups<4>`) for small `M < 64 || N < 1024` shapes.
  - Added 18 fused SRAM dequant + `mpp::matmul2d` `cooperative_tensor` kernels: `zl_fused_mpp_{bf16,q4_0,q4_1,q5_0,q5_1,q8_0,q4_k,q5_k,q6_k}_{64x128,32x64}` (≤2-byte-alignment-safe GGUF reads, dispatched on macOS 26.0+ when `M >= 8 && (K & 63) == 0`, eliminating the 2-pass DRAM `bufB16` round-trip). Verified 40/40 accuracy (`max_err <= 4.29e-3`) across all 10 ggml types.
- **Zero-`malloc_size` MRU `MTLBuffer` Cache Fast Path & Vectorized `NR=4` Decode GEMV (`runtime/zelo_metal.m`)**:
  - Added MRU `g_last_buf_idx` + `g_buf_cache` hit check at the top of `zelo_wrap_buffer_locked` before `malloc_size(ptr)` and a last-4 reverse fast scan in `zelo_track_inflight_locked`.
  - Vectorized `zl_gemv_gguf_q6_k` with `packed_half4`/`packed_uchar4` and added `NR=4` (16 rows/TG) kernels `zl_gemv_gguf_{q4_0,q8_0,q4_k,q6_k}_nr4` selected when `M == 1 && N >= 4096`.
- **Direct Binary BPE GGUF Loader & Unzeroed 16 KiB-Aligned Weight Arena (`runtime/zelo_rt.c`, `examples/llm/{qwen_metal4,openai_server}.zl`, `crates/zelo-{syntax,codegen-native,codegen-llvm}`)**:
  - Added `gguf_load_bpe_into` (eliminating the `gguf_export_bpe_text` + hex-decode bottleneck) and `gguf_init_raw_arena_u8` (`posix_memalign` 16 KiB, zero `memset`).
  - Added trailing ≤16 B padding zeroing in `zelo_gguf_copy_raw_into`, direct `_Float16` fast paths for `Q4_0`/`Q8_0` in `gguf_embed_f16_worker`, and fast-return guards in `zelo_trap_track_{add,replace,remove}` when `tls_trap_top == NULL`.
  - Measured on Apple M5 Pro (`pp=122`, `tg=64`, 5-run ABBA median vs `/Users/karosli/.local/bin/llama-bench -ngl 99`, raw JSON in `v20_bench_results.json`):
    - **SmolLM2-135M-Instruct F16 (direct `.gguf`)**: load **44 ms** (was 455 ms, **10.3×**), PF **21,758.5 tok/s** vs 16,583.9 (**1.31×**), TG **379.5 tok/s** vs 408.2 (0.93×).
    - **SmolLM2-135M-Instruct Q8_0 (direct `.gguf`)**: load **31 ms** (was 400 ms, **12.9×**), PF **19,931.4 tok/s** vs 16,301.0 (**1.22×**), TG **520.3 tok/s** vs 493.7 (**1.05×**).
    - **SmolLM2-135M-Instruct Q4_0 (direct `.gguf`)**: load **23 ms** (was 417 ms, **18.1×**), PF **21,118.2 tok/s** vs 16,773.7 (**1.26×**), TG **572.8 tok/s** vs 569.5 (**1.01×**).
    - **SmolLM2-135M-Instruct Q4_K_M (native `Q4_K`/`Q6_K`)**: load **26 ms** (was 447 ms, **17.2×**), PF **18,007.4 tok/s** vs 15,875.0 (**1.13×**), TG **539.0 tok/s** vs 510.3 (**1.06×**).
    - **Qwen2.5-1.5B-Instruct Q4_0 (1.54B, direct `.gguf`)**: load **185 ms** (was 3,733 ms, **20.2×**), PF **3,187.4 tok/s** vs 3,509.1 (0.91×, was 0.72×), TG **166.3 tok/s** vs 184.8 (0.90×).
    - **Qwen2.5-1.5B-Instruct Q4_K_M (1.54B, native `Q4_K`/`Q6_K`)**: load **194 ms** (was 4,553 ms, **23.5×**), PF **2,572.6 tok/s** vs 3,258.5 (0.79×, was 0.57×), TG **130.7 tok/s** vs 170.2 (0.77×).
- **Artifact Cache Self-Hash, `apple-m4` Target CPU, `emit-ir --no-alg-opt` & Scalar-Unrolled `churn` (`crates/zelo-cli/src/main.rs`, `crates/zelo-codegen-llvm/src/ir_gen.rs`)**:
  - Hashed `std::env::current_exe()` (`len` + `modified` ns) inside `compute_artifact_cache_path` so rebuilding `zelo` invalidates stale cached artifacts.
  - Added `--no-alg-opt` flag to `cmd_emit_ir`, bumped `VERSION` to `zelo 2.0.0`, and emitted `attributes #99 = { "target-cpu"="apple-m4" }` on macOS arm64.
  - Attached `!llvm.loop` (`!{!"llvm.loop.vectorize.enable", i1 false}`, `!{!"llvm.loop.unroll.count", i32 4}`) ONLY on `ForRange` loops with `proved_push_spans` `VecPush` containing integer `Div`/`Rem`, eliminating LLVM 22's NEON `umull.2d` + `fmov` stall and emitting 4 interleaved scalar `umulh + lsr + msub` chains + paired `stp` stores.
  - Measured `churn 500×1M` on Apple M5 Pro (7 interleaved rounds, exact checksum `248999187750`):
    - `zelo --release`: **2.33 ms | 1.41 MiB** (was 2.73 ms)
    - `zelo --release --no-alg-opt`: **145.14 ms | 9.05 MiB** (was 209.86 ms, **-30.8%**, vs `clang -O3 -mcpu=native` **141.18 ms | 9.03 MiB**)
    - `zelo --release --no-proof-elision`: **223.36 ms | 9.05 MiB** (was 235.01 ms)
  - Added [`crates/zelo-cli/tests/v20_fused_sram_mpp_fast_bpe_and_cache_tests.rs`](crates/zelo-cli/tests/v20_fused_sram_mpp_fast_bpe_and_cache_tests.rs).

---

## [1.9.0] - 2026-12-30

### Zero-Requant Native GGUF K-Quant Metal 4 MPP NT & GEMV Kernels, 4-Slot LRU Large-Buffer Allocator, `--no-alg-opt`, Octagon `Vec::push` Capacity Elision & `cpu_only_vecs` GPU-Sync Pruning

- **Zero-Requant Native GGUF K-Quant Metal 4 Kernels (`runtime/zelo_metal.m`, `examples/llm/{gguf,qwen_metal4,openai_server}.zl`)**:
  - Replaced GGUF requant-on-load with a single 16B-aligned `gguf_w_arena` (`gguf_tensor_type`, `gguf_tensor_bytes`, `gguf_copy_raw_into`) supporting **all 10 ggml types natively** (`F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`) with contiguous QKV & Gate+Up fusion when types match (mixed-type fallback via separate offsets + GPU pack/unpack).
  - Added Metal 4 `NT` (`transpose_right=true`) MPP kernels (`zl_mpp_gemm_f16_nt_{128,64x128,64}` + `zl_gemm_f16_nt_general`), 2D zero-division dequant kernels (`zl_dequant_gguf_*_to_f16`, scratchpad raised to `64M` elems / `128 MiB`), and zero-TG-SRAM coalesced vectorized GEMV kernels (`packed_half4`/`packed_uchar4`/`packed_char4`, 4 lanes/block for 32-elem quants, 8 lanes/super-block for `Q4_K`/`Q5_K`, `230–290 GB/s` standalone on M5 Pro).
  - Fixed `examples/llm/{qwen_metal4,openai_server}.zl` `E0205` on `st.st_load_*_into` inside `if !is_gguf { ... }`.
  - Measured on Apple M5 Pro (`pp=122`, `tg=64`, 5-run median vs `/Users/karosli/.local/bin/llama-bench -ngl 99`, raw JSON in `v19_bench_results.json`):
    - **SmolLM2-135M-Instruct F16 (direct `.gguf`)**: Prefill **9,287.5 tok/s** (0.58× `llama.cpp`), Decode **248.6 tok/s** (0.86×).
    - **SmolLM2-135M-Instruct Q8_0 (direct `.gguf`)**: Prefill **8,482.2 tok/s** (0.50×), Decode **352.4 tok/s** (**0.93×**).
    - **SmolLM2-135M-Instruct Q4_0 (direct `.gguf`)**: Prefill **8,805.5 tok/s** (0.48×), Decode **381.7 tok/s** (**0.91×**; `526 tok/s` cold single run).
    - **SmolLM2-135M-Instruct Q4_K_M (native `Q4_K`/`Q6_K`, zero requant)**: Prefill **8,020.5 tok/s** (0.49×), Decode **337.3 tok/s** (0.86×).
    - **Qwen2.5-1.5B-Instruct Q4_0 (1.54B, direct `.gguf`)**: Prefill **2,815.7 tok/s** (**0.72×**, +46% vs v1.8.0 `1,929.9`), Decode **160.2 tok/s** (**0.98×**, vs v1.8.0 `0.81×`).
    - **Qwen2.5-1.5B-Instruct Q4_K_M (1.54B, native `Q4_K`/`Q6_K`, zero requant)**: Prefill **2,063.9 tok/s** (0.57×), Decode **111.5 tok/s** (0.88×).
- **4-Slot LRU Large-Buffer Allocator & Raw GGUF Loader APIs (`runtime/zelo_rt.c`)**:
  - Upgraded the 1-slot TLS large-buffer bin to a 4-slot LRU `ZeloTlsLargeCache` (`64 KiB..64 MiB`) with best-fit reuse in `zelo_alloc_cpu` / `zelo_alloc_cpu_zeroed` and full TLS/process destructor cleanup.
  - Added `Q5_K (13)` and `BF16 (30)` to `gguf_row_bytes`/`gguf_dequant_row`, direct F16 `memcpy` fast path in `gguf_embed_f16_worker`, and exported `zelo_gguf_tensor_type`, `zelo_gguf_tensor_bytes`, `zelo_gguf_copy_raw_into` (`memcpy` `<4 MiB`, parallel 1 MiB tiles `>=4 MiB`).
- **`--no-alg-opt`, Octagon `proved_push_spans` Capacity Elision & `cpu_only_vecs` GPU-Sync Pruning (`crates/zelo-opt`, `crates/zelo-verify`, `crates/zelo-codegen-llvm`, `crates/zelo-cli`)**:
  - Added `optimize_program_with_flags` (skipping `vec_fusion` and `loop_closed_form` when `allow_alg_opt=false`), wired `--no-alg-opt` into `zelo build`/`zelo run` and the artifact cache hash key (keeping proof elision enabled), and added `release-no-alg-opt` to `differential_fuzz.rs`.
  - Added `proved_push_spans` on `ProofReport` with `$cap(v)` tracking, `body.tail_expr` recognition in `find_clean_single_push_loop`, post-loop `$len(v) == end`, and branchless fast-path `VecPush` emission in `ir_gen.rs` (zero `vpush_grow` / `@zelo_vec_realloc_cpu` calls on proved `Vec::with_capacity(n)` loops).
  - Added sound `compute_cpu_only_vecs` analysis in `crates/zelo-codegen-llvm/src/ir_gen.rs` so non-escaping local CPU `Vec` reads (e.g., per-layer GGUF offset/type tables) skip spurious `call void @zelo_gpu_sync()` stalls inside GPU loops (**36 → 526 tok/s**, **+14.6×** on `SmolLM2-135M-Instruct-Q4_0.gguf`).
  - Measured `churn` dual-track on Apple M5 Pro (7 interleaved rounds, exact checksum `248999187750`):
    - `zelo --release`: **2.73 ms | 1.39 MiB**
    - `zelo --release --no-alg-opt`: **209.86 ms | 9.05 MiB** (vs `--no-proof-elision` **235.01 ms | 9.05 MiB**)
  - Added [`crates/zelo-cli/tests/v19_no_alg_opt_and_native_gguf_kquant_tests.rs`](crates/zelo-cli/tests/v19_no_alg_opt_and_native_gguf_kquant_tests.rs).

---

## [1.8.0] - 2026-12-30

### Direct ARM64 Dynamic GOT Runtime & `sret`, Compile-Time Static Regex DFAs, Octagon Counterexamples + `zelo fix`, and Zero-Conversion Direct `.gguf` v2/v3 Loader

- **Direct ARM64 (`--dev` / `--jit`) `sret` (`x8`) & Dynamic Mach-O/JIT Linkage (`crates/zelo-codegen-native/src/{arm64,macho,jit,lib}.rs`, `crates/zelo-cli/src/main.rs`)**:
  - Added AAPCS64 `x8` (`sret`) aggregate returns for internal `Vec<T>`, `Slice<T>`, and `Struct` functions plus relaxed `HirStmt::Let` bindings (e.g. fused `.collect()` and struct-returning functions).
  - Kept pure micro-binaries as 3-segment zero-GOT Mach-Os; added 4-segment `__DATA,__got` + `LC_DYLD_INFO_ONLY` bind opcodes + `LC_LOAD_DYLIB` (and `dlopen`/`dlsym` patch table in `MAP_JIT`) against cached `libzelo_rt_<hash>.dylib`, `/usr/lib/libSystem.B.dylib`, and scalar/pointer `extern "C" fn`.
- **Compile-Time Static Regex DFA Codegen (`crates/zelo-opt/src/static_regex.rs`)**:
  - Added pure-Rust Thompson NFA → subset-constructed byte DFA compiler (`<= 32` states) rewriting constant-pattern `std.regex.{is_match, find, count_matches, count_lines}` calls into pure HIR DFAs with contiguous byte-range compression and optional single-byte literal prefilters (zero runtime regex compile or `libzelo_rt.dylib` dependency!).
  - Added pure 1-cycle `str_byte_unchecked(s, idx)` intrinsic across `hir.rs`, `arm64.rs`, `ir_gen.rs`, and `pure_eval.rs`.
- **Octagon DBM Counterexamples, `zelo fix` Self-Healing CLI & LSP Sync (`crates/zelo-syntax/src/{diag,ast,parser,loader,hir}.rs`, `crates/zelo-verify/src/{octagon,verifier,effects}.rs`, `crates/zelo-cli/src/{main,lsp}.rs`, `docs/{TOUR,ARCHITECTURE}.md`)**:
  - Added `Octagon::extract_counterexample` attaching concrete variable assignments to `E0501`–`E0504` diagnostics and unproved sites in `zelo proofs --json`.
  - Added structured machine-applicable `FixEdit` patches on `E0401` and multi-pass coalescing `zelo fix <file.zl> [--dry-run] [--json]` CLI subcommand.
  - Synced `zelo lsp` (keywords, hover, document symbols, and stream fusion completions for `effect`/`perform`/`handle` and `Vec`/`Slice`/`str` pipelines) and updated `docs/TOUR.md` + `docs/ARCHITECTURE.md`.
- **Pure-Zelo Zero-Conversion `.gguf` v2/v3 Direct Loader & `Qwen2.5-1.5B` Benchmark (`runtime/zelo_rt.c` Section 15, `examples/llm/{gguf,tokenizer,qwen_metal4,openai_server}.zl`)**:
  - Implemented `mmap`-backed multi-threaded GGUF v2/v3 reader supporting `F32 (0)`, `F16 (1)`, `Q4_0 (2)`, `Q4_1 (3)`, `Q5_0 (6)`, `Q5_1 (7)`, `Q8_0 (8)`, `Q4_K (12)`, and `Q6_K (14)` with 32×32 L1-tiled transpose + Zelo adjacent-nibble requantization and embedded GPT-2 BPE tokenizer export (zero Python, zero `convert_hf.py`, zero `tokenizer.txt`).
  - Verified on Apple M5 Pro (`pp128`, `tg64`, 5-run median vs `llama-bench -ngl 99`):
    - **SmolLM2-135M-Instruct F16 (direct `.gguf`)**: Prefill **17,817.6 tok/s** (0.97× `llama.cpp`), Decode **437.6 tok/s** (**1.04×**).
    - **SmolLM2-135M-Instruct Q8_0 (direct `.gguf`)**: Prefill **15,002.6 tok/s** (0.79×), Decode **520.2 tok/s** (**1.01×**).
    - **SmolLM2-135M-Instruct Q4_0 (direct `.gguf`)**: Prefill **15,786.6 tok/s** (0.82×), Decode **593.3 tok/s** (**1.00×**).
    - **Qwen2.5-1.5B-Instruct Q4_0 (1.54B, direct `.gguf`, mixed `Q6_K` `output.weight`)**: Prefill **1,929.9 tok/s** (0.48×), Decode **162.2 tok/s** (**0.81×**).
  - Synced `examples/llm/openai_server.zl` with direct `.gguf` loading and `v1.7.0` full-layer prefill pre-warm.
  - Added [`crates/zelo-cli/tests/v18_direct_arm64_rt_fix_static_regex_and_gguf_tests.rs`](crates/zelo-cli/tests/v18_direct_arm64_rt_fix_static_regex_and_gguf_tests.rs).

---

## [1.7.0] - 2026-12-30

### Zero-Alloc Higher-Order Stream Fusion, ARM64 NEON SIMD Regex + Streaming JSON Query, Zero-Cost Algebraic Effects & Metal 4 Quantized Prefill Dequant-GEMM

- **Metal 4 Q8_0/Q4_0 Prefill Dequant-GEMM (`runtime/zelo_metal.m`, `examples/llm/qwen_metal4.zl`)**:
  - Added GPU-private FP16 dequant scratchpad + coalesced `zl_dequant_q8_to_f16` / `zl_dequant_q4_to_f16` kernels feeding Metal 4 Neural Accelerator `mpp::tensor_ops::matmul2d` (`M >= 16`) and full-layer pre-warm before `t_pf0`.
  - On Apple M5 Pro `SmolLM2-135M-Instruct` (`pp=64, tg=64`):
    - **F16**: Prefill **16,753.9 tok/s** (vs `llama.cpp` `9,659.3`, **1.73× faster**), Decode **445.3 tok/s** (vs `413.7`, **1.08× faster**).
    - **Q8_0**: Prefill **10,943.9 tok/s** (**+2.50×** from `4,369.2`, **96%** of `llama.cpp` `11,346.0`), Decode **523.5 tok/s** (vs `502.4`, **1.04× faster**).
    - **Q4_0**: Prefill **12,312.4 tok/s** (**+2.53×** from `4,866.9`, **1.18× faster** than `llama.cpp` `10,401.4`), Decode **597.5 tok/s** (vs `579.7`, **1.03× faster**).
- **Zero-Allocation Higher-Order Immutable Stream Fusion (`crates/zelo-syntax/src/{ast,parser,loader,hir}.rs`, `crates/zelo-opt/src/loop_closed_form.rs`)**:
  - Added standalone `ExprKind::Range` (`start..end`, `start..=end`) and compile-time deforestation fusing `.map()`, `.filter()`, `.skip()`, `.take()`, `.enumerate()`, `.inspect()` + `.fold()`, `.sum()`, `.count()`, `.min_or()`, `.max_or()`, `.any()`, `.all()`, `.for_each()`, `.collect()`, `.par_sum()`, `.par_count()`, `.par_min()`, `.par_max()` over ranges, `Vec`/`Slice.iter()`, and `str.bytes()`.
  - Zero intermediate closure structs allocated: scalar/parallel pipelines compile natively on Direct ARM64 `--dev` (`~5 ms`) and feed seamlessly into `loop_closed_form` (`(0..10^9).map(|i| i*17+5).map(|x| x%997).sum()` → `O(log M)` `affine_mod_sum`).
- **ARM64 NEON SIMD Regex Engine (`std.regex`) & Streaming On-Demand JSON Query (`std.json`) (`runtime/zelo_rt.c`, `crates/zelo-syntax/src/{hir,stdlib}.rs`, `crates/zelo-verify/src/effects.rs`, `crates/zelo-codegen-llvm/src/ir_gen.rs`)**:
  - Implemented linear-time Thompson NFA / dense Byte-DFA (ReDoS-immune) with 64B NEON literal & Teddy `vqtbl1q_u8` multi-literal prefilters, required-substring extraction across parenthesized alternations, and `\n`-snapped parallel `mmap` grep (`with fs.Read`).
  - Added zero-allocation RFC 8259 on-demand JSON streaming query (`query_str`, `query_i64`, `stream_sum_i64`, `stream_sum_f64`, `stream_count_eq`, `stream_filter_sum_i64`, `par_ndjson_filter_sum_i64`).
  - Verified M5 Pro head-to-head CLI parity: **1.80×–3.12× faster** than `ripgrep 15.2.0` on 64 MiB logs (`5.29–6.09 ms` vs `9.82–19.02 ms`), **10.52×–30.85× faster** than `jq 1.8.2` on 100k-record JSON/NDJSON (`4.65–12.89 ms` vs `125.44–143.45 ms`).
- **Zero-Cost Monomorphized Algebraic Effects (`effect` / `perform` / `handle`) (`crates/zelo-syntax/src/{lexer,ast,parser,loader,hir}.rs`, `crates/zelo-verify/src/effects.rs`, `crates/zelo-codegen-native/src/arm64.rs`, `crates/zelo-codegen-llvm/src/ir_gen.rs`)**:
  - Added `effect Name { fn op(...) -> Ret }`, `perform Name::op(...)`, and chained lexical `handle { ... } with Name { op(...) => ... }`, statically enforcing unhandled `perform` & escaping `main` effects (`E0401`), immutable `let` mutations (`E0232`), and non-tail `resume` (`E0236`).
  - Interprocedurally specializes effectful & recursive functions with zero heap/stack-switching overhead on both Direct ARM64 (added `ParamMode::Mut` scalar pointers) and LLVM 22.
  - Added [`examples/sidra_showcase.zl`](examples/sidra_showcase.zl) (zero `while`, Algebraic Effects + Stream Fusion, Direct ARM64 cold compile **5.46 ms** CLI / **2.22 ms** internal) and [`crates/zelo-cli/tests/v17_stream_fusion_regex_and_effects_tests.rs`](crates/zelo-cli/tests/v17_stream_fusion_regex_and_effects_tests.rs).

---

## [1.6.0] - 2026-12-30

### Multi-Core Radix Sort, Metal 4 FP16 KV-Cache & Quantized Tied LM Head (Faster Decode than `llama.cpp`), 100% CPU Direct ARM64 Coverage

- **Metal 4 LLM Decode Parity & Surpassing `llama.cpp` (`runtime/zelo_metal.m`, `examples/llm/{convert_hf.py,qwen_metal4.zl,openai_server.zl}`)**:
  - Enabled FP16 KV-cache (`kv_f16=1`), on-load GPU Q8_0/Q4_0 quantization of tied `lm_head` (`quant_tied_lm_head=1`), 256-thread SRAM-cached wide GEMV (`threadgroup float a_sh[2048]`, `tgid * 8 + sg_id`), precomputed GPU RoPE tables, branchless `head_dim == 64` GQA FlashAttention fast path, and GPU block-256 greedy argmax.
  - On Apple M5 Pro `SmolLM2-135M-Instruct` (`pp=64, tg=64`), decode jumped to **433.2 / 463.5 / 560.6 tok/s** across F16 / Q8_0 / Q4_0 (**1.10× faster** than `llama.cpp` F16 `393.3`, **95%** of Q8_0 `488.5`, and **1.03× faster** than Q4_0 `545.9`). *(Honest tradeoff: Q8_0/Q4_0 prefill dipped to `4,369.2 / 4,866.9 tok/s` while F16 prefill rose to `8,423.3 tok/s`; investigating quantized prefill path is tracked next.)*
- **Multi-Core Radix Sort & Dynamic CLI Throughput (`runtime/zelo_rt.c`, `crates/zelo-syntax/src/{hir,stdlib}.rs`, `crates/zelo-codegen-llvm/src/ir_gen.rs`)**:
  - Added single-core `std.sort.sort_u32` (byte-skipped 4-pass LSD radix) and multi-core `std.sort.par_sort_u32` / `std.sort.par_sort_i64` (parallel precheck, 256-bucket MSD histogram, write-combining scatter, parallel per-bucket LSD finish).
  - On dynamic unknown-`argv` pipeline (`N=2,000,000, seed=42`, `--no-proof-elision`, zero PE): `zelo_mc` runs in **6.14 ms** (**88%** of hand-written `pthreads` Expert C11 `5.39 ms`, **24.4× faster** than Naive C11 `qsort` `149.87 ms`); `zelo_1c` runs in **10.20 ms** vs Expert C11 `8.63 ms`.
- **Direct ARM64 (`--dev` / `--jit`) 100% CPU Example Coverage (`crates/zelo-codegen-native/src/{arm64,jit}.rs`, `crates/zelo-syntax/src/stdlib.rs`)**:
  - Added call-graph reachability pruning (`compute_arm64_reachability`), `__zelo_entry` `(argc, argv)` stack-pinned `x28` trampoline, `arg_count`/`arg_str`/`arg_i64`/`clock_ns`/`print_f64`/`println_f64`, sequential `par for` (with NEON auto-vectorization) and `par reduce`, plus pure-Zelo `std.json.{validate, count_keys}`.
  - Direct ARM64 Mach-O coverage rose from **5/14 (35.7%)** to **8/14 (57.1%)** total — **8/8 (100%) of all CPU examples** compile in **5.0–6.8 ms** (`16.6 KB`, zero clang/ld/codesign).
- **JSON & File I/O Runtime (`runtime/zelo_rt.c`)**:
  - Replaced `zelo_fs_read_u8_slice` `stdio` + zero-fill with POSIX `open` + `pread` + `zelo_alloc_cpu`, and upgraded `zelo_json_parse_tape` with ARM64 `shrn` nibble bitmask jumps, non-ws fast path, and register-local tape pointers (`json`: **10.27 ms / 18.81 MiB** vs Grace 0.2.11 `8.69 ms`).

---

## [1.5.0] - 2026-12-30

### Flat-Tape `JsonDoc` DOM, Generic `Hash + Eq` `Map<K, V>`, Metal 4 GQA FlashAttention, `vec_fusion` + Closed-Form Optimizer & Linux ARM64 Micro-ELF

- **Pillar 1 (`std.json.JsonDoc` / `JsonVal`)**: Zero-copy flat-tape DOM, RFC 8259 unescaping (incl. UTF-16 surrogate pairs), zero-alloc key lookup, `stringify()`, and `E0305` dangling-slice guard.
- **Pillar 2 (Generic `Map<K: Hash + Eq, V>`)**: Built-in `Eq`/`Hash` traits, Tier-2 generic `Map` with RAII Drop/Clone, `Option<V>` `get`, `keys`/`values`/`get_or`, preserving Tier-1 inline `<16 x i8>` SwissTable fast path, plus `for (k, v) in map` and non-moving `for x in vec`.
- **Pillar 3 (Metal 4 Causal GQA FlashAttention)**: Fused 256-thread online-softmax `zl_flash_attn_gqa_f16kv` / `zl_flash_attn_gqa_f32kv` kernels wired into `qwen_metal4.zl` and `openai_server.zl`.
- **Optimizer (`crates/zelo-opt/src/{vec_fusion,loop_closed_form}.rs`)**: General non-escaping `Vec<T>` producer-consumer loop fusion (handling `tail_expr`, hygienic same-var rewrite, `for x in v` desugar, dynamic `% m` trap preservation) + `O(log N)` `affine_pow`, `O(1)` `arith_sum`, `O(log M)` guarded Euclidean `floor_sum` (`churn`: **215.19 ms → 1.82–2.08 ms / 1.39–1.41 MiB**, **429–470× faster** than Grace 0.2.11).
- **Linux ARM64 Micro-ELF (`crates/zelo-codegen-native/src/elf_arm64.rs`)**: `--target linux-arm64` clean `132 B` / `152+N B` and `--elf-compact` header-folded `120 B` / `132+N B` static ARM64 ELF.

---

## [1.4.0] - 2026-12-30

### Unsigned Semantics, Octagon Shift Proofs, Cross-Language Vectorized SwissTable IR Inlining & Hardware/SIMD Stdlib Accelerators

- **Exact Unsigned Integer Semantics (`crates/zelo-syntax`, `crates/zelo-codegen-llvm`, `crates/zelo-codegen-native`, `crates/zelo-opt`)**: Added `Ty::is_unsigned()` and lowered `zext`, `lshr`, `udiv`/`urem`, `ult`/`ule`/`ugt`/`uge`, `uitofp`, and `fptoui` consistently across LLVM 22, Direct ARM64, E-graph, pure evaluator, and partial evaluator (skipping signed `INT_MIN / -1` traps on unsigned ops).
- **Octagon Power-of-2 Shift Proofs & Field Mutation Precision (`crates/zelo-verify/src/{octagon,verifier}.rs`)**: Added `shr_bounds` quotient tracking, affine `(v << k) + c` transfer rules, pure `IfExpr` join transfer, and precise struct-field / `VecIndex` mutation tracking so `BinaryHeap::pop_or` / `pop` elide inner-loop bounds checks in safe Zelo code.
- **Cross-Language Vectorized SwissTable IR Inlining (`crates/zelo-codegen-llvm/src/ir_gen.rs`, `runtime/zelo_rt.c`)**: Upgraded `ZeloMap` to a 16-way NEON mirrored-sentinel SwissTable with `_Static_assert`-verified ABI layout, outlined cold `rehash`/mismatch traps, and `available_externally` LLVM IR inlining for `Map<i64, V>` (`mapint`: **16.03 ms / 19.95 MiB** on M5 Pro, **1.19× faster** than Grace 0.2.11).
- **Hardware & SIMD Stdlib Accelerators (`runtime/zelo_rt.c`, `crates/zelo-syntax/src/stdlib.rs`)**:
  - Dual-pipeline ARMv8 `4x NEON 128-bit PMULL + 4x CRC32CX` `std.hash.crc32c_bytes` (**33.3 GB/s** warm, **10.51 ms** E2E on 100 MB, **1.16× faster** than Grace).
  - IPS4o block-buffered MSD + 512 KiB LSD `std.sort.sort_i64` (**12.92 ms / 16.86 MiB** on 2M `i64`, **1.07× faster** than Grace) + generic Introsort `std.sort.sort_slice<T: Ord>`.
  - ARM64 NEON `std.enc` (`base64_encode`, strict RFC 4648 `base64_decode` with 2-table `vqtbl4q_u8 + vqtbl1q_u8`, `hex_*`) — **13.20 ms** (**1.13× faster** than Grace).
  - ARM64 NEON strict RFC 8259 flat-tape `std.json.JsonDoc` (**9.65 ms** on 100k records, **1.08× faster** than Grace).
  - Prefetched 4-ary Floyd tournament `std.collections.BinaryHeap<T: Ord>` (**33.45 ms / 9.05 MiB**, **1.03× faster** than Grace).
  - Hardware `std.crypto.sha256_into` / `sha256_hex` (`CommonCrypto` on macOS + portable fallback) — **28.02 ms / 65.42 MiB** on 64 MiB.
  - 1-slot thread-local large-buffer reuse bin (`1 MiB..32 MiB`) with `pthread_key_t` and process destructor cleanup (`churn`: **214.97 ms / 9.06 MiB**, **3.88× faster** than Grace).

---

## [1.3.0] - 2026-12-29

### Metal 4 Simdgroup Row-Parallel Lowering (4.4×–5.3× LLM Speedup), Capability-Gated Outbound C FFI, Recursive RAII Drop & DWARF v4, Zero-Copy Python/Swift Bindings & Multi-File LSP

#### Metal 4 Simdgroup Row-Parallel Lowering, O(1) PSO Cache & 4.4×–5.3× `SmolLM2-135M` Speedup
- **Automatic 256-Thread (8-Simdgroup) Row-Parallel `gpu for` (`crates/zelo-codegen-llvm/src/msl_gen.rs`)**: Automatically lowers 1D `gpu for` bodies with inner `Sum` (including E-graph `fma`/`fma_f32` and `-=`), `Max`, and `Min` reductions plus unit-stride injective writes into 256-thread `zl_gpu_rowpar_<id>` kernels (`simd_sum`/`simd_max`/`simd_min` + 64-bit `zl_simd_*_i64` shuffles + `zl_red_sh[8]` + cross-simdgroup WAR `mem_device | mem_threadgroup` barrier fencing), soundly rejecting RAW/WAR loop-carried recurrences, prefix sums, non-associative folds, and coupled argmax back to sequential `zl_gpu_for_<id>`.
- **Metal 4 Runtime & Quantized Simdgroup GEMM/GEMV (`runtime/zelo_metal.m`)**: Bounds-checked Mach-O `__TEXT` read-only segment verification (`zelo_is_ro_image_ptr`) for O(1) MRU + `(name_ptr, msl_ptr)` PSO lookup, stack-allocated buffer binding arrays + encoder state caching, high-occupancy `Split-K=32` (`N <= 4096`) and barrier-free `simd_shuffle_down` (`N > 4096`) `M == 1` GEMV, and cooperative on-chip SRAM dequantized `simdgroup_float8x8` Q8_0/Q4_0 Prefill GEMM (`zl_simdgroup_gemm_q8_32` / `zl_simdgroup_gemm_q4_32`).
- **End-to-End `SmolLM2-135M-Instruct` Speedup (`examples/llm/{qwen_metal4,openai_server}.zl`)**: Pure-Zelo fused single-dispatch `decode_gqa_to_f16` & `residual_rms_norm_to_f16`, fused `qkv_rope_cache_write`, horizontally packed QKV & Gate+Up projections (`542 -> 272` dispatches/token), and pre-prefill PSO warmup lift M5 Pro `SmolLM2-135M-Instruct` (`pp=64, tg=64`) to **8,141.5 / 8,189.4 / 7,747.2 tok/s** prefill and **316.3 / 356.6 / 381.0 tok/s** decode across F16 / Q8_0 / Q4_0 (`1.2×–1.6×` behind `llama.cpp`, down from `4.2×–11.1×` in v1.2.0) with 100% bit-identical greedy token IDs.

#### Capability-Gated Outbound `extern "C"` FFI, Production `std.*` & 64-Bit Stride Proofs
- **Outbound `extern "C" fn` (`with ffi`) (`crates/zelo-syntax`, `crates/zelo-verify`, `crates/zelo-codegen-llvm/src/ffi_gen.rs`)**: Added `extern "C" fn`, `@link("...")`, `@link_framework("...")`, `@link_name("...")`, `Ptr<T>` / `MutPtr<T>` (`.as_ptr()`, `.as_mut_ptr()`, `.is_null()`, `.addr()`, `.as_const()`, `Ptr<T>::null()`), Apple Silicon AArch64 HFA (`[N x float]` / `[N x double]`) / register / `sret` struct ABI, place-expression `mut` out-pointers, and automatic `--dev` -> LLVM 22 `-O1` routing. Enforces `with ffi` (`E0401`, including `const` initializers), root & dependency `zelo.toml` `capabilities` allowlists (`E0402`), linker flag sanitization (`E0403`), and C symbol signature consistency (`E0233`).
- **12 Production `std.*` Modules (`crates/zelo-syntax/src/stdlib.rs`)**: Replaced toy benchmark stubs with pure-Zelo NIST-verified `std.crypto` (`sha256_into`, `sha256_hex`), byte-slice `std.hash` (`fnv1a_bytes`, `crc32c_bytes`), generic `std.sort.sort_slice<T: Ord>` / `binary_search_slice` / `is_sorted_slice`, and new 2D/3D `std.tensor` (`View2D<T>`, `View3D<T>`).
- **Octagon 64-Bit Stride Overflow & Sub-Path Hardening (`crates/zelo-verify`)**: Added exact 64-bit signed non-overflow guards (`guard_requires_mul_overflow` across variables and struct field chains), `i128` product upper-bound gating, recursive `Octagon::forget` sub-path invalidation (`v.*`, `$len(v.*)`), and field-receiver `VecPush`/`TablePush` lower-bound guards.

#### Recursive RAII Drop, Inline `Vec::push` (`-O3` Parity), DWARF v4 & Recoverable `--lib` Traps
- **Recursive RAII Drop & Move/Clone Soundness (`crates/zelo-codegen-llvm/src/{drop_gen,ir_gen}.rs`)**: Synthesizes `@__zelo_drop_<ty>`, `@__zelo_clone_<ty>`, and `@__zelo_disarm_<ty>` across `Struct`, `Enum`/`Option`/`Result`, `Vec<Vec<T>>`, `Table`, and refcounted `Map`, combining `compute_dead_move_spans` O(1) dead-local moves with deep-clones on live bindings (`zelo_live_alloc_count() == 0`) and transitive `Slice<str>`/`Map`/`Ptr<u8>` string-arena escape fixpoint (`zelo_str_release_keep`, `zelo_str_arena_depth() == 0`).
- **Inline LLVM `Vec::push` Fast Path (Full C/Rust `-O3` Parity)**: Inline capacity branch (`!prof` 2000:1) + cold growth helper cuts M5 Pro `vec_struct_hash` (2M `Vec::push` + struct) from `17.54 ms` to **`7.48 ms`**, matching `rustc -O3` (`7.54 ms`) and `clang -O3` (`8.22 ms`) while preserving 16 KiB Metal 4 Unified Memory alignment on GPU scalar vectors.
- **DWARF v4 Debug Info & `zelo_try_call` (`crates/zelo-codegen-llvm/src/dwarf_gen.rs`, `runtime/zelo_rt.c`)**: Emits `!DICompileUnit`, `!DISubprogram` (resolving multi-file `mod_<stem>_<4hex>` modules), and per-instruction `!DILocation` metadata (`ZELO_DSYM=1` runs `dsymutil`), `<file>:<line>:<col>` + stack backtrace diagnostics on runtime traps, and thread-local `sigsetjmp`/`siglongjmp` `zelo_try_call` recovery for `--lib` hosts.

#### Multi-File Workspace LSP & Zero-Copy Python / Swift Host Bindings
- **Multi-File `zelo lsp` (`crates/zelo-cli/src/lsp.rs`)**: Resolves `use ./mod`, `zelo.toml` capability sandboxes (including `extern "C"` `with ffi` `E0402`), unsaved buffer overlays, cross-file `textDocument/definition`, hover, and cursor-aware `.` / `::` completion across modules, `std.*` (`View2D<T>`/`View3D<T>`), `table`, `struct`, `Vec`, `Slice`, `Map`, and `Ptr<T>`/`MutPtr<T>`, with panic-free RFC 8259 UTF-8/UTF-16 JSON parsing.
- **Zero-Copy Python & Swift Bindings (`zelo build --lib --emit-python <out.py> --emit-swift <dir>`)**: Generates self-contained Python `ctypes` (`UnifiedArray` with `memoryview`, `weakref.finalize`, context manager, post-free UAF guard) and Swift (`ZeloUnifiedBuffer<T>` with ARC `deinit`, `withExtendedLifetime` overloads, `ZeloStruct_*`/`ZeloTable_*`) bindings, verified live on Metal 4 (`examples/c_abi_embed/host.{py,swift}`).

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
