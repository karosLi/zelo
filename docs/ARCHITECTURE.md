# Zelo Architecture (`zeloc` Pure Self-Hosted)

Zelo is organized as a strict **5-Ring Acyclic Architecture** enforced mechanically by `./build/zeloc arch --enforce`.

```text
Ring 0: std/rt.zl                (minimal OS / memory / hash / spawn primitives)
Ring 1: selfhost/*.zl            (pure-Zelo compiler, LSP, formatter, test runner, arch gate)
Ring 2: std/runtime.zl           (<= 1,100 lines: core strings, Vec/Map, I/O, formatting)
Ring 3: std/*.zl                 (domain libraries: fs, http, json, toml, regex, crypto, spatial, metal, gguf)
Ring 4: examples/, tests/, benches/
```

Ring 1 (`selfhost/*.zl`) may import **only** `std.rt` and strictly lower-ranked `./*.zl` modules. Zero foreign source files (`.rs`, `.c`, `.m`, `.cpp`, `.h`, `.py`, `.js`, `.metal`) are permitted inside scanned repository directories.

---

## 1. Compiler Module Rank DAG (`selfhost/`)

| Rank | Modules | Responsibility |
|---|---|---|
| 0 | `tok.zl` | Lexer & interned string pool (`StrPool`) |
| 1 | `ast.zl` | SoA AST tables, type IDs, target flags, `fn_pub` / `is_lib`, LSP diag buffers |
| 2 | `parser.zl` | Recursive-descent parser, modules (`use`), attributes (`@link`, `@trusted_rt`), `pub` tracking, `table` / `effect` lowering |
| 3 | `sema.zl` | Name resolution, type checking, capability propagation, method resolution |
| 4 | `mono.zl` | Generic struct/enum/function monomorphization & algebraic `effect`/`handle` lowering |
| 5 | `verify.zl` | Capability audit, dead-function reachability pruning (`pub fn` roots in `--lib`), Octagon DBM proof pass |
| 6 | `simd_ir.zl`, `msl_emit.zl` | Portable/NEON LLVM SIMD helpers & Metal 4 MSL kernel lowering for `gpu for` |
| 7 | `ir_builder.zl` | Typed LLVM 22 IR emitter state, target triples, cross-platform `@main` / `zelo_lib_init` / pthread work-stealing |
| 8 | `ir_loop_match.zl` | Loop/SIMD/argmin pattern matching helpers |
| 9 | `ir_emit.zl`, `wasm_emit.zl`, `arm64_emit.zl` | Full LLVM IR emitter, zero-LLVM Wasm32 emitter (128 pages / 8 MiB), direct ARM64 `MAP_JIT` emitter |
| 10 | `llvm_c.zl` | In-process `libLLVM.dylib` / `libLLVM.so` C-API bindings (New Pass Manager, PIC obj emission, ORC LLJIT) |
| 11 | `tools.zl`, `arch.zl`, `lsp.zl` | `fmt`, `test` harness, C99 `.h` & C# P/Invoke `.cs` emitters, `zelo.toml` manifest/init, arch gate, LSP 3.17 |
| 12 | `zeloc.zl` | CLI driver, 2-tier stat/content cache, parallel slice codegen, macOS `ld` / Linux `cc` driver |

---

## 2. Three-Stage Portable Bootstrap

Zelo bootstraps cleanly from a single portable LLVM IR seed committed at `bootstrap/zeloc_stage2.ll.gz`:

1. **Seed → Stage-1**: Compile `zeloc_stage2.ll.gz` with the host C/LLVM linker (`clang` / `cc`) into a bootstrap binary.
2. **Stage-1 → Stage-2**: Stage-1 compiles `selfhost/zeloc.zl` into Stage-2.
3. **Stage-2 → Stage-3**: Stage-2 compiles `selfhost/zeloc.zl` into Stage-3.
4. **Fixed-Point Check**: `sh bootstrap/bootstrap.sh --verify` asserts `Stage-2 == Stage-3` byte-for-byte.

The portable seed uses `target_os = -1` (no host-specific triples or `apple-m4` attributes outside string constants), enabling identical bootstrapping on `macos-arm64`, `linux-x64`, and `linux-arm64`.

---

## 3. Caching & Incremental Compilation

- **Tier-0 Stat Manifest (`man_b_*`, `man_r_*`)**: Checks `(size, mtime_sec, mtime_nsec)` of every transitive `.zl` file for fast warm builds and JIT runs.
- **Tier-1 Content-Hash Artifact Cache (`bin_*`, `obj_r_*`)**: Keys compiled executables and JIT object buffers by compiler fingerprint, mode tag, and source content hash (APFS `clonefile` on macOS).
- **Tier-2 Parallel Module Slice Codegen**: For multi-module builds (`>= 3` modules, unless `--lto` or `--lib`), compiles each module slice concurrently via `dispatch_apply_f` (macOS) or pthreads (Linux).

---

## 4. C ABI Shared Library Pipeline (`zeloc build --lib`)

1. `parser.zl` records `pub` visibility on top-level functions in `Ast.fn_pub`.
2. `verify.zl` roots dead-function reachability at `mod == 0 && fn_pub != 0` (plus runtime intrinsics).
3. `ir_emit.zl` emits exported `pub fn` with external linkage (`define `) and all other reachable helpers with `define internal `, omitting `@main`.
4. `ir_builder.zl` emits `zelo_lib_init`, `zelo_alloc_unified`, `zelo_free_unified`, and `zelo_gpu_sync`.
5. `llvm_c.zl` compiles with `LLVMRelocPIC` and `zeloc.zl` links with `-dylib` (macOS) or `-shared` (Linux).
6. `tools.zl` optionally emits matching C99/C++ headers (`--emit-header`) and C# `[DllImport]` bindings (`--emit-csharp`).

---

## 5. Automated Verification Gates

- `sh bootstrap/bootstrap.sh --verify` — Byte-for-byte `Stage-2 == Stage-3` fixed point.
- `./build/zeloc arch --enforce` — Zero foreign files, DAG rank compliance, `std/runtime.zl <= 1100` lines, dead/missing MSL kernel check, LOC/byte ceilings.
- `.github/workflows/ci.yml` — Continuous verification on both `macos-15` (`macos-arm64`) and `ubuntu-24.04` (`linux-x64`).
