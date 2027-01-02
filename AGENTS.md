# Zelo Engineering Constraints

Enforced mechanically by `selfhost/arch.zl`, `tests/arch_gate_test.zl`, and `.github/workflows/ci.yml`.

## Mandatory Verification Sequence

1. `./build/zeloc build --release --no-cache selfhost/zeloc.zl -o build/zeloc`
2. `./build/zeloc arch --enforce` (must print `ARCH GATE: PASS`)
3. Regenerate portable seed: `./build/zeloc emit-ir --portable selfhost/zeloc.zl -o /tmp/zl_s2.ll` (confirm 0 non-literal `target triple.*macosx` or `@dispatch_apply_f`), then `gzip -9 -c /tmp/zl_s2.ll > bootstrap/zeloc_stage2.ll.gz`
4. `sh bootstrap/bootstrap.sh --verify` (must print `Stage-2 == Stage-3`)
5. `./build/zeloc test --no-cache` and `./build/zeloc test --release --no-cache tests/arch_gate_test.zl`

## Architecture & Performance Rules

- **Never loosen ceilings** in `selfhost/arch.zl` (`zl_lines <= 45500`, `zl_bytes <= 2000000`, `max_file_lines <= 3600`, `max_fn_lines <= 780`, `multi_semi_lines <= 800`, `avg_bytes_per_line_non_msl <= 45`, `std_runtime_lines <= 1100`, `arm64_emit_lines <= 1900`, `arm64_raw_magic_eu <= 140`, `arm64_linker_leaks == 0`, `dead_selfhost_fns == 0`). Split modules or extract helpers instead of cramming multiple statements onto one line.
- **5-Ring DAG & linker separation**: register every new `selfhost/*.zl` file in `arch_selfhost_rank`. Keep the static ELF64 linker in `selfhost/elf64_ld.zl` (only `use std.rt as rt`), never inside `selfhost/arm64_emit.zl`.
- **Named AArch64 encoders**: emit moves, `ldr`/`str x`, `fmov`, `cmp #imm`, and `b.<cond>` via `a64_mov`, `a64_ldr_x`, `a64_str_x`, `a64_fmov_x_d`, `a64_fmov_d_x`, `a64_cmp_imm`, and `a64_b_cond` instead of raw decimal `eu(...)` literals.
- **Native emitter scope**: keep `selfhost/arm64_emit.zl` scoped to scalar, `Ptr`/`MutPtr`, `str` basics, `f64`, 1-field scalar `struct`, and scalar `Vec<T>`; route complex aggregates/generics to LLVM rather than growing `arm64_emit.zl`.
- **General optimizations only**: optimize compiler/runtime algorithms generically; do not specialize for benchmark fixtures.
- **High-risk review**: run an independent read-only audit on compiler backend, ABI, or runtime changes before claiming completion.
