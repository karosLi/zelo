# Contributing to Zelo

Thank you for your interest in **Zelo** (`karosLi/zelo`)!

## Architectural Guardrails

1. **100% Pure-Zelo Repository**: All compiler, runtime, stdlib, bootstrap, test, and benchmark code is written in `.zl`. Zero `.rs`, `.c`, `.m`, `.mm`, `.cpp`, `.cc`, `.h`, `.hpp`, `.py`, `.js`, or `.metal` source files outside `_refs/`.
2. **5-Ring Layered Acyclic Architecture**:
   - **Ring 0**: `std/rt.zl`, `bootstrap/` (`no-c-runtime` minimal OS/JIT substrate)
   - **Ring 1**: `selfhost/` (depends only on `std.rt` and lower compiler sub-rings)
   - **Ring 2**: `std/runtime.zl` (core language intrinsics only: `Vec`, `str`, `Map`, `print*`, `arg_*`, `clock_*`, math)
   - **Ring 3**: Explicit domain `std/*.zl` modules (`use std.<mod>`)
   - **Ring 4**: `examples/`, `benches/`, `tests/`
3. **Honest, Reproducible Benchmarks**: Never hardcode benchmark names or bypass runtime `argv` evaluation. Every benchmark must verify exact (or tightly bounded FP) checksums against reference outputs.
4. **Test & Self-Host Integrity**: Every change must keep `Stage-2 == Stage-3` byte-identical, pass `zeloc arch`, and pass all test suites without weakening assertions.

## Local Workflow

```sh
sh bootstrap/bootstrap.sh --verify
./build/zeloc arch --enforce
./build/zeloc test --no-cache tests/
./build/zeloc test --release --no-cache tests/
./build/zeloc test --dev --no-cache --backend arm64 tests/arm64_jit_test.zl
```
