# Contributing to Zelo

Thank you for your interest in **Zelo** (`kiln-sh/Zelo`)!

## Architectural Guardrails

1. **Zero external Cargo dependencies**: Every crate in `crates/` uses Rust `std` only so the compiler builds cleanly offline in ~5 seconds.
2. **Honest, reproducible benchmarks**: Never hardcode benchmark names or bypass runtime `argv` evaluation. Every compute benchmark in `benchmarks/vs_grace.py` must verify bit-exact (or tightly bounded FP32/FP16) checksums against reference outputs.
3. **Zero warnings & full test integrity**: Run `cargo test --release --workspace` before opening a PR; do not silence warnings with `#[allow(...)]` or weaken assertions.

## Local Workflow

```sh
cargo build --release
cargo test --release
./target/release/zelo test
python3 benchmarks/vs_grace.py
```
