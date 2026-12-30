# Zelo (100% Pure-Zelo Self-Hosted)

**A zero-GC, data-oriented systems & Apple Silicon Metal 4 GPU programming language — written 100% in Zelo (`.zl`). Zero Rust, zero C, zero Objective-C `.m`, zero Python.**

Repository: [`https://github.com/karosLi/zelo`](https://github.com/karosLi/zelo) · [15-Minute Tour](docs/TOUR.md) · [Architecture](docs/ARCHITECTURE.md) · [Security Model](SECURITY.md) · [Changelog](CHANGELOG.md)

> **Historical Stage 0 Archive**: The earlier Rust/C/Objective-C Stage 0 toolchain (up through `v2.4.0`) is preserved intact on the `stage0-archive` branch and tag `v2.4.0`. The `main` branch contains exclusively the pure-Zelo self-hosted compiler (`selfhost/*.zl`), zero-C/zero-`.m` standard library & Metal 4 runtime (`std/*.zl`), pure-Zelo bootstrapper (`bootstrap/bootstrap.zl` + portable LLVM IR seed `bootstrap/zeloc_stage2.ll.gz`), examples, benchmarks, and test suites.

---

## Pure-Zelo Architecture

- **Self-Hosted Compiler (`selfhost/*.zl`)**:
  - Lexer, parser, generics monomorphizer (`mono.zl`), semantic checker (`sema.zl`), Antoine Miné Octagon DBM static bounds/contract verifier (`verify.zl`), LLVM 22 IR emitter (`ir_emit.zl`), ARM64 NEON/Crypto/CRC32C intrinsic emitter (`simd_ir.zl`), MSL kernel emitter (`msl_emit.zl`), direct Wasm32 binary emitter (`wasm_emit.zl`), and `zeloc fmt`/`test` (`tools.zl`).
  - Verified **three-stage byte-for-byte fixed point**: `Stage-2 (build/zeloc) == Stage-3 (build/s3/zeloc)`.
- **Zero-C CPU Runtime & Stdlib (`std/*.zl`)**:
  - Hardware-accelerated pure-Zelo `std/runtime.zl` (16 KiB VM-page-aligned allocator, O(1)-header `str`, 16B-aligned NEON SwissTable `Map`, CRC32C, SHA-256, RFC 4648 Base64, JSON tape parser, sort, POSIX fs, CLI `arg_*`, `clock_gettime`, `-lm` math prelude, and Darwin POSIX socket HTTP/1.1 + SSE server/client).
  - Pure-Zelo `mmap` GGUF v2/v3 loader (`std/gguf_rt.zl`) supporting `F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q6_K` and direct BPE tokenizer loading.
- **Zero-`.m` Apple Silicon Metal 4 GPU Engine (`std/metal.zl` + `std/metal_msl.zl`)**:
  - Direct Objective-C runtime ABI (`sel_registerName`, `objc_getClass`, typed `objc_msgSend`) with 16-slot `MTLLibrary` cache, 256-slot PSO cache, persistent `MTLCommandBuffer` / `MTLComputeCommandEncoder` batching, 64-slot zero-copy 16 KiB `newBufferWithBytesNoCopy:` cache, and embedded Metal 4 MSL kernels (`mpp::matmul2d`, fused SRAM-MPP GGUF prefill, FlashAttention GQA, quantized GEMV, RMSNorm, RoPE, SwiGLU, Argmax, EmbedOne).
  - Binaries link **only** macOS system libraries (`Metal.framework`, `Foundation.framework`, `libobjc.A.dylib`, `libSystem.B.dylib`).

---

## Quick Start (Zero Rust / Zero C / Zero Python)

Requires macOS Apple Silicon and Homebrew `llvm` (`libLLVM.dylib`).

```sh
# 1. Three-stage clean-room self-hosting bootstrap & fixed-point verification
sh bootstrap/bootstrap.sh --verify

# 2. Run pure-Zelo unit & integration tests (including Metal 4 GEMM)
./build/zeloc test tests/smoke.zl
./build/zeloc test tests/stage2_full.zl

# 3. Run pure-Zelo CPU + Metal 4 GPU benchmark suite
./build/zeloc run --release benches/pure_zelo_bench.zl

# 4. Run end-to-end pure-Zelo Metal 4 LLM inference (no Python needed)
./build/zeloc run --release examples/llm/gen_tiny_model.zl
./build/zeloc build --release examples/llm/qwen_metal4.zl -o /tmp/zl_qwen
/tmp/zl_qwen /tmp/zelo_tiny.safetensors /tmp/zelo_tiny_tok.txt "AB" 6 0 0 0

# 5. Direct WebAssembly 1.0 binary output
./build/zeloc build --target wasm32 examples/wasm_ui_showcase.zl -o /tmp/ui.wasm
```

---

## Apple M5 Pro Pure-Zelo Measurements (`benches/pure_zelo_bench.zl`)

All numbers below are produced directly by the self-hosted `build/zeloc` compiler with **0% Rust, 0% C, and 0% Objective-C `.m`**:

| Workload | Time | Verification |
|---|---:|---|
| `tail_lcg(50M)` | `71 ms` | `sum=1042931114` |
| `collatz(200k)` | `17 ms` | `sum=22938602` |
| `crc32c(16MiB)` | **`1 ms`** | `crc=2730246460` |
| `sha256(8MiB)` | **`2 ms`** | `c568ff27e8009ca4...` |
| `sort(500k)` | **`3 ms`** | `min=955 max=2147479349` |
| `mapint(200k)` | **`12 ms`** | `sum=19999900000` |
| `metal4_gemm_f16(1024×1024 ×10)` | **`4 ms`** (`0.4 ms/call`) | Metal 4 `mpp::matmul2d` |
| `examples/gpu_gemm_2d.zl` | `2.27 ms` | `checksum=251920384` (exact match) |
| `examples/llm/qwen_metal4.zl` (tiny F16) | `pf 3699 tok/s`, `dec 1341 tok/s` | `gen_text=AAYSSY` (rc=0) |
