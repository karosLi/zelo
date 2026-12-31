# A Tour of Zelo

Zelo (`.zl`) is a **100% pure self-hosted**, zero-GC, capability-tracked systems and GPU programming language. Its compiler (`zeloc`), standard library (`std/`), Metal 4 GPU shader suite (`std/metal_msl.zl`), LSP 3.17 language server (`selfhost/lsp.zl`), formatter, test runner, and architecture gate are all written entirely in Zelo with **zero foreign source files**.

---

## 1. Hello World & Zero-Config Projects (`zelo.toml`)

Scaffold a new binary or shared-library project with `zeloc init`:

```sh
zeloc init my_app
cd my_app
zeloc check
zeloc test
zeloc build
zeloc run
```

Each project includes a `zelo.toml` manifest:

```toml
[package]
name = "my_app"
version = "0.1.0"
entry = "src/main.zl"
release = true
test_dir = "tests"
```

Pass `--lib` to `zeloc init --lib my_kernel` to scaffold a C-ABI embeddable shared library (`.dylib` on macOS, `.so` on Linux).

---

## 2. Explicit Capabilities & Algebraic Effects

Zelo tracks side effects directly in function signatures:

```zelo
fn main() -> i64 with io {
    println_str("hello from zelo")
    0
}
```

- Pure functions declare no `with ...` clause and can be safely parallelized or inlined.
- Side effects (`io`, `fs.Read`, `fs.Write`, `net.Listen`, `clock`, `env`, `ffi`) are checked statically by `selfhost/verify.zl`.
- User-defined `effect` / `handle` blocks compile away via monomorphization in `selfhost/mono.zl`.

---

## 3. Data-Oriented `table` (SoA) & Loops

First-class `table` types store columns contiguously in Structure-of-Arrays layout:

```zelo
table Particles {
    x: f32,
    y: f32,
    vx: f32,
    vy: f32,
}

pub fn step_particles_cpu(mut p: Particles, dt: f32) -> i64 {
    let n = p.len()
    for i in 0..n {
        p.x[i] += p.vx[i] * dt
        p.y[i] += p.vy[i] * dt
    }
    n
}
```

The compiler also supports `par for` (GCD on macOS, pthread work-stealing on Linux/portable) and `gpu for` (Apple Silicon Metal 4 compute dispatch).

---

## 4. Octagon DBM Formal Verification

`selfhost/verify.zl` runs an Octagon Difference-Bound Matrix (DBM) abstract interpreter over loops, slices, arithmetic, and `requires` / `ensures` contracts:

```sh
zeloc proofs examples/c_abi_embed/kernel.zl
```

Proven invariants (`proof_div0`, `proof_nonneg`, `proof_bounds`) let the LLVM 22 backend elide redundant bounds and division checks automatically.

---

## 5. Multi-Target Backends

| Target | Command | Output |
|---|---|---|
| **macOS ARM64 native** | `zeloc build --release app.zl -o app` | Mach-O arm64 binary |
| **Linux x86-64 / ARM64** | `zeloc build --target linux-x64 app.zl -o app` | ELF64 binary |
| **C ABI shared lib** | `zeloc build --lib --emit-header k.h --emit-csharp k.cs kernel.zl -o libk.dylib` | `.dylib`/`.so` + `.h` + `.cs` |
| **WebAssembly** | `zeloc build --target wasm32 app.zl -o app.wasm` | Zero-LLVM `.wasm` (8 MiB linear memory) |
| **Direct ARM64 JIT** | `zeloc run --backend arm64 app.zl` | In-memory `MAP_JIT` execution |
| **LLVM 22 ORC JIT** | `zeloc run app.zl` | In-process JIT with Tier-0/Tier-1 cache |

---

## 6. Developer Tooling Built Into `zeloc`

- **Formatter**: `zeloc fmt [--check] file.zl`
- **Test Runner**: `zeloc test [--dev|--release] [--no-cache] [file_or_dir ...]`
- **Language Server**: `zeloc lsp` (LSP 3.17 stdio: diagnostics, hover with proof witnesses, definition, symbols, inlay hints, completions; see [editors/vscode/README.md](file:///Users/karosli/Documents/Study/Zelo/editors/vscode/README.md))
- **Architecture Gate**: `zeloc arch --enforce` (enforces zero foreign source files, 5-ring DAG isolation, and LOC/byte budgets)

---

## 7. Local Metal 4 AI Server

[examples/llm/openai_server.zl](file:///Users/karosli/Documents/Study/Zelo/examples/llm/openai_server.zl) compiles into a single self-contained binary serving:

- `GET /` — Embedded zero-dependency dark-mode streaming SSE Web Chat UI
- `GET /health` — Model, quantization, and Prefix KV-Cache telemetry
- `POST /v1/cache/clear` — Reset Prefix KV-Cache
- `POST /v1/chat/completions` & `POST /v1/completions` — OpenAI-compatible JSON/SSE with multi-turn **Prefix KV-Cache reuse**, `temperature`, `top_p`, `repetition_penalty`, and `seed`.

See [ARCHITECTURE.md](ARCHITECTURE.md) and [SPEC.md](SPEC.md) for compiler internals and language rules.
