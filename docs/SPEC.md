# Zelo Language Specification (`zeloc` 0.5+)

Zelo (`.zl`) is a compiled, zero-GC, capability-tracked, data-oriented systems and GPU programming language implemented entirely in pure Zelo.

---

## 1. Lexical Elements & Reserved Keywords

- Line comments: `// ...`
- Identifiers: `[A-Za-z_][A-Za-z0-9_]*`
- Reserved keywords include: `fn`, `pub`, `let`, `var`, `mut`, `struct`, `enum`, `table`, `impl`, `const`, `use`, `as`, `extern`, `if`, `else`, `match`, `while`, `for`, `par`, `gpu`, `in`, `break`, `continue`, `return`, `become`, `with`, `requires`, `ensures`, `effect`, `handle`, `take`, `true`, `false`, `assert`.
- Strings support escapes and `f"..."` interpolation.

---

## 2. Type System

- **Primitives**: `void`, `bool`, `u8`, `i32`, `u32`, `i64`, `u64`, `f16`, `f32`, `f64`, `str`.
- **Pointers**: `Ptr<T>`, `MutPtr<T>` (explicit raw pointers, requiring `with ffi` or `@trusted_rt`).
- **Containers**: `Vec<T>`, `Slice<T>`, `Map<K, V>`.
- **User Types**: `struct`, `enum` (with optional tagged payloads; built-in `Option<T>` and `Result<T, E>`), and `table` (64B-aligned SoA layout synthesizing `Name::zeroed(n)` and `Name.len()`).
- **Generics**: Monomorphized at compile time in `selfhost/mono.zl`.

---

## 3. Memory & Calling Convention

- Deterministic scope-exit drops for owning types (`Vec<T>`, `Map<K, V>`, and structs containing them).
- `mut` parameters pass by `ptr noalias nonnull align 8`.
- Non-drop structs with `> 2` fields pass by `ptr readonly nonnull align 8`.
- Under `zeloc build --lib`, exported `pub fn` symbols use the `zl_<name>` prefix alongside `zelo_lib_init`, `zelo_alloc_unified`, `zelo_free_unified`, and `zelo_gpu_sync`.

---

## 4. Capabilities & Algebraic Effects

Functions declaring side effects must list them with `with`:

- `ffi`, `io`, `fs` (`fs.Read`, `fs.Write`), `net` (`net.Listen`), `clock`, `env`.

Functions annotated `@trusted_rt` encapsulate low-level runtime/stdlib primitives so safe callers remain capability-clean.

Custom `effect` declarations define typed operations that are lowered statically via `handle` blocks.

---

## 5. Contracts & Octagon DBM Verification

Functions may attach preconditions and postconditions:

```zelo
pub fn dot_slice_cpu(a: Slice<f32>, b: Slice<f32>) -> f32
    requires a.len() == b.len()
{ ... }
```

The verifier in `selfhost/verify.zl` tracks relational bounds across loops and branches using Octagon Difference-Bound Matrices, recording `proof_div0`, `proof_nonneg`, and `proof_bounds` witnesses.

---

## 6. Project Manifest (`zelo.toml`)

```toml
[package]
name = "my_app"
version = "0.1.0"
entry = "src/main.zl"
out = "build/my_app"
test_dir = "tests"
release = true
lib = false
# Optional for lib builds:
# emit_header = "build/my_app.h"
# emit_csharp = "build/my_app.cs"
```

When `zelo.toml` is present in the current directory, `zeloc check`, `zeloc proofs`, `zeloc test`, `zeloc build`, and `zeloc run` work with zero file arguments.

---

## 7. Modules & Attributes

- `use std.<mod> [as <alias>]` imports a standard library module from `std/`.
- `use ./<name> [as <alias>]` imports a sibling module relative to the importing file.
- `@link("<lib>")` links a system library or macOS framework (`@link("framework:Metal")`).
- `@link_name("<symbol>")` binds an `extern "C"` declaration to a specific native symbol name.
- `@trusted_rt` marks trusted runtime bridge functions.
