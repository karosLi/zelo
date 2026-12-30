pub mod arm64;
pub mod elf_arm64;
pub mod elf_x64;
pub mod jit;
pub mod macho;
pub mod sha256;
pub mod wasm;

pub use arm64::{
    compile_program_arm64, compile_program_arm64_with_proofs, patch_got_adrp_ldr, CompiledArm64,
    ExternDylib, ExternImport,
};
pub use elf_arm64::emit_linux_arm64_elf_stdout;
pub use elf_x64::emit_linux_x64_elf_stdout;
pub use jit::{run_arm64_jit, run_arm64_jit_with_rt};
pub use macho::{
    emit_macos_arm64_macho, emit_macos_arm64_macho_with_rt, emit_macos_arm64_supercompiled,
    ensure_runtime_dylib,
};
pub use wasm::emit_wasm32;
