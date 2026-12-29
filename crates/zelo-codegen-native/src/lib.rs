pub mod arm64;
pub mod elf_arm64;
pub mod elf_x64;
pub mod jit;
pub mod macho;
pub mod sha256;
pub mod wasm;

pub use arm64::{compile_program_arm64, compile_program_arm64_with_proofs, CompiledArm64};
pub use elf_arm64::emit_linux_arm64_elf_stdout;
pub use elf_x64::emit_linux_x64_elf_stdout;
pub use jit::run_arm64_jit;
pub use macho::{emit_macos_arm64_macho, emit_macos_arm64_supercompiled};
pub use wasm::emit_wasm32;
