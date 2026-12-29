use crate::arm64::CompiledArm64;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
unsafe extern "C" {
    fn mmap(
        addr: *mut core::ffi::c_void,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut core::ffi::c_void;
    fn munmap(addr: *mut core::ffi::c_void, len: usize) -> i32;
    fn pthread_jit_write_protect_np(enabled: i32);
    fn sys_icache_invalidate(start: *mut core::ffi::c_void, len: usize);
}

/// Executes compiled ARM64 machine code directly in-process using Apple Silicon `MAP_JIT`!
/// Zero disk IO, zero external compiler/linker/codesign subprocesses — sub-millisecond execution.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub fn run_arm64_jit(compiled: &CompiledArm64) -> Result<i64, String> {
    const PROT_READ: i32 = 1;
    const PROT_WRITE: i32 = 2;
    const PROT_EXEC: i32 = 4;
    const MAP_PRIVATE: i32 = 0x0002;
    const MAP_ANON: i32 = 0x1000;
    const MAP_JIT: i32 = 0x0800;

    let page_size = 16384usize;
    let alloc_len = (compiled.bytes.len() + page_size - 1) & !(page_size - 1);
    let alloc_len = alloc_len.max(page_size);

    unsafe {
        let mem = mmap(
            core::ptr::null_mut(),
            alloc_len,
            PROT_READ | PROT_WRITE | PROT_EXEC,
            MAP_PRIVATE | MAP_ANON | MAP_JIT,
            -1,
            0,
        );
        if mem.is_null() || (mem as isize) == -1 {
            return Err("mmap(MAP_JIT) failed".into());
        }

        // Disable W^X execute protection on this thread, write code, re-enable execute protection
        pthread_jit_write_protect_np(0);
        core::ptr::copy_nonoverlapping(compiled.bytes.as_ptr(), mem as *mut u8, compiled.bytes.len());
        pthread_jit_write_protect_np(1);
        sys_icache_invalidate(mem, compiled.bytes.len());

        let entry_ptr = (mem as *const u8).add(compiled.main_offset);
        let entry: extern "C" fn(i64, *const *const u8) -> i64 = core::mem::transmute(entry_ptr);
        let result = entry(0, core::ptr::null());

        munmap(mem, alloc_len);
        Ok(result)
    }
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
pub fn run_arm64_jit(_compiled: &CompiledArm64) -> Result<i64, String> {
    Err("in-process ARM64 MAP_JIT is only available on macOS Apple Silicon (aarch64)".into())
}
