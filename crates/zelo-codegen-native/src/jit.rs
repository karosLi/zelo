use std::ffi::CString;
use std::path::Path;

use crate::arm64::{patch_got_adrp_ldr, CompiledArm64, ExternDylib};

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
    fn dlopen(path: *const core::ffi::c_char, mode: i32) -> *mut core::ffi::c_void;
    fn dlsym(handle: *mut core::ffi::c_void, symbol: *const core::ffi::c_char) -> *mut core::ffi::c_void;
}

/// Executes compiled ARM64 machine code directly in-process using Apple Silicon `MAP_JIT`!
/// Zero disk IO, zero external compiler/linker/codesign subprocesses — sub-millisecond execution.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub fn run_arm64_jit(compiled: &CompiledArm64) -> Result<i64, String> {
    run_arm64_jit_with_rt(compiled, None)
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub fn run_arm64_jit_with_rt(
    compiled: &CompiledArm64,
    rt_dylib_path: Option<&Path>,
) -> Result<i64, String> {
    const PROT_READ: i32 = 1;
    const PROT_WRITE: i32 = 2;
    const PROT_EXEC: i32 = 4;
    const MAP_PRIVATE: i32 = 0x0002;
    const MAP_ANON: i32 = 0x1000;
    const MAP_JIT: i32 = 0x0800;
    const RTLD_LAZY: i32 = 0x1;
    const RTLD_DEFAULT: *mut core::ffi::c_void = -2isize as *mut core::ffi::c_void;

    let page_size = 16384usize;
    let code_alloc_len = ((compiled.bytes.len() + page_size - 1) & !(page_size - 1)).max(page_size);
    let has_imports = !compiled.extern_imports.is_empty();
    let alloc_len = if has_imports {
        code_alloc_len + page_size
    } else {
        code_alloc_len
    };

    unsafe {
        // Resolve dynamic imports before flipping W^X
        let mut resolved_addrs: Vec<u64> = Vec::with_capacity(compiled.extern_imports.len());
        for imp in &compiled.extern_imports {
            let handle = match &imp.dylib {
                ExternDylib::LibSystem => RTLD_DEFAULT,
                ExternDylib::ZeloRuntime => {
                    let p = rt_dylib_path
                        .ok_or_else(|| "libzelo_rt.dylib path required for MAP_JIT runtime calls".to_string())?;
                    let cpath = CString::new(p.to_string_lossy().as_bytes())
                        .map_err(|_| "invalid runtime dylib path".to_string())?;
                    let h = dlopen(cpath.as_ptr(), RTLD_LAZY);
                    if h.is_null() {
                        return Err(format!("dlopen failed for `{}`", p.display()));
                    }
                    h
                }
                ExternDylib::DylibPath(p) => {
                    let cpath = CString::new(p.as_bytes()).map_err(|_| "invalid dylib path".to_string())?;
                    let h = dlopen(cpath.as_ptr(), RTLD_LAZY);
                    if h.is_null() {
                        return Err(format!("dlopen failed for `{}`", p));
                    }
                    h
                }
                ExternDylib::Framework(name) => {
                    let fp = format!("/System/Library/Frameworks/{}.framework/{}", name, name);
                    let cpath = CString::new(fp.as_bytes()).map_err(|_| "invalid framework path".to_string())?;
                    let h = dlopen(cpath.as_ptr(), RTLD_LAZY);
                    if h.is_null() {
                        return Err(format!("dlopen failed for framework `{}`", name));
                    }
                    h
                }
            };
            let csym = CString::new(imp.c_symbol.as_bytes())
                .map_err(|_| format!("invalid symbol `{}`", imp.c_symbol))?;
            let addr = dlsym(handle, csym.as_ptr());
            if addr.is_null() {
                return Err(format!("dlsym failed for `{}`", imp.c_symbol));
            }
            resolved_addrs.push(addr as usize as u64);
        }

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

        // Disable W^X execute protection on this thread, write code + GOT, re-enable execute protection
        pthread_jit_write_protect_np(0);
        let mem_slice = core::slice::from_raw_parts_mut(mem as *mut u8, alloc_len);
        mem_slice[..compiled.bytes.len()].copy_from_slice(&compiled.bytes);
        if has_imports {
            let got_base_vm = (mem as u64) + (code_alloc_len as u64);
            for (slot, &addr) in resolved_addrs.iter().enumerate() {
                let off = code_alloc_len + slot * 8;
                mem_slice[off..off + 8].copy_from_slice(&addr.to_le_bytes());
            }
            if let Err(e) = patch_got_adrp_ldr(
                mem_slice,
                0,
                mem as u64,
                got_base_vm,
                &compiled.got_patches,
            ) {
                pthread_jit_write_protect_np(1);
                munmap(mem, alloc_len);
                return Err(e);
            }
        }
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

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
pub fn run_arm64_jit_with_rt(
    _compiled: &CompiledArm64,
    _rt_dylib_path: Option<&Path>,
) -> Result<i64, String> {
    Err("in-process ARM64 MAP_JIT is only available on macOS Apple Silicon (aarch64)".into())
}
