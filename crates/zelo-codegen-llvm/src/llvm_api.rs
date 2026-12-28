use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_uint, c_void};
use std::path::Path;
use std::sync::OnceLock;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

const RTLD_LAZY: c_int = 1;
const RTLD_LOCAL: c_int = 4;

type LLVMContextRef = *mut c_void;
type LLVMModuleRef = *mut c_void;
type LLVMMemoryBufferRef = *mut c_void;
type LLVMTargetRef = *mut c_void;
type LLVMTargetMachineRef = *mut c_void;
type LLVMPassBuilderOptionsRef = *mut c_void;
type LLVMErrorRef = *mut c_void;

struct LlvmApi {
    init_aarch64_target_info: unsafe extern "C" fn(),
    init_aarch64_target: unsafe extern "C" fn(),
    init_aarch64_target_mc: unsafe extern "C" fn(),
    init_aarch64_asm_printer: unsafe extern "C" fn(),
    init_aarch64_asm_parser: unsafe extern "C" fn(),
    context_create: unsafe extern "C" fn() -> LLVMContextRef,
    context_dispose: unsafe extern "C" fn(LLVMContextRef),
    create_mem_buf: unsafe extern "C" fn(*const c_char, usize, *const c_char, c_int) -> LLVMMemoryBufferRef,
    parse_ir_in_context: unsafe extern "C" fn(
        LLVMContextRef,
        LLVMMemoryBufferRef,
        *mut LLVMModuleRef,
        *mut *mut c_char,
    ) -> c_int,
    dispose_module: unsafe extern "C" fn(LLVMModuleRef),
    dispose_message: unsafe extern "C" fn(*mut c_char),
    get_default_triple: unsafe extern "C" fn() -> *mut c_char,
    get_host_cpu_name: unsafe extern "C" fn() -> *mut c_char,
    get_host_cpu_features: unsafe extern "C" fn() -> *mut c_char,
    get_target_from_triple: unsafe extern "C" fn(*const c_char, *mut LLVMTargetRef, *mut *mut c_char) -> c_int,
    create_target_machine: unsafe extern "C" fn(
        LLVMTargetRef,
        *const c_char,
        *const c_char,
        *const c_char,
        c_uint,
        c_uint,
        c_uint,
    ) -> LLVMTargetMachineRef,
    dispose_target_machine: unsafe extern "C" fn(LLVMTargetMachineRef),
    create_pass_builder_options: unsafe extern "C" fn() -> LLVMPassBuilderOptionsRef,
    dispose_pass_builder_options: unsafe extern "C" fn(LLVMPassBuilderOptionsRef),
    run_passes: unsafe extern "C" fn(
        LLVMModuleRef,
        *const c_char,
        LLVMTargetMachineRef,
        LLVMPassBuilderOptionsRef,
    ) -> LLVMErrorRef,
    get_error_message: unsafe extern "C" fn(LLVMErrorRef) -> *mut c_char,
    dispose_error_message: unsafe extern "C" fn(*mut c_char),
    emit_to_file: unsafe extern "C" fn(
        LLVMTargetMachineRef,
        LLVMModuleRef,
        *const c_char,
        c_uint,
        *mut *mut c_char,
    ) -> c_int,
    set_target: unsafe extern "C" fn(LLVMModuleRef, *const c_char),
}

unsafe impl Send for LlvmApi {}
unsafe impl Sync for LlvmApi {}

static LLVM_API: OnceLock<Result<LlvmApi, String>> = OnceLock::new();

unsafe fn load_sym<T>(handle: *mut c_void, name: &str) -> Result<T, String> {
    let cname = CString::new(name).unwrap();
    let ptr = unsafe { dlsym(handle, cname.as_ptr()) };
    if ptr.is_null() {
        return Err(format!("missing symbol `{}` in libLLVM.dylib", name));
    }
    Ok(unsafe { core::mem::transmute_copy(&ptr) })
}

fn get_llvm_api() -> Result<&'static LlvmApi, String> {
    LLVM_API
        .get_or_init(|| {
            let candidates = [
                "/opt/homebrew/opt/llvm/lib/libLLVM.dylib",
                "/opt/homebrew/opt/llvm@22/lib/libLLVM.dylib",
                "/opt/homebrew/opt/llvm@20/lib/libLLVM.dylib",
                "/usr/local/opt/llvm/lib/libLLVM.dylib",
                "libLLVM.dylib",
                "libLLVM.so",
            ];
            let mut handle = core::ptr::null_mut();
            for cand in candidates {
                let cpath = CString::new(cand).unwrap();
                let h = unsafe { dlopen(cpath.as_ptr(), RTLD_LAZY | RTLD_LOCAL) };
                if !h.is_null() {
                    handle = h;
                    break;
                }
            }
            if handle.is_null() {
                return Err("unable to dlopen libLLVM.dylib".into());
            }
            let api = unsafe {
                LlvmApi {
                    init_aarch64_target_info: load_sym(handle, "LLVMInitializeAArch64TargetInfo")?,
                    init_aarch64_target: load_sym(handle, "LLVMInitializeAArch64Target")?,
                    init_aarch64_target_mc: load_sym(handle, "LLVMInitializeAArch64TargetMC")?,
                    init_aarch64_asm_printer: load_sym(handle, "LLVMInitializeAArch64AsmPrinter")?,
                    init_aarch64_asm_parser: load_sym(handle, "LLVMInitializeAArch64AsmParser")?,
                    context_create: load_sym(handle, "LLVMContextCreate")?,
                    context_dispose: load_sym(handle, "LLVMContextDispose")?,
                    create_mem_buf: load_sym(handle, "LLVMCreateMemoryBufferWithMemoryRangeCopy")?,
                    parse_ir_in_context: load_sym(handle, "LLVMParseIRInContext")?,
                    dispose_module: load_sym(handle, "LLVMDisposeModule")?,
                    dispose_message: load_sym(handle, "LLVMDisposeMessage")?,
                    get_default_triple: load_sym(handle, "LLVMGetDefaultTargetTriple")?,
                    get_host_cpu_name: load_sym(handle, "LLVMGetHostCPUName")?,
                    get_host_cpu_features: load_sym(handle, "LLVMGetHostCPUFeatures")?,
                    get_target_from_triple: load_sym(handle, "LLVMGetTargetFromTriple")?,
                    create_target_machine: load_sym(handle, "LLVMCreateTargetMachine")?,
                    dispose_target_machine: load_sym(handle, "LLVMDisposeTargetMachine")?,
                    create_pass_builder_options: load_sym(handle, "LLVMCreatePassBuilderOptions")?,
                    dispose_pass_builder_options: load_sym(handle, "LLVMDisposePassBuilderOptions")?,
                    run_passes: load_sym(handle, "LLVMRunPasses")?,
                    get_error_message: load_sym(handle, "LLVMGetErrorMessage")?,
                    dispose_error_message: load_sym(handle, "LLVMDisposeErrorMessage")?,
                    emit_to_file: load_sym(handle, "LLVMTargetMachineEmitToFile")?,
                    set_target: load_sym(handle, "LLVMSetTarget")?,
                }
            };
            unsafe {
                (api.init_aarch64_target_info)();
                (api.init_aarch64_target)();
                (api.init_aarch64_target_mc)();
                (api.init_aarch64_asm_printer)();
                (api.init_aarch64_asm_parser)();
            }
            Ok(api)
        })
        .as_ref()
        .map_err(|e| e.clone())
}

/// Parses LLVM IR, runs LLVM 22 New Pass Manager (`default<O3>` or `default<O0>`), and emits
/// a native object file completely IN-PROCESS via `libLLVM.dylib` — zero `llc`/`opt`/`clang` forks!
pub fn compile_ir_in_process(ir: &str, obj_out: &Path, pass_pipeline: &str) -> Result<(), String> {
    let api = get_llvm_api()?;

    unsafe {
        let ctx = (api.context_create)();
        let buf_name = CString::new("zelo_module").unwrap();
        let mem_buf = (api.create_mem_buf)(ir.as_ptr() as *const c_char, ir.len(), buf_name.as_ptr(), 0);

        let mut module: LLVMModuleRef = core::ptr::null_mut();
        let mut err_msg: *mut c_char = core::ptr::null_mut();
        let parse_rc = (api.parse_ir_in_context)(ctx, mem_buf, &mut module, &mut err_msg);
        if parse_rc != 0 {
            let msg = if !err_msg.is_null() {
                let s = CStr::from_ptr(err_msg).to_string_lossy().into_owned();
                (api.dispose_message)(err_msg);
                s
            } else {
                "LLVMParseIRInContext failed".into()
            };
            (api.context_dispose)(ctx);
            return Err(format!("LLVM IR parse error: {}", msg));
        }

        let triple_ptr = (api.get_default_triple)();
        let cpu_ptr = (api.get_host_cpu_name)();
        let feat_ptr = (api.get_host_cpu_features)();
        (api.set_target)(module, triple_ptr);

        let mut target: LLVMTargetRef = core::ptr::null_mut();
        let mut tgt_err: *mut c_char = core::ptr::null_mut();
        if (api.get_target_from_triple)(triple_ptr, &mut target, &mut tgt_err) != 0 {
            let msg = if !tgt_err.is_null() {
                let s = CStr::from_ptr(tgt_err).to_string_lossy().into_owned();
                (api.dispose_message)(tgt_err);
                s
            } else {
                "LLVMGetTargetFromTriple failed".into()
            };
            (api.dispose_message)(triple_ptr);
            (api.dispose_message)(cpu_ptr);
            (api.dispose_message)(feat_ptr);
            (api.dispose_module)(module);
            (api.context_dispose)(ctx);
            return Err(msg);
        }

        // LLVMCodeGenLevelAggressive = 3, LLVMRelocPIC = 2, LLVMCodeModelDefault = 0
        let cg_level = if pass_pipeline.contains("O0") { 0 } else { 3 };
        let tm = (api.create_target_machine)(target, triple_ptr, cpu_ptr, feat_ptr, cg_level, 2, 0);

        let pb_opts = (api.create_pass_builder_options)();
        let c_passes = CString::new(pass_pipeline).unwrap();
        let pass_err = (api.run_passes)(module, c_passes.as_ptr(), tm, pb_opts);
        (api.dispose_pass_builder_options)(pb_opts);
        if !pass_err.is_null() {
            let em = (api.get_error_message)(pass_err);
            let s = CStr::from_ptr(em).to_string_lossy().into_owned();
            (api.dispose_error_message)(em);
            (api.dispose_target_machine)(tm);
            (api.dispose_message)(triple_ptr);
            (api.dispose_message)(cpu_ptr);
            (api.dispose_message)(feat_ptr);
            (api.dispose_module)(module);
            (api.context_dispose)(ctx);
            return Err(format!("LLVMRunPasses failed: {}", s));
        }

        let c_out = CString::new(obj_out.to_str().ok_or("invalid output path")?).unwrap();
        let mut emit_err: *mut c_char = core::ptr::null_mut();
        // LLVMObjectFile = 1
        let emit_rc = (api.emit_to_file)(tm, module, c_out.as_ptr(), 1, &mut emit_err);

        (api.dispose_target_machine)(tm);
        (api.dispose_message)(triple_ptr);
        (api.dispose_message)(cpu_ptr);
        (api.dispose_message)(feat_ptr);
        (api.dispose_module)(module);
        (api.context_dispose)(ctx);

        if emit_rc != 0 {
            let msg = if !emit_err.is_null() {
                let s = CStr::from_ptr(emit_err).to_string_lossy().into_owned();
                (api.dispose_message)(emit_err);
                s
            } else {
                "LLVMTargetMachineEmitToFile failed".into()
            };
            return Err(msg);
        }
    }

    Ok(())
}
