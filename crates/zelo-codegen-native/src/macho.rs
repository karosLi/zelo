use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::arm64::{patch_got_adrp_ldr, Arm64Asm, CompiledArm64, ExternDylib};
use crate::sha256::sha256;

/// Compiles and caches `libzelo_rt_<sha256>.dylib` inside `cache_dir` so Direct ARM64 Mach-O
/// and `MAP_JIT` runs share a single precompiled native SIMD runtime dylib.
pub fn ensure_runtime_dylib(rt_c_path: &Path, cache_dir: &Path) -> Result<PathBuf, String> {
    let src = fs::read(rt_c_path)
        .map_err(|e| format!("failed to read runtime `{}`: {}", rt_c_path.display(), e))?;
    let digest = sha256(&src);
    let mut hex = String::with_capacity(16);
    for b in &digest[0..8] {
        use std::fmt::Write as _;
        let _ = write!(hex, "{:02x}", b);
    }
    let _ = fs::create_dir_all(cache_dir);
    let dylib_path = cache_dir.join(format!("libzelo_rt_{}.dylib", hex));
    if dylib_path.exists() {
        return Ok(dylib_path);
    }
    let abs_dylib = if dylib_path.is_absolute() {
        dylib_path.clone()
    } else {
        std::env::current_dir()
            .map_err(|e| e.to_string())?
            .join(&dylib_path)
    };
    let tmp_path = cache_dir.join(format!("libzelo_rt_{}.tmp.{}.dylib", hex, std::process::id()));
    let status = Command::new("/usr/bin/clang")
        .args(["-O3", "-mcpu=native", "-dynamiclib"])
        .arg(rt_c_path)
        .arg("-install_name")
        .arg(&abs_dylib)
        .arg("-o")
        .arg(&tmp_path)
        .status()
        .map_err(|e| format!("failed to invoke clang for libzelo_rt.dylib: {}", e))?;
    if !status.success() {
        let _ = fs::remove_file(&tmp_path);
        return Err("clang failed to build cached libzelo_rt.dylib".into());
    }
    let _ = fs::rename(&tmp_path, &dylib_path);
    Ok(abs_dylib)
}

/// Emits a standalone, spec-compliant, ad-hoc signed macOS ARM64 Mach-O 64-bit executable
/// directly from pure Rust — ZERO `clang`, ZERO `ld`, ZERO `codesign` subprocesses!
///
/// Layout:
/// - `__PAGEZERO` (`vmaddr = 0`, `vmsize = 0x1_0000_0000`)
/// - `__TEXT` (`vmaddr = 0x1_0000_0000`, `vmsize = align_16k(header + cmds + code)`, `RX`)
///   - Section `__text` containing `compiled.bytes`
/// - `__LINKEDIT` (`vmaddr = 0x1_0000_0000 + text_size`, `vmsize = 0x4000`, `R`)
///   - Embedded `LC_CODE_SIGNATURE` SuperBlob (`CSMAGIC_EMBEDDED_SIGNATURE` + `CSMAGIC_CODEDIRECTORY`,
///     `CS_ADHOC | CS_LINKER_SIGNED`, 4 KiB SHA-256 page hashes)
pub fn emit_macos_arm64_macho(compiled: &CompiledArm64, out_path: &Path) -> Result<usize, String> {
    emit_macos_arm64_macho_with_rt(compiled, out_path, None)
}

pub fn emit_macos_arm64_macho_with_rt(
    compiled: &CompiledArm64,
    out_path: &Path,
    rt_dylib_path: Option<&Path>,
) -> Result<usize, String> {
    if !compiled.extern_imports.is_empty() {
        return emit_macos_arm64_macho_dynamic(compiled, out_path, rt_dylib_path);
    }
    const PAGE_SIZE: usize = 0x4000; // 16 KiB ARM64 page size
    const CS_PAGE_SIZE: usize = 0x1000; // 4 KiB code-signing page size
    const VM_TEXT: u64 = 0x0000_0001_0000_0000;

    // Build Load Commands buffer first so we know exact `sizeofcmds` and `__text` offset
    let dylinker_path = b"/usr/lib/dyld\0";
    let dylinker_cmdsize = align8(12 + dylinker_path.len()) as u32;

    let dylib_path = b"/usr/lib/libSystem.B.dylib\0";
    let dylib_cmdsize = align8(24 + dylib_path.len()) as u32;

    // Load command sizes:
    // 0: LC_SEGMENT_64 __PAGEZERO (72)
    // 1: LC_SEGMENT_64 __TEXT + 1 section (72 + 80 = 152)
    // 2: LC_SEGMENT_64 __LINKEDIT (72)
    // 3: LC_DYLD_INFO_ONLY (48)
    // 4: LC_SYMTAB (24)
    // 5: LC_DYSYMTAB (80)
    // 6: LC_LOAD_DYLINKER (dylinker_cmdsize)
    // 7: LC_UUID (24)
    // 8: LC_BUILD_VERSION (24)
    // 9: LC_MAIN (24)
    // 10: LC_LOAD_DYLIB (dylib_cmdsize)
    // 11: LC_CODE_SIGNATURE (16)
    let ncmds: u32 = 12;
    let sizeofcmds: u32 = 72 + 152 + 72 + 48 + 24 + 80 + dylinker_cmdsize + 24 + 24 + 24 + dylib_cmdsize + 16;
    let header_end = 32 + sizeofcmds as usize;
    let text_file_off = align16(header_end);
    let entry_file_off = text_file_off + compiled.main_offset;
    let text_raw_end = text_file_off + compiled.bytes.len();
    let text_seg_size = align_up(text_raw_end, PAGE_SIZE);

    // Pre-calculate CodeSignature size for `code_limit = text_seg_size`
    let ident = out_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("zelo_bin");
    let ident_bytes = format!("{}\0", ident).into_bytes();
    let n_code_slots = (text_seg_size + CS_PAGE_SIZE - 1) / CS_PAGE_SIZE;
    let cd_header_len = 88usize; // CodeDirectory v0x20400 (with execSegBase/Limit/Flags)
    let cd_ident_off = cd_header_len;
    let cd_hash_off = cd_ident_off + ident_bytes.len();
    let cd_len = cd_hash_off + n_code_slots * 32;
    let superblob_len = 12 + 8 + cd_len; // SuperBlob header (12) + 1 BlobIndex (8) + CodeDirectory

    let linkedit_file_off = text_seg_size;
    let linkedit_file_size = align16(superblob_len);
    let linkedit_vm_size = align_up(linkedit_file_size.max(1), PAGE_SIZE);

    let mut buf = vec![0u8; text_seg_size + linkedit_file_size];

    // --- Mach-O 64 Header (32 bytes) ---
    let mut p = 0usize;
    write_u32(&mut buf, &mut p, 0xfeed_facf); // MH_MAGIC_64
    write_u32(&mut buf, &mut p, 0x0100_000c); // CPU_TYPE_ARM64
    write_u32(&mut buf, &mut p, 0x0000_0000); // CPU_SUBTYPE_ARM64_ALL
    write_u32(&mut buf, &mut p, 2);           // MH_EXECUTE
    write_u32(&mut buf, &mut p, ncmds);
    write_u32(&mut buf, &mut p, sizeofcmds);
    write_u32(&mut buf, &mut p, 0x0020_0085); // MH_NOUNDEFS | MH_DYLDLINK | MH_TWOLEVEL | MH_PIE
    write_u32(&mut buf, &mut p, 0);           // reserved

    // 0: LC_SEGMENT_64 __PAGEZERO
    write_segment_64(&mut buf, &mut p, "__PAGEZERO", 0, VM_TEXT, 0, 0, 0, 0, 0);

    // 1: LC_SEGMENT_64 __TEXT + __text section
    write_u32(&mut buf, &mut p, 0x19); // LC_SEGMENT_64
    write_u32(&mut buf, &mut p, 152);
    write_fixed_str(&mut buf, &mut p, "__TEXT", 16);
    write_u64(&mut buf, &mut p, VM_TEXT);
    write_u64(&mut buf, &mut p, text_seg_size as u64);
    write_u64(&mut buf, &mut p, 0);
    write_u64(&mut buf, &mut p, text_seg_size as u64);
    write_u32(&mut buf, &mut p, 5); // maxprot RX
    write_u32(&mut buf, &mut p, 5); // initprot RX
    write_u32(&mut buf, &mut p, 1); // nsects
    write_u32(&mut buf, &mut p, 0); // flags
    // Section __text (80 bytes)
    write_fixed_str(&mut buf, &mut p, "__text", 16);
    write_fixed_str(&mut buf, &mut p, "__TEXT", 16);
    write_u64(&mut buf, &mut p, VM_TEXT + text_file_off as u64);
    write_u64(&mut buf, &mut p, compiled.bytes.len() as u64);
    write_u32(&mut buf, &mut p, text_file_off as u32);
    write_u32(&mut buf, &mut p, 2); // align 2^2 = 4
    write_u32(&mut buf, &mut p, 0); // reloff
    write_u32(&mut buf, &mut p, 0); // nreloc
    write_u32(&mut buf, &mut p, 0x8000_0400); // S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS
    write_u32(&mut buf, &mut p, 0);
    write_u32(&mut buf, &mut p, 0);
    write_u32(&mut buf, &mut p, 0);

    // 2: LC_SEGMENT_64 __LINKEDIT
    write_segment_64(
        &mut buf,
        &mut p,
        "__LINKEDIT",
        VM_TEXT + text_seg_size as u64,
        linkedit_vm_size as u64,
        linkedit_file_off as u64,
        linkedit_file_size as u64,
        1,
        1,
        0,
    );

    // 3: LC_DYLD_INFO_ONLY (all zero offsets — zero dynamic relocations needed!)
    write_u32(&mut buf, &mut p, 0x8000_0022);
    write_u32(&mut buf, &mut p, 48);
    for _ in 0..10 {
        write_u32(&mut buf, &mut p, 0);
    }

    // 4: LC_SYMTAB (empty)
    write_u32(&mut buf, &mut p, 0x2);
    write_u32(&mut buf, &mut p, 24);
    write_u32(&mut buf, &mut p, 0);
    write_u32(&mut buf, &mut p, 0);
    write_u32(&mut buf, &mut p, 0);
    write_u32(&mut buf, &mut p, 0);

    // 5: LC_DYSYMTAB (empty)
    write_u32(&mut buf, &mut p, 0xb);
    write_u32(&mut buf, &mut p, 80);
    for _ in 0..18 {
        write_u32(&mut buf, &mut p, 0);
    }

    // 6: LC_LOAD_DYLINKER
    let dl_start = p;
    write_u32(&mut buf, &mut p, 0xe);
    write_u32(&mut buf, &mut p, dylinker_cmdsize);
    write_u32(&mut buf, &mut p, 12);
    buf[p..p + dylinker_path.len()].copy_from_slice(dylinker_path);
    p = dl_start + dylinker_cmdsize as usize;

    // 7: LC_UUID (deterministic SHA-256 prefix of code bytes)
    let code_hash = sha256(&compiled.bytes);
    write_u32(&mut buf, &mut p, 0x1b);
    write_u32(&mut buf, &mut p, 24);
    buf[p..p + 16].copy_from_slice(&code_hash[0..16]);
    p += 16;

    // 8: LC_BUILD_VERSION (macOS 15.0 minos, 15.0 sdk)
    write_u32(&mut buf, &mut p, 0x32);
    write_u32(&mut buf, &mut p, 24);
    write_u32(&mut buf, &mut p, 1);          // PLATFORM_MACOS
    write_u32(&mut buf, &mut p, 0x000f_0000); // minos 15.0.0
    write_u32(&mut buf, &mut p, 0x000f_0000); // sdk 15.0.0
    write_u32(&mut buf, &mut p, 0);          // ntools

    // 9: LC_MAIN
    write_u32(&mut buf, &mut p, 0x8000_0028);
    write_u32(&mut buf, &mut p, 24);
    write_u64(&mut buf, &mut p, entry_file_off as u64);
    write_u64(&mut buf, &mut p, 0);

    // 10: LC_LOAD_DYLIB `/usr/lib/libSystem.B.dylib`
    let dy_start = p;
    write_u32(&mut buf, &mut p, 0xc);
    write_u32(&mut buf, &mut p, dylib_cmdsize);
    write_u32(&mut buf, &mut p, 24); // name offset
    write_u32(&mut buf, &mut p, 2);  // timestamp
    write_u32(&mut buf, &mut p, 0x054c_0000); // current version
    write_u32(&mut buf, &mut p, 0x0001_0000); // compat version 1.0.0
    buf[p..p + dylib_path.len()].copy_from_slice(dylib_path);
    p = dy_start + dylib_cmdsize as usize;

    // 11: LC_CODE_SIGNATURE
    write_u32(&mut buf, &mut p, 0x1d);
    write_u32(&mut buf, &mut p, 16);
    write_u32(&mut buf, &mut p, linkedit_file_off as u32);
    write_u32(&mut buf, &mut p, superblob_len as u32);

    debug_assert_eq!(p, header_end);

    // Copy ARM64 machine code + rodata into `__TEXT,__text`
    buf[text_file_off..text_file_off + compiled.bytes.len()].copy_from_slice(&compiled.bytes);

    // --- Build Embedded SHA-256 Ad-Hoc Code Signature in `__LINKEDIT` (Big-Endian!) ---
    let mut sp = linkedit_file_off;
    // CS_SuperBlob (12 bytes)
    write_be_u32(&mut buf, &mut sp, 0xfade_0cc0); // CSMAGIC_EMBEDDED_SIGNATURE
    write_be_u32(&mut buf, &mut sp, superblob_len as u32);
    write_be_u32(&mut buf, &mut sp, 1); // count = 1 (CodeDirectory)
    // CS_BlobIndex (8 bytes)
    write_be_u32(&mut buf, &mut sp, 0);  // CSSLOT_CODEDIRECTORY
    write_be_u32(&mut buf, &mut sp, 20); // offset from start of SuperBlob

    // CS_CodeDirectory v0x20400 (88-byte header + ident + n_code_slots * 32-byte SHA-256 hashes)
    write_be_u32(&mut buf, &mut sp, 0xfade_0c02); // CSMAGIC_CODEDIRECTORY
    write_be_u32(&mut buf, &mut sp, cd_len as u32);
    write_be_u32(&mut buf, &mut sp, 0x0002_0400); // version 2.4.0 (execSeg support)
    write_be_u32(&mut buf, &mut sp, 0x0002_0002); // CS_ADHOC | CS_LINKER_SIGNED
    write_be_u32(&mut buf, &mut sp, cd_hash_off as u32);
    write_be_u32(&mut buf, &mut sp, cd_ident_off as u32);
    write_be_u32(&mut buf, &mut sp, 0); // nSpecialSlots
    write_be_u32(&mut buf, &mut sp, n_code_slots as u32);
    write_be_u32(&mut buf, &mut sp, text_seg_size as u32); // codeLimit
    buf[sp] = 32; // hashSize = SHA-256 (32 bytes)
    buf[sp + 1] = 2; // hashType = CS_HASHTYPE_SHA256
    buf[sp + 2] = 0; // platform
    buf[sp + 3] = 12; // pageSize = log2(4096) = 12
    sp += 4;
    write_be_u32(&mut buf, &mut sp, 0); // spare2
    write_be_u32(&mut buf, &mut sp, 0); // scatterOffset
    write_be_u32(&mut buf, &mut sp, 0); // teamOffset
    write_be_u32(&mut buf, &mut sp, 0); // spare3
    write_be_u64(&mut buf, &mut sp, 0); // codeLimit64
    write_be_u64(&mut buf, &mut sp, 0); // execSegBase (file offset of __TEXT = 0)
    write_be_u64(&mut buf, &mut sp, text_seg_size as u64); // execSegLimit
    write_be_u64(&mut buf, &mut sp, 0x1); // execSegFlags = CS_EXECSEG_MAIN_BINARY

    // Identifier string
    buf[sp..sp + ident_bytes.len()].copy_from_slice(&ident_bytes);
    sp += ident_bytes.len();

    // Hash every 4 KiB page from 0..text_seg_size
    for slot in 0..n_code_slots {
        let start = slot * CS_PAGE_SIZE;
        let end = (start + CS_PAGE_SIZE).min(text_seg_size);
        let digest = sha256(&buf[start..end]);
        buf[sp..sp + 32].copy_from_slice(&digest);
        sp += 32;
    }

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    fs::write(out_path, &buf).map_err(|e| format!("failed to write Mach-O `{}`: {}", out_path.display(), e))?;
    let mut perms = fs::metadata(out_path)
        .map_err(|e| e.to_string())?
        .permissions();
    perms.set_mode(0o755);
    fs::set_permissions(out_path, perms).map_err(|e| e.to_string())?;

    Ok(buf.len())
}

fn push_uleb128(out: &mut Vec<u8>, mut val: u64) {
    loop {
        let mut byte = (val & 0x7f) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if val == 0 {
            break;
        }
    }
}

fn resolve_dylib_install_path(
    dylib: &ExternDylib,
    rt_dylib_path: Option<&Path>,
) -> Result<String, String> {
    match dylib {
        ExternDylib::LibSystem => Ok("/usr/lib/libSystem.B.dylib".to_string()),
        ExternDylib::ZeloRuntime => {
            let p = rt_dylib_path
                .ok_or_else(|| "libzelo_rt.dylib path required for dynamic Mach-O".to_string())?;
            Ok(p.to_string_lossy().into_owned())
        }
        ExternDylib::DylibPath(p) => Ok(p.clone()),
        ExternDylib::Framework(name) => Ok(format!(
            "/System/Library/Frameworks/{}.framework/{}",
            name, name
        )),
    }
}

/// Emits a 4-segment (`__PAGEZERO`, `__TEXT`, `__DATA` with `__got`, `__LINKEDIT`)
/// ad-hoc signed macOS ARM64 Mach-O 64-bit executable with `LC_DYLD_INFO_ONLY` non-lazy
/// GOT bindings against `/usr/lib/libSystem.B.dylib`, cached `libzelo_rt.dylib`, and any
/// `@link`/`@link_framework` libraries — ZERO `ld`, ZERO `codesign` subprocesses!
fn emit_macos_arm64_macho_dynamic(
    compiled: &CompiledArm64,
    out_path: &Path,
    rt_dylib_path: Option<&Path>,
) -> Result<usize, String> {
    const PAGE_SIZE: usize = 0x4000;
    const CS_PAGE_SIZE: usize = 0x1000;
    const VM_TEXT: u64 = 0x0000_0001_0000_0000;

    // Ordinal 1 is always libSystem.B.dylib
    let mut dylib_paths: Vec<String> = vec!["/usr/lib/libSystem.B.dylib".to_string()];
    let mut import_ordinals: Vec<u64> = Vec::with_capacity(compiled.extern_imports.len());
    for imp in &compiled.extern_imports {
        let p = resolve_dylib_install_path(&imp.dylib, rt_dylib_path)?;
        let ord = if let Some(pos) = dylib_paths.iter().position(|x| x == &p) {
            (pos + 1) as u64
        } else {
            dylib_paths.push(p);
            dylib_paths.len() as u64
        };
        import_ordinals.push(ord);
    }

    let dylinker_path = b"/usr/lib/dyld\0";
    let dylinker_cmdsize = align8(12 + dylinker_path.len()) as u32;
    let dylib_cmdsizes: Vec<u32> = dylib_paths
        .iter()
        .map(|s| align8(24 + s.len() + 1) as u32)
        .collect();
    let total_dylib_cmds_size: u32 = dylib_cmdsizes.iter().sum();

    // Load commands:
    // 0: __PAGEZERO (72)
    // 1: __TEXT + __text (152)
    // 2: __DATA + __got (152)
    // 3: __LINKEDIT (72)
    // 4: LC_DYLD_INFO_ONLY (48)
    // 5: LC_SYMTAB (24)
    // 6: LC_DYSYMTAB (80)
    // 7: LC_LOAD_DYLINKER (dylinker_cmdsize)
    // 8: LC_UUID (24)
    // 9: LC_BUILD_VERSION (24)
    // 10: LC_MAIN (24)
    // 11..11+N: LC_LOAD_DYLIB (total_dylib_cmds_size)
    // last: LC_CODE_SIGNATURE (16)
    let ncmds: u32 = 12 + dylib_paths.len() as u32;
    let sizeofcmds: u32 = 72
        + 152
        + 152
        + 72
        + 48
        + 24
        + 80
        + dylinker_cmdsize
        + 24
        + 24
        + 24
        + total_dylib_cmds_size
        + 16;
    let header_end = 32 + sizeofcmds as usize;
    let text_file_off = align16(header_end);
    let entry_file_off = text_file_off + compiled.main_offset;
    let text_raw_end = text_file_off + compiled.bytes.len();
    let text_seg_size = align_up(text_raw_end, PAGE_SIZE);

    let data_file_off = text_seg_size;
    let data_seg_size = PAGE_SIZE;
    let got_size = compiled.extern_imports.len() * 8;
    let data_vm = VM_TEXT + text_seg_size as u64;

    // Build LC_DYLD_INFO_ONLY bind opcodes for non-lazy GOT pointers in __DATA (seg idx 2)
    let mut bind_bytes: Vec<u8> = Vec::with_capacity(compiled.extern_imports.len() * 32 + 16);
    bind_bytes.push(0x51); // BIND_OPCODE_SET_TYPE_IMM | BIND_TYPE_POINTER
    bind_bytes.push(0x72); // BIND_OPCODE_SET_SEGMENT_AND_OFFSET_ULEB | seg_idx=2 (__DATA)
    bind_bytes.push(0x00); // offset = 0
    for (imp, &ord) in compiled.extern_imports.iter().zip(import_ordinals.iter()) {
        if ord <= 15 {
            bind_bytes.push(0x10 | (ord as u8)); // BIND_OPCODE_SET_DYLIB_ORDINAL_IMM
        } else {
            bind_bytes.push(0x20); // BIND_OPCODE_SET_DYLIB_ORDINAL_ULEB
            push_uleb128(&mut bind_bytes, ord);
        }
        bind_bytes.push(0x40); // BIND_OPCODE_SET_SYMBOL_TRAILING_FLAGS_IMM(0)
        bind_bytes.push(b'_');
        bind_bytes.extend_from_slice(imp.c_symbol.as_bytes());
        bind_bytes.push(0);
        bind_bytes.push(0x90); // BIND_OPCODE_DO_BIND (auto-advances offset by 8)
    }
    bind_bytes.push(0x00); // BIND_OPCODE_DONE
    while bind_bytes.len() % 8 != 0 {
        bind_bytes.push(0);
    }

    let linkedit_file_off = text_seg_size + data_seg_size;
    let cs_off = align16(linkedit_file_off + bind_bytes.len());

    let ident = out_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("zelo_bin");
    let ident_bytes = format!("{}\0", ident).into_bytes();
    let n_code_slots = (cs_off + CS_PAGE_SIZE - 1) / CS_PAGE_SIZE;
    let cd_header_len = 88usize;
    let cd_ident_off = cd_header_len;
    let cd_hash_off = cd_ident_off + ident_bytes.len();
    let cd_len = cd_hash_off + n_code_slots * 32;
    let superblob_len = 12 + 8 + cd_len;

    let total_size = cs_off + align16(superblob_len);
    let linkedit_file_size = total_size - linkedit_file_off;
    let linkedit_vm_size = align_up(linkedit_file_size.max(1), PAGE_SIZE);

    let mut buf = vec![0u8; total_size];
    let mut p = 0usize;
    write_u32(&mut buf, &mut p, 0xfeed_facf); // MH_MAGIC_64
    write_u32(&mut buf, &mut p, 0x0100_000c); // CPU_TYPE_ARM64
    write_u32(&mut buf, &mut p, 0x0000_0000); // CPU_SUBTYPE_ARM64_ALL
    write_u32(&mut buf, &mut p, 2);           // MH_EXECUTE
    write_u32(&mut buf, &mut p, ncmds);
    write_u32(&mut buf, &mut p, sizeofcmds);
    write_u32(&mut buf, &mut p, 0x0020_0085); // MH_NOUNDEFS | MH_DYLDLINK | MH_TWOLEVEL | MH_PIE
    write_u32(&mut buf, &mut p, 0);

    // 0: __PAGEZERO
    write_segment_64(&mut buf, &mut p, "__PAGEZERO", 0, VM_TEXT, 0, 0, 0, 0, 0);

    // 1: __TEXT + __text
    write_u32(&mut buf, &mut p, 0x19);
    write_u32(&mut buf, &mut p, 152);
    write_fixed_str(&mut buf, &mut p, "__TEXT", 16);
    write_u64(&mut buf, &mut p, VM_TEXT);
    write_u64(&mut buf, &mut p, text_seg_size as u64);
    write_u64(&mut buf, &mut p, 0);
    write_u64(&mut buf, &mut p, text_seg_size as u64);
    write_u32(&mut buf, &mut p, 5);
    write_u32(&mut buf, &mut p, 5);
    write_u32(&mut buf, &mut p, 1);
    write_u32(&mut buf, &mut p, 0);
    write_fixed_str(&mut buf, &mut p, "__text", 16);
    write_fixed_str(&mut buf, &mut p, "__TEXT", 16);
    write_u64(&mut buf, &mut p, VM_TEXT + text_file_off as u64);
    write_u64(&mut buf, &mut p, compiled.bytes.len() as u64);
    write_u32(&mut buf, &mut p, text_file_off as u32);
    write_u32(&mut buf, &mut p, 2);
    write_u32(&mut buf, &mut p, 0);
    write_u32(&mut buf, &mut p, 0);
    write_u32(&mut buf, &mut p, 0x8000_0400);
    write_u32(&mut buf, &mut p, 0);
    write_u32(&mut buf, &mut p, 0);
    write_u32(&mut buf, &mut p, 0);

    // 2: __DATA + __got (S_NON_LAZY_SYMBOL_POINTERS = 0x6)
    write_u32(&mut buf, &mut p, 0x19);
    write_u32(&mut buf, &mut p, 152);
    write_fixed_str(&mut buf, &mut p, "__DATA", 16);
    write_u64(&mut buf, &mut p, data_vm);
    write_u64(&mut buf, &mut p, data_seg_size as u64);
    write_u64(&mut buf, &mut p, data_file_off as u64);
    write_u64(&mut buf, &mut p, data_seg_size as u64);
    write_u32(&mut buf, &mut p, 3); // RW
    write_u32(&mut buf, &mut p, 3); // RW
    write_u32(&mut buf, &mut p, 1);
    write_u32(&mut buf, &mut p, 0);
    write_fixed_str(&mut buf, &mut p, "__got", 16);
    write_fixed_str(&mut buf, &mut p, "__DATA", 16);
    write_u64(&mut buf, &mut p, data_vm);
    write_u64(&mut buf, &mut p, got_size as u64);
    write_u32(&mut buf, &mut p, data_file_off as u32);
    write_u32(&mut buf, &mut p, 3); // align 2^3 = 8
    write_u32(&mut buf, &mut p, 0);
    write_u32(&mut buf, &mut p, 0);
    write_u32(&mut buf, &mut p, 0x6); // S_NON_LAZY_SYMBOL_POINTERS
    write_u32(&mut buf, &mut p, 0);
    write_u32(&mut buf, &mut p, 0);
    write_u32(&mut buf, &mut p, 0);

    // 3: __LINKEDIT
    write_segment_64(
        &mut buf,
        &mut p,
        "__LINKEDIT",
        VM_TEXT + linkedit_file_off as u64,
        linkedit_vm_size as u64,
        linkedit_file_off as u64,
        linkedit_file_size as u64,
        1,
        1,
        0,
    );

    // 4: LC_DYLD_INFO_ONLY
    write_u32(&mut buf, &mut p, 0x8000_0022);
    write_u32(&mut buf, &mut p, 48);
    write_u32(&mut buf, &mut p, 0); // rebase_off
    write_u32(&mut buf, &mut p, 0); // rebase_size
    write_u32(&mut buf, &mut p, linkedit_file_off as u32); // bind_off
    write_u32(&mut buf, &mut p, bind_bytes.len() as u32);  // bind_size
    for _ in 0..6 {
        write_u32(&mut buf, &mut p, 0);
    }

    // 5: LC_SYMTAB (empty)
    write_u32(&mut buf, &mut p, 0x2);
    write_u32(&mut buf, &mut p, 24);
    for _ in 0..4 {
        write_u32(&mut buf, &mut p, 0);
    }

    // 6: LC_DYSYMTAB (empty)
    write_u32(&mut buf, &mut p, 0xb);
    write_u32(&mut buf, &mut p, 80);
    for _ in 0..18 {
        write_u32(&mut buf, &mut p, 0);
    }

    // 7: LC_LOAD_DYLINKER
    let dl_start = p;
    write_u32(&mut buf, &mut p, 0xe);
    write_u32(&mut buf, &mut p, dylinker_cmdsize);
    write_u32(&mut buf, &mut p, 12);
    buf[p..p + dylinker_path.len()].copy_from_slice(dylinker_path);
    p = dl_start + dylinker_cmdsize as usize;

    // 8: LC_UUID
    let code_hash = sha256(&compiled.bytes);
    write_u32(&mut buf, &mut p, 0x1b);
    write_u32(&mut buf, &mut p, 24);
    buf[p..p + 16].copy_from_slice(&code_hash[0..16]);
    p += 16;

    // 9: LC_BUILD_VERSION
    write_u32(&mut buf, &mut p, 0x32);
    write_u32(&mut buf, &mut p, 24);
    write_u32(&mut buf, &mut p, 1);
    write_u32(&mut buf, &mut p, 0x000f_0000);
    write_u32(&mut buf, &mut p, 0x000f_0000);
    write_u32(&mut buf, &mut p, 0);

    // 10: LC_MAIN
    write_u32(&mut buf, &mut p, 0x8000_0028);
    write_u32(&mut buf, &mut p, 24);
    write_u64(&mut buf, &mut p, entry_file_off as u64);
    write_u64(&mut buf, &mut p, 0);

    // 11..: LC_LOAD_DYLIB entries
    for (dy_path, &cmdsize) in dylib_paths.iter().zip(dylib_cmdsizes.iter()) {
        let dy_start = p;
        write_u32(&mut buf, &mut p, 0xc);
        write_u32(&mut buf, &mut p, cmdsize);
        write_u32(&mut buf, &mut p, 24);
        write_u32(&mut buf, &mut p, 2);
        write_u32(&mut buf, &mut p, 0x0001_0000);
        write_u32(&mut buf, &mut p, 0x0001_0000);
        let bytes = dy_path.as_bytes();
        buf[p..p + bytes.len()].copy_from_slice(bytes);
        buf[p + bytes.len()] = 0;
        p = dy_start + cmdsize as usize;
    }

    // last: LC_CODE_SIGNATURE
    write_u32(&mut buf, &mut p, 0x1d);
    write_u32(&mut buf, &mut p, 16);
    write_u32(&mut buf, &mut p, cs_off as u32);
    write_u32(&mut buf, &mut p, superblob_len as u32);
    debug_assert_eq!(p, header_end);

    // Copy code + rodata and patch GOT `adrp`+`ldr` instructions against `data_vm`
    buf[text_file_off..text_file_off + compiled.bytes.len()].copy_from_slice(&compiled.bytes);
    patch_got_adrp_ldr(
        &mut buf,
        text_file_off,
        VM_TEXT,
        data_vm,
        &compiled.got_patches,
    )?;

    // Copy bind opcodes into __LINKEDIT
    buf[linkedit_file_off..linkedit_file_off + bind_bytes.len()].copy_from_slice(&bind_bytes);

    // Build embedded SHA-256 ad-hoc CodeDirectory over 0..cs_off
    let mut sp = cs_off;
    write_be_u32(&mut buf, &mut sp, 0xfade_0cc0);
    write_be_u32(&mut buf, &mut sp, superblob_len as u32);
    write_be_u32(&mut buf, &mut sp, 1);
    write_be_u32(&mut buf, &mut sp, 0);
    write_be_u32(&mut buf, &mut sp, 20);

    write_be_u32(&mut buf, &mut sp, 0xfade_0c02);
    write_be_u32(&mut buf, &mut sp, cd_len as u32);
    write_be_u32(&mut buf, &mut sp, 0x0002_0400);
    write_be_u32(&mut buf, &mut sp, 0x0002_0002);
    write_be_u32(&mut buf, &mut sp, cd_hash_off as u32);
    write_be_u32(&mut buf, &mut sp, cd_ident_off as u32);
    write_be_u32(&mut buf, &mut sp, 0);
    write_be_u32(&mut buf, &mut sp, n_code_slots as u32);
    write_be_u32(&mut buf, &mut sp, cs_off as u32);
    buf[sp] = 32;
    buf[sp + 1] = 2;
    buf[sp + 2] = 0;
    buf[sp + 3] = 12;
    sp += 4;
    write_be_u32(&mut buf, &mut sp, 0);
    write_be_u32(&mut buf, &mut sp, 0);
    write_be_u32(&mut buf, &mut sp, 0);
    write_be_u32(&mut buf, &mut sp, 0);
    write_be_u64(&mut buf, &mut sp, 0);
    write_be_u64(&mut buf, &mut sp, 0);
    write_be_u64(&mut buf, &mut sp, text_seg_size as u64);
    write_be_u64(&mut buf, &mut sp, 0x1);
    buf[sp..sp + ident_bytes.len()].copy_from_slice(&ident_bytes);
    sp += ident_bytes.len();
    for slot in 0..n_code_slots {
        let start = slot * CS_PAGE_SIZE;
        let end = (start + CS_PAGE_SIZE).min(cs_off);
        let digest = sha256(&buf[start..end]);
        buf[sp..sp + 32].copy_from_slice(&digest);
        sp += 32;
    }

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    fs::write(out_path, &buf)
        .map_err(|e| format!("failed to write Mach-O `{}`: {}", out_path.display(), e))?;
    let mut perms = fs::metadata(out_path)
        .map_err(|e| e.to_string())?
        .permissions();
    perms.set_mode(0o755);
    fs::set_permissions(out_path, perms).map_err(|e| e.to_string())?;
    Ok(buf.len())
}

/// Emits a supercompiled macOS ARM64 Mach-O executable directly from verified pure stdout + exit code!
pub fn emit_macos_arm64_supercompiled(
    stdout_bytes: &[u8],
    exit_code: i64,
    out_path: &Path,
) -> Result<usize, String> {
    let mut asm = Arm64Asm::new();
    asm.bind_label("main");
    if !stdout_bytes.is_empty() {
        let ro_off = asm.add_rodata(stdout_bytes);
        asm.movz(0, 1, 0); // fd = stdout
        asm.adr_rodata(1, ro_off);
        asm.mov_imm64(2, stdout_bytes.len() as i64);
        asm.movz(16, 4, 0); // SYS_write
        asm.svc_darwin();
    }
    asm.mov_imm64(0, exit_code & 0xff);
    asm.ret();
    let compiled = asm.finish("main")?;
    emit_macos_arm64_macho(&compiled, out_path)
}

fn write_segment_64(
    buf: &mut [u8],
    p: &mut usize,
    name: &str,
    vmaddr: u64,
    vmsize: u64,
    fileoff: u64,
    filesize: u64,
    maxprot: u32,
    initprot: u32,
    nsects: u32,
) {
    write_u32(buf, p, 0x19); // LC_SEGMENT_64
    write_u32(buf, p, 72);
    write_fixed_str(buf, p, name, 16);
    write_u64(buf, p, vmaddr);
    write_u64(buf, p, vmsize);
    write_u64(buf, p, fileoff);
    write_u64(buf, p, filesize);
    write_u32(buf, p, maxprot);
    write_u32(buf, p, initprot);
    write_u32(buf, p, nsects);
    write_u32(buf, p, 0);
}

fn write_fixed_str(buf: &mut [u8], p: &mut usize, s: &str, len: usize) {
    let b = s.as_bytes();
    let n = b.len().min(len);
    buf[*p..*p + n].copy_from_slice(&b[..n]);
    *p += len;
}

fn write_u32(buf: &mut [u8], p: &mut usize, v: u32) {
    buf[*p..*p + 4].copy_from_slice(&v.to_le_bytes());
    *p += 4;
}

fn write_u64(buf: &mut [u8], p: &mut usize, v: u64) {
    buf[*p..*p + 8].copy_from_slice(&v.to_le_bytes());
    *p += 8;
}

fn write_be_u32(buf: &mut [u8], p: &mut usize, v: u32) {
    buf[*p..*p + 4].copy_from_slice(&v.to_be_bytes());
    *p += 4;
}

fn write_be_u64(buf: &mut [u8], p: &mut usize, v: u64) {
    buf[*p..*p + 8].copy_from_slice(&v.to_be_bytes());
    *p += 8;
}

fn align8(x: usize) -> usize {
    (x + 7) & !7
}

fn align16(x: usize) -> usize {
    (x + 15) & !15
}

fn align_up(x: usize, a: usize) -> usize {
    (x + a - 1) & !(a - 1)
}
