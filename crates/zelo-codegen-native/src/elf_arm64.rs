use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;

#[inline]
fn movz_x(rd: u32, imm16: u16) -> u32 {
    0xD280_0000u32 | ((imm16 as u32) << 5) | (rd & 31)
}

#[inline]
fn movk_x_lsl16(rd: u32, imm16: u16) -> u32 {
    0xF2A0_0000u32 | ((imm16 as u32) << 5) | (rd & 31)
}

#[inline]
fn adr_x(rd: u32, byte_off: i32) -> u32 {
    let immlo = (byte_off as u32) & 0x3;
    let immhi = ((byte_off >> 2) as u32) & 0x7ffff;
    0x1000_0000u32 | (immlo << 29) | (immhi << 5) | (rd & 31)
}

#[inline]
fn branch_rel(byte_off: i32) -> u32 {
    debug_assert!(byte_off & 3 == 0);
    let imm26 = ((byte_off >> 2) as u32) & 0x03ff_ffff;
    0x1400_0000u32 | imm26
}

#[inline]
fn svc0() -> u32 {
    0xD400_0001u32
}

#[inline]
fn put_u32(buf: &mut [u8], off: usize, word: u32) {
    buf[off..off + 4].copy_from_slice(&word.to_le_bytes());
}

/// Direct zero-libc Linux AArch64 (`EM_AARCH64 = 183`) static ELF-64 executable emitter.
///
/// Modes:
/// - `compact == false` (strict gABI clean, non-overlapping headers):
///   - empty stdout: **132 B** (120 B headers + 3 insns)
///   - non-empty stdout `<= 65535 B`: **152 + N B** (120 B headers + 8 insns + payload)
///   - non-empty stdout `> 65535 B`: **156 + N B** (120 B headers + 9 insns + payload)
/// - `compact == true` (`--elf-compact`, header-folded ELF):
///   - empty stdout: **120 B** (exit stub folded into `Ehdr[40..52]`)
///   - non-empty stdout `<= 65535 B`: **132 + N B** (instructions folded into `Ehdr[40..52]`,
///     `Phdr.p_paddr[88..96]`, and `Phdr.p_align[112..120]`, beating Grace's 153 B and TAS golf 135.4 B!)
pub fn emit_linux_arm64_elf_stdout(
    stdout_bytes: &[u8],
    exit_code: i64,
    compact: bool,
    out_path: &Path,
) -> Result<usize, String> {
    const VADDR_BASE: u64 = 0x0040_0000;
    const CODE_OFF: usize = 120; // 64 (Ehdr) + 56 (Phdr)
    const SYS_WRITE: u16 = 64;
    const SYS_EXIT_GROUP: u16 = 94;

    let ec = (exit_code & 0xff) as u16;
    let use_compact = compact && stdout_bytes.len() <= u16::MAX as usize;

    let mut elf = if use_compact {
        if stdout_bytes.is_empty() {
            let mut b = vec![0u8; CODE_OFF];
            write_elf64_headers(&mut b, VADDR_BASE + 40, CODE_OFF as u64);
            // Fold exit stub directly into Ehdr[40..52] (e_shoff + e_flags)
            put_u32(&mut b, 40, movz_x(0, ec));
            put_u32(&mut b, 44, movz_x(8, SYS_EXIT_GROUP));
            put_u32(&mut b, 48, svc0());
            b
        } else {
            let payload_off = 132usize;
            let total = payload_off + stdout_bytes.len();
            let mut b = vec![0u8; total];
            write_elf64_headers(&mut b, VADDR_BASE + 40, total as u64);
            // Ehdr[40..52]: fd=1, x1=payload (44 + 88 = 132), b Phdr.p_paddr (48 + 40 = 88)
            put_u32(&mut b, 40, movz_x(0, 1));
            put_u32(&mut b, 44, adr_x(1, (payload_off - 44) as i32));
            put_u32(&mut b, 48, branch_rel(88 - 48));
            // Phdr.p_paddr[88..96]: x2=len, b Phdr.p_align (92 + 20 = 112)
            put_u32(&mut b, 88, movz_x(2, stdout_bytes.len() as u16));
            put_u32(&mut b, 92, branch_rel(112 - 92));
            // Phdr.p_align[112..120]: SYS_write, svc #0 (falls through to offset 120!)
            put_u32(&mut b, 112, movz_x(8, SYS_WRITE));
            put_u32(&mut b, 116, svc0());
            // Offset 120..132: exit_group(ec)
            put_u32(&mut b, 120, movz_x(0, ec));
            put_u32(&mut b, 124, movz_x(8, SYS_EXIT_GROUP));
            put_u32(&mut b, 128, svc0());
            b[payload_off..].copy_from_slice(stdout_bytes);
            b
        }
    } else if stdout_bytes.is_empty() {
        let total = CODE_OFF + 12;
        let mut b = vec![0u8; total];
        write_elf64_headers(&mut b, VADDR_BASE + CODE_OFF as u64, total as u64);
        put_u32(&mut b, CODE_OFF, movz_x(0, ec));
        put_u32(&mut b, CODE_OFF + 4, movz_x(8, SYS_EXIT_GROUP));
        put_u32(&mut b, CODE_OFF + 8, svc0());
        b
    } else if stdout_bytes.len() <= u16::MAX as usize {
        let payload_off = CODE_OFF + 32; // 152
        let total = payload_off + stdout_bytes.len();
        let mut b = vec![0u8; total];
        write_elf64_headers(&mut b, VADDR_BASE + CODE_OFF as u64, total as u64);
        put_u32(&mut b, CODE_OFF, movz_x(0, 1));
        put_u32(&mut b, CODE_OFF + 4, adr_x(1, (payload_off - (CODE_OFF + 4)) as i32)); // +28
        put_u32(&mut b, CODE_OFF + 8, movz_x(2, stdout_bytes.len() as u16));
        put_u32(&mut b, CODE_OFF + 12, movz_x(8, SYS_WRITE));
        put_u32(&mut b, CODE_OFF + 16, svc0());
        put_u32(&mut b, CODE_OFF + 20, movz_x(0, ec));
        put_u32(&mut b, CODE_OFF + 24, movz_x(8, SYS_EXIT_GROUP));
        put_u32(&mut b, CODE_OFF + 28, svc0());
        b[payload_off..].copy_from_slice(stdout_bytes);
        b
    } else {
        if stdout_bytes.len() > u32::MAX as usize {
            return Err("supercompiled stdout exceeds 4 GiB".to_string());
        }
        let len32 = stdout_bytes.len() as u32;
        let payload_off = CODE_OFF + 36; // 156
        let total = payload_off + stdout_bytes.len();
        let mut b = vec![0u8; total];
        write_elf64_headers(&mut b, VADDR_BASE + CODE_OFF as u64, total as u64);
        put_u32(&mut b, CODE_OFF, movz_x(0, 1));
        put_u32(&mut b, CODE_OFF + 4, adr_x(1, (payload_off - (CODE_OFF + 4)) as i32)); // +32
        put_u32(&mut b, CODE_OFF + 8, movz_x(2, (len32 & 0xffff) as u16));
        put_u32(&mut b, CODE_OFF + 12, movk_x_lsl16(2, (len32 >> 16) as u16));
        put_u32(&mut b, CODE_OFF + 16, movz_x(8, SYS_WRITE));
        put_u32(&mut b, CODE_OFF + 20, svc0());
        put_u32(&mut b, CODE_OFF + 24, movz_x(0, ec));
        put_u32(&mut b, CODE_OFF + 28, movz_x(8, SYS_EXIT_GROUP));
        put_u32(&mut b, CODE_OFF + 32, svc0());
        b[payload_off..].copy_from_slice(stdout_bytes);
        b
    };

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    // Keep clippy/rustc quiet if unused
    let _ = &mut elf;
    fs::write(out_path, &elf).map_err(|e| e.to_string())?;
    let mut perms = fs::metadata(out_path).map_err(|e| e.to_string())?.permissions();
    perms.set_mode(0o755);
    let _ = fs::set_permissions(out_path, perms);
    Ok(elf.len())
}

fn write_elf64_headers(elf: &mut [u8], entry: u64, filesz: u64) {
    const VADDR_BASE: u64 = 0x0040_0000;
    // Elf64_Ehdr (64 bytes)
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2; // ELFCLASS64
    elf[5] = 1; // ELFDATA2LSB
    elf[6] = 1; // EV_CURRENT
    elf[7] = 0; // ELFOSABI_NONE
    elf[16..18].copy_from_slice(&2u16.to_le_bytes());   // ET_EXEC
    elf[18..20].copy_from_slice(&183u16.to_le_bytes()); // EM_AARCH64
    elf[20..24].copy_from_slice(&1u32.to_le_bytes());   // EV_CURRENT
    elf[24..32].copy_from_slice(&entry.to_le_bytes());  // e_entry
    elf[32..40].copy_from_slice(&64u64.to_le_bytes());  // e_phoff
    elf[52..54].copy_from_slice(&64u16.to_le_bytes());  // e_ehsize
    elf[54..56].copy_from_slice(&56u16.to_le_bytes());  // e_phentsize
    elf[56..58].copy_from_slice(&1u16.to_le_bytes());   // e_phnum

    // Elf64_Phdr (56 bytes at offset 64)
    elf[64..68].copy_from_slice(&1u32.to_le_bytes());          // PT_LOAD
    elf[68..72].copy_from_slice(&5u32.to_le_bytes());          // PF_R | PF_X
    elf[72..80].copy_from_slice(&0u64.to_le_bytes());          // p_offset
    elf[80..88].copy_from_slice(&VADDR_BASE.to_le_bytes());    // p_vaddr
    elf[88..96].copy_from_slice(&VADDR_BASE.to_le_bytes());    // p_paddr
    elf[96..104].copy_from_slice(&filesz.to_le_bytes());       // p_filesz
    elf[104..112].copy_from_slice(&filesz.to_le_bytes());      // p_memsz
    elf[112..120].copy_from_slice(&0x10000u64.to_le_bytes());  // p_align (64 KiB)
}
