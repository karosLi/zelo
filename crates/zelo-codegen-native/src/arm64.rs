use std::collections::{HashMap, HashSet};

use zelo_syntax::ast::{AssignOp, BinOp, ExecSpace, ParamMode, UnaryOp};
use zelo_syntax::hir::*;

/// Target dynamic library owning an imported C symbol for Direct ARM64 Mach-O / `MAP_JIT`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ExternDylib {
    LibSystem,
    ZeloRuntime,
    DylibPath(String),
    Framework(String),
}

/// External C symbol bound via `__DATA,__got` + `LC_DYLD_INFO_ONLY` (Mach-O) or `dlsym` (`MAP_JIT`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ExternImport {
    pub c_symbol: String,
    pub dylib: ExternDylib,
}

/// Compiled in-memory AArch64 (Apple Silicon ARM64) code + read-only data bundle.
#[derive(Debug, Clone)]
pub struct CompiledArm64 {
    /// Raw bytes: `[machine_code (4-byte aligned) ... | rodata ...]`
    pub bytes: Vec<u8>,
    /// Byte offset of `main` entry point within `bytes`.
    pub main_offset: usize,
    /// Number of ARM64 instructions emitted.
    pub instruction_count: usize,
    /// Number of ARM64 NEON 128-bit SIMD loops auto-vectorized directly in native backend.
    pub neon_loops_emitted: usize,
    /// Dynamic symbol imports requiring GOT slots (empty for pure zero-GOT micro-binaries).
    pub extern_imports: Vec<ExternImport>,
    /// `(code_word_idx_of_adrp, got_slot_idx)` pairs to patch once `got_base_vm` is known.
    pub got_patches: Vec<(usize, usize)>,
}

/// Patches every `adrp x16, ...; ldr x16, [x16, ...]` sequence emitted by `Arm64Asm::bl_extern`
/// so it loads `*(got_base_vm + got_slot_idx * 8)`.
pub fn patch_got_adrp_ldr(
    code_bytes: &mut [u8],
    code_start_off: usize,
    pc_base_vm: u64,
    got_base_vm: u64,
    got_patches: &[(usize, usize)],
) -> Result<(), String> {
    for &(word_idx, slot_idx) in got_patches {
        let inst_off = code_start_off + word_idx * 4;
        let pc_vm = pc_base_vm + (inst_off as u64);
        let slot_vm = got_base_vm + (slot_idx as u64) * 8;
        let page_delta = (((slot_vm & !0xfff) as i64) - ((pc_vm & !0xfff) as i64)) >> 12;
        if !(-(1 << 20)..(1 << 20)).contains(&page_delta) {
            return Err("ARM64 GOT adrp offset out of ±4 GiB range".into());
        }
        let immlo = ((page_delta as u32) & 3) << 29;
        let immhi = (((page_delta >> 2) as u32) & 0x7ffff) << 5;
        let adrp = 0x9000_0010 | immlo | immhi;
        let ldr_imm12 = ((slot_vm & 0xfff) / 8) as u32;
        let ldr = 0xf940_0210 | (ldr_imm12 << 10);
        code_bytes[inst_off..inst_off + 4].copy_from_slice(&adrp.to_le_bytes());
        code_bytes[inst_off + 4..inst_off + 8].copy_from_slice(&ldr.to_le_bytes());
    }
    Ok(())
}

// ARM64 condition codes
pub const COND_EQ: u32 = 0x0;
pub const COND_NE: u32 = 0x1;
pub const COND_CS: u32 = 0x2; // unsigned >=
pub const COND_CC: u32 = 0x3; // unsigned <
pub const COND_HI: u32 = 0x8; // unsigned >
pub const COND_LS: u32 = 0x9; // unsigned <=
pub const COND_LT: u32 = 0xb;
pub const COND_GE: u32 = 0xa;
pub const COND_GT: u32 = 0xc;
pub const COND_LE: u32 = 0xd;

/// Direct AArch64 + NEON 128-bit SIMD instruction assembler with label/branch patching
/// and PC-relative `.rodata` fixups — ZERO external assembler/linker required.
pub struct Arm64Asm {
    pub code: Vec<u32>,
    pub rodata: Vec<u8>,
    labels: HashMap<String, usize>,
    branch_patches: Vec<(usize, String, BranchKind)>,
    rodata_patches: Vec<(usize, usize)>,
    extern_imports: Vec<ExternImport>,
    extern_map: HashMap<ExternImport, usize>,
    got_patches: Vec<(usize, usize)>,
    pub neon_loops_emitted: usize,
}

#[derive(Clone, Copy)]
enum BranchKind {
    B,
    Bl,
    BCond(u32),
    Cbz(u32),
    Cbnz(u32),
}

impl Arm64Asm {
    pub fn new() -> Self {
        Self {
            code: Vec::with_capacity(1024),
            rodata: Vec::new(),
            labels: HashMap::new(),
            branch_patches: Vec::new(),
            rodata_patches: Vec::new(),
            extern_imports: Vec::new(),
            extern_map: HashMap::new(),
            got_patches: Vec::new(),
            neon_loops_emitted: 0,
        }
    }

    pub fn bl_extern(&mut self, c_symbol: &str, dylib: ExternDylib) {
        let key = ExternImport {
            c_symbol: c_symbol.to_string(),
            dylib,
        };
        let slot_idx = if let Some(&idx) = self.extern_map.get(&key) {
            idx
        } else {
            let idx = self.extern_imports.len();
            self.extern_imports.push(key.clone());
            self.extern_map.insert(key, idx);
            idx
        };
        self.got_patches.push((self.code.len(), slot_idx));
        self.emit(0x9000_0010); // adrp x16, #0 (patched)
        self.emit(0xf940_0210); // ldr  x16, [x16, #0] (patched)
        self.emit(0xd63f_0200); // blr  x16
    }

    pub fn fcvt_s_d(&mut self, sd: u32, dn: u32) {
        self.emit(0x1e62_4000 | ((dn & 31) << 5) | (sd & 31));
    }

    pub fn fcvt_d_s(&mut self, dd: u32, sn: u32) {
        self.emit(0x1e22_c000 | ((sn & 31) << 5) | (dd & 31));
    }

    pub fn sxtw_x_w(&mut self, xd: u32, wn: u32) {
        self.emit(0x9340_7c00 | ((wn & 31) << 5) | (xd & 31));
    }

    pub fn uxtw_x_w(&mut self, xd: u32, wn: u32) {
        self.emit(0x2a00_03e0 | ((wn & 31) << 16) | (xd & 31));
    }

    pub fn uxtb_x_w(&mut self, xd: u32, wn: u32) {
        self.emit(0x5300_1c00 | ((wn & 31) << 5) | (xd & 31));
    }

    pub fn emit(&mut self, inst: u32) {
        self.code.push(inst);
    }

    pub fn bind_label(&mut self, name: impl Into<String>) {
        self.labels.insert(name.into(), self.code.len());
    }

    pub fn add_rodata(&mut self, bytes: &[u8]) -> usize {
        while self.rodata.len() % 8 != 0 {
            self.rodata.push(0);
        }
        let off = self.rodata.len();
        self.rodata.extend_from_slice(bytes);
        off
    }

    // --- Core ARM64 Scalar Instructions ---

    pub fn movz(&mut self, rd: u32, imm16: u16, shift: u32) {
        self.emit(0xd2800000 | ((shift & 3) << 21) | ((imm16 as u32) << 5) | (rd & 31));
    }

    pub fn movk(&mut self, rd: u32, imm16: u16, shift: u32) {
        self.emit(0xf2800000 | ((shift & 3) << 21) | ((imm16 as u32) << 5) | (rd & 31));
    }

    pub fn movn(&mut self, rd: u32, imm16: u16, shift: u32) {
        self.emit(0x92800000 | ((shift & 3) << 21) | ((imm16 as u32) << 5) | (rd & 31));
    }

    pub fn mov_imm64(&mut self, rd: u32, val: i64) {
        let u = val as u64;
        if val < 0 && val >= -65536 {
            self.movn(rd, (!u) as u16, 0);
            return;
        }
        self.movz(rd, (u & 0xffff) as u16, 0);
        if (u >> 16) & 0xffff != 0 {
            self.movk(rd, ((u >> 16) & 0xffff) as u16, 1);
        }
        if (u >> 32) & 0xffff != 0 {
            self.movk(rd, ((u >> 32) & 0xffff) as u16, 2);
        }
        if (u >> 48) & 0xffff != 0 {
            self.movk(rd, ((u >> 48) & 0xffff) as u16, 3);
        }
    }

    pub fn mov_reg(&mut self, rd: u32, rm: u32) {
        if rd == rm {
            return;
        }
        if rd == 31 || rm == 31 {
            self.add_imm(rd, rm, 0);
        } else {
            self.emit(0xaa0003e0 | ((rm & 31) << 16) | (rd & 31));
        }
    }

    pub fn add_imm(&mut self, rd: u32, rn: u32, imm12: u32) {
        debug_assert!(imm12 < 4096);
        self.emit(0x91000000 | ((imm12 & 0xfff) << 10) | ((rn & 31) << 5) | (rd & 31));
    }

    pub fn sub_imm(&mut self, rd: u32, rn: u32, imm12: u32) {
        debug_assert!(imm12 < 4096);
        self.emit(0xd1000000 | ((imm12 & 0xfff) << 10) | ((rn & 31) << 5) | (rd & 31));
    }

    pub fn add_reg(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0x8b000000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }

    pub fn add_reg_lsl(&mut self, rd: u32, rn: u32, rm: u32, shift: u32) {
        self.emit(0x8b000000 | ((rm & 31) << 16) | ((shift & 63) << 10) | ((rn & 31) << 5) | (rd & 31));
    }

    pub fn sub_reg(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0xcb000000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }

    pub fn mul_reg(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0x9b007c00 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }

    pub fn sdiv_reg(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0x9ac00c00 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }

    pub fn udiv_reg(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0x9ac00800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }

    pub fn msub_reg(&mut self, rd: u32, rn: u32, rm: u32, ra: u32) {
        self.emit(0x9b008000 | ((rm & 31) << 16) | ((ra & 31) << 10) | ((rn & 31) << 5) | (rd & 31));
    }

    pub fn and_reg(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0x8a000000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }

    pub fn orr_reg(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0xaa000000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }

    pub fn eor_reg(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0xca000000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }

    pub fn lslv_reg(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0x9ac02000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }

    pub fn asrv_reg(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0x9ac02800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }

    pub fn lsrv_reg(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0x9ac02400 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }

    pub fn neg_reg(&mut self, rd: u32, rm: u32) {
        self.sub_reg(rd, 31, rm);
    }

    pub fn mvn_reg(&mut self, rd: u32, rm: u32) {
        self.emit(0xaa2003e0 | ((rm & 31) << 16) | (rd & 31));
    }

    pub fn cmp_reg(&mut self, rn: u32, rm: u32) {
        self.emit(0xeb00001f | ((rm & 31) << 16) | ((rn & 31) << 5));
    }

    pub fn cmp_imm(&mut self, rn: u32, imm12: u32) {
        self.emit(0xf100001f | ((imm12 & 0xfff) << 10) | ((rn & 31) << 5));
    }

    pub fn cset(&mut self, rd: u32, cond: u32) {
        let inv = cond ^ 1;
        self.emit(0x9a9f07e0 | ((inv & 0xf) << 12) | (rd & 31));
    }

    // --- Scalar Floating-Point ---

    pub fn fadd_d(&mut self, dd: u32, dn: u32, dm: u32) {
        self.emit(0x1e602800 | ((dm & 31) << 16) | ((dn & 31) << 5) | (dd & 31));
    }

    pub fn fsub_d(&mut self, dd: u32, dn: u32, dm: u32) {
        self.emit(0x1e603800 | ((dm & 31) << 16) | ((dn & 31) << 5) | (dd & 31));
    }

    pub fn fmul_d(&mut self, dd: u32, dn: u32, dm: u32) {
        self.emit(0x1e600800 | ((dm & 31) << 16) | ((dn & 31) << 5) | (dd & 31));
    }

    pub fn fdiv_d(&mut self, dd: u32, dn: u32, dm: u32) {
        self.emit(0x1e601800 | ((dm & 31) << 16) | ((dn & 31) << 5) | (dd & 31));
    }

    pub fn fmadd_d(&mut self, dd: u32, dn: u32, dm: u32, da: u32) {
        self.emit(0x1f400000 | ((dm & 31) << 16) | ((da & 31) << 10) | ((dn & 31) << 5) | (dd & 31));
    }

    pub fn fneg_d(&mut self, dd: u32, dn: u32) {
        self.emit(0x1e614000 | ((dn & 31) << 5) | (dd & 31));
    }

    pub fn fsqrt_d(&mut self, dd: u32, dn: u32) {
        self.emit(0x1e61c000 | ((dn & 31) << 5) | (dd & 31));
    }

    pub fn fcmp_d(&mut self, dn: u32, dm: u32) {
        self.emit(0x1e602000 | ((dm & 31) << 16) | ((dn & 31) << 5));
    }

    pub fn fmov_d_from_x(&mut self, dd: u32, xn: u32) {
        self.emit(0x9e670000 | ((xn & 31) << 5) | (dd & 31));
    }

    pub fn fmov_x_from_d(&mut self, xd: u32, dn: u32) {
        self.emit(0x9e660000 | ((dn & 31) << 5) | (xd & 31));
    }

    pub fn scvtf_d_x(&mut self, dd: u32, xn: u32) {
        self.emit(0x9e620000 | ((xn & 31) << 5) | (dd & 31));
    }

    pub fn ucvtf_d_x(&mut self, dd: u32, xn: u32) {
        self.emit(0x9e630000 | ((xn & 31) << 5) | (dd & 31));
    }

    pub fn fcvtzs_x_d(&mut self, xd: u32, dn: u32) {
        self.emit(0x9e780000 | ((dn & 31) << 5) | (xd & 31));
    }

    pub fn fcvtzu_x_d(&mut self, xd: u32, dn: u32) {
        self.emit(0x9e790000 | ((dn & 31) << 5) | (xd & 31));
    }

    pub fn fcvt_s_from_d(&mut self, sd: u32, dn: u32) {
        self.emit(0x1e624000 | ((dn & 31) << 5) | (sd & 31));
    }

    pub fn fcvt_d_from_s(&mut self, dd: u32, sn: u32) {
        self.emit(0x1e22c000 | ((sn & 31) << 5) | (dd & 31));
    }

    // --- ARM64 NEON 128-bit Vector Instructions (`V0..V31`) ---

    pub fn ldr_q_uoff(&mut self, qt: u32, rn: u32, off_bytes: u32) {
        let imm12 = (off_bytes / 16) & 0xfff;
        self.emit(0x3dc00000 | (imm12 << 10) | ((rn & 31) << 5) | (qt & 31));
    }

    pub fn str_q_uoff(&mut self, qt: u32, rn: u32, off_bytes: u32) {
        let imm12 = (off_bytes / 16) & 0xfff;
        self.emit(0x3d800000 | (imm12 << 10) | ((rn & 31) << 5) | (qt & 31));
    }

    pub fn dup_2d_gpr(&mut self, vd: u32, xn: u32) {
        self.emit(0x4e080c00 | ((xn & 31) << 5) | (vd & 31));
    }

    pub fn dup_4s_elem0(&mut self, vd: u32, vn: u32) {
        self.emit(0x4e040400 | ((vn & 31) << 5) | (vd & 31));
    }

    pub fn fadd_2d(&mut self, vd: u32, vn: u32, vm: u32) {
        self.emit(0x4e60d400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31));
    }

    pub fn fsub_2d(&mut self, vd: u32, vn: u32, vm: u32) {
        self.emit(0x4ee0d400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31));
    }

    pub fn fmul_2d(&mut self, vd: u32, vn: u32, vm: u32) {
        self.emit(0x6e60dc00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31));
    }

    pub fn fdiv_2d(&mut self, vd: u32, vn: u32, vm: u32) {
        self.emit(0x6e60fc00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31));
    }

    pub fn fmla_2d(&mut self, vd: u32, vn: u32, vm: u32) {
        self.emit(0x4e60cc00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31));
    }

    pub fn fadd_4s(&mut self, vd: u32, vn: u32, vm: u32) {
        self.emit(0x4e20d400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31));
    }

    pub fn fsub_4s(&mut self, vd: u32, vn: u32, vm: u32) {
        self.emit(0x4ea0d400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31));
    }

    pub fn fmul_4s(&mut self, vd: u32, vn: u32, vm: u32) {
        self.emit(0x6e20dc00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31));
    }

    pub fn fdiv_4s(&mut self, vd: u32, vn: u32, vm: u32) {
        self.emit(0x6e20fc00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31));
    }

    pub fn fmla_4s(&mut self, vd: u32, vn: u32, vm: u32) {
        self.emit(0x4e20cc00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31));
    }

    pub fn add_2d(&mut self, vd: u32, vn: u32, vm: u32) {
        self.emit(0x4ee08400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31));
    }

    pub fn sub_2d(&mut self, vd: u32, vn: u32, vm: u32) {
        self.emit(0x6ee08400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31));
    }

    // --- Memory & Stack ---

    pub fn stp_pre(&mut self, rt1: u32, rt2: u32, rn: u32, offset_bytes: i32) {
        let imm7 = ((offset_bytes / 8) as u32) & 0x7f;
        self.emit(0xa9800000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31));
    }

    pub fn ldp_post(&mut self, rt1: u32, rt2: u32, rn: u32, offset_bytes: i32) {
        let imm7 = ((offset_bytes / 8) as u32) & 0x7f;
        self.emit(0xa8c00000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31));
    }

    pub fn ldr_uoff(&mut self, rt: u32, rn: u32, offset_bytes: u32) {
        let imm12 = (offset_bytes / 8) & 0xfff;
        self.emit(0xf9400000 | (imm12 << 10) | ((rn & 31) << 5) | (rt & 31));
    }

    pub fn str_uoff(&mut self, rt: u32, rn: u32, offset_bytes: u32) {
        let imm12 = (offset_bytes / 8) & 0xfff;
        self.emit(0xf9000000 | (imm12 << 10) | ((rn & 31) << 5) | (rt & 31));
    }

    pub fn ldr_s_uoff(&mut self, st: u32, rn: u32, offset_bytes: u32) {
        let imm12 = (offset_bytes / 4) & 0xfff;
        self.emit(0xbd400000 | (imm12 << 10) | ((rn & 31) << 5) | (st & 31));
    }

    pub fn str_s_uoff(&mut self, st: u32, rn: u32, offset_bytes: u32) {
        let imm12 = (offset_bytes / 4) & 0xfff;
        self.emit(0xbd000000 | (imm12 << 10) | ((rn & 31) << 5) | (st & 31));
    }

    pub fn ldrb_uoff(&mut self, rt: u32, rn: u32, offset_bytes: u32) {
        self.emit(0x39400000 | ((offset_bytes & 0xfff) << 10) | ((rn & 31) << 5) | (rt & 31));
    }

    pub fn strb_uoff(&mut self, rt: u32, rn: u32, offset_bytes: u32) {
        self.emit(0x39000000 | ((offset_bytes & 0xfff) << 10) | ((rn & 31) << 5) | (rt & 31));
    }

    pub fn ldr_indexed_8(&mut self, rt: u32, rn: u32, rm: u32) {
        self.emit(0xf8607800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31));
    }

    pub fn str_indexed_8(&mut self, rt: u32, rn: u32, rm: u32) {
        self.emit(0xf8207800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31));
    }

    pub fn ldrb_indexed(&mut self, rt: u32, rn: u32, rm: u32) {
        self.emit(0x38606800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31));
    }

    pub fn strb_indexed(&mut self, rt: u32, rn: u32, rm: u32) {
        self.emit(0x38206800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31));
    }

    // --- Branches & Syscalls ---

    pub fn b(&mut self, label: &str) {
        let idx = self.code.len();
        self.branch_patches.push((idx, label.to_string(), BranchKind::B));
        self.emit(0x14000000);
    }

    pub fn bl(&mut self, label: &str) {
        let idx = self.code.len();
        self.branch_patches.push((idx, label.to_string(), BranchKind::Bl));
        self.emit(0x94000000);
    }

    pub fn b_cond(&mut self, cond: u32, label: &str) {
        let idx = self.code.len();
        self.branch_patches.push((idx, label.to_string(), BranchKind::BCond(cond)));
        self.emit(0x54000000 | (cond & 0xf));
    }

    pub fn cbz(&mut self, rt: u32, label: &str) {
        let idx = self.code.len();
        self.branch_patches.push((idx, label.to_string(), BranchKind::Cbz(rt)));
        self.emit(0xb4000000 | (rt & 31));
    }

    pub fn cbnz(&mut self, rt: u32, label: &str) {
        let idx = self.code.len();
        self.branch_patches.push((idx, label.to_string(), BranchKind::Cbnz(rt)));
        self.emit(0xb5000000 | (rt & 31));
    }

    pub fn adr_rodata(&mut self, rd: u32, rodata_off: usize) {
        let idx = self.code.len();
        self.rodata_patches.push((idx, rodata_off));
        self.emit(0x10000000 | (rd & 31));
    }

    pub fn ret(&mut self) {
        self.emit(0xd65f03c0);
    }

    pub fn svc_darwin(&mut self) {
        self.emit(0xd4001001);
    }

    pub fn finish(mut self, main_label: &str) -> Result<CompiledArm64, String> {
        let code_byte_len = self.code.len() * 4;
        for (idx, label, kind) in &self.branch_patches {
            let target = *self
                .labels
                .get(label)
                .ok_or_else(|| format!("unresolved ARM64 label `{}`", label))?;
            let rel = (target as isize) - (*idx as isize);
            let inst = match kind {
                BranchKind::B | BranchKind::Bl => {
                    if !(-(1 << 25)..(1 << 25)).contains(&rel) {
                        return Err(format!("ARM64 B/BL target `{}` out of ±128 MiB range", label));
                    }
                    let op = if matches!(kind, BranchKind::B) { 0x14000000 } else { 0x94000000 };
                    op | ((rel as u32) & 0x03ff_ffff)
                }
                BranchKind::BCond(cond) => {
                    if !(-(1 << 18)..(1 << 18)).contains(&rel) {
                        return Err(format!("ARM64 B.cond target `{}` out of ±1 MiB range", label));
                    }
                    0x54000000 | (((rel as u32) & 0x7ffff) << 5) | (*cond & 0xf)
                }
                BranchKind::Cbz(rt) => {
                    if !(-(1 << 18)..(1 << 18)).contains(&rel) {
                        return Err(format!("ARM64 CBZ target `{}` out of ±1 MiB range", label));
                    }
                    0xb4000000 | (((rel as u32) & 0x7ffff) << 5) | (*rt & 31)
                }
                BranchKind::Cbnz(rt) => {
                    if !(-(1 << 18)..(1 << 18)).contains(&rel) {
                        return Err(format!("ARM64 CBNZ target `{}` out of ±1 MiB range", label));
                    }
                    0xb5000000 | (((rel as u32) & 0x7ffff) << 5) | (*rt & 31)
                }
            };
            self.code[*idx] = inst;
        }

        for (idx, ro_off) in &self.rodata_patches {
            let pc_byte = (*idx * 4) as isize;
            let target_byte = (code_byte_len + *ro_off) as isize;
            let delta = target_byte - pc_byte;
            if !(-(1 << 20)..(1 << 20)).contains(&delta) {
                return Err("ARM64 ADR rodata offset out of ±1 MiB range".into());
            }
            let rd = self.code[*idx] & 31;
            let immlo = ((delta as u32) & 3) << 29;
            let immhi = (((delta >> 2) as u32) & 0x7ffff) << 5;
            self.code[*idx] = 0x10000000 | immlo | immhi | rd;
        }

        let main_idx = *self
            .labels
            .get(main_label)
            .ok_or_else(|| format!("missing entry point `{}`", main_label))?;

        let instruction_count = self.code.len();
        let neon_loops_emitted = self.neon_loops_emitted;
        let mut bytes = Vec::with_capacity(code_byte_len + self.rodata.len());
        for w in &self.code {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        bytes.extend_from_slice(&self.rodata);

        Ok(CompiledArm64 {
            bytes,
            main_offset: main_idx * 4,
            instruction_count,
            neon_loops_emitted,
            extern_imports: self.extern_imports,
            got_patches: self.got_patches,
        })
    }
}

fn emit_mmap_zero_helper(asm: &mut Arm64Asm) {
    asm.bind_label("__zelo_mmap_zero");
    asm.mov_imm64(1, 16383);
    asm.add_reg(1, 0, 1);
    asm.mov_imm64(2, !16383i64);
    asm.and_reg(1, 1, 2);
    asm.cbnz(1, "__mmap_len_ok");
    asm.movz(1, 16384, 0);
    asm.bind_label("__mmap_len_ok");
    asm.movz(0, 0, 0);
    asm.movz(2, 3, 0);
    asm.movz(3, 0x1002, 0);
    asm.mov_imm64(4, -1);
    asm.movz(5, 0, 0);
    asm.movz(16, 197, 0); // Darwin SYS_mmap
    asm.svc_darwin();
    asm.ret();
}

/// Zero-libc `__zelo_memcpy_bytes(x0: dst, x1: src, x2: nbytes)`.
fn emit_memcpy_helper(asm: &mut Arm64Asm) {
    asm.bind_label("__zelo_memcpy_bytes");
    asm.movz(3, 0, 0);
    asm.bind_label("__mc_loop");
    asm.cmp_reg(3, 2);
    asm.b_cond(COND_GE, "__mc_done");
    asm.ldrb_indexed(4, 1, 3);
    asm.strb_indexed(4, 0, 3);
    asm.add_imm(3, 3, 1);
    asm.b("__mc_loop");
    asm.bind_label("__mc_done");
    asm.ret();
}

/// Zero-libc `__zelo_strlen(x0: ptr) -> x0: len`.
fn emit_strlen_helper(asm: &mut Arm64Asm) {
    asm.bind_label("__zelo_strlen");
    asm.movz(1, 0, 0);
    asm.bind_label("__sl_loop");
    asm.ldrb_indexed(2, 0, 1);
    asm.cbz(2, "__sl_done");
    asm.add_imm(1, 1, 1);
    asm.b("__sl_loop");
    asm.bind_label("__sl_done");
    asm.mov_reg(0, 1);
    asm.ret();
}

/// Zero-libc `__zelo_print_str(x0: ptr)` via Darwin SYS_write.
fn emit_print_str_helper(asm: &mut Arm64Asm) {
    asm.bind_label("__zelo_print_str");
    asm.stp_pre(29, 30, 31, -32);
    asm.mov_reg(29, 31);
    asm.str_uoff(0, 31, 16);
    asm.bl("__zelo_strlen");
    asm.mov_reg(2, 0);      // x2 = len
    asm.ldr_uoff(1, 31, 16); // x1 = ptr
    asm.movz(0, 1, 0);      // fd = 1 (stdout)
    asm.movz(16, 4, 0);     // Darwin SYS_write
    asm.svc_darwin();
    asm.ldp_post(29, 30, 31, 32);
    asm.ret();
}

/// Zero-libc `__zelo_println_str(x0: ptr)`.
fn emit_println_str_helper(asm: &mut Arm64Asm) {
    asm.bind_label("__zelo_println_str");
    asm.stp_pre(29, 30, 31, -32);
    asm.mov_reg(29, 31);
    asm.bl("__zelo_print_str");
    asm.movz(2, b'\n' as u16, 0);
    asm.strb_uoff(2, 31, 16);
    asm.movz(0, 1, 0);
    asm.add_imm(1, 31, 16);
    asm.movz(2, 1, 0);
    asm.movz(16, 4, 0);
    asm.svc_darwin();
    asm.ldp_post(29, 30, 31, 32);
    asm.ret();
}

/// Zero-libc `__zelo_streq(x0: a, x1: b) -> x0: 0|1`.
fn emit_streq_helper(asm: &mut Arm64Asm) {
    asm.bind_label("__zelo_streq");
    asm.movz(2, 0, 0);
    asm.bind_label("__seq_loop");
    asm.ldrb_indexed(3, 0, 2);
    asm.ldrb_indexed(4, 1, 2);
    asm.cmp_reg(3, 4);
    asm.b_cond(COND_NE, "__seq_no");
    asm.cbz(3, "__seq_yes");
    asm.add_imm(2, 2, 1);
    asm.b("__seq_loop");
    asm.bind_label("__seq_yes");
    asm.movz(0, 1, 0);
    asm.ret();
    asm.bind_label("__seq_no");
    asm.movz(0, 0, 0);
    asm.ret();
}

/// Zero-libc `__zelo_str_concat(x0: a, x1: b) -> x0: newly allocated C-string`.
fn emit_str_concat_helper(asm: &mut Arm64Asm) {
    asm.bind_label("__zelo_str_concat");
    asm.stp_pre(29, 30, 31, -64);
    asm.mov_reg(29, 31);
    asm.str_uoff(0, 31, 16); // a
    asm.str_uoff(1, 31, 24); // b
    asm.bl("__zelo_strlen");
    asm.str_uoff(0, 31, 32); // la
    asm.ldr_uoff(0, 31, 24);
    asm.bl("__zelo_strlen");
    asm.str_uoff(0, 31, 40); // lb
    asm.ldr_uoff(9, 31, 32);
    asm.add_reg(0, 0, 9);
    asm.add_imm(0, 0, 1);
    asm.bl("__zelo_mmap_zero");
    asm.str_uoff(0, 31, 48); // dst
    asm.ldr_uoff(1, 31, 16); // src = a
    asm.ldr_uoff(2, 31, 32); // la
    asm.bl("__zelo_memcpy_bytes");
    asm.ldr_uoff(0, 31, 48);
    asm.ldr_uoff(9, 31, 32);
    asm.add_reg(0, 0, 9);    // dst + la
    asm.ldr_uoff(1, 31, 24); // src = b
    asm.ldr_uoff(2, 31, 40); // lb
    asm.bl("__zelo_memcpy_bytes");
    asm.ldr_uoff(0, 31, 48);
    asm.ldp_post(29, 30, 31, 64);
    asm.ret();
}

/// Zero-libc `__zelo_str_slice(x0: s, x1: start, x2: end) -> x0: newly allocated C-string`.
fn emit_str_slice_helper(asm: &mut Arm64Asm) {
    asm.bind_label("__zelo_str_slice");
    asm.stp_pre(29, 30, 31, -64);
    asm.mov_reg(29, 31);
    asm.str_uoff(0, 31, 16); // s
    asm.str_uoff(1, 31, 24); // start
    asm.str_uoff(2, 31, 32); // end
    asm.bl("__zelo_strlen"); // x0 = len
    asm.ldr_uoff(9, 31, 24); // start
    asm.cmp_imm(9, 0);
    asm.b_cond(COND_GE, "__ss_s_ge0");
    asm.movz(9, 0, 0);
    asm.bind_label("__ss_s_ge0");
    asm.cmp_reg(9, 0);
    asm.b_cond(COND_LE, "__ss_s_ok");
    asm.mov_reg(9, 0);
    asm.bind_label("__ss_s_ok");
    asm.ldr_uoff(10, 31, 32); // end
    asm.cmp_reg(10, 9);
    asm.b_cond(COND_GE, "__ss_e_ge_s");
    asm.mov_reg(10, 9);
    asm.bind_label("__ss_e_ge_s");
    asm.cmp_reg(10, 0);
    asm.b_cond(COND_LE, "__ss_e_ok");
    asm.mov_reg(10, 0);
    asm.bind_label("__ss_e_ok");
    asm.sub_reg(11, 10, 9);  // n = end - start
    asm.str_uoff(9, 31, 24);
    asm.str_uoff(11, 31, 40); // n
    asm.add_imm(0, 11, 1);
    asm.bl("__zelo_mmap_zero");
    asm.str_uoff(0, 31, 48); // dst
    asm.ldr_uoff(1, 31, 16); // s
    asm.ldr_uoff(9, 31, 24); // start
    asm.add_reg(1, 1, 9);    // s + start
    asm.ldr_uoff(2, 31, 40); // n
    asm.bl("__zelo_memcpy_bytes");
    asm.ldr_uoff(0, 31, 48);
    asm.ldp_post(29, 30, 31, 64);
    asm.ret();
}

/// Zero-libc `__zelo_i64_to_str(x0: val) -> x0: newly allocated decimal C-string`.
fn emit_i64_to_str_helper(asm: &mut Arm64Asm) {
    asm.bind_label("__zelo_i64_to_str");
    asm.stp_pre(29, 30, 31, -96);
    asm.mov_reg(29, 31);
    // Stack buffer [sp+32 .. sp+79], write backwards from sp+79
    asm.add_imm(1, 31, 79);
    asm.movz(4, 0, 0);
    asm.cmp_imm(0, 0);
    asm.b_cond(COND_GE, "__i2s_pos");
    asm.movz(4, 1, 0);
    asm.neg_reg(0, 0);
    asm.bind_label("__i2s_pos");
    asm.cbnz(0, "__i2s_loop");
    asm.movz(2, b'0' as u16, 0);
    asm.sub_imm(1, 1, 1);
    asm.strb_uoff(2, 1, 0);
    asm.b("__i2s_sign");
    asm.bind_label("__i2s_loop");
    asm.movz(5, 10, 0);
    asm.udiv_reg(6, 0, 5);
    asm.msub_reg(7, 6, 5, 0);
    asm.add_imm(7, 7, b'0' as u32);
    asm.sub_imm(1, 1, 1);
    asm.strb_uoff(7, 1, 0);
    asm.mov_reg(0, 6);
    asm.cbnz(0, "__i2s_loop");
    asm.bind_label("__i2s_sign");
    asm.cbz(4, "__i2s_copy");
    asm.movz(2, b'-' as u16, 0);
    asm.sub_imm(1, 1, 1);
    asm.strb_uoff(2, 1, 0);
    asm.bind_label("__i2s_copy");
    asm.add_imm(2, 31, 79);
    asm.sub_reg(2, 2, 1);    // len
    asm.str_uoff(1, 31, 16); // start_ptr
    asm.str_uoff(2, 31, 24); // len
    asm.add_imm(0, 2, 1);
    asm.bl("__zelo_mmap_zero");
    asm.str_uoff(0, 31, 80); // dst
    asm.ldr_uoff(1, 31, 16);
    asm.ldr_uoff(2, 31, 24);
    asm.bl("__zelo_memcpy_bytes");
    asm.ldr_uoff(0, 31, 80);
    asm.ldp_post(29, 30, 31, 96);
    asm.ret();
}

/// Zero-libc `__zelo_f64_to_str(d0: val) -> x0: newly allocated `%.6f` C-string`.
fn emit_f64_to_str_helper(asm: &mut Arm64Asm) {
    asm.bind_label("__zelo_f64_to_str");
    asm.stp_pre(29, 30, 31, -112);
    asm.mov_reg(29, 31);
    // Check negative
    asm.movz(4, 0, 0);
    asm.movz(9, 0, 0);
    asm.fmov_d_from_x(1, 9);
    asm.fcmp_d(0, 1);
    asm.b_cond(COND_GE, "__f2s_pos");
    asm.movz(4, 1, 0);
    asm.fneg_d(0, 0);
    asm.bind_label("__f2s_pos");
    // scaled = (i64)(d0 * 1_000_000.0 + 0.5)
    asm.mov_imm64(9, 1_000_000.0_f64.to_bits() as i64);
    asm.fmov_d_from_x(1, 9);
    asm.fmul_d(0, 0, 1);
    asm.mov_imm64(9, 0.5_f64.to_bits() as i64);
    asm.fmov_d_from_x(1, 9);
    asm.fadd_d(0, 0, 1);
    asm.fcvtzs_x_d(0, 0);

    asm.add_imm(1, 31, 95); // write backwards into [sp+32 .. sp+95]
    asm.movz(5, 10, 0);
    // Emit 6 fractional digits
    asm.movz(8, 6, 0);
    asm.bind_label("__f2s_frac");
    asm.udiv_reg(6, 0, 5);
    asm.msub_reg(7, 6, 5, 0);
    asm.add_imm(7, 7, b'0' as u32);
    asm.sub_imm(1, 1, 1);
    asm.strb_uoff(7, 1, 0);
    asm.mov_reg(0, 6);
    asm.sub_imm(8, 8, 1);
    asm.cbnz(8, "__f2s_frac");

    // Emit '.'
    asm.movz(2, b'.' as u16, 0);
    asm.sub_imm(1, 1, 1);
    asm.strb_uoff(2, 1, 0);

    // Emit integer part
    asm.cbnz(0, "__f2s_int");
    asm.movz(2, b'0' as u16, 0);
    asm.sub_imm(1, 1, 1);
    asm.strb_uoff(2, 1, 0);
    asm.b("__f2s_sign");
    asm.bind_label("__f2s_int");
    asm.udiv_reg(6, 0, 5);
    asm.msub_reg(7, 6, 5, 0);
    asm.add_imm(7, 7, b'0' as u32);
    asm.sub_imm(1, 1, 1);
    asm.strb_uoff(7, 1, 0);
    asm.mov_reg(0, 6);
    asm.cbnz(0, "__f2s_int");

    asm.bind_label("__f2s_sign");
    asm.cbz(4, "__f2s_copy");
    asm.movz(2, b'-' as u16, 0);
    asm.sub_imm(1, 1, 1);
    asm.strb_uoff(2, 1, 0);

    asm.bind_label("__f2s_copy");
    asm.add_imm(2, 31, 95);
    asm.sub_reg(2, 2, 1);    // len
    asm.str_uoff(1, 31, 16); // start_ptr
    asm.str_uoff(2, 31, 24); // len
    asm.add_imm(0, 2, 1);
    asm.bl("__zelo_mmap_zero");
    asm.str_uoff(0, 31, 96); // dst
    asm.ldr_uoff(1, 31, 16);
    asm.ldr_uoff(2, 31, 24);
    asm.bl("__zelo_memcpy_bytes");
    asm.ldr_uoff(0, 31, 96);
    asm.ldp_post(29, 30, 31, 112);
    asm.ret();
}

/// Zero-libc `__zelo_bool_to_str(x0: bool) -> x0: "true"|"false"`.
fn emit_bool_to_str_helper(asm: &mut Arm64Asm) {
    let t_off = asm.add_rodata(b"true\0");
    let f_off = asm.add_rodata(b"false\0");
    asm.bind_label("__zelo_bool_to_str");
    asm.cbz(0, "__b2s_false");
    asm.adr_rodata(0, t_off);
    asm.ret();
    asm.bind_label("__b2s_false");
    asm.adr_rodata(0, f_off);
    asm.ret();
}

fn emit_print_i64_helper(asm: &mut Arm64Asm) {
    asm.bind_label("__zelo_print_i64");
    asm.stp_pre(29, 30, 31, -48);
    asm.mov_reg(29, 31);
    asm.add_imm(1, 31, 47);
    asm.movz(2, b'\n' as u16, 0);
    asm.sub_imm(1, 1, 1);
    asm.strb_uoff(2, 1, 0);

    asm.movz(4, 0, 0);
    asm.cmp_imm(0, 0);
    asm.b_cond(COND_GE, "__pi64_pos");
    asm.movz(4, 1, 0);
    asm.neg_reg(0, 0);
    asm.bind_label("__pi64_pos");

    asm.cbnz(0, "__pi64_loop");
    asm.movz(2, b'0' as u16, 0);
    asm.sub_imm(1, 1, 1);
    asm.strb_uoff(2, 1, 0);
    asm.b("__pi64_sign");

    asm.bind_label("__pi64_loop");
    asm.movz(5, 10, 0);
    asm.udiv_reg(6, 0, 5);
    asm.msub_reg(7, 6, 5, 0);
    asm.add_imm(7, 7, b'0' as u32);
    asm.sub_imm(1, 1, 1);
    asm.strb_uoff(7, 1, 0);
    asm.mov_reg(0, 6);
    asm.cbnz(0, "__pi64_loop");

    asm.bind_label("__pi64_sign");
    asm.cbz(4, "__pi64_write");
    asm.movz(2, b'-' as u16, 0);
    asm.sub_imm(1, 1, 1);
    asm.strb_uoff(2, 1, 0);

    asm.bind_label("__pi64_write");
    asm.add_imm(2, 31, 47);
    asm.sub_reg(2, 2, 1);
    asm.movz(0, 1, 0);
    asm.movz(16, 4, 0);
    asm.svc_darwin();

    asm.ldp_post(29, 30, 31, 48);
    asm.ret();
}

fn emit_splitmix64_helper(asm: &mut Arm64Asm) {
    asm.bind_label("splitmix64");
    asm.mov_imm64(1, 0x9e3779b97f4a7c15u64 as i64);
    asm.add_reg(0, 0, 1);
    asm.movz(2, 30, 0);
    asm.lsrv_reg(3, 0, 2);
    asm.eor_reg(0, 0, 3);
    asm.mov_imm64(1, 0xbf58476d1ce4e5b9u64 as i64);
    asm.mul_reg(0, 0, 1);
    asm.movz(2, 27, 0);
    asm.lsrv_reg(3, 0, 2);
    asm.eor_reg(0, 0, 3);
    asm.mov_imm64(1, 0x94d049bb133111ebu64 as i64);
    asm.mul_reg(0, 0, 1);
    asm.movz(2, 31, 0);
    asm.lsrv_reg(3, 0, 2);
    asm.eor_reg(0, 0, 3);
    asm.ret();
}

/// Zero-libc `__zelo_str_byte_at(x0: s, x1: idx) -> x0: byte (0..255) or -1`.
fn emit_str_byte_at_helper(asm: &mut Arm64Asm) {
    asm.bind_label("__zelo_str_byte_at");
    asm.stp_pre(29, 30, 31, -32);
    asm.mov_reg(29, 31);
    asm.str_uoff(0, 31, 16);
    asm.str_uoff(1, 31, 24);
    asm.cbz(0, "__sba_oob");
    asm.cmp_imm(1, 0);
    asm.b_cond(COND_LT, "__sba_oob");
    asm.bl("__zelo_strlen");
    asm.ldr_uoff(1, 31, 24);
    asm.cmp_reg(1, 0);
    asm.b_cond(COND_GE, "__sba_oob");
    asm.ldr_uoff(9, 31, 16);
    asm.ldrb_indexed(0, 9, 1);
    asm.ldp_post(29, 30, 31, 32);
    asm.ret();
    asm.bind_label("__sba_oob");
    asm.mov_imm64(0, -1);
    asm.ldp_post(29, 30, 31, 32);
    asm.ret();
}

/// Zero-libc `__zelo_str_from_byte(x0: b) -> x0: newly allocated 1-byte C-string`.
fn emit_str_from_byte_helper(asm: &mut Arm64Asm) {
    asm.bind_label("__zelo_str_from_byte");
    asm.stp_pre(29, 30, 31, -32);
    asm.mov_reg(29, 31);
    asm.str_uoff(0, 31, 16);
    asm.movz(0, 2, 0);
    asm.bl("__zelo_mmap_zero");
    asm.ldr_uoff(9, 31, 16);
    asm.strb_uoff(9, 0, 0);
    asm.ldp_post(29, 30, 31, 32);
    asm.ret();
}

/// Zero-libc `__zelo_str_hash(x0: s) -> x0: FNV-1a 64-bit hash`.
fn emit_str_hash_helper(asm: &mut Arm64Asm) {
    asm.bind_label("__zelo_str_hash");
    asm.mov_imm64(1, 0xcbf29ce484222325u64 as i64);
    asm.mov_imm64(2, 0x100000001b3u64 as i64);
    asm.cbz(0, "__sh_done");
    asm.bind_label("__sh_loop");
    asm.ldrb_uoff(3, 0, 0);
    asm.cbz(3, "__sh_done");
    asm.eor_reg(1, 1, 3);
    asm.mul_reg(1, 1, 2);
    asm.add_imm(0, 0, 1);
    asm.b("__sh_loop");
    asm.bind_label("__sh_done");
    asm.mov_reg(0, 1);
    asm.ret();
}

/// Zero-libc `__zelo_str_to_i64(x0: s) -> x0: parsed base-10 signed integer`.
fn emit_str_to_i64_helper(asm: &mut Arm64Asm) {
    asm.bind_label("__zelo_str_to_i64");
    asm.movz(1, 0, 0); // acc
    asm.movz(2, 0, 0); // neg
    asm.cbz(0, "__s2i_done");
    asm.bind_label("__s2i_ws");
    asm.ldrb_uoff(3, 0, 0);
    asm.cmp_imm(3, 32);
    asm.b_cond(COND_EQ, "__s2i_ws_adv");
    asm.cmp_imm(3, 9);
    asm.b_cond(COND_EQ, "__s2i_ws_adv");
    asm.cmp_imm(3, 10);
    asm.b_cond(COND_EQ, "__s2i_ws_adv");
    asm.cmp_imm(3, 13);
    asm.b_cond(COND_NE, "__s2i_sign");
    asm.bind_label("__s2i_ws_adv");
    asm.add_imm(0, 0, 1);
    asm.b("__s2i_ws");
    asm.bind_label("__s2i_sign");
    asm.cmp_imm(3, b'-' as u32);
    asm.b_cond(COND_NE, "__s2i_plus");
    asm.movz(2, 1, 0);
    asm.add_imm(0, 0, 1);
    asm.b("__s2i_loop");
    asm.bind_label("__s2i_plus");
    asm.cmp_imm(3, b'+' as u32);
    asm.b_cond(COND_NE, "__s2i_loop");
    asm.add_imm(0, 0, 1);
    asm.bind_label("__s2i_loop");
    asm.ldrb_uoff(3, 0, 0);
    asm.cmp_imm(3, b'0' as u32);
    asm.b_cond(COND_LT, "__s2i_apply");
    asm.cmp_imm(3, b'9' as u32);
    asm.b_cond(COND_GT, "__s2i_apply");
    asm.sub_imm(3, 3, b'0' as u32);
    asm.movz(4, 10, 0);
    asm.mul_reg(1, 1, 4);
    asm.add_reg(1, 1, 3);
    asm.add_imm(0, 0, 1);
    asm.b("__s2i_loop");
    asm.bind_label("__s2i_apply");
    asm.cbz(2, "__s2i_done");
    asm.neg_reg(1, 1);
    asm.bind_label("__s2i_done");
    asm.mov_reg(0, 1);
    asm.ret();
}

/// Zero-libc `__zelo_str_find(x0: haystack, x1: needle, x2: start) -> x0: index or -1`.
fn emit_str_find_helper(asm: &mut Arm64Asm) {
    asm.bind_label("__zelo_str_find");
    asm.stp_pre(29, 30, 31, -64);
    asm.mov_reg(29, 31);
    asm.str_uoff(0, 31, 16); // h
    asm.str_uoff(1, 31, 24); // n
    asm.str_uoff(2, 31, 32); // start
    asm.cbz(0, "__sf_nf");
    asm.cbz(1, "__sf_nf");
    asm.bl("__zelo_strlen");
    asm.str_uoff(0, 31, 40); // hlen
    asm.ldr_uoff(0, 31, 24);
    asm.bl("__zelo_strlen");
    asm.str_uoff(0, 31, 48); // nlen
    asm.ldr_uoff(9, 31, 32); // start
    asm.cmp_imm(9, 0);
    asm.b_cond(COND_GE, "__sf_s_ge0");
    asm.movz(9, 0, 0);
    asm.bind_label("__sf_s_ge0");
    asm.ldr_uoff(10, 31, 40); // hlen
    asm.cmp_reg(9, 10);
    asm.b_cond(COND_GT, "__sf_nf");
    asm.ldr_uoff(11, 31, 48); // nlen
    asm.cbnz(11, "__sf_nonempty");
    asm.mov_reg(0, 9);
    asm.ldp_post(29, 30, 31, 64);
    asm.ret();
    asm.bind_label("__sf_nonempty");
    asm.cmp_reg(11, 10);
    asm.b_cond(COND_GT, "__sf_nf");
    asm.sub_reg(12, 10, 11); // limit = hlen - nlen
    asm.ldr_uoff(13, 31, 16); // h
    asm.ldr_uoff(14, 31, 24); // n
    asm.bind_label("__sf_outer");
    asm.cmp_reg(9, 12);
    asm.b_cond(COND_GT, "__sf_nf");
    asm.movz(15, 0, 0); // j = 0
    asm.bind_label("__sf_inner");
    asm.cmp_reg(15, 11);
    asm.b_cond(COND_GE, "__sf_found");
    asm.add_reg(3, 9, 15);
    asm.ldrb_indexed(4, 13, 3);
    asm.ldrb_indexed(5, 14, 15);
    asm.cmp_reg(4, 5);
    asm.b_cond(COND_NE, "__sf_next");
    asm.add_imm(15, 15, 1);
    asm.b("__sf_inner");
    asm.bind_label("__sf_next");
    asm.add_imm(9, 9, 1);
    asm.b("__sf_outer");
    asm.bind_label("__sf_found");
    asm.mov_reg(0, 9);
    asm.ldp_post(29, 30, 31, 64);
    asm.ret();
    asm.bind_label("__sf_nf");
    asm.mov_imm64(0, -1);
    asm.ldp_post(29, 30, 31, 64);
    asm.ret();
}

/// Zero-libc polymorphic `Map<K, V>` helpers:
/// Header (32B): `[0]=len, [8]=cap, [16]=entries_ptr, [24]=used`
/// Entry (24B):  `[0]=state (0=empty,1=occ,2=tomb), [8]=key, [16]=val`
fn emit_map_helpers(asm: &mut Arm64Asm) {
    // __zelo_map_hash(x0: key, x1: key_is_str) -> x0
    asm.bind_label("__zelo_map_hash");
    asm.cbnz(1, "__zelo_str_hash");
    asm.b("splitmix64");

    // __zelo_map_eq(x0: a, x1: b, x2: key_is_str) -> x0 (0 or 1)
    asm.bind_label("__zelo_map_eq");
    asm.cbnz(2, "__zelo_streq");
    asm.cmp_reg(0, 1);
    asm.cset(0, COND_EQ);
    asm.ret();

    // __zelo_map_len(x0: m) -> x0
    asm.bind_label("__zelo_map_len");
    asm.cbz(0, "__ml_zero");
    asm.ldr_uoff(0, 0, 0);
    asm.ret();
    asm.bind_label("__ml_zero");
    asm.movz(0, 0, 0);
    asm.ret();

    // __zelo_map_new(x0: init_cap, x1: key_is_str) -> x0: m
    asm.bind_label("__zelo_map_new");
    asm.stp_pre(29, 30, 31, -48);
    asm.mov_reg(29, 31);
    asm.movz(9, 16, 0); // cap = 16
    asm.bind_label("__mn_pow2");
    asm.cmp_reg(9, 0);
    asm.b_cond(COND_GE, "__mn_pow2_done");
    asm.add_reg(9, 9, 9);
    asm.b("__mn_pow2");
    asm.bind_label("__mn_pow2_done");
    asm.str_uoff(9, 31, 16); // cap
    asm.movz(0, 32, 0);
    asm.bl("__zelo_mmap_zero");
    asm.str_uoff(0, 31, 24); // m
    asm.ldr_uoff(9, 31, 16); // cap
    asm.movz(10, 24, 0);
    asm.mul_reg(0, 9, 10);
    asm.bl("__zelo_mmap_zero"); // entries
    asm.ldr_uoff(11, 31, 24); // m
    asm.ldr_uoff(9, 31, 16);  // cap
    asm.str_uoff(9, 11, 8);   // m.cap = cap
    asm.str_uoff(0, 11, 16);  // m.entries = entries
    asm.mov_reg(0, 11);
    asm.ldp_post(29, 30, 31, 48);
    asm.ret();

    // __zelo_map_rehash(x0: m, x1: new_cap, x2: key_is_str)
    // Stack: [16]=m, [24]=new_cap, [32]=kis, [40]=old_entries, [48]=old_cap, [56]=new_entries, [64]=i
    asm.bind_label("__zelo_map_rehash");
    asm.stp_pre(29, 30, 31, -80);
    asm.mov_reg(29, 31);
    asm.str_uoff(0, 31, 16);
    asm.str_uoff(1, 31, 24);
    asm.str_uoff(2, 31, 32);
    asm.ldr_uoff(9, 0, 16); // old_entries
    asm.ldr_uoff(10, 0, 8); // old_cap
    asm.str_uoff(9, 31, 40);
    asm.str_uoff(10, 31, 48);
    asm.movz(11, 24, 0);
    asm.mul_reg(0, 1, 11);
    asm.bl("__zelo_mmap_zero");
    asm.str_uoff(0, 31, 56); // new_entries
    asm.movz(9, 0, 0);
    asm.str_uoff(9, 31, 64); // i = 0
    asm.movz(10, 0, 0);
    asm.ldr_uoff(11, 31, 16);
    asm.str_uoff(10, 11, 0); // m.len = 0
    asm.bind_label("__mr_loop");
    asm.ldr_uoff(9, 31, 64);
    asm.ldr_uoff(10, 31, 48);
    asm.cmp_reg(9, 10);
    asm.b_cond(COND_GE, "__mr_done");
    // e = old_entries + i * 24
    asm.movz(11, 24, 0);
    asm.mul_reg(12, 9, 11);
    asm.ldr_uoff(13, 31, 40);
    asm.add_reg(13, 13, 12);
    asm.ldr_uoff(14, 13, 0); // state
    asm.cmp_imm(14, 1);
    asm.b_cond(COND_NE, "__mr_next");
    // Hash old entry key
    asm.ldr_uoff(0, 13, 8);  // key
    asm.ldr_uoff(1, 31, 32); // kis
    asm.bl("__zelo_map_hash");
    asm.ldr_uoff(10, 31, 24); // new_cap
    asm.sub_imm(10, 10, 1);   // mask
    asm.and_reg(11, 0, 10);   // slot
    asm.ldr_uoff(12, 31, 56); // new_entries
    asm.bind_label("__mr_probe");
    asm.movz(13, 24, 0);
    asm.mul_reg(14, 11, 13);
    asm.add_reg(14, 12, 14);
    asm.ldr_uoff(15, 14, 0); // ne[slot].state
    asm.cbz(15, "__mr_place");
    asm.add_imm(11, 11, 1);
    asm.and_reg(11, 11, 10);
    asm.b("__mr_probe");
    asm.bind_label("__mr_place");
    // Reload old entry ptr
    asm.ldr_uoff(9, 31, 64);
    asm.movz(13, 24, 0);
    asm.mul_reg(15, 9, 13);
    asm.ldr_uoff(13, 31, 40);
    asm.add_reg(13, 13, 15);
    asm.movz(1, 1, 0);
    asm.ldr_uoff(2, 13, 8);
    asm.ldr_uoff(3, 13, 16);
    asm.str_uoff(1, 14, 0);
    asm.str_uoff(2, 14, 8);
    asm.str_uoff(3, 14, 16);
    asm.ldr_uoff(4, 31, 16); // m
    asm.ldr_uoff(5, 4, 0);
    asm.add_imm(5, 5, 1);
    asm.str_uoff(5, 4, 0);
    asm.bind_label("__mr_next");
    asm.ldr_uoff(9, 31, 64);
    asm.add_imm(9, 9, 1);
    asm.str_uoff(9, 31, 64);
    asm.b("__mr_loop");
    asm.bind_label("__mr_done");
    asm.ldr_uoff(4, 31, 16); // m
    asm.ldr_uoff(5, 31, 24); // new_cap
    asm.ldr_uoff(6, 31, 56); // new_entries
    asm.ldr_uoff(7, 4, 0);   // new_len
    asm.str_uoff(5, 4, 8);   // m.cap
    asm.str_uoff(6, 4, 16);  // m.entries
    asm.str_uoff(7, 4, 24);  // m.used = new_len
    asm.ldp_post(29, 30, 31, 80);
    asm.ret();

    // __zelo_map_insert(x0: m, x1: key, x2: val, x3: key_is_str)
    // Stack: [16]=m, [24]=key, [32]=val, [40]=kis, [48]=slot, [56]=first_tomb
    asm.bind_label("__zelo_map_insert");
    asm.stp_pre(29, 30, 31, -80);
    asm.mov_reg(29, 31);
    asm.cbz(0, "__mi_ret");
    asm.str_uoff(0, 31, 16);
    asm.str_uoff(1, 31, 24);
    asm.str_uoff(2, 31, 32);
    asm.str_uoff(3, 31, 40);
    // Rehash check: (used + 1) * 10 >= cap * 7
    asm.ldr_uoff(9, 0, 24); // used
    asm.add_imm(9, 9, 1);
    asm.movz(10, 10, 0);
    asm.mul_reg(9, 9, 10);
    asm.ldr_uoff(11, 0, 8); // cap
    asm.movz(12, 7, 0);
    asm.mul_reg(12, 11, 12);
    asm.cmp_reg(9, 12);
    asm.b_cond(COND_LT, "__mi_no_rehash");
    asm.ldr_uoff(13, 0, 0); // len
    asm.add_reg(13, 13, 13);
    asm.cmp_reg(13, 11);
    asm.b_cond(COND_LT, "__mi_same_cap");
    asm.add_reg(11, 11, 11); // new_cap = cap * 2
    asm.bind_label("__mi_same_cap");
    asm.mov_reg(1, 11);
    asm.ldr_uoff(2, 31, 40);
    asm.bl("__zelo_map_rehash");
    asm.bind_label("__mi_no_rehash");
    asm.ldr_uoff(0, 31, 24); // key
    asm.ldr_uoff(1, 31, 40); // kis
    asm.bl("__zelo_map_hash");
    asm.ldr_uoff(9, 31, 16); // m
    asm.ldr_uoff(10, 9, 8);  // cap
    asm.sub_imm(10, 10, 1);
    asm.and_reg(0, 0, 10);
    asm.str_uoff(0, 31, 48); // slot
    asm.mov_imm64(11, -1);
    asm.str_uoff(11, 31, 56); // first_tomb = -1
    asm.bind_label("__mi_probe");
    asm.ldr_uoff(9, 31, 16);  // m
    asm.ldr_uoff(10, 9, 16);  // entries
    asm.ldr_uoff(11, 31, 48); // slot
    asm.movz(12, 24, 0);
    asm.mul_reg(13, 11, 12);
    asm.add_reg(13, 10, 13);  // entry_ptr
    asm.ldr_uoff(14, 13, 0);  // state
    asm.cbz(14, "__mi_insert_empty");
    asm.cmp_imm(14, 1);
    asm.b_cond(COND_NE, "__mi_tomb");
    // state == 1: compare keys
    asm.ldr_uoff(0, 13, 8);   // e.key
    asm.ldr_uoff(1, 31, 24);  // key
    asm.ldr_uoff(2, 31, 40);  // kis
    asm.bl("__zelo_map_eq");
    asm.cbz(0, "__mi_step");
    // Update existing entry
    asm.ldr_uoff(9, 31, 16);
    asm.ldr_uoff(10, 9, 16);
    asm.ldr_uoff(11, 31, 48);
    asm.movz(12, 24, 0);
    asm.mul_reg(13, 11, 12);
    asm.add_reg(13, 10, 13);
    asm.ldr_uoff(14, 31, 32); // val
    asm.str_uoff(14, 13, 16);
    asm.b("__mi_ret");
    asm.bind_label("__mi_tomb");
    asm.ldr_uoff(15, 31, 56);
    asm.cmp_imm(15, 0);
    asm.b_cond(COND_GE, "__mi_step");
    asm.str_uoff(11, 31, 56);
    asm.bind_label("__mi_step");
    asm.ldr_uoff(9, 31, 16);
    asm.ldr_uoff(10, 9, 8);
    asm.sub_imm(10, 10, 1);
    asm.ldr_uoff(11, 31, 48);
    asm.add_imm(11, 11, 1);
    asm.and_reg(11, 11, 10);
    asm.str_uoff(11, 31, 48);
    asm.b("__mi_probe");
    asm.bind_label("__mi_insert_empty");
    asm.ldr_uoff(11, 31, 56); // first_tomb
    asm.cmp_imm(11, 0);
    asm.b_cond(COND_GE, "__mi_use_dst");
    asm.ldr_uoff(11, 31, 48); // slot
    asm.bind_label("__mi_use_dst");
    asm.ldr_uoff(9, 31, 16);  // m
    asm.ldr_uoff(10, 9, 16);  // entries
    asm.movz(12, 24, 0);
    asm.mul_reg(13, 11, 12);
    asm.add_reg(13, 10, 13);  // dst_entry
    asm.ldr_uoff(14, 13, 0);  // old state
    asm.cbnz(14, "__mi_no_inc_used");
    asm.ldr_uoff(15, 9, 24);  // used
    asm.add_imm(15, 15, 1);
    asm.str_uoff(15, 9, 24);
    asm.bind_label("__mi_no_inc_used");
    asm.movz(1, 1, 0);
    asm.ldr_uoff(2, 31, 24);  // key
    asm.ldr_uoff(3, 31, 32);  // val
    asm.str_uoff(1, 13, 0);
    asm.str_uoff(2, 13, 8);
    asm.str_uoff(3, 13, 16);
    asm.ldr_uoff(4, 9, 0);    // len
    asm.add_imm(4, 4, 1);
    asm.str_uoff(4, 9, 0);
    asm.bind_label("__mi_ret");
    asm.ldp_post(29, 30, 31, 80);
    asm.ret();

    // __zelo_map_get_or(x0: m, x1: key, x2: def, x3: key_is_str) -> x0
    // Stack: [16]=m, [24]=key, [32]=def, [40]=kis, [48]=slot, [56]=probes
    asm.bind_label("__zelo_map_get_or");
    asm.stp_pre(29, 30, 31, -80);
    asm.mov_reg(29, 31);
    asm.str_uoff(0, 31, 16);
    asm.str_uoff(1, 31, 24);
    asm.str_uoff(2, 31, 32);
    asm.str_uoff(3, 31, 40);
    asm.cbz(0, "__mg_def");
    asm.ldr_uoff(9, 0, 0);
    asm.cbz(9, "__mg_def");
    asm.mov_reg(0, 1);
    asm.mov_reg(1, 3);
    asm.bl("__zelo_map_hash");
    asm.ldr_uoff(9, 31, 16);
    asm.ldr_uoff(10, 9, 8);
    asm.sub_imm(10, 10, 1);
    asm.and_reg(0, 0, 10);
    asm.str_uoff(0, 31, 48);
    asm.movz(11, 0, 0);
    asm.str_uoff(11, 31, 56);
    asm.bind_label("__mg_probe");
    asm.ldr_uoff(9, 31, 16);
    asm.ldr_uoff(10, 9, 8);   // cap
    asm.ldr_uoff(11, 31, 56); // probes
    asm.cmp_reg(11, 10);
    asm.b_cond(COND_GE, "__mg_def");
    asm.ldr_uoff(12, 9, 16);  // entries
    asm.ldr_uoff(13, 31, 48); // slot
    asm.movz(14, 24, 0);
    asm.mul_reg(15, 13, 14);
    asm.add_reg(15, 12, 15);
    asm.ldr_uoff(1, 15, 0);   // state
    asm.cbz(1, "__mg_def");
    asm.cmp_imm(1, 1);
    asm.b_cond(COND_NE, "__mg_step");
    asm.ldr_uoff(0, 15, 8);
    asm.ldr_uoff(1, 31, 24);
    asm.ldr_uoff(2, 31, 40);
    asm.bl("__zelo_map_eq");
    asm.cbz(0, "__mg_step");
    asm.ldr_uoff(9, 31, 16);
    asm.ldr_uoff(12, 9, 16);
    asm.ldr_uoff(13, 31, 48);
    asm.movz(14, 24, 0);
    asm.mul_reg(15, 13, 14);
    asm.add_reg(15, 12, 15);
    asm.ldr_uoff(0, 15, 16);
    asm.ldp_post(29, 30, 31, 80);
    asm.ret();
    asm.bind_label("__mg_step");
    asm.ldr_uoff(9, 31, 16);
    asm.ldr_uoff(10, 9, 8);
    asm.sub_imm(10, 10, 1);
    asm.ldr_uoff(13, 31, 48);
    asm.add_imm(13, 13, 1);
    asm.and_reg(13, 13, 10);
    asm.str_uoff(13, 31, 48);
    asm.ldr_uoff(11, 31, 56);
    asm.add_imm(11, 11, 1);
    asm.str_uoff(11, 31, 56);
    asm.b("__mg_probe");
    asm.bind_label("__mg_def");
    asm.ldr_uoff(0, 31, 32);
    asm.ldp_post(29, 30, 31, 80);
    asm.ret();

    // __zelo_map_contains(x0: m, x1: key, x2: key_is_str) -> x0 (0 or 1)
    asm.bind_label("__zelo_map_contains");
    asm.stp_pre(29, 30, 31, -64);
    asm.mov_reg(29, 31);
    asm.str_uoff(0, 31, 16);
    asm.str_uoff(1, 31, 24);
    asm.str_uoff(2, 31, 32);
    asm.cbz(0, "__mc_no");
    asm.ldr_uoff(9, 0, 0);
    asm.cbz(9, "__mc_no");
    asm.mov_reg(0, 1);
    asm.mov_reg(1, 2);
    asm.bl("__zelo_map_hash");
    asm.ldr_uoff(9, 31, 16);
    asm.ldr_uoff(10, 9, 8);
    asm.sub_imm(10, 10, 1);
    asm.and_reg(0, 0, 10);
    asm.str_uoff(0, 31, 40); // slot
    asm.movz(11, 0, 0);
    asm.str_uoff(11, 31, 48); // probes
    asm.bind_label("__mc_probe");
    asm.ldr_uoff(9, 31, 16);
    asm.ldr_uoff(10, 9, 8);
    asm.ldr_uoff(11, 31, 48);
    asm.cmp_reg(11, 10);
    asm.b_cond(COND_GE, "__mc_no");
    asm.ldr_uoff(12, 9, 16);
    asm.ldr_uoff(13, 31, 40);
    asm.movz(14, 24, 0);
    asm.mul_reg(15, 13, 14);
    asm.add_reg(15, 12, 15);
    asm.ldr_uoff(1, 15, 0);
    asm.cbz(1, "__mc_no");
    asm.cmp_imm(1, 1);
    asm.b_cond(COND_NE, "__mc_step");
    asm.ldr_uoff(0, 15, 8);
    asm.ldr_uoff(1, 31, 24);
    asm.ldr_uoff(2, 31, 32);
    asm.bl("__zelo_map_eq");
    asm.cbz(0, "__mc_step");
    asm.movz(0, 1, 0);
    asm.ldp_post(29, 30, 31, 64);
    asm.ret();
    asm.bind_label("__mc_step");
    asm.ldr_uoff(9, 31, 16);
    asm.ldr_uoff(10, 9, 8);
    asm.sub_imm(10, 10, 1);
    asm.ldr_uoff(13, 31, 40);
    asm.add_imm(13, 13, 1);
    asm.and_reg(13, 13, 10);
    asm.str_uoff(13, 31, 40);
    asm.ldr_uoff(11, 31, 48);
    asm.add_imm(11, 11, 1);
    asm.str_uoff(11, 31, 48);
    asm.b("__mc_probe");
    asm.bind_label("__mc_no");
    asm.movz(0, 0, 0);
    asm.ldp_post(29, 30, 31, 64);
    asm.ret();

    // __zelo_map_remove(x0: m, x1: key, x2: key_is_str) -> x0 (0 or 1)
    asm.bind_label("__zelo_map_remove");
    asm.stp_pre(29, 30, 31, -64);
    asm.mov_reg(29, 31);
    asm.str_uoff(0, 31, 16);
    asm.str_uoff(1, 31, 24);
    asm.str_uoff(2, 31, 32);
    asm.cbz(0, "__mrm_no");
    asm.ldr_uoff(9, 0, 0);
    asm.cbz(9, "__mrm_no");
    asm.mov_reg(0, 1);
    asm.mov_reg(1, 2);
    asm.bl("__zelo_map_hash");
    asm.ldr_uoff(9, 31, 16);
    asm.ldr_uoff(10, 9, 8);
    asm.sub_imm(10, 10, 1);
    asm.and_reg(0, 0, 10);
    asm.str_uoff(0, 31, 40);
    asm.movz(11, 0, 0);
    asm.str_uoff(11, 31, 48);
    asm.bind_label("__mrm_probe");
    asm.ldr_uoff(9, 31, 16);
    asm.ldr_uoff(10, 9, 8);
    asm.ldr_uoff(11, 31, 48);
    asm.cmp_reg(11, 10);
    asm.b_cond(COND_GE, "__mrm_no");
    asm.ldr_uoff(12, 9, 16);
    asm.ldr_uoff(13, 31, 40);
    asm.movz(14, 24, 0);
    asm.mul_reg(15, 13, 14);
    asm.add_reg(15, 12, 15);
    asm.ldr_uoff(1, 15, 0);
    asm.cbz(1, "__mrm_no");
    asm.cmp_imm(1, 1);
    asm.b_cond(COND_NE, "__mrm_step");
    asm.ldr_uoff(0, 15, 8);
    asm.ldr_uoff(1, 31, 24);
    asm.ldr_uoff(2, 31, 32);
    asm.bl("__zelo_map_eq");
    asm.cbz(0, "__mrm_step");
    asm.ldr_uoff(9, 31, 16);
    asm.ldr_uoff(12, 9, 16);
    asm.ldr_uoff(13, 31, 40);
    asm.movz(14, 24, 0);
    asm.mul_reg(15, 13, 14);
    asm.add_reg(15, 12, 15);
    asm.movz(2, 2, 0);
    asm.str_uoff(2, 15, 0); // tombstone
    asm.ldr_uoff(3, 9, 0);
    asm.sub_imm(3, 3, 1);
    asm.str_uoff(3, 9, 0);
    asm.movz(0, 1, 0);
    asm.ldp_post(29, 30, 31, 64);
    asm.ret();
    asm.bind_label("__mrm_step");
    asm.ldr_uoff(9, 31, 16);
    asm.ldr_uoff(10, 9, 8);
    asm.sub_imm(10, 10, 1);
    asm.ldr_uoff(13, 31, 40);
    asm.add_imm(13, 13, 1);
    asm.and_reg(13, 13, 10);
    asm.str_uoff(13, 31, 40);
    asm.ldr_uoff(11, 31, 48);
    asm.add_imm(11, 11, 1);
    asm.str_uoff(11, 31, 48);
    asm.b("__mrm_probe");
    asm.bind_label("__mrm_no");
    asm.movz(0, 0, 0);
    asm.ldp_post(29, 30, 31, 64);
    asm.ret();
}

/// Compiles a Zelo `HirProgram` directly into native ARM64 + NEON 128-bit SIMD machine code
/// with ZERO LLVM, ZERO `clang`, ZERO `ld`, ZERO `codesign`!
///
/// Natively supports:
/// - Scalars (`i64`, `f64`, `f32`, `bool`), recursion, `become` O(1) tail calls
/// - Monomorphized `struct`s (unboxed stack layouts, struct literals, field reads/writes, pass-by-ptr)
/// - Monomorphized `Vec<T>` (`::new()`, `::with_capacity(n)`, `::zeroed(n)`, `.len()`, `.push(v)`, `v[i]` r/w, pass-by-ptr)
/// - First-class SoA `table` (`::zeroed(n)`, `.len()`, `p.col[i]` r/w) backed by zero-libc `SYS_mmap`
/// - **Auto-NEON 128-bit SIMD vectorization** (`V.2D` & `V.4S`, hardware `FMLA`) on BOTH `table` AND `Vec<T>` loops!
/// Zero-libc Darwin trap stubs for runtime bounds, div0/overflow, contract, and allocation safety.
fn emit_trap_helpers(asm: &mut Arm64Asm) {
    let traps = [
        ("__zelo_trap_bounds", b"zelo: index out of bounds\n".as_slice(), 101u16),
        ("__zelo_trap_div0", b"zelo: integer division by zero or overflow\n".as_slice(), 102u16),
        ("__zelo_trap_contract", b"zelo: contract violation\n".as_slice(), 103u16),
        ("__zelo_trap_alloc", b"zelo: invalid negative allocation size\n".as_slice(), 104u16),
    ];
    for (lbl, msg, code) in traps {
        let ro = asm.add_rodata(msg);
        asm.bind_label(lbl);
        asm.movz(0, 2, 0);
        asm.adr_rodata(1, ro);
        asm.movz(2, msg.len() as u16, 0);
        asm.movz(16, 4, 0);
        asm.svc_darwin();
        asm.movz(0, code, 0);
        asm.movz(16, 1, 0);
        asm.svc_darwin();
    }
}

pub fn compile_program_arm64(prog: &HirProgram) -> Result<CompiledArm64, String> {
    let empty: HashSet<(String, usize, usize)> = HashSet::new();
    compile_program_arm64_with_proofs(prog, &empty, &empty)
}

fn is_sret_ty(ty: &Ty) -> bool {
    matches!(ty, Ty::Vec(_) | Ty::Slice(_) | Ty::Struct(_))
}

fn is_zelo_rt_builtin(name: &str) -> bool {
    matches!(
        name,
        "fs_exists"
            | "fs_file_size"
            | "fs_read_str"
            | "fs_read_str_range"
            | "fs_read_u64_le"
            | "fs_read_bytes"
            | "fs_read_u8_slice"
            | "fs_read_u8_into"
            | "fs_read_f16_slice"
            | "fs_read_f32_slice"
            | "fs_read_f16_into"
            | "fs_read_f32_into"
            | "fs_write_str"
            | "fs_write_bytes"
            | "fs_write_f16_vec"
            | "fs_write_f32_vec"
            | "json_validate"
            | "json_count_keys"
            | "json_get_str"
            | "json_get_i64"
            | "json_escape"
            | "__rt_crc32c_slice"
            | "__rt_sha256_into"
            | "__rt_sha256_hex"
            | "__rt_base64_encode_slice"
            | "__rt_base64_decode_slice"
            | "__rt_sort_i64_slice"
            | "__rt_sort_u32_slice"
            | "__rt_par_sort_i64_slice"
            | "__rt_par_sort_u32_slice"
            | "__rt_json_parse_tape"
            | "__rt_str_to_u8_vec"
            | "__rt_empty_u8_slice"
            | "__rt_json_tape_unescape"
            | "__rt_json_tape_key_eq"
            | "__rt_json_tape_i64"
            | "__rt_json_lazy_obj_get_i64"
            | "__rt_json_tape_f64"
            | "__rt_json_tape_stringify"
            | "__rt_regex_compile"
            | "__rt_regex_free"
            | "__rt_regex_is_match_slice"
            | "__rt_regex_find_span_slice"
            | "__rt_regex_count_matches_slice"
            | "__rt_regex_count_lines_slice"
            | "__rt_regex_par_count_lines_slice"
            | "__rt_regex_grep_file_count"
            | "__rt_json_query_path_str"
            | "__rt_json_query_path_i64"
            | "__rt_json_stream_sum_i64"
            | "__rt_json_stream_sum_f64"
            | "__rt_json_stream_count_eq_str"
            | "__rt_json_stream_filter_sum_i64"
            | "__rt_json_par_ndjson_filter_sum_i64"
            | "__rt_affine_pow_u64"
            | "__rt_arith_sum_i64"
            | "__rt_can_affine_mod_sum"
            | "__rt_affine_mod_sum"
            | "http_listen"
            | "http_local_port"
            | "http_accept"
            | "http_req_method"
            | "http_req_path"
            | "http_req_body"
            | "http_respond"
            | "http_sse_begin"
            | "http_sse_send"
            | "http_sse_end"
            | "http_close"
            | "http_post_local"
    )
}

#[cfg(target_os = "macos")]
fn probe_dlopen(path: &str) -> bool {
    unsafe extern "C" {
        fn dlopen(path: *const core::ffi::c_char, mode: i32) -> *mut core::ffi::c_void;
    }
    const RTLD_LAZY: i32 = 0x1;
    let Ok(cpath) = std::ffi::CString::new(path) else {
        return false;
    };
    unsafe { !dlopen(cpath.as_ptr(), RTLD_LAZY).is_null() }
}

#[cfg(not(target_os = "macos"))]
fn probe_dlopen(_path: &str) -> bool {
    false
}

fn resolve_extern_dylib(ef: &HirExternFn) -> Result<ExternDylib, String> {
    if !ef.link_frameworks.is_empty() {
        if ef.link_frameworks.len() > 1 || !ef.link_libs.is_empty() {
            return Err("extern fn with multiple link libraries/frameworks defers to LLVM".into());
        }
        let fw = &ef.link_frameworks[0];
        let fp = format!("/System/Library/Frameworks/{}.framework/{}", fw, fw);
        if probe_dlopen(&fp) {
            return Ok(ExternDylib::Framework(fw.clone()));
        }
        return Err(format!("framework `{}` not directly loadable; deferring to LLVM", fw));
    }
    if ef.link_libs.is_empty() {
        return Ok(ExternDylib::LibSystem);
    }
    if ef.link_libs.len() > 1 {
        return Err("extern fn with multiple @link libraries defers to LLVM".into());
    }
    let lib = &ef.link_libs[0];
    if matches!(lib.as_str(), "c" | "m" | "System") {
        return Ok(ExternDylib::LibSystem);
    }
    let candidates = if lib.starts_with('/') {
        vec![lib.clone()]
    } else {
        vec![
            format!("/usr/lib/lib{}.dylib", lib),
            format!("/usr/lib/lib{}.1.dylib", lib),
            format!("/opt/homebrew/lib/lib{}.dylib", lib),
            format!("/usr/local/lib/lib{}.dylib", lib),
        ]
    };
    for cand in candidates {
        if probe_dlopen(&cand) {
            return Ok(ExternDylib::DylibPath(cand));
        }
    }
    Err(format!("@link(\"{}\") not directly loadable; deferring to LLVM", lib))
}

fn block_uses_zelo_rt(blk: &HirBlock) -> bool {
    for s in &blk.stmts {
        match s {
            HirStmt::Let { value, .. }
            | HirStmt::Assign { value, .. }
            | HirStmt::Assert { cond: value, .. }
            | HirStmt::Expr(value) => {
                if expr_uses_zelo_rt(value) {
                    return true;
                }
            }
            HirStmt::Return { value: Some(v), .. } => {
                if expr_uses_zelo_rt(v) {
                    return true;
                }
            }
            HirStmt::If { cond, then_block, else_block, .. } => {
                if expr_uses_zelo_rt(cond)
                    || block_uses_zelo_rt(then_block)
                    || else_block.as_ref().is_some_and(block_uses_zelo_rt)
                {
                    return true;
                }
            }
            HirStmt::While { cond, body, .. } => {
                if expr_uses_zelo_rt(cond) || block_uses_zelo_rt(body) {
                    return true;
                }
            }
            HirStmt::ForRange { start, end, body, .. } => {
                if expr_uses_zelo_rt(start) || expr_uses_zelo_rt(end) || block_uses_zelo_rt(body) {
                    return true;
                }
            }
            HirStmt::Become { callee, args, .. } => {
                if is_zelo_rt_builtin(callee) || args.iter().any(|(_, a)| expr_uses_zelo_rt(a)) {
                    return true;
                }
            }
            _ => {}
        }
    }
    blk.tail_expr.as_deref().is_some_and(expr_uses_zelo_rt)
}

fn expr_uses_zelo_rt(e: &HirExpr) -> bool {
    match &e.kind {
        HirExprKind::Call { callee, args } => {
            is_zelo_rt_builtin(callee) || args.iter().any(|(_, a)| expr_uses_zelo_rt(a))
        }
        HirExprKind::Binary { lhs, rhs, .. } => expr_uses_zelo_rt(lhs) || expr_uses_zelo_rt(rhs),
        HirExprKind::Unary { operand, .. }
        | HirExprKind::Cast { expr: operand, .. }
        | HirExprKind::Field { base: operand, .. }
        | HirExprKind::VecLen { vec: operand }
        | HirExprKind::TableLen { table: operand, .. }
        | HirExprKind::StrLen { str_expr: operand } => expr_uses_zelo_rt(operand),
        HirExprKind::VecPush { vec, value } | HirExprKind::VecIndex { vec, index: value } => {
            expr_uses_zelo_rt(vec) || expr_uses_zelo_rt(value)
        }
        HirExprKind::VecSlice { base, start, end } | HirExprKind::StrSlice { base, start, end } => {
            expr_uses_zelo_rt(base) || expr_uses_zelo_rt(start) || expr_uses_zelo_rt(end)
        }
        HirExprKind::StructLit { fields, .. } => fields.iter().any(|(_, f)| expr_uses_zelo_rt(f)),
        HirExprKind::EnumLit { payload, .. } => payload.iter().any(expr_uses_zelo_rt),
        HirExprKind::Match { scrutinee, arms } => {
            expr_uses_zelo_rt(scrutinee) || arms.iter().any(|a| block_uses_zelo_rt(&a.body))
        }
        HirExprKind::StrInterp { parts } => parts
            .iter()
            .any(|p| matches!(p, HirInterpPart::Expr(ex) if expr_uses_zelo_rt(ex))),
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            expr_uses_zelo_rt(cond)
                || block_uses_zelo_rt(then_block)
                || block_uses_zelo_rt(else_block)
        }
        HirExprKind::ParReduce { init, start, end, body, .. } => {
            expr_uses_zelo_rt(init)
                || expr_uses_zelo_rt(start)
                || expr_uses_zelo_rt(end)
                || block_uses_zelo_rt(body)
        }
        _ => false,
    }
}

pub fn compile_program_arm64_with_proofs(
    prog: &HirProgram,
    proved_bounds: &HashSet<(String, usize, usize)>,
    proved_div0: &HashSet<(String, usize, usize)>,
) -> Result<CompiledArm64, String> {
    if !prog.functions.iter().any(|f| f.name == "main") {
        return Err("direct ARM64 requires `main` entry point".into());
    }
    let (reachable_fns, used_structs) = compute_arm64_reachability(prog);
    if prog.structs.iter().any(|s| {
        used_structs.contains(&s.name)
            && s.fields
                .iter()
                .any(|(_, t)| matches!(t, Ty::Slice(_) | Ty::Vec(_)))
    }) {
        return Err("nested slice/vec struct fields defer to in-process LLVM backend".into());
    }
    let mut extern_map: HashMap<String, (&HirExternFn, ExternDylib)> = HashMap::new();
    for ef in &prog.extern_fns {
        if !reachable_fns.contains(&ef.name) {
            continue;
        }
        if matches!(ef.ret_ty, Ty::Struct(_) | Ty::Vec(_) | Ty::Slice(_))
            || ef
                .params
                .iter()
                .any(|p| matches!(p.ty, Ty::Struct(_) | Ty::Vec(_) | Ty::Slice(_)))
        {
            return Err(format!(
                "extern \"C\" fn `{}` passes/returns aggregate by value; routing to LLVM backend",
                ef.name
            ));
        }
        let gpr_cnt = ef.params.iter().filter(|p| !p.ty.is_float()).count();
        let fpr_cnt = ef.params.iter().filter(|p| p.ty.is_float()).count();
        if gpr_cnt > 8 || fpr_cnt > 8 {
            return Err(format!(
                "extern \"C\" fn `{}` exceeds 8 register args; routing to LLVM backend",
                ef.name
            ));
        }
        let dylib = resolve_extern_dylib(ef)?;
        extern_map.insert(ef.name.clone(), (ef, dylib));
    }
    let uses_zelo_rt = prog
        .functions
        .iter()
        .any(|f| reachable_fns.contains(&f.name) && block_uses_zelo_rt(&f.body));
    let mut asm = Arm64Asm::new();
    let mut consts = HashMap::new();
    for c in &prog.consts {
        if let HirExprKind::IntLit(v) = c.value.kind {
            consts.insert(c.name.clone(), v);
        }
    }

    let mut tables: HashMap<String, Vec<(String, Ty)>> = HashMap::new();
    for t in &prog.tables {
        tables.insert(t.name.clone(), t.columns.clone());
    }

    let mut structs: HashMap<String, Vec<(String, Ty)>> = HashMap::new();
    for s in &prog.structs {
        structs.insert(s.name.clone(), s.fields.clone());
    }

    let mut enums: HashMap<String, usize> = HashMap::new();
    for e in &prog.enums {
        let max_fields = e.variants.iter().map(|(_, f)| f.len()).max().unwrap_or(0);
        enums.insert(e.name.clone(), max_fields);
    }

    asm.b("__zelo_entry");
    emit_entry_helper(&mut asm, uses_zelo_rt);
    emit_arg_str_helper(&mut asm);
    emit_clock_ns_helper(&mut asm);
    emit_trap_helpers(&mut asm);
    emit_mmap_zero_helper(&mut asm);
    emit_memcpy_helper(&mut asm);
    emit_strlen_helper(&mut asm);
    emit_print_str_helper(&mut asm);
    emit_println_str_helper(&mut asm);
    emit_streq_helper(&mut asm);
    emit_str_concat_helper(&mut asm);
    emit_str_slice_helper(&mut asm);
    emit_i64_to_str_helper(&mut asm);
    emit_f64_to_str_helper(&mut asm);
    emit_bool_to_str_helper(&mut asm);
    emit_print_i64_helper(&mut asm);
    emit_splitmix64_helper(&mut asm);
    emit_str_byte_at_helper(&mut asm);
    emit_str_from_byte_helper(&mut asm);
    emit_str_hash_helper(&mut asm);
    emit_str_to_i64_helper(&mut asm);
    emit_str_find_helper(&mut asm);
    emit_map_helpers(&mut asm);

    let mut lbl_seq = 0usize;
    for func in &prog.functions {
        if !reachable_fns.contains(&func.name) {
            continue;
        }
        let mut cg = FnCodegen {
            asm: &mut asm,
            fn_name: &func.name,
            consts: &consts,
            tables: &tables,
            structs: &structs,
            enums: &enums,
            locals: HashMap::new(),
            table_locals: HashMap::new(),
            vec_locals: HashMap::new(),
            slice_locals: HashSet::new(),
            mut_scalar_locals: HashSet::new(),
            struct_locals: HashMap::new(),
            next_slot: 0,
            max_slot: 0,
            frame_size: 0,
            lbl_seq: &mut lbl_seq,
            loop_stack: Vec::new(),
            proved_bounds,
            proved_div0,
            current_ensures: &func.ensures,
            ret_ty: &func.ret_ty,
            sret_slot: None,
            extern_map: &extern_map,
        };
        cg.compile_fn(func)?;
    }

    asm.finish("__zelo_entry")
}

fn emit_entry_helper(asm: &mut Arm64Asm, sync_rt_args: bool) {
    // `__zelo_entry(x0=argc, x1=argv) -> x0`: saves `[argc, argv]` on stack and pins `x28` to it.
    asm.bind_label("__zelo_entry");
    asm.sub_imm(31, 31, 48);
    asm.str_uoff(29, 31, 0);
    asm.str_uoff(30, 31, 8);
    asm.str_uoff(28, 31, 16);
    asm.str_uoff(0, 31, 24);
    asm.str_uoff(1, 31, 32);
    asm.mov_reg(29, 31);
    asm.add_imm(28, 31, 24);
    if sync_rt_args {
        asm.bl_extern("zelo_set_args", ExternDylib::ZeloRuntime);
    }
    asm.bl("fn__main");
    asm.ldr_uoff(28, 31, 16);
    asm.ldr_uoff(29, 31, 0);
    asm.ldr_uoff(30, 31, 8);
    asm.add_imm(31, 31, 48);
    asm.ret();
}

fn emit_arg_str_helper(asm: &mut Arm64Asm) {
    let empty_ro = asm.add_rodata(b"\0");
    asm.bind_label("__zelo_arg_str");
    asm.cmp_imm(0, 0);
    asm.b_cond(COND_LT, "__arg_str_empty");
    asm.ldr_uoff(9, 28, 0);
    asm.cmp_reg(0, 9);
    asm.b_cond(COND_GE, "__arg_str_empty");
    asm.ldr_uoff(10, 28, 8);
    asm.cbz(10, "__arg_str_empty");
    asm.add_reg_lsl(10, 10, 0, 3);
    asm.ldr_uoff(0, 10, 0);
    asm.cbz(0, "__arg_str_empty");
    asm.ret();
    asm.bind_label("__arg_str_empty");
    asm.adr_rodata(0, empty_ro);
    asm.ret();
}

fn emit_clock_ns_helper(asm: &mut Arm64Asm) {
    asm.bind_label("__zelo_clock_ns");
    asm.emit(0xd53be049); // mrs x9, cntvct_el0
    asm.emit(0xd53be00a); // mrs x10, cntfrq_el0
    asm.mov_imm64(11, 1_000_000_000);
    asm.udiv_reg(12, 9, 10);
    asm.msub_reg(13, 12, 10, 9);
    asm.mul_reg(12, 12, 11);
    asm.mul_reg(13, 13, 11);
    asm.udiv_reg(13, 13, 10);
    asm.add_reg(0, 12, 13);
    asm.ret();
}

fn compute_arm64_reachability(prog: &HirProgram) -> (HashSet<String>, HashSet<String>) {
    let fn_map: HashMap<&str, &HirFn> = prog
        .functions
        .iter()
        .map(|f| (f.name.as_str(), f))
        .collect();
    let struct_map: HashMap<&str, &HirStruct> = prog
        .structs
        .iter()
        .map(|s| (s.name.as_str(), s))
        .collect();
    let enum_map: HashMap<&str, &HirEnum> = prog
        .enums
        .iter()
        .map(|e| (e.name.as_str(), e))
        .collect();
    let table_map: HashMap<&str, &HirTable> = prog
        .tables
        .iter()
        .map(|t| (t.name.as_str(), t))
        .collect();

    fn record_ty(
        ty: &Ty,
        struct_map: &HashMap<&str, &HirStruct>,
        enum_map: &HashMap<&str, &HirEnum>,
        table_map: &HashMap<&str, &HirTable>,
        used_structs: &mut HashSet<String>,
        seen_enums: &mut HashSet<String>,
        seen_tables: &mut HashSet<String>,
    ) {
        match ty {
            Ty::Vec(inner) | Ty::Slice(inner) | Ty::Ptr { inner, .. } => {
                record_ty(inner, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
            }
            Ty::Map(k, v) => {
                record_ty(k, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                record_ty(v, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
            }
            Ty::Struct(sname) => {
                if used_structs.insert(sname.clone()) {
                    if let Some(st) = struct_map.get(sname.as_str()) {
                        for (_, fty) in &st.fields {
                            record_ty(fty, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                        }
                    }
                }
            }
            Ty::Enum(ename) => {
                if seen_enums.insert(ename.clone()) {
                    if let Some(en) = enum_map.get(ename.as_str()) {
                        for (_, payload) in &en.variants {
                            for pty in payload {
                                record_ty(pty, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                            }
                        }
                    }
                }
            }
            Ty::Table(tname) => {
                if seen_tables.insert(tname.clone()) {
                    if let Some(tb) = table_map.get(tname.as_str()) {
                        for (_, cty) in &tb.columns {
                            record_ty(cty, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    fn walk_block(
        blk: &HirBlock,
        work: &mut Vec<String>,
        reachable: &mut HashSet<String>,
        struct_map: &HashMap<&str, &HirStruct>,
        enum_map: &HashMap<&str, &HirEnum>,
        table_map: &HashMap<&str, &HirTable>,
        used_structs: &mut HashSet<String>,
        seen_enums: &mut HashSet<String>,
        seen_tables: &mut HashSet<String>,
    ) {
        for s in &blk.stmts {
            match s {
                HirStmt::Let { ty, value, .. } => {
                    record_ty(ty, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                    walk_expr(value, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                }
                HirStmt::Assign { target, value, .. } => {
                    walk_lvalue(target, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                    walk_expr(value, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                }
                HirStmt::If { cond, then_block, else_block, .. } => {
                    walk_expr(cond, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                    walk_block(then_block, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                    if let Some(eb) = else_block {
                        walk_block(eb, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                    }
                }
                HirStmt::While { cond, body, .. } => {
                    walk_expr(cond, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                    walk_block(body, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                }
                HirStmt::ForRange { start, end, body, .. } => {
                    walk_expr(start, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                    walk_expr(end, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                    walk_block(body, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                }
                HirStmt::GpuFor2D { r_start, r_end, c_start, c_end, body, .. } => {
                    walk_expr(r_start, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                    walk_expr(r_end, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                    walk_expr(c_start, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                    walk_expr(c_end, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                    walk_block(body, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                }
                HirStmt::Return { value: Some(v), .. } | HirStmt::Assert { cond: v, .. } | HirStmt::Expr(v) => {
                    walk_expr(v, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                }
                HirStmt::Become { callee, args, .. } => {
                    if reachable.insert(callee.clone()) {
                        work.push(callee.clone());
                    }
                    for (_, a) in args {
                        walk_expr(a, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                    }
                }
                _ => {}
            }
        }
        if let Some(te) = &blk.tail_expr {
            walk_expr(te, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
        }
    }

    fn walk_lvalue(
        lv: &HirLValue,
        work: &mut Vec<String>,
        reachable: &mut HashSet<String>,
        struct_map: &HashMap<&str, &HirStruct>,
        enum_map: &HashMap<&str, &HirEnum>,
        table_map: &HashMap<&str, &HirTable>,
        used_structs: &mut HashSet<String>,
        seen_enums: &mut HashSet<String>,
        seen_tables: &mut HashSet<String>,
    ) {
        match lv {
            HirLValue::Var { ty, .. } | HirLValue::Field { ty, .. } => {
                record_ty(ty, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                if let HirLValue::Field { base, .. } = lv {
                    walk_lvalue(base, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                }
            }
            HirLValue::TableColIndex { index, elem_ty, .. } => {
                record_ty(elem_ty, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                walk_expr(index, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
            }
            HirLValue::VecIndex { base, index, elem_ty, .. } => {
                record_ty(elem_ty, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                walk_lvalue(base, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                walk_expr(index, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
            }
            HirLValue::SharedIndex { row, col, elem_ty, .. } => {
                record_ty(elem_ty, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                walk_expr(row, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                if let Some(c) = col {
                    walk_expr(c, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                }
            }
        }
    }

    fn walk_expr(
        e: &HirExpr,
        work: &mut Vec<String>,
        reachable: &mut HashSet<String>,
        struct_map: &HashMap<&str, &HirStruct>,
        enum_map: &HashMap<&str, &HirEnum>,
        table_map: &HashMap<&str, &HirTable>,
        used_structs: &mut HashSet<String>,
        seen_enums: &mut HashSet<String>,
        seen_tables: &mut HashSet<String>,
    ) {
        record_ty(&e.ty, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
        match &e.kind {
            HirExprKind::Binary { lhs, rhs, .. } => {
                walk_expr(lhs, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                walk_expr(rhs, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
            }
            HirExprKind::Unary { operand, .. }
            | HirExprKind::Cast { expr: operand, .. }
            | HirExprKind::Field { base: operand, .. }
            | HirExprKind::VecLen { vec: operand }
            | HirExprKind::TableLen { table: operand, .. }
            | HirExprKind::StrLen { str_expr: operand } => {
                walk_expr(operand, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
            }
            HirExprKind::VecNew { elem_ty, capacity, .. } => {
                record_ty(elem_ty, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                if let Some(c) = capacity {
                    walk_expr(c, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                }
            }
            HirExprKind::TableNew { capacity, .. } => {
                walk_expr(capacity, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
            }
            HirExprKind::VecPush { vec, value } | HirExprKind::VecIndex { vec, index: value } => {
                walk_expr(vec, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                walk_expr(value, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
            }
            HirExprKind::TablePush { table, values, .. } => {
                walk_expr(table, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                for v in values {
                    walk_expr(v, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                }
            }
            HirExprKind::TableColIndex { table, index, .. } => {
                walk_expr(table, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                walk_expr(index, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
            }
            HirExprKind::SharedIndex { row, col, .. } => {
                walk_expr(row, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                if let Some(c) = col {
                    walk_expr(c, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                }
            }
            HirExprKind::VecSlice { base, start, end } | HirExprKind::StrSlice { base, start, end } => {
                walk_expr(base, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                walk_expr(start, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                walk_expr(end, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
            }
            HirExprKind::StructLit { name: struct_name, fields } => {
                if used_structs.insert(struct_name.clone()) {
                    if let Some(st) = struct_map.get(struct_name.as_str()) {
                        for (_, fty) in &st.fields {
                            record_ty(fty, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                        }
                    }
                }
                for (_, fe) in fields {
                    walk_expr(fe, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                }
            }
            HirExprKind::EnumLit { payload, .. } => {
                for pe in payload {
                    walk_expr(pe, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                }
            }
            HirExprKind::Match { scrutinee, arms } => {
                walk_expr(scrutinee, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                for arm in arms {
                    walk_block(&arm.body, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                }
            }
            HirExprKind::StrInterp { parts } => {
                for p in parts {
                    if let HirInterpPart::Expr(ex) = p {
                        walk_expr(ex, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                    }
                }
            }
            HirExprKind::IfExpr { cond, then_block, else_block } => {
                walk_expr(cond, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                walk_block(then_block, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                walk_block(else_block, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
            }
            HirExprKind::ParReduce { init, start, end, body, .. } => {
                walk_expr(init, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                walk_expr(start, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                walk_expr(end, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                walk_block(body, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
            }
            HirExprKind::Call { callee, args } => {
                if reachable.insert(callee.clone()) {
                    work.push(callee.clone());
                }
                for (_, a) in args {
                    walk_expr(a, work, reachable, struct_map, enum_map, table_map, used_structs, seen_enums, seen_tables);
                }
            }
            _ => {}
        }
    }

    let mut reachable = HashSet::new();
    let mut used_structs = HashSet::new();
    let mut seen_enums = HashSet::new();
    let mut seen_tables = HashSet::new();
    let mut work = vec!["main".to_string()];
    reachable.insert("main".to_string());

    while let Some(name) = work.pop() {
        let Some(f) = fn_map.get(name.as_str()) else {
            continue;
        };
        record_ty(&f.ret_ty, &struct_map, &enum_map, &table_map, &mut used_structs, &mut seen_enums, &mut seen_tables);
        for p in &f.params {
            record_ty(&p.ty, &struct_map, &enum_map, &table_map, &mut used_structs, &mut seen_enums, &mut seen_tables);
        }
        for req in &f.requires {
            walk_expr(req, &mut work, &mut reachable, &struct_map, &enum_map, &table_map, &mut used_structs, &mut seen_enums, &mut seen_tables);
        }
        for ens in &f.ensures {
            walk_expr(ens, &mut work, &mut reachable, &struct_map, &enum_map, &table_map, &mut used_structs, &mut seen_enums, &mut seen_tables);
        }
        walk_block(&f.body, &mut work, &mut reachable, &struct_map, &enum_map, &table_map, &mut used_structs, &mut seen_enums, &mut seen_tables);
    }

    (reachable, used_structs)
}

#[derive(Clone)]
struct TableLocalLayout {
    base_slot_off: u32,
    is_ptr: bool,
    col_types: Vec<Ty>,
}

#[derive(Clone)]
struct VecLocalLayout {
    /// Stack byte offset of either inline 24B `[len, cap, ptr]` header (`is_ptr=false`)
    /// or 8B pointer to caller's header (`is_ptr=true`).
    slot_off: u32,
    is_ptr: bool,
    elem_ty: Ty,
}

#[derive(Clone)]
struct StructLocalLayout {
    slot_off: u32,
    is_ptr: bool,
    fields: Vec<(String, Ty)>,
}

struct FnCodegen<'a> {
    asm: &'a mut Arm64Asm,
    fn_name: &'a str,
    consts: &'a HashMap<String, i64>,
    tables: &'a HashMap<String, Vec<(String, Ty)>>,
    structs: &'a HashMap<String, Vec<(String, Ty)>>,
    enums: &'a HashMap<String, usize>,
    locals: HashMap<String, (u32, Ty)>,
    table_locals: HashMap<String, TableLocalLayout>,
    vec_locals: HashMap<String, VecLocalLayout>,
    slice_locals: HashSet<String>,
    mut_scalar_locals: HashSet<String>,
    struct_locals: HashMap<String, StructLocalLayout>,
    next_slot: u32,
    max_slot: u32,
    frame_size: u32,
    lbl_seq: &'a mut usize,
    loop_stack: Vec<(String, String)>,
    proved_bounds: &'a HashSet<(String, usize, usize)>,
    proved_div0: &'a HashSet<(String, usize, usize)>,
    current_ensures: &'a [HirExpr],
    ret_ty: &'a Ty,
    sret_slot: Option<u32>,
    extern_map: &'a HashMap<String, (&'a HirExternFn, ExternDylib)>,
}

fn arm64_elem_supported(ty: &Ty) -> bool {
    matches!(
        ty,
        Ty::I64 | Ty::U64 | Ty::F64 | Ty::Str | Ty::Map(_, _) | Ty::F32 | Ty::U8 | Ty::Bool
    )
}

impl<'a> FnCodegen<'a> {
    /// Emits a zero-overhead-when-proved runtime bounds check on `[hdr_reg]` (`len` at offset 0).
    /// Preserves `hdr_reg` and `idx_reg`; clobbers `x13`.
    fn emit_bounds_check(&mut self, hdr_reg: u32, idx_reg: u32, span: zelo_syntax::diag::Span) {
        if self
            .proved_bounds
            .contains(&(self.fn_name.to_string(), span.start, span.end))
        {
            return;
        }
        self.asm.cmp_imm(idx_reg, 0);
        self.asm.b_cond(COND_LT, "__zelo_trap_bounds");
        self.asm.ldr_uoff(13, hdr_reg, 0);
        self.asm.cmp_reg(idx_reg, 13);
        self.asm.b_cond(COND_GE, "__zelo_trap_bounds");
    }

    /// Emits a runtime division-by-zero & `i64::MIN / -1` guard. Clobbers `x13`, `x14`.
    fn emit_div_guard_ex(
        &mut self,
        lhs_reg: u32,
        rhs_reg: u32,
        span: Option<zelo_syntax::diag::Span>,
        rhs_const: Option<i64>,
        is_unsigned: bool,
    ) {
        if let Some(c) = rhs_const {
            if c != 0 && (is_unsigned || c != -1) {
                return;
            }
        }
        let proved = span.is_some_and(|sp| {
            self.proved_div0
                .contains(&(self.fn_name.to_string(), sp.start, sp.end))
        });
        if !proved {
            self.asm.cbz(rhs_reg, "__zelo_trap_div0");
        }
        if is_unsigned {
            return;
        }
        // Guard signed `i64::MIN / -1` overflow trap
        let l_div_ok = self.fresh_label("div_ok");
        self.asm.mov_imm64(13, -1);
        self.asm.cmp_reg(rhs_reg, 13);
        self.asm.b_cond(COND_NE, &l_div_ok);
        self.asm.mov_imm64(14, i64::MIN);
        self.asm.cmp_reg(lhs_reg, 14);
        self.asm.b_cond(COND_EQ, "__zelo_trap_div0");
        self.asm.bind_label(&l_div_ok);
    }

    fn emit_div_guard(
        &mut self,
        lhs_reg: u32,
        rhs_reg: u32,
        span: Option<zelo_syntax::diag::Span>,
        rhs_const: Option<i64>,
    ) {
        self.emit_div_guard_ex(lhs_reg, rhs_reg, span, rhs_const, false);
    }

    fn emit_ensures_checks(&mut self, ret_ty: &Ty) -> Result<(), String> {
        if self.current_ensures.is_empty() || *ret_ty == Ty::Void {
            return Ok(());
        }
        let ret_spill = self.alloc_slots(1);
        let top = self.next_slot;
        if ret_ty.is_float() {
            self.asm.fmov_x_from_d(9, 0);
            self.asm.str_uoff(9, 31, ret_spill);
        } else {
            self.asm.str_uoff(0, 31, ret_spill);
        }
        let prev = self.locals.insert("result".to_string(), (ret_spill, ret_ty.clone()));
        for ens in self.current_ensures.to_vec() {
            self.compile_expr(&ens)?;
            self.asm.cbz(0, "__zelo_trap_contract");
        }
        if let Some(p) = prev {
            self.locals.insert("result".to_string(), p);
        } else {
            self.locals.remove("result");
        }
        self.asm.ldr_uoff(0, 31, ret_spill);
        if ret_ty.is_float() {
            self.asm.fmov_d_from_x(0, 0);
        }
        self.release_slots_if_top(top, 1);
        Ok(())
    }
    fn fresh_label(&mut self, prefix: &str) -> String {
        let id = *self.lbl_seq;
        *self.lbl_seq += 1;
        format!("L_{}_{}", prefix, id)
    }

    fn alloc_slots(&mut self, count: u32) -> u32 {
        let off = 16 + self.next_slot * 8;
        self.next_slot += count;
        if self.next_slot > self.max_slot {
            self.max_slot = self.next_slot;
        }
        off
    }

    fn release_slots_if_top(&mut self, expected_top: u32, count: u32) {
        if self.next_slot == expected_top {
            self.next_slot -= count;
        }
    }

    fn alloc_local(&mut self, name: &str, ty: Ty) -> u32 {
        let off = self.alloc_slots(1);
        self.locals.insert(name.to_string(), (off, ty));
        off
    }

    fn load_vec_hdr_ptr(&mut self, rd: u32, layout: &VecLocalLayout) {
        if layout.is_ptr {
            self.asm.ldr_uoff(rd, 31, layout.slot_off);
        } else {
            self.asm.add_imm(rd, 31, layout.slot_off);
        }
    }

    fn load_table_hdr_ptr(&mut self, rd: u32, layout: &TableLocalLayout) {
        if layout.is_ptr {
            self.asm.ldr_uoff(rd, 31, layout.base_slot_off);
        } else {
            self.asm.add_imm(rd, 31, layout.base_slot_off);
        }
    }

    fn load_struct_base_ptr(&mut self, rd: u32, layout: &StructLocalLayout) {
        if layout.is_ptr {
            self.asm.ldr_uoff(rd, 31, layout.slot_off);
        } else {
            self.asm.add_imm(rd, 31, layout.slot_off);
        }
    }

    /// Returns `(persistent_local_slots, peak_slots_needed_within_block)`.
    fn count_slots_block_ex(&self, blk: &HirBlock) -> (u32, u32) {
        let mut persist = 0u32;
        let mut peak = 0u32;
        for s in &blk.stmts {
            match s {
                HirStmt::Let { ty, value, .. } => {
                    peak = peak.max(persist + self.count_slots_expr(value));
                    persist += match ty {
                        Ty::Table(tname) => {
                            2 + self.tables.get(tname).map(|c| c.len() as u32).unwrap_or(0)
                        }
                        Ty::Vec(_) | Ty::Slice(_) => 3,
                        Ty::Struct(sname) => {
                            self.structs.get(sname).map(|f| f.len() as u32).unwrap_or(1).max(1)
                        }
                        _ => 1,
                    };
                    peak = peak.max(persist);
                }
                HirStmt::Assign { value, .. } => {
                    peak = peak.max(persist + self.count_slots_expr(value) + 2);
                }
                HirStmt::If { cond, then_block, else_block, .. } => {
                    peak = peak.max(persist + self.count_slots_expr(cond));
                    let (tp, tk) = self.count_slots_block_ex(then_block);
                    peak = peak.max(persist + tk);
                    persist += tp;
                    if let Some(e) = else_block {
                        let (ep, ek) = self.count_slots_block_ex(e);
                        peak = peak.max(persist + ek);
                        persist += ep;
                    }
                }
                HirStmt::While { cond, body, .. } => {
                    peak = peak.max(persist + self.count_slots_expr(cond));
                    let (bp, bk) = self.count_slots_block_ex(body);
                    peak = peak.max(persist + bk);
                    persist += bp;
                }
                HirStmt::ForRange { start, end, body, .. } => {
                    peak = peak.max(persist + self.count_slots_expr(start) + self.count_slots_expr(end) + 3);
                    persist += 3;
                    let (bp, bk) = self.count_slots_block_ex(body);
                    peak = peak.max(persist + bk);
                    persist += bp;
                }
                HirStmt::Return { value: Some(v), .. } => {
                    peak = peak.max(persist + self.count_slots_expr(v) + 2);
                }
                HirStmt::Become { args, .. } => {
                    let arg_temps: u32 = args.iter().map(|(_, a)| self.count_slots_expr(a)).sum();
                    peak = peak.max(persist + (args.len() as u32) * 2 + arg_temps + 4);
                }
                HirStmt::Assert { cond, .. } => {
                    peak = peak.max(persist + self.count_slots_expr(cond) + 1);
                }
                HirStmt::Expr(e) => {
                    peak = peak.max(persist + self.count_slots_expr(e));
                }
                _ => {}
            }
        }
        if let Some(t) = &blk.tail_expr {
            peak = peak.max(persist + self.count_slots_expr(t));
        }
        (persist, peak.max(persist))
    }

    fn count_slots_block(&self, blk: &HirBlock) -> u32 {
        self.count_slots_block_ex(blk).1
    }

    fn count_slots_expr(&self, e: &HirExpr) -> u32 {
        match &e.kind {
            HirExprKind::Binary { lhs, rhs, .. } => 1 + self.count_slots_expr(lhs) + self.count_slots_expr(rhs),
            HirExprKind::Unary { operand, .. } | HirExprKind::Cast { expr: operand, .. } => {
                self.count_slots_expr(operand)
            }
            HirExprKind::Call { args, .. } => {
                let sum_args: u32 = args.iter().map(|(_, a)| self.count_slots_expr(a)).sum();
                let sret_extra = match &e.ty {
                    Ty::Vec(_) | Ty::Slice(_) => 3,
                    Ty::Struct(sname) => self.structs.get(sname).map(|f| f.len() as u32).unwrap_or(1).max(1),
                    _ => 0,
                };
                (args.len() as u32) + sum_args + sret_extra + 4
            }
            HirExprKind::VecNew { capacity, .. } => {
                4 + capacity.as_deref().map(|c| self.count_slots_expr(c)).unwrap_or(0)
            }
            HirExprKind::Match { scrutinee, arms } => {
                let mut peak = 2 + self.count_slots_expr(scrutinee);
                let mut bind_persist = 2u32;
                for arm in arms {
                    if let HirPattern::Variant { bindings, .. } = &arm.pattern {
                        bind_persist += bindings.len() as u32;
                    }
                    let (ap, ak) = self.count_slots_block_ex(&arm.body);
                    peak = peak.max(bind_persist + ak);
                    bind_persist += ap;
                }
                peak.max(bind_persist)
            }
            HirExprKind::IfExpr { cond, then_block, else_block } => {
                let c = self.count_slots_expr(cond);
                let (tp, tk) = self.count_slots_block_ex(then_block);
                let (_, ek) = self.count_slots_block_ex(else_block);
                c.max(tk).max(tp + ek)
            }
            HirExprKind::StrInterp { parts } => 4 + (parts.len() as u32) * 2,
            HirExprKind::EnumLit { payload, .. } => 2 + payload.len() as u32,
            HirExprKind::StructLit { fields, .. } => {
                let sub: u32 = fields.iter().map(|(_, v)| self.count_slots_expr(v)).sum();
                (fields.len().max(1) as u32) + sub + 2
            }
            HirExprKind::VecSlice { base, start, end } => {
                5 + self.count_slots_expr(base) + self.count_slots_expr(start) + self.count_slots_expr(end)
            }
            HirExprKind::ParReduce { init, start, end, body, .. } => {
                6 + self
                    .count_slots_expr(init)
                    .max(self.count_slots_expr(start))
                    .max(self.count_slots_expr(end))
                    .max(self.count_slots_block(body))
            }
            _ => 0,
        }
    }

    fn copy_sret_from_x0(&mut self) {
        let Some(sret_off) = self.sret_slot else {
            return;
        };
        let n_slots: u32 = match self.ret_ty {
            Ty::Vec(_) | Ty::Slice(_) => 3,
            Ty::Struct(sname) => self
                .structs
                .get(sname)
                .map(|f| f.len() as u32)
                .unwrap_or(1)
                .max(1),
            _ => return,
        };
        self.asm.ldr_uoff(11, 31, sret_off);
        for i in 0..n_slots {
            self.asm.ldr_uoff(9, 0, i * 8);
            self.asm.str_uoff(9, 11, i * 8);
        }
        self.asm.mov_reg(0, 11);
    }

    fn compile_fn(&mut self, func: &HirFn) -> Result<(), String> {
        if matches!(func.ret_ty, Ty::Table(_)) {
            return Err("returning `Table` by value deferred to LLVM backend".into());
        }
        let contract_slots: u32 = func
            .requires
            .iter()
            .chain(func.ensures.iter())
            .map(|e| self.count_slots_expr(e))
            .max()
            .unwrap_or(0)
            + 4;
        let num_vars = (func.params.len() as u32) + self.count_slots_block(&func.body) + contract_slots + 24;
        let raw_size = 16 + num_vars * 8;
        self.frame_size = (raw_size + 15) & !15;
        if self.frame_size > 3800 {
            return Err("function stack frame exceeds direct ARM64 limit".into());
        }

        self.asm.bind_label(format!("fn__{}", func.name));
        self.asm.sub_imm(31, 31, self.frame_size);
        self.asm.str_uoff(29, 31, 0);
        self.asm.str_uoff(30, 31, 8);
        self.asm.mov_reg(29, 31);

        if is_sret_ty(&func.ret_ty) && func.name != "main" {
            let sret_off = self.alloc_slots(1);
            self.asm.str_uoff(8, 31, sret_off);
            self.sret_slot = Some(sret_off);
        }

        self.asm.bind_label(format!("fn_tail__{}", func.name));

        let mut gpr_idx = 0u32;
        let mut fpr_idx = 0u32;
        for p in &func.params {
            match &p.ty {
                Ty::Vec(elem_ty) | Ty::Slice(elem_ty) => {
                    if !arm64_elem_supported(elem_ty) {
                        return Err(format!("Vec<{:?}> element width deferred to LLVM backend", elem_ty));
                    }
                    let off = self.alloc_slots(1);
                    self.asm.str_uoff(gpr_idx, 31, off);
                    gpr_idx += 1;
                    if matches!(&p.ty, Ty::Slice(_)) {
                        self.slice_locals.insert(p.name.clone());
                    }
                    self.vec_locals.insert(
                        p.name.clone(),
                        VecLocalLayout {
                            slot_off: off,
                            is_ptr: true,
                            elem_ty: (**elem_ty).clone(),
                        },
                    );
                }
                Ty::Table(tname) => {
                    let cols = self
                        .tables
                        .get(tname)
                        .ok_or_else(|| format!("unknown table `{}`", tname))?;
                    for (_, cty) in cols {
                        if !arm64_elem_supported(cty) {
                            return Err(format!("table column type `{:?}` deferred to LLVM backend", cty));
                        }
                    }
                    let off = self.alloc_slots(1);
                    self.asm.str_uoff(gpr_idx, 31, off);
                    gpr_idx += 1;
                    self.table_locals.insert(
                        p.name.clone(),
                        TableLocalLayout {
                            base_slot_off: off,
                            is_ptr: true,
                            col_types: cols.iter().map(|(_, t)| t.clone()).collect(),
                        },
                    );
                }
                Ty::Struct(sname) => {
                    let fields = self
                        .structs
                        .get(sname)
                        .ok_or_else(|| format!("unknown struct `{}`", sname))?
                        .clone();
                    let off = self.alloc_slots(1);
                    self.asm.str_uoff(gpr_idx, 31, off);
                    gpr_idx += 1;
                    self.struct_locals.insert(
                        p.name.clone(),
                        StructLocalLayout {
                            slot_off: off,
                            is_ptr: true,
                            fields,
                        },
                    );
                }
                _ if p.mode == ParamMode::Mut && (p.ty.is_scalar() || p.ty == Ty::Str) => {
                    let off = self.alloc_local(&p.name, p.ty.clone());
                    self.asm.str_uoff(gpr_idx, 31, off);
                    self.mut_scalar_locals.insert(p.name.clone());
                    gpr_idx += 1;
                }
                t if t.is_float() => {
                    let off = self.alloc_local(&p.name, p.ty.clone());
                    self.asm.fmov_x_from_d(9, fpr_idx);
                    self.asm.str_uoff(9, 31, off);
                    fpr_idx += 1;
                }
                _ => {
                    let off = self.alloc_local(&p.name, p.ty.clone());
                    self.asm.str_uoff(gpr_idx, 31, off);
                    gpr_idx += 1;
                }
            }
        }

        // Guaranteed O(1) runtime entry check for `requires` contracts (eliminates Octagon soundness bypass!)
        for req in &func.requires {
            self.compile_expr(req)?;
            self.asm.cbz(0, "__zelo_trap_contract");
        }

        self.compile_block(&func.body)?;
        self.copy_sret_from_x0();
        self.emit_ensures_checks(&func.ret_ty)?;

        self.asm.bind_label(format!("fn_ret__{}", func.name));
        if 16 + self.max_slot * 8 > self.frame_size {
            return Err(format!(
                "direct ARM64 spill usage ({} B) exceeded allocated frame ({} B)",
                16 + self.max_slot * 8,
                self.frame_size
            ));
        }
        self.asm.ldr_uoff(29, 31, 0);
        self.asm.ldr_uoff(30, 31, 8);
        self.asm.add_imm(31, 31, self.frame_size);
        self.asm.ret();
        Ok(())
    }

    fn compile_block(&mut self, blk: &HirBlock) -> Result<(), String> {
        for stmt in &blk.stmts {
            self.compile_stmt(stmt)?;
        }
        if let Some(tail) = &blk.tail_expr {
            self.compile_expr(tail)?;
        }
        Ok(())
    }

    fn compile_stmt(&mut self, stmt: &HirStmt) -> Result<(), String> {
        match stmt {
            HirStmt::Let { name, ty: Ty::Table(_), value, .. } => {
                let HirExprKind::TableNew { table_name, capacity, zeroed } = &value.kind else {
                    return Err("direct ARM64 supports `Table::zeroed(n)` / `with_capacity(n)`".into());
                };
                let cols = self
                    .tables
                    .get(table_name)
                    .ok_or_else(|| format!("unknown table `{}`", table_name))?
                    .clone();
                let col_types: Vec<Ty> = cols.iter().map(|(_, t)| t.clone()).collect();
                for cty in &col_types {
                    if !arm64_elem_supported(cty) {
                        return Err(format!("table column type `{:?}` deferred to LLVM backend", cty));
                    }
                }
                let base_off = self.alloc_slots(2 + col_types.len() as u32);

                self.compile_expr(capacity)?;
                self.asm.cmp_imm(0, 0);
                self.asm.b_cond(COND_LT, "__zelo_trap_alloc");
                self.asm.str_uoff(0, 31, base_off + 8);
                if *zeroed {
                    self.asm.str_uoff(0, 31, base_off);
                } else {
                    self.asm.movz(9, 0, 0);
                    self.asm.str_uoff(9, 31, base_off);
                }

                for (ci, cty) in col_types.iter().enumerate() {
                    self.asm.ldr_uoff(0, 31, base_off + 8);
                    let esize = cty.byte_size().max(1) as i64;
                    self.asm.mov_imm64(1, esize);
                    self.asm.mul_reg(0, 0, 1);
                    self.asm.bl("__zelo_mmap_zero");
                    self.asm.str_uoff(0, 31, base_off + 16 + (ci as u32) * 8);
                }

                self.table_locals.insert(
                    name.clone(),
                    TableLocalLayout {
                        base_slot_off: base_off,
                        is_ptr: false,
                        col_types,
                    },
                );
            }
            HirStmt::Let { name, ty: Ty::Vec(elem_ty), value, .. } => {
                if !arm64_elem_supported(elem_ty) {
                    return Err(format!("Vec<{:?}> element width deferred to LLVM backend", elem_ty));
                }
                let base_off = self.alloc_slots(3); // [len, cap, data_ptr]
                if let HirExprKind::VecNew { capacity, zeroed, .. } = &value.kind {
                    match capacity {
                        Some(cap_expr) => {
                            self.compile_expr(cap_expr)?;
                            self.asm.cmp_imm(0, 0);
                            self.asm.b_cond(COND_LT, "__zelo_trap_alloc");
                        }
                        None => self.asm.movz(0, 8, 0),
                    }
                    self.asm.str_uoff(0, 31, base_off + 8); // cap
                    if *zeroed {
                        self.asm.str_uoff(0, 31, base_off); // len = cap
                    } else {
                        self.asm.movz(9, 0, 0);
                        self.asm.str_uoff(9, 31, base_off); // len = 0
                    }
                    let esize = elem_ty.byte_size().max(1) as i64;
                    self.asm.mov_imm64(1, esize);
                    self.asm.mul_reg(0, 0, 1);
                    self.asm.bl("__zelo_mmap_zero");
                    self.asm.str_uoff(0, 31, base_off + 16); // data_ptr
                } else {
                    self.compile_expr(value)?; // x0 = ptr to 24B [len, cap, data_ptr]
                    for i in 0..3u32 {
                        self.asm.ldr_uoff(9, 0, i * 8);
                        self.asm.str_uoff(9, 31, base_off + i * 8);
                    }
                }

                self.slice_locals.remove(name);
                self.vec_locals.insert(
                    name.clone(),
                    VecLocalLayout {
                        slot_off: base_off,
                        is_ptr: false,
                        elem_ty: (**elem_ty).clone(),
                    },
                );
            }
            HirStmt::Let { name, ty: Ty::Slice(elem_ty), value, .. } => {
                if !arm64_elem_supported(elem_ty) {
                    return Err(format!("Slice<{:?}> element width deferred to LLVM backend", elem_ty));
                }
                self.slice_locals.insert(name.clone());
                match &value.kind {
                    HirExprKind::VecSlice { .. } | HirExprKind::Field { .. } => {
                        self.compile_expr(value)?; // x0 = ptr to 3-slot slice header
                        let slot_off = self.alloc_slots(1);
                        self.asm.str_uoff(0, 31, slot_off);
                        self.vec_locals.insert(
                            name.clone(),
                            VecLocalLayout {
                                slot_off,
                                is_ptr: true,
                                elem_ty: (**elem_ty).clone(),
                            },
                        );
                    }
                    HirExprKind::Var(src_name) => {
                        let src = self
                            .vec_locals
                            .get(src_name)
                            .cloned()
                            .ok_or_else(|| format!("unknown Slice/Vec var `{}`", src_name))?;
                        self.load_vec_hdr_ptr(11, &src);
                        let base_off = self.alloc_slots(3);
                        self.asm.ldr_uoff(9, 11, 0);
                        self.asm.str_uoff(9, 31, base_off);
                        self.asm.movz(9, 0, 0);
                        self.asm.str_uoff(9, 31, base_off + 8);
                        self.asm.ldr_uoff(9, 11, 16);
                        self.asm.str_uoff(9, 31, base_off + 16);
                        self.vec_locals.insert(
                            name.clone(),
                            VecLocalLayout {
                                slot_off: base_off,
                                is_ptr: false,
                                elem_ty: (**elem_ty).clone(),
                            },
                        );
                    }
                    _ => {
                        self.compile_expr(value)?;
                        let base_off = self.alloc_slots(3);
                        for i in 0..3u32 {
                            self.asm.ldr_uoff(9, 0, i * 8);
                            self.asm.str_uoff(9, 31, base_off + i * 8);
                        }
                        self.vec_locals.insert(
                            name.clone(),
                            VecLocalLayout {
                                slot_off: base_off,
                                is_ptr: false,
                                elem_ty: (**elem_ty).clone(),
                            },
                        );
                    }
                }
            }
            HirStmt::Let { name, ty: Ty::Struct(sname), value, .. } => {
                let fields_decl = self
                    .structs
                    .get(sname)
                    .ok_or_else(|| format!("unknown struct `{}`", sname))?
                    .clone();
                if matches!(value.kind, HirExprKind::Field { .. }) {
                    self.compile_expr(value)?;
                    let slot_off = self.alloc_slots(1);
                    self.asm.str_uoff(0, 31, slot_off);
                    self.struct_locals.insert(
                        name.clone(),
                        StructLocalLayout {
                            slot_off,
                            is_ptr: true,
                            fields: fields_decl,
                        },
                    );
                } else {
                    let base_off = self.alloc_slots(fields_decl.len().max(1) as u32);
                    match &value.kind {
                        HirExprKind::StructLit { fields, .. } => {
                            for (idx, (fname, fty)) in fields_decl.iter().enumerate() {
                                if let Some((_, fexpr)) = fields.iter().find(|(n, _)| n == fname) {
                                    self.compile_expr(fexpr)?;
                                    if fty.is_float() {
                                        self.asm.fmov_x_from_d(0, 0);
                                    }
                                    self.asm.str_uoff(0, 31, base_off + (idx as u32) * 8);
                                }
                            }
                        }
                        HirExprKind::Var(src_name) => {
                            let src_layout = self
                                .struct_locals
                                .get(src_name)
                                .cloned()
                                .ok_or_else(|| format!("unknown struct var `{}`", src_name))?;
                            self.load_struct_base_ptr(11, &src_layout);
                            for idx in 0..fields_decl.len() {
                                self.asm.ldr_uoff(9, 11, (idx as u32) * 8);
                                self.asm.str_uoff(9, 31, base_off + (idx as u32) * 8);
                            }
                        }
                        _ => {
                            self.compile_expr(value)?;
                            for idx in 0..fields_decl.len() {
                                self.asm.ldr_uoff(9, 0, (idx as u32) * 8);
                                self.asm.str_uoff(9, 31, base_off + (idx as u32) * 8);
                            }
                        }
                    }
                    self.struct_locals.insert(
                        name.clone(),
                        StructLocalLayout {
                            slot_off: base_off,
                            is_ptr: false,
                            fields: fields_decl,
                        },
                    );
                }
            }
            HirStmt::Let { name, ty, value, .. } => {
                self.compile_expr(value)?;
                let off = self.alloc_local(name, ty.clone());
                if ty.is_float() {
                    self.asm.fmov_x_from_d(0, 0);
                }
                self.asm.str_uoff(0, 31, off);
            }
            HirStmt::Assign { target, op, value, .. } => match target {
                HirLValue::Var { name, ty, .. } => {
                    let (off, l_ty) = self
                        .locals
                        .get(name)
                        .cloned()
                        .ok_or_else(|| format!("unknown local `{}`", name))?;
                    let is_mut_ptr = self.mut_scalar_locals.contains(name);
                    self.compile_expr(value)?;
                    if l_ty.is_float() || ty.is_float() {
                        if !matches!(op, AssignOp::Assign) {
                            if is_mut_ptr {
                                self.asm.ldr_uoff(10, 31, off);
                                self.asm.ldr_uoff(9, 10, 0);
                            } else {
                                self.asm.ldr_uoff(9, 31, off);
                            }
                            self.asm.fmov_d_from_x(1, 9);
                            match op {
                                AssignOp::AddAssign => self.asm.fadd_d(0, 1, 0),
                                AssignOp::SubAssign => self.asm.fsub_d(0, 1, 0),
                                AssignOp::MulAssign => self.asm.fmul_d(0, 1, 0),
                                AssignOp::DivAssign => self.asm.fdiv_d(0, 1, 0),
                                AssignOp::Assign => {}
                            }
                        }
                        self.asm.fmov_x_from_d(0, 0);
                        if is_mut_ptr {
                            self.asm.ldr_uoff(10, 31, off);
                            self.asm.str_uoff(0, 10, 0);
                        } else {
                            self.asm.str_uoff(0, 31, off);
                        }
                    } else {
                        if !matches!(op, AssignOp::Assign) {
                            if is_mut_ptr {
                                self.asm.ldr_uoff(10, 31, off);
                                self.asm.ldr_uoff(9, 10, 0);
                            } else {
                                self.asm.ldr_uoff(9, 31, off);
                            }
                            match op {
                                AssignOp::AddAssign => self.asm.add_reg(0, 9, 0),
                                AssignOp::SubAssign => self.asm.sub_reg(0, 9, 0),
                                AssignOp::MulAssign => self.asm.mul_reg(0, 9, 0),
                                AssignOp::DivAssign => {
                                    let rc = if let HirExprKind::IntLit(v) = value.kind { Some(v) } else { None };
                                    self.emit_div_guard(9, 0, None, rc);
                                    self.asm.sdiv_reg(0, 9, 0);
                                }
                                AssignOp::Assign => {}
                            }
                        }
                        if is_mut_ptr {
                            self.asm.ldr_uoff(10, 31, off);
                            self.asm.str_uoff(0, 10, 0);
                        } else {
                            self.asm.str_uoff(0, 31, off);
                        }
                    }
                }
                HirLValue::Field { base, field, ty, .. } => {
                    let HirLValue::Var { name, .. } = base.as_ref() else {
                        return Err("nested struct field assignment unsupported in direct ARM64".into());
                    };
                    let layout = self
                        .struct_locals
                        .get(name)
                        .cloned()
                        .ok_or_else(|| format!("unknown struct `{}`", name))?;
                    let fidx = layout
                        .fields
                        .iter()
                        .position(|(n, _)| n == field)
                        .ok_or_else(|| format!("unknown field `{}`", field))?;
                    self.compile_expr(value)?;
                    self.load_struct_base_ptr(11, &layout);
                    let foff = (fidx as u32) * 8;
                    if ty.is_float() {
                        if !matches!(op, AssignOp::Assign) {
                            self.asm.ldr_uoff(9, 11, foff);
                            self.asm.fmov_d_from_x(1, 9);
                            match op {
                                AssignOp::AddAssign => self.asm.fadd_d(0, 1, 0),
                                AssignOp::SubAssign => self.asm.fsub_d(0, 1, 0),
                                AssignOp::MulAssign => self.asm.fmul_d(0, 1, 0),
                                AssignOp::DivAssign => self.asm.fdiv_d(0, 1, 0),
                                AssignOp::Assign => {}
                            }
                        }
                        self.asm.fmov_x_from_d(0, 0);
                        self.asm.str_uoff(0, 11, foff);
                    } else {
                        if !matches!(op, AssignOp::Assign) {
                            self.asm.ldr_uoff(9, 11, foff);
                            match op {
                                AssignOp::AddAssign => self.asm.add_reg(0, 9, 0),
                                AssignOp::SubAssign => self.asm.sub_reg(0, 9, 0),
                                AssignOp::MulAssign => self.asm.mul_reg(0, 9, 0),
                                AssignOp::DivAssign => {
                                    let rc = if let HirExprKind::IntLit(v) = value.kind { Some(v) } else { None };
                                    self.emit_div_guard(9, 0, None, rc);
                                    self.asm.sdiv_reg(0, 9, 0);
                                }
                                AssignOp::Assign => {}
                            }
                        }
                        self.asm.str_uoff(0, 11, foff);
                    }
                }
                HirLValue::TableColIndex { table_var, col_idx, elem_ty, index, span, .. } => {
                    let layout = self
                        .table_locals
                        .get(table_var)
                        .cloned()
                        .ok_or_else(|| format!("unknown table `{}`", table_var))?;
                    self.compile_expr(value)?;
                    let v_spill = self.alloc_slots(1);
                    let top = self.next_slot;
                    if elem_ty.is_float() {
                        self.asm.fmov_x_from_d(9, 0);
                        self.asm.str_uoff(9, 31, v_spill);
                    } else {
                        self.asm.str_uoff(0, 31, v_spill);
                    }
                    self.compile_expr(index)?;
                    self.release_slots_if_top(top, 1);

                    self.load_table_hdr_ptr(12, &layout);
                    self.emit_bounds_check(12, 0, *span);
                    self.asm.ldr_uoff(11, 12, 16 + (*col_idx as u32) * 8);
                    self.emit_indexed_store(11, 0, v_spill, elem_ty, *op);
                }
                HirLValue::VecIndex { base, elem_ty, index, span } => {
                    let HirLValue::Var { name, .. } = base.as_ref() else {
                        return Err("direct ARM64 supports direct Vec var indexing".into());
                    };
                    let layout = self
                        .vec_locals
                        .get(name)
                        .cloned()
                        .ok_or_else(|| format!("unknown Vec `{}`", name))?;
                    self.compile_expr(value)?;
                    let v_spill = self.alloc_slots(1);
                    let top = self.next_slot;
                    if elem_ty.is_float() {
                        self.asm.fmov_x_from_d(9, 0);
                        self.asm.str_uoff(9, 31, v_spill);
                    } else {
                        self.asm.str_uoff(0, 31, v_spill);
                    }
                    self.compile_expr(index)?;
                    self.release_slots_if_top(top, 1);

                    self.load_vec_hdr_ptr(12, &layout);
                    self.emit_bounds_check(12, 0, *span);
                    self.asm.ldr_uoff(11, 12, 16); // data_ptr
                    self.emit_indexed_store(11, 0, v_spill, elem_ty, *op);
                }
                HirLValue::SharedIndex { .. } => {
                    return Err("GPU `shared` tile requires Metal 4 runtime (LLVM backend)".into());
                }
            },
            HirStmt::If { cond, then_block, else_block, .. } => {
                let l_else = self.fresh_label("else");
                let l_end = self.fresh_label("endif");
                self.compile_expr(cond)?;
                self.asm.cbz(0, &l_else);
                self.compile_block(then_block)?;
                if else_block.is_some() {
                    self.asm.b(&l_end);
                }
                self.asm.bind_label(&l_else);
                if let Some(eb) = else_block {
                    self.compile_block(eb)?;
                }
                self.asm.bind_label(&l_end);
            }
            HirStmt::While { cond, body, .. } => {
                let l_head = self.fresh_label("while_head");
                let l_end = self.fresh_label("while_end");
                self.loop_stack.push((l_head.clone(), l_end.clone()));
                self.asm.bind_label(&l_head);
                self.compile_expr(cond)?;
                self.asm.cbz(0, &l_end);
                self.compile_block(body)?;
                self.asm.b(&l_head);
                self.asm.bind_label(&l_end);
                self.loop_stack.pop();
            }
            HirStmt::GpuFor2D { .. } | HirStmt::SharedTile { .. } => {
                return Err("2D `gpu for` / `shared` tile requires Metal 4 runtime (LLVM backend)".into());
            }
            HirStmt::ForRange { var, start, end, inclusive, exec, body, .. } => {
                if matches!(exec, ExecSpace::Gpu) {
                    return Err("`gpu for` requires Metal runtime (LLVM backend)".into());
                }

                // Auto-NEON 128-bit SIMD Vectorizer for BOTH `table` AND `Vec<T>` loops!
                if !inclusive && self.try_emit_neon_loop(var, start, end, body)? {
                    self.asm.neon_loops_emitted += 1;
                    return Ok(());
                }

                let l_head = self.fresh_label("for_head");
                let l_step = self.fresh_label("for_step");
                let l_end = self.fresh_label("for_end");
                self.compile_expr(start)?;
                let var_off = self.alloc_local(var, Ty::I64);
                self.asm.str_uoff(0, 31, var_off);

                self.compile_expr(end)?;
                let end_name = format!("__end_{}", self.next_slot);
                let end_off = self.alloc_local(&end_name, Ty::I64);
                self.asm.str_uoff(0, 31, end_off);

                self.loop_stack.push((l_step.clone(), l_end.clone()));
                self.asm.bind_label(&l_head);
                self.asm.ldr_uoff(9, 31, var_off);
                self.asm.ldr_uoff(10, 31, end_off);
                self.asm.cmp_reg(9, 10);
                self.asm.b_cond(if *inclusive { COND_GT } else { COND_GE }, &l_end);
                self.compile_block(body)?;
                self.asm.bind_label(&l_step);
                self.asm.ldr_uoff(9, 31, var_off);
                self.asm.add_imm(9, 9, 1);
                self.asm.str_uoff(9, 31, var_off);
                self.asm.b(&l_head);
                self.asm.bind_label(&l_end);
                self.loop_stack.pop();
            }
            HirStmt::Return { value, .. } => {
                if let Some(v) = value {
                    self.compile_expr(v)?;
                    self.copy_sret_from_x0();
                    self.emit_ensures_checks(self.ret_ty)?;
                }
                let ret_lbl = format!("fn_ret__{}", self.fn_name);
                self.asm.b(&ret_lbl);
            }
            HirStmt::Become { callee, args, .. } => {
                // If function has `ensures` postconditions, `sret` return, or aggregate pointer args
                // (where a second `become` arg could read a stack slice header overwritten by the first),
                // lower through the call + return path so aliasing is 100% sound!
                let has_agg_arg = args
                    .iter()
                    .any(|(_, a)| matches!(a.ty, Ty::Slice(_) | Ty::Vec(_) | Ty::Struct(_)));
                if callee == self.fn_name
                    && self.current_ensures.is_empty()
                    && self.sret_slot.is_none()
                    && !has_agg_arg
                {
                    let base = self.next_slot;
                    let _ = self.alloc_slots(args.len() as u32);
                    let top = self.next_slot;
                    for (idx, (_, a)) in args.iter().enumerate() {
                        self.compile_expr(a)?;
                        let tmp_off = 16 + (base + idx as u32) * 8;
                        if a.ty.is_float() {
                            self.asm.fmov_x_from_d(0, 0);
                        }
                        self.asm.str_uoff(0, 31, tmp_off);
                    }
                    self.release_slots_if_top(top, args.len() as u32);
                    let mut gpr = 0u32;
                    let mut fpr = 0u32;
                    for (idx, (_, a)) in args.iter().enumerate() {
                        let tmp_off = 16 + (base + idx as u32) * 8;
                        if a.ty.is_float() {
                            self.asm.ldr_uoff(9, 31, tmp_off);
                            self.asm.fmov_d_from_x(fpr, 9);
                            fpr += 1;
                        } else {
                            self.asm.ldr_uoff(gpr, 31, tmp_off);
                            gpr += 1;
                        }
                    }
                    let tail_lbl = format!("fn_tail__{}", self.fn_name);
                    self.asm.b(&tail_lbl);
                } else {
                    self.compile_call_raw(callee, args, self.ret_ty)?;
                    self.emit_ensures_checks(self.ret_ty)?;
                    let ret_lbl = format!("fn_ret__{}", self.fn_name);
                    self.asm.b(&ret_lbl);
                }
            }
            HirStmt::Assert { cond, .. } => {
                let l_ok = self.fresh_label("assert_ok");
                self.compile_expr(cond)?;
                self.asm.cbnz(0, &l_ok);
                self.asm.movz(0, 1, 0);
                self.asm.movz(16, 1, 0);
                self.asm.svc_darwin();
                self.asm.bind_label(&l_ok);
            }
            HirStmt::Break(_) => {
                if let Some((_, brk)) = self.loop_stack.last().cloned() {
                    self.asm.b(&brk);
                }
            }
            HirStmt::Continue(_) => {
                if let Some((cont, _)) = self.loop_stack.last().cloned() {
                    self.asm.b(&cont);
                }
            }
            HirStmt::Expr(e) => {
                self.compile_expr(e)?;
            }
        }
        Ok(())
    }

    fn emit_indexed_store(&mut self, base_reg: u32, idx_reg: u32, val_spill_off: u32, elem_ty: &Ty, op: AssignOp) {
        if matches!(elem_ty, Ty::U8 | Ty::Bool) {
            self.asm.ldr_uoff(9, 31, val_spill_off);
            if !matches!(op, AssignOp::Assign) {
                self.asm.ldrb_indexed(10, base_reg, idx_reg);
                match op {
                    AssignOp::AddAssign => self.asm.add_reg(9, 10, 9),
                    AssignOp::SubAssign => self.asm.sub_reg(9, 10, 9),
                    AssignOp::MulAssign => self.asm.mul_reg(9, 10, 9),
                    AssignOp::DivAssign => {
                        self.emit_div_guard(10, 9, None, None);
                        self.asm.sdiv_reg(9, 10, 9);
                    }
                    AssignOp::Assign => {}
                }
            }
            self.asm.strb_indexed(9, base_reg, idx_reg);
        } else if *elem_ty == Ty::F32 {
            self.asm.add_reg_lsl(base_reg, base_reg, idx_reg, 2);
            self.asm.ldr_uoff(9, 31, val_spill_off);
            self.asm.fmov_d_from_x(0, 9);
            if !matches!(op, AssignOp::Assign) {
                self.asm.ldr_s_uoff(1, base_reg, 0);
                self.asm.fcvt_d_from_s(1, 1);
                match op {
                    AssignOp::AddAssign => self.asm.fadd_d(0, 1, 0),
                    AssignOp::SubAssign => self.asm.fsub_d(0, 1, 0),
                    AssignOp::MulAssign => self.asm.fmul_d(0, 1, 0),
                    AssignOp::DivAssign => self.asm.fdiv_d(0, 1, 0),
                    AssignOp::Assign => {}
                }
            }
            self.asm.fcvt_s_from_d(0, 0);
            self.asm.str_s_uoff(0, base_reg, 0);
        } else {
            self.asm.ldr_uoff(9, 31, val_spill_off);
            if !matches!(op, AssignOp::Assign) {
                self.asm.ldr_indexed_8(10, base_reg, idx_reg);
                if elem_ty.is_float() {
                    self.asm.fmov_d_from_x(1, 10);
                    self.asm.fmov_d_from_x(0, 9);
                    match op {
                        AssignOp::AddAssign => self.asm.fadd_d(0, 1, 0),
                        AssignOp::SubAssign => self.asm.fsub_d(0, 1, 0),
                        AssignOp::MulAssign => self.asm.fmul_d(0, 1, 0),
                        AssignOp::DivAssign => self.asm.fdiv_d(0, 1, 0),
                        AssignOp::Assign => {}
                    }
                    self.asm.fmov_x_from_d(9, 0);
                } else {
                    match op {
                        AssignOp::AddAssign => self.asm.add_reg(9, 10, 9),
                        AssignOp::SubAssign => self.asm.sub_reg(9, 10, 9),
                        AssignOp::MulAssign => self.asm.mul_reg(9, 10, 9),
                        AssignOp::DivAssign => {
                            self.emit_div_guard(10, 9, None, None);
                            self.asm.sdiv_reg(9, 10, 9);
                        }
                        AssignOp::Assign => {}
                    }
                }
            }
            self.asm.str_indexed_8(9, base_reg, idx_reg);
        }
    }

    /// Auto-NEON 128-bit SIMD Vectorizer for BOTH `table` column loops AND `Vec<T>` loops!
    fn try_emit_neon_loop(
        &mut self,
        iv: &str,
        start: &HirExpr,
        end: &HirExpr,
        body: &HirBlock,
    ) -> Result<bool, String> {
        if body.stmts.is_empty() || body.tail_expr.is_some() {
            return Ok(false);
        }
        let mut checked_tables: HashSet<String> = HashSet::new();
        let mut checked_vecs: HashSet<String> = HashSet::new();
        let mut lane_ty: Option<Ty> = None;
        for stmt in &body.stmts {
            let (elem_ty, idx_expr, value) = match stmt {
                HirStmt::Assign {
                    target: HirLValue::TableColIndex { table_var, elem_ty, index, .. },
                    op: AssignOp::Assign,
                    value,
                    ..
                } if self.table_locals.contains_key(table_var) => {
                    checked_tables.insert(table_var.clone());
                    (elem_ty, index, value)
                }
                HirStmt::Assign {
                    target: HirLValue::VecIndex { base, elem_ty, index, .. },
                    op: AssignOp::Assign,
                    value,
                    ..
                } => {
                    let HirLValue::Var { name, .. } = base.as_ref() else {
                        return Ok(false);
                    };
                    if !self.vec_locals.contains_key(name) || self.slice_locals.contains(name) {
                        return Ok(false);
                    }
                    checked_vecs.insert(name.clone());
                    (elem_ty, index, value)
                }
                _ => return Ok(false),
            };
            if !matches!(&idx_expr.kind, HirExprKind::Var(n) if n == iv) {
                return Ok(false);
            }
            if !matches!(elem_ty, Ty::F64 | Ty::F32 | Ty::I64) {
                return Ok(false);
            }
            match &lane_ty {
                None => lane_ty = Some(elem_ty.clone()),
                Some(prev) if prev != elem_ty => return Ok(false),
                _ => {}
            }
            if !self.is_neon_vectorizable_expr(value, iv, elem_ty) {
                return Ok(false);
            }
            collect_neon_containers(value, &mut checked_tables, &mut checked_vecs);
        }
        // Zero-copy `Slice<T>` views can alias each other with loop-carried RAW dependence
        // (`dst = v[1..9]`, `src = v[0..8]`); bail out to scalar loop for soundness.
        if checked_vecs.iter().any(|v| self.slice_locals.contains(v)) {
            return Ok(false);
        }
        let lane_ty = lane_ty.unwrap();
        let stride: u32 = if lane_ty == Ty::F32 { 4 } else { 2 };
        let elem_shift: u32 = if lane_ty == Ty::F32 { 2 } else { 3 };

        self.compile_expr(start)?;
        let var_off = self.alloc_local(iv, Ty::I64);
        self.asm.str_uoff(0, 31, var_off);

        self.compile_expr(end)?;
        let end_name = format!("__nend_{}", self.next_slot);
        let end_off = self.alloc_local(&end_name, Ty::I64);
        self.asm.str_uoff(0, 31, end_off);

        // O(1) hoisted loop-entry bounds check for every container touched by this NEON SIMD loop!
        // Preserves 100% SIMD throughput while guaranteeing zero out-of-bounds memory access.
        let l_neon_empty = self.fresh_label("neon_empty");
        self.asm.ldr_uoff(9, 31, var_off);
        self.asm.ldr_uoff(10, 31, end_off);
        self.asm.cmp_reg(9, 10);
        self.asm.b_cond(COND_GE, &l_neon_empty);
        self.asm.cmp_imm(9, 0);
        self.asm.b_cond(COND_LT, "__zelo_trap_bounds");
        for tv in &checked_tables {
            if let Some(layout) = self.table_locals.get(tv).cloned() {
                self.load_table_hdr_ptr(12, &layout);
                self.asm.ldr_uoff(13, 12, 0);
                self.asm.cmp_reg(10, 13);
                self.asm.b_cond(COND_GT, "__zelo_trap_bounds");
            }
        }
        for vv in &checked_vecs {
            if let Some(layout) = self.vec_locals.get(vv).cloned() {
                self.load_vec_hdr_ptr(12, &layout);
                self.asm.ldr_uoff(13, 12, 0);
                self.asm.cmp_reg(10, 13);
                self.asm.b_cond(COND_GT, "__zelo_trap_bounds");
            }
        }
        self.asm.bind_label(&l_neon_empty);

        let l_vec_head = self.fresh_label("neon_head");
        let l_tail_head = self.fresh_label("neon_tail");
        let l_end = self.fresh_label("neon_end");

        self.asm.bind_label(&l_vec_head);
        self.asm.ldr_uoff(9, 31, var_off);
        self.asm.add_imm(11, 9, stride);
        self.asm.ldr_uoff(10, 31, end_off);
        self.asm.cmp_reg(11, 10);
        self.asm.b_cond(COND_GT, &l_tail_head);

        for stmt in &body.stmts {
            match stmt {
                HirStmt::Assign {
                    target: HirLValue::TableColIndex { table_var, col_idx, .. },
                    value,
                    ..
                } => {
                    self.emit_neon_expr(value, iv, &lane_ty, var_off, elem_shift, 0)?;
                    let layout = self.table_locals[table_var].clone();
                    self.load_table_hdr_ptr(13, &layout);
                    self.asm.ldr_uoff(12, 13, 16 + (*col_idx as u32) * 8);
                    self.asm.ldr_uoff(9, 31, var_off);
                    self.asm.add_reg_lsl(12, 12, 9, elem_shift);
                    self.asm.str_q_uoff(0, 12, 0);
                }
                HirStmt::Assign {
                    target: HirLValue::VecIndex { base, .. },
                    value,
                    ..
                } => {
                    if let HirLValue::Var { name, .. } = base.as_ref() {
                        self.emit_neon_expr(value, iv, &lane_ty, var_off, elem_shift, 0)?;
                        let layout = self.vec_locals[name].clone();
                        self.load_vec_hdr_ptr(13, &layout);
                        self.asm.ldr_uoff(12, 13, 16);
                        self.asm.ldr_uoff(9, 31, var_off);
                        self.asm.add_reg_lsl(12, 12, 9, elem_shift);
                        self.asm.str_q_uoff(0, 12, 0);
                    }
                }
                _ => {}
            }
        }

        self.asm.ldr_uoff(9, 31, var_off);
        self.asm.add_imm(9, 9, stride);
        self.asm.str_uoff(9, 31, var_off);
        self.asm.b(&l_vec_head);

        // Exact scalar tail loop for remaining `n % stride` elements
        self.asm.bind_label(&l_tail_head);
        self.asm.ldr_uoff(9, 31, var_off);
        self.asm.ldr_uoff(10, 31, end_off);
        self.asm.cmp_reg(9, 10);
        self.asm.b_cond(COND_GE, &l_end);
        self.compile_block(body)?;
        self.asm.ldr_uoff(9, 31, var_off);
        self.asm.add_imm(9, 9, 1);
        self.asm.str_uoff(9, 31, var_off);
        self.asm.b(&l_tail_head);

        self.asm.bind_label(&l_end);
        Ok(true)
    }

    fn is_neon_vectorizable_expr(&self, expr: &HirExpr, iv: &str, lane_ty: &Ty) -> bool {
        match &expr.kind {
            HirExprKind::FloatLit(_) => lane_ty.is_float(),
            HirExprKind::IntLit(_) => *lane_ty == Ty::I64,
            HirExprKind::Var(n) => {
                n != iv && self.locals.get(n).is_some_and(|(_, t)| t == lane_ty)
            }
            HirExprKind::TableColIndex { table, index, .. } => {
                let tbl_ok = matches!(&table.kind, HirExprKind::Var(tv) if self.table_locals.contains_key(tv));
                let idx_ok = matches!(&index.kind, HirExprKind::Var(n) if n == iv);
                tbl_ok && idx_ok && &expr.ty == lane_ty
            }
            HirExprKind::VecIndex { vec, index } => {
                let vec_ok = matches!(&vec.kind, HirExprKind::Var(vv) if self.vec_locals.contains_key(vv));
                let idx_ok = matches!(&index.kind, HirExprKind::Var(n) if n == iv);
                vec_ok && idx_ok && &expr.ty == lane_ty
            }
            HirExprKind::Binary { op, lhs, rhs } => {
                let op_ok = if lane_ty.is_float() {
                    matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div)
                } else {
                    matches!(op, BinOp::Add | BinOp::Sub)
                };
                op_ok
                    && self.is_neon_vectorizable_expr(lhs, iv, lane_ty)
                    && self.is_neon_vectorizable_expr(rhs, iv, lane_ty)
            }
            HirExprKind::Call { callee, args }
                if (callee == "fma" || callee == "fma_f32") && args.len() == 3 && lane_ty.is_float() =>
            {
                args.iter().all(|(_, a)| self.is_neon_vectorizable_expr(a, iv, lane_ty))
            }
            _ => false,
        }
    }

    fn emit_neon_expr(
        &mut self,
        expr: &HirExpr,
        iv: &str,
        lane_ty: &Ty,
        var_off: u32,
        elem_shift: u32,
        dst_v: u32,
    ) -> Result<(), String> {
        if dst_v > 14 {
            return Err("NEON expression depth exceeded".into());
        }
        match &expr.kind {
            HirExprKind::FloatLit(v) => {
                if *lane_ty == Ty::F32 {
                    let bits = (*v as f32).to_bits() as i64;
                    self.asm.mov_imm64(9, bits);
                    self.asm.fmov_d_from_x(dst_v, 9);
                    self.asm.dup_4s_elem0(dst_v, dst_v);
                } else {
                    self.asm.mov_imm64(9, v.to_bits() as i64);
                    self.asm.dup_2d_gpr(dst_v, 9);
                }
            }
            HirExprKind::IntLit(v) => {
                self.asm.mov_imm64(9, *v);
                self.asm.dup_2d_gpr(dst_v, 9);
            }
            HirExprKind::Var(n) => {
                let (off, _) = self.locals[n];
                self.asm.ldr_uoff(9, 31, off);
                if *lane_ty == Ty::F32 {
                    self.asm.fmov_d_from_x(dst_v, 9);
                    self.asm.fcvt_s_from_d(dst_v, dst_v);
                    self.asm.dup_4s_elem0(dst_v, dst_v);
                } else {
                    self.asm.dup_2d_gpr(dst_v, 9);
                }
            }
            HirExprKind::TableColIndex { table, col_idx, .. } => {
                if let HirExprKind::Var(tvar) = &table.kind {
                    let layout = self.table_locals[tvar].clone();
                    self.load_table_hdr_ptr(13, &layout);
                    self.asm.ldr_uoff(12, 13, 16 + (*col_idx as u32) * 8);
                    self.asm.ldr_uoff(9, 31, var_off);
                    self.asm.add_reg_lsl(12, 12, 9, elem_shift);
                    self.asm.ldr_q_uoff(dst_v, 12, 0);
                }
            }
            HirExprKind::VecIndex { vec, .. } => {
                if let HirExprKind::Var(vvar) = &vec.kind {
                    let layout = self.vec_locals[vvar].clone();
                    self.load_vec_hdr_ptr(13, &layout);
                    self.asm.ldr_uoff(12, 13, 16);
                    self.asm.ldr_uoff(9, 31, var_off);
                    self.asm.add_reg_lsl(12, 12, 9, elem_shift);
                    self.asm.ldr_q_uoff(dst_v, 12, 0);
                }
            }
            HirExprKind::Call { callee, args } if (callee == "fma" || callee == "fma_f32") && args.len() == 3 => {
                self.emit_neon_expr(&args[2].1, iv, lane_ty, var_off, elem_shift, dst_v)?;
                self.emit_neon_expr(&args[0].1, iv, lane_ty, var_off, elem_shift, dst_v + 1)?;
                self.emit_neon_expr(&args[1].1, iv, lane_ty, var_off, elem_shift, dst_v + 2)?;
                if *lane_ty == Ty::F32 {
                    self.asm.fmla_4s(dst_v, dst_v + 1, dst_v + 2);
                } else {
                    self.asm.fmla_2d(dst_v, dst_v + 1, dst_v + 2);
                }
            }
            HirExprKind::Binary { op, lhs, rhs } => {
                self.emit_neon_expr(lhs, iv, lane_ty, var_off, elem_shift, dst_v)?;
                self.emit_neon_expr(rhs, iv, lane_ty, var_off, elem_shift, dst_v + 1)?;
                match (lane_ty, op) {
                    (Ty::F64, BinOp::Add) => self.asm.fadd_2d(dst_v, dst_v, dst_v + 1),
                    (Ty::F64, BinOp::Sub) => self.asm.fsub_2d(dst_v, dst_v, dst_v + 1),
                    (Ty::F64, BinOp::Mul) => self.asm.fmul_2d(dst_v, dst_v, dst_v + 1),
                    (Ty::F64, BinOp::Div) => self.asm.fdiv_2d(dst_v, dst_v, dst_v + 1),
                    (Ty::F32, BinOp::Add) => self.asm.fadd_4s(dst_v, dst_v, dst_v + 1),
                    (Ty::F32, BinOp::Sub) => self.asm.fsub_4s(dst_v, dst_v, dst_v + 1),
                    (Ty::F32, BinOp::Mul) => self.asm.fmul_4s(dst_v, dst_v, dst_v + 1),
                    (Ty::F32, BinOp::Div) => self.asm.fdiv_4s(dst_v, dst_v, dst_v + 1),
                    (Ty::I64, BinOp::Add) => self.asm.add_2d(dst_v, dst_v, dst_v + 1),
                    (Ty::I64, BinOp::Sub) => self.asm.sub_2d(dst_v, dst_v, dst_v + 1),
                    _ => return Err("unsupported NEON op".into()),
                }
            }
            _ => return Err("unsupported NEON expr".into()),
        }
        Ok(())
    }

    fn compile_expr(&mut self, expr: &HirExpr) -> Result<(), String> {
        match &expr.kind {
            HirExprKind::IntLit(v) => {
                self.asm.mov_imm64(0, *v);
            }
            HirExprKind::FloatLit(v) => {
                self.asm.mov_imm64(9, v.to_bits() as i64);
                self.asm.fmov_d_from_x(0, 9);
            }
            HirExprKind::BoolLit(b) => {
                self.asm.movz(0, if *b { 1 } else { 0 }, 0);
            }
            HirExprKind::StrLit(s) => {
                let mut bytes = s.as_bytes().to_vec();
                bytes.push(0);
                let off = self.asm.add_rodata(&bytes);
                self.asm.adr_rodata(0, off);
            }
            HirExprKind::Var(name) => {
                if let Some(&(off, ref ty)) = self.locals.get(name) {
                    if self.mut_scalar_locals.contains(name) {
                        self.asm.ldr_uoff(9, 31, off);
                        self.asm.ldr_uoff(0, 9, 0);
                    } else {
                        self.asm.ldr_uoff(0, 31, off);
                    }
                    if ty.is_float() {
                        self.asm.fmov_d_from_x(0, 0);
                    }
                } else if let Some(vl) = self.vec_locals.get(name).cloned() {
                    self.load_vec_hdr_ptr(0, &vl);
                } else if let Some(tl) = self.table_locals.get(name).cloned() {
                    self.load_table_hdr_ptr(0, &tl);
                } else if let Some(sl) = self.struct_locals.get(name).cloned() {
                    self.load_struct_base_ptr(0, &sl);
                } else if let Some(&cval) = self.consts.get(name) {
                    self.asm.mov_imm64(0, cval);
                } else {
                    return Err(format!("unknown variable `{}` in ARM64 backend", name));
                }
            }
            HirExprKind::Field { base, field_idx, .. } => {
                let HirExprKind::Var(sname) = &base.kind else {
                    return Err("field access on expression requires local struct var".into());
                };
                let layout = self
                    .struct_locals
                    .get(sname)
                    .cloned()
                    .ok_or_else(|| format!("unknown struct var `{}`", sname))?;
                self.load_struct_base_ptr(11, &layout);
                self.asm.ldr_uoff(0, 11, (*field_idx as u32) * 8);
                if expr.ty.is_float() {
                    self.asm.fmov_d_from_x(0, 0);
                }
            }
            HirExprKind::VecLen { vec } => {
                if let HirExprKind::Var(vname) = &vec.kind {
                    let layout = self
                        .vec_locals
                        .get(vname)
                        .cloned()
                        .ok_or_else(|| format!("unknown Vec `{}`", vname))?;
                    self.load_vec_hdr_ptr(11, &layout);
                    self.asm.ldr_uoff(0, 11, 0);
                } else {
                    self.compile_expr(vec)?;
                    self.asm.ldr_uoff(0, 0, 0);
                }
            }
            HirExprKind::VecIndex { vec, index } => {
                let elem_ty = match &vec.ty {
                    Ty::Vec(t) | Ty::Slice(t) => (**t).clone(),
                    _ => expr.ty.clone(),
                };
                if let HirExprKind::Var(vname) = &vec.kind {
                    let layout = self
                        .vec_locals
                        .get(vname)
                        .cloned()
                        .ok_or_else(|| format!("unknown Vec `{}`", vname))?;
                    self.compile_expr(index)?; // x0 = idx
                    self.load_vec_hdr_ptr(12, &layout);
                } else {
                    self.compile_expr(vec)?; // x0 = hdr_ptr
                    let hdr_sp = self.alloc_slots(1);
                    let after_sp = self.next_slot;
                    self.asm.str_uoff(0, 31, hdr_sp);
                    self.compile_expr(index)?; // x0 = idx
                    self.asm.ldr_uoff(12, 31, hdr_sp);
                    if self.next_slot == after_sp {
                        self.next_slot -= 1;
                    }
                }
                self.emit_bounds_check(12, 0, expr.span);
                self.asm.ldr_uoff(11, 12, 16); // data_ptr
                if matches!(elem_ty, Ty::U8 | Ty::Bool) {
                    self.asm.ldrb_indexed(0, 11, 0);
                } else if elem_ty == Ty::F32 {
                    self.asm.add_reg_lsl(11, 11, 0, 2);
                    self.asm.ldr_s_uoff(0, 11, 0);
                    self.asm.fcvt_d_from_s(0, 0);
                } else {
                    self.asm.ldr_indexed_8(0, 11, 0);
                    if elem_ty.is_float() {
                        self.asm.fmov_d_from_x(0, 0);
                    }
                }
            }
            HirExprKind::VecPush { vec, value } => {
                let HirExprKind::Var(vname) = &vec.kind else {
                    return Err("vec.push requires local/param Vec var".into());
                };
                let layout = self
                    .vec_locals
                    .get(vname)
                    .cloned()
                    .ok_or_else(|| format!("unknown Vec `{}`", vname))?;
                let esize = layout.elem_ty.byte_size().max(1) as i64;
                self.compile_expr(value)?;
                let val_spill = self.alloc_slots(1);
                if layout.elem_ty.is_float() {
                    self.asm.fmov_x_from_d(9, 0);
                    self.asm.str_uoff(9, 31, val_spill);
                } else {
                    self.asm.str_uoff(0, 31, val_spill);
                }
                let hdr_spill = self.alloc_slots(1);
                self.load_vec_hdr_ptr(12, &layout);
                self.asm.str_uoff(12, 31, hdr_spill);

                // Check `len >= cap` -> grow via `__zelo_mmap_zero` + `__zelo_memcpy_bytes`
                let l_put = self.fresh_label("vpush_put");
                self.asm.ldr_uoff(9, 12, 0);  // len
                self.asm.ldr_uoff(10, 12, 8); // cap
                self.asm.cmp_reg(9, 10);
                self.asm.b_cond(COND_LT, &l_put);

                // Slow grow path: new_cap = cap * 2 + 8
                self.asm.add_reg(10, 10, 10);
                self.asm.add_imm(10, 10, 8);
                let ncap_spill = self.alloc_slots(1);
                self.asm.str_uoff(10, 31, ncap_spill);
                self.asm.mov_imm64(1, esize);
                self.asm.mul_reg(0, 10, 1);
                self.asm.bl("__zelo_mmap_zero"); // x0 = new_ptr
                let nptr_spill = self.alloc_slots(1);
                self.asm.str_uoff(0, 31, nptr_spill);

                // Copy old bytes: memcpy(new_ptr, old_ptr, len * esize)
                self.asm.ldr_uoff(12, 31, hdr_spill);
                self.asm.ldr_uoff(1, 12, 16); // old_ptr
                self.asm.ldr_uoff(2, 12, 0);  // len
                self.asm.mov_imm64(3, esize);
                self.asm.mul_reg(2, 2, 3);
                self.asm.bl("__zelo_memcpy_bytes");

                // Update header cap & data_ptr
                self.asm.ldr_uoff(12, 31, hdr_spill);
                self.asm.ldr_uoff(10, 31, ncap_spill);
                self.asm.ldr_uoff(11, 31, nptr_spill);
                self.asm.str_uoff(10, 12, 8);
                self.asm.str_uoff(11, 12, 16);
                self.next_slot -= 2; // release ncap_spill & nptr_spill

                self.asm.bind_label(&l_put);
                self.asm.ldr_uoff(12, 31, hdr_spill);
                self.asm.ldr_uoff(0, 12, 0);  // x0 = len (index)
                self.asm.ldr_uoff(11, 12, 16); // x11 = data_ptr
                self.emit_indexed_store(11, 0, val_spill, &layout.elem_ty, AssignOp::Assign);
                self.asm.ldr_uoff(12, 31, hdr_spill);
                self.asm.ldr_uoff(9, 12, 0);
                self.asm.add_imm(9, 9, 1);
                self.asm.str_uoff(9, 12, 0);
                self.next_slot -= 2; // release val_spill & hdr_spill
            }
            HirExprKind::TableLen { table, .. } => {
                let HirExprKind::Var(tvar) = &table.kind else {
                    return Err("table.len() requires local/param table var".into());
                };
                let layout = self
                    .table_locals
                    .get(tvar)
                    .cloned()
                    .ok_or_else(|| format!("unknown table `{}`", tvar))?;
                self.load_table_hdr_ptr(11, &layout);
                self.asm.ldr_uoff(0, 11, 0);
            }
            HirExprKind::TableColIndex { table, col_idx, index, .. } => {
                let HirExprKind::Var(tvar) = &table.kind else {
                    return Err("table column read requires local/param table var".into());
                };
                let layout = self
                    .table_locals
                    .get(tvar)
                    .cloned()
                    .ok_or_else(|| format!("unknown table `{}`", tvar))?;
                let elem_ty = layout.col_types[*col_idx].clone();
                self.compile_expr(index)?;
                self.load_table_hdr_ptr(12, &layout);
                self.emit_bounds_check(12, 0, expr.span);
                self.asm.ldr_uoff(11, 12, 16 + (*col_idx as u32) * 8);
                if matches!(elem_ty, Ty::U8 | Ty::Bool) {
                    self.asm.ldrb_indexed(0, 11, 0);
                } else if elem_ty == Ty::F32 {
                    self.asm.add_reg_lsl(11, 11, 0, 2);
                    self.asm.ldr_s_uoff(0, 11, 0);
                    self.asm.fcvt_d_from_s(0, 0);
                } else {
                    self.asm.ldr_indexed_8(0, 11, 0);
                    if elem_ty.is_float() {
                        self.asm.fmov_d_from_x(0, 0);
                    }
                }
            }
            HirExprKind::Unary { op, operand } => {
                self.compile_expr(operand)?;
                match op {
                    UnaryOp::Neg => {
                        if operand.ty.is_float() {
                            self.asm.fneg_d(0, 0);
                        } else {
                            self.asm.neg_reg(0, 0);
                        }
                    }
                    UnaryOp::Not => {
                        self.asm.cmp_imm(0, 0);
                        self.asm.cset(0, COND_EQ);
                    }
                    UnaryOp::BitNot => self.asm.mvn_reg(0, 0),
                }
            }
            HirExprKind::Cast { expr: inner, to } => {
                if matches!(inner.ty, Ty::I32 | Ty::U32) || matches!(to, Ty::I32 | Ty::U32) {
                    return Err("32-bit int cast uses LLVM backend".into());
                }
                self.compile_expr(inner)?;
                if inner.ty.is_int() && to.is_float() {
                    if inner.ty == Ty::U8 {
                        self.asm.mov_imm64(13, 0xff);
                        self.asm.and_reg(0, 0, 13);
                    }
                    if inner.ty.is_unsigned() {
                        self.asm.ucvtf_d_x(0, 0);
                    } else {
                        self.asm.scvtf_d_x(0, 0);
                    }
                } else if inner.ty.is_float() && to.is_int() {
                    if to.is_unsigned() {
                        self.asm.fcvtzu_x_d(0, 0);
                    } else {
                        self.asm.fcvtzs_x_d(0, 0);
                    }
                    if *to == Ty::U8 {
                        self.asm.mov_imm64(13, 0xff);
                        self.asm.and_reg(0, 0, 13);
                    } else if *to == Ty::U32 {
                        self.asm.uxtw_x_w(0, 0);
                    } else if *to == Ty::I32 {
                        self.asm.sxtw_x_w(0, 0);
                    }
                } else if inner.ty == Ty::U8 || *to == Ty::U8 {
                    self.asm.mov_imm64(13, 0xff);
                    self.asm.and_reg(0, 0, 13);
                } else if *to == Ty::U32 {
                    self.asm.uxtw_x_w(0, 0);
                } else if *to == Ty::I32 {
                    self.asm.sxtw_x_w(0, 0);
                }
            }
            HirExprKind::Binary { op, lhs, rhs } => {
                // Short-circuit boolean `&&` and `||`!
                if *op == BinOp::And {
                    let l_false = self.fresh_label("sc_and_f");
                    let l_end = self.fresh_label("sc_and_e");
                    self.compile_expr(lhs)?;
                    self.asm.cbz(0, &l_false);
                    self.compile_expr(rhs)?;
                    self.asm.cmp_imm(0, 0);
                    self.asm.cset(0, COND_NE);
                    self.asm.b(&l_end);
                    self.asm.bind_label(&l_false);
                    self.asm.movz(0, 0, 0);
                    self.asm.bind_label(&l_end);
                    return Ok(());
                }
                if *op == BinOp::Or {
                    let l_true = self.fresh_label("sc_or_t");
                    let l_end = self.fresh_label("sc_or_e");
                    self.compile_expr(lhs)?;
                    self.asm.cbnz(0, &l_true);
                    self.compile_expr(rhs)?;
                    self.asm.cmp_imm(0, 0);
                    self.asm.cset(0, COND_NE);
                    self.asm.b(&l_end);
                    self.asm.bind_label(&l_true);
                    self.asm.movz(0, 1, 0);
                    self.asm.bind_label(&l_end);
                    return Ok(());
                }
                // First-class string concatenation (`+`) and equality (`==`, `!=`)!
                if lhs.ty == Ty::Str && rhs.ty == Ty::Str {
                    self.compile_expr(lhs)?;
                    let spill_off = self.alloc_slots(1);
                    let top = self.next_slot;
                    self.asm.str_uoff(0, 31, spill_off);
                    self.compile_expr(rhs)?;
                    self.release_slots_if_top(top, 1);
                    self.asm.mov_reg(1, 0);
                    self.asm.ldr_uoff(0, 31, spill_off);
                    match op {
                        BinOp::Add => self.asm.bl("__zelo_str_concat"),
                        BinOp::Eq => self.asm.bl("__zelo_streq"),
                        BinOp::Ne => {
                            self.asm.bl("__zelo_streq");
                            self.asm.cmp_imm(0, 0);
                            self.asm.cset(0, COND_EQ);
                        }
                        _ => return Err(format!("unsupported str op {:?}", op)),
                    }
                    return Ok(());
                }
                let is_fp = lhs.ty.is_float() || rhs.ty.is_float();
                self.compile_expr(lhs)?;
                let spill_off = self.alloc_slots(1);
                let top = self.next_slot;
                if lhs.ty.is_float() {
                    self.asm.fmov_x_from_d(9, 0);
                    self.asm.str_uoff(9, 31, spill_off);
                } else {
                    self.asm.str_uoff(0, 31, spill_off);
                }
                self.compile_expr(rhs)?;
                self.release_slots_if_top(top, 1);

                if is_fp {
                    self.asm.fmov_x_from_d(10, 0);
                    self.asm.fmov_d_from_x(1, 10);
                    self.asm.ldr_uoff(9, 31, spill_off);
                    self.asm.fmov_d_from_x(0, 9);
                    match op {
                        BinOp::Add => self.asm.fadd_d(0, 0, 1),
                        BinOp::Sub => self.asm.fsub_d(0, 0, 1),
                        BinOp::Mul => self.asm.fmul_d(0, 0, 1),
                        BinOp::Div => self.asm.fdiv_d(0, 0, 1),
                        BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                            self.asm.fcmp_d(0, 1);
                            let cond = match op {
                                BinOp::Eq => COND_EQ,
                                BinOp::Ne => COND_NE,
                                BinOp::Lt => COND_LT,
                                BinOp::Le => COND_LE,
                                BinOp::Gt => COND_GT,
                                BinOp::Ge => COND_GE,
                                _ => COND_EQ,
                            };
                            self.asm.cset(0, cond);
                        }
                        _ => return Err(format!("unsupported float op {:?}", op)),
                    }
                } else {
                    let is_32 = matches!(lhs.ty, Ty::I32 | Ty::U32) || matches!(rhs.ty, Ty::I32 | Ty::U32);
                    if is_32 && matches!(op, BinOp::Div | BinOp::Rem | BinOp::Shl | BinOp::Shr) {
                        return Err("32-bit div/shift uses LLVM backend".into());
                    }
                    let is_u = lhs.ty.is_unsigned();
                    self.asm.mov_reg(1, 0);
                    self.asm.ldr_uoff(0, 31, spill_off);
                    if lhs.ty == Ty::U8 {
                        self.asm.mov_imm64(13, 0xff);
                        self.asm.and_reg(0, 0, 13);
                        self.asm.and_reg(1, 1, 13);
                    } else if lhs.ty == Ty::U32 {
                        self.asm.uxtw_x_w(0, 0);
                        self.asm.uxtw_x_w(1, 1);
                    } else if lhs.ty == Ty::I32 {
                        self.asm.sxtw_x_w(0, 0);
                        self.asm.sxtw_x_w(1, 1);
                    }
                    match op {
                        BinOp::Add => self.asm.add_reg(0, 0, 1),
                        BinOp::Sub => self.asm.sub_reg(0, 0, 1),
                        BinOp::Mul => self.asm.mul_reg(0, 0, 1),
                        BinOp::Div => {
                            let rc = if let HirExprKind::IntLit(v) = rhs.kind { Some(v) } else { None };
                            self.emit_div_guard_ex(0, 1, Some(expr.span), rc, is_u);
                            if is_u {
                                self.asm.udiv_reg(0, 0, 1);
                            } else {
                                self.asm.sdiv_reg(0, 0, 1);
                            }
                        }
                        BinOp::Rem => {
                            let rc = if let HirExprKind::IntLit(v) = rhs.kind { Some(v) } else { None };
                            self.emit_div_guard_ex(0, 1, Some(expr.span), rc, is_u);
                            if is_u {
                                self.asm.udiv_reg(2, 0, 1);
                            } else {
                                self.asm.sdiv_reg(2, 0, 1);
                            }
                            self.asm.msub_reg(0, 2, 1, 0);
                        }
                        BinOp::BitAnd => self.asm.and_reg(0, 0, 1),
                        BinOp::BitOr => self.asm.orr_reg(0, 0, 1),
                        BinOp::BitXor => self.asm.eor_reg(0, 0, 1),
                        BinOp::Shl => self.asm.lslv_reg(0, 0, 1),
                        BinOp::Shr => {
                            if is_u {
                                self.asm.lsrv_reg(0, 0, 1);
                            } else {
                                self.asm.asrv_reg(0, 0, 1);
                            }
                        }
                        BinOp::And => {
                            self.asm.and_reg(0, 0, 1);
                            self.asm.cmp_imm(0, 0);
                            self.asm.cset(0, COND_NE);
                        }
                        BinOp::Or => {
                            self.asm.orr_reg(0, 0, 1);
                            self.asm.cmp_imm(0, 0);
                            self.asm.cset(0, COND_NE);
                        }
                        BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                            self.asm.cmp_reg(0, 1);
                            let cond = match (is_u, op) {
                                (_, BinOp::Eq) => COND_EQ,
                                (_, BinOp::Ne) => COND_NE,
                                (true, BinOp::Lt) => COND_CC,
                                (true, BinOp::Le) => COND_LS,
                                (true, BinOp::Gt) => COND_HI,
                                (true, BinOp::Ge) => COND_CS,
                                (false, BinOp::Lt) => COND_LT,
                                (false, BinOp::Le) => COND_LE,
                                (false, BinOp::Gt) => COND_GT,
                                (false, BinOp::Ge) => COND_GE,
                                _ => COND_EQ,
                            };
                            self.asm.cset(0, cond);
                        }
                    }
                    if lhs.ty == Ty::U8 && matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Shl) {
                        self.asm.mov_imm64(13, 0xff);
                        self.asm.and_reg(0, 0, 13);
                    } else if lhs.ty == Ty::U32
                        && matches!(
                            op,
                            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor
                        )
                    {
                        self.asm.uxtw_x_w(0, 0);
                    } else if lhs.ty == Ty::I32
                        && matches!(
                            op,
                            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor
                        )
                    {
                        self.asm.sxtw_x_w(0, 0);
                    }
                }
            }
            HirExprKind::EnumLit { enum_name, tag, payload } => {
                let max_p = self.enums.get(enum_name).copied().unwrap_or(payload.len());
                let total_bytes = ((1 + max_p.max(1)) * 8) as i64;
                self.asm.mov_imm64(0, total_bytes);
                self.asm.bl("__zelo_mmap_zero"); // x0 = ptr
                let ptr_spill = self.alloc_slots(1);
                let top = self.next_slot;
                self.asm.str_uoff(0, 31, ptr_spill);
                self.asm.mov_imm64(9, *tag as i64);
                self.asm.str_uoff(9, 0, 0);
                for (idx, pexpr) in payload.iter().enumerate() {
                    self.compile_expr(pexpr)?;
                    if pexpr.ty.is_float() {
                        self.asm.fmov_x_from_d(0, 0);
                    }
                    self.asm.ldr_uoff(11, 31, ptr_spill);
                    self.asm.str_uoff(0, 11, 8 + (idx as u32) * 8);
                }
                self.asm.ldr_uoff(0, 31, ptr_spill);
                self.release_slots_if_top(top, 1);
            }
            HirExprKind::Match { scrutinee, arms } => {
                self.compile_expr(scrutinee)?;
                let scrut_spill = self.alloc_slots(1);
                let match_top = self.next_slot;
                self.asm.str_uoff(0, 31, scrut_spill);
                let l_end = self.fresh_label("match_end");
                let mut check_lbls = Vec::with_capacity(arms.len() + 1);
                for i in 0..arms.len() {
                    check_lbls.push(self.fresh_label(&format!("match_chk_{}", i)));
                }
                check_lbls.push(l_end.clone());

                for (i, arm) in arms.iter().enumerate() {
                    self.asm.bind_label(&check_lbls[i]);
                    let l_next = &check_lbls[i + 1];
                    match &arm.pattern {
                        HirPattern::Wildcard => {}
                        HirPattern::Variant { tag, .. } => {
                            self.asm.ldr_uoff(9, 31, scrut_spill);
                            self.asm.ldr_uoff(9, 9, 0); // tag
                            self.asm.mov_imm64(10, *tag as i64);
                            self.asm.cmp_reg(9, 10);
                            self.asm.b_cond(COND_NE, l_next);
                        }
                        HirPattern::IntLit(v) => {
                            self.asm.ldr_uoff(9, 31, scrut_spill);
                            self.asm.mov_imm64(10, *v);
                            self.asm.cmp_reg(9, 10);
                            self.asm.b_cond(COND_NE, l_next);
                        }
                        HirPattern::BoolLit(b) => {
                            self.asm.ldr_uoff(9, 31, scrut_spill);
                            self.asm.cmp_imm(9, if *b { 1 } else { 0 });
                            self.asm.b_cond(COND_NE, l_next);
                        }
                    }

                    let mut saved = Vec::new();
                    if let HirPattern::Variant { bindings, .. } = &arm.pattern {
                        for (bidx, (bname, bty)) in bindings.iter().enumerate() {
                            if bname == "_" {
                                continue;
                            }
                            let boff = self.alloc_slots(1);
                            self.asm.ldr_uoff(9, 31, scrut_spill);
                            self.asm.ldr_uoff(10, 9, 8 + (bidx as u32) * 8);
                            self.asm.str_uoff(10, 31, boff);
                            let prev = self.locals.insert(bname.clone(), (boff, bty.clone()));
                            saved.push((bname.clone(), prev));
                        }
                    }
                    self.compile_block(&arm.body)?;
                    for (bname, prev) in saved {
                        if let Some(p) = prev {
                            self.locals.insert(bname, p);
                        } else {
                            self.locals.remove(&bname);
                        }
                    }
                    self.asm.b(&l_end);
                }

                self.asm.bind_label(&l_end);
                self.release_slots_if_top(match_top, 1);
            }
            HirExprKind::StrLen { str_expr } => {
                self.compile_expr(str_expr)?;
                self.asm.bl("__zelo_strlen");
            }
            HirExprKind::StrSlice { base, start, end } => {
                self.compile_expr(base)?;
                let s_off = self.alloc_slots(1);
                self.asm.str_uoff(0, 31, s_off);
                self.compile_expr(start)?;
                let lo_off = self.alloc_slots(1);
                let top = self.next_slot;
                self.asm.str_uoff(0, 31, lo_off);
                self.compile_expr(end)?;
                self.asm.mov_reg(2, 0);
                self.asm.ldr_uoff(1, 31, lo_off);
                self.asm.ldr_uoff(0, 31, s_off);
                self.release_slots_if_top(top, 2);
                self.asm.bl("__zelo_str_slice");
            }
            HirExprKind::VecSlice { base, start, end } => {
                let elem_ty = match &base.ty {
                    Ty::Vec(t) | Ty::Slice(t) => (**t).clone(),
                    _ => Ty::I64,
                };
                if !arm64_elem_supported(&elem_ty) {
                    return Err(format!("Slice<{:?}> element width deferred to LLVM backend", elem_ty));
                }
                let esize = elem_ty.byte_size().max(1) as i64;
                let hdr_off = self.alloc_slots(3); // persistent slice header [len, cap=0, data_ptr]
                let base_sp = self.alloc_slots(1);
                let lo_sp = self.alloc_slots(1);
                let after_sp = self.next_slot;
                self.compile_expr(base)?; // x0 = base hdr_ptr
                self.asm.str_uoff(0, 31, base_sp);
                self.compile_expr(start)?; // x0 = lo
                self.asm.str_uoff(0, 31, lo_sp);
                self.compile_expr(end)?; // x0 = hi
                self.asm.ldr_uoff(9, 31, lo_sp);   // x9 = lo
                self.asm.ldr_uoff(12, 31, base_sp); // x12 = base hdr_ptr
                if self.next_slot == after_sp {
                    self.next_slot -= 2; // release base_sp & lo_sp when no subexpr persisted slots
                }

                if !self
                    .proved_bounds
                    .contains(&(self.fn_name.to_string(), expr.span.start, expr.span.end))
                {
                    self.asm.ldr_uoff(10, 12, 0); // x10 = base.len
                    self.asm.cmp_imm(9, 0);
                    self.asm.b_cond(COND_LT, "__zelo_trap_bounds");
                    self.asm.cmp_reg(0, 9);
                    self.asm.b_cond(COND_LT, "__zelo_trap_bounds");
                    self.asm.cmp_reg(0, 10);
                    self.asm.b_cond(COND_GT, "__zelo_trap_bounds");
                }
                // slice.len = hi - lo, slice.cap = 0, slice.data_ptr = base.data_ptr + lo * esize
                self.asm.sub_reg(10, 0, 9);
                self.asm.str_uoff(10, 31, hdr_off);
                self.asm.movz(10, 0, 0);
                self.asm.str_uoff(10, 31, hdr_off + 8);
                self.asm.ldr_uoff(11, 12, 16);
                self.asm.mov_imm64(10, esize);
                self.asm.mul_reg(9, 9, 10);
                self.asm.add_reg(11, 11, 9);
                self.asm.str_uoff(11, 31, hdr_off + 16);
                self.asm.add_imm(0, 31, hdr_off);
            }
            HirExprKind::StructLit { name: struct_name, fields } => {
                let fields_decl = self
                    .structs
                    .get(struct_name)
                    .ok_or_else(|| format!("unknown struct `{}`", struct_name))?
                    .clone();
                let base_off = self.alloc_slots(fields_decl.len().max(1) as u32);
                for (idx, (fname, fty)) in fields_decl.iter().enumerate() {
                    if let Some((_, fexpr)) = fields.iter().find(|(n, _)| n == fname) {
                        self.compile_expr(fexpr)?;
                        if fty.is_float() {
                            self.asm.fmov_x_from_d(0, 0);
                        }
                        self.asm.str_uoff(0, 31, base_off + (idx as u32) * 8);
                    }
                }
                self.asm.add_imm(0, 31, base_off);
            }
            HirExprKind::StrInterp { parts } => {
                let acc_off = self.alloc_slots(1);
                let acc_top = self.next_slot;
                let mut has_acc = false;
                for part in parts {
                    match part {
                        HirInterpPart::Lit(s) => {
                            let mut bytes = s.as_bytes().to_vec();
                            bytes.push(0);
                            let ro = self.asm.add_rodata(&bytes);
                            self.asm.adr_rodata(0, ro);
                        }
                        HirInterpPart::Expr(e) => {
                            self.compile_expr(e)?;
                            match &e.ty {
                                Ty::Str => {}
                                Ty::Bool => self.asm.bl("__zelo_bool_to_str"),
                                t if t.is_float() => self.asm.bl("__zelo_f64_to_str"),
                                _ => self.asm.bl("__zelo_i64_to_str"),
                            }
                        }
                    }
                    if !has_acc {
                        self.asm.str_uoff(0, 31, acc_off);
                        has_acc = true;
                    } else {
                        self.asm.mov_reg(1, 0);
                        self.asm.ldr_uoff(0, 31, acc_off);
                        self.asm.bl("__zelo_str_concat");
                        self.asm.str_uoff(0, 31, acc_off);
                    }
                }
                if has_acc {
                    self.asm.ldr_uoff(0, 31, acc_off);
                } else {
                    let ro = self.asm.add_rodata(b"\0");
                    self.asm.adr_rodata(0, ro);
                }
                self.release_slots_if_top(acc_top, 1);
            }
            HirExprKind::IfExpr { cond, then_block, else_block } => {
                let l_else = self.fresh_label("ifx_else");
                let l_end = self.fresh_label("ifx_end");
                self.compile_expr(cond)?;
                self.asm.cbz(0, &l_else);
                self.compile_block(then_block)?;
                self.asm.b(&l_end);
                self.asm.bind_label(&l_else);
                self.compile_block(else_block)?;
                self.asm.bind_label(&l_end);
            }
            HirExprKind::Call { callee, args } => {
                self.compile_call_raw(callee, args, &expr.ty)?;
            }
            HirExprKind::ParReduce { op, init, var, start, end, exec, body }
                if matches!(exec, ExecSpace::Seq | ExecSpace::Par)
                    && matches!(expr.ty, Ty::I64 | Ty::U64 | Ty::F64 | Ty::F32) =>
            {
                use zelo_syntax::ast::ReduceOp;
                let saved_slot = self.next_slot;
                let saved_locals = self.locals.clone();
                let base_off = self.alloc_slots(3);
                let acc_off = base_off;
                let var_off = base_off + 8;
                let end_off = base_off + 16;
                self.locals.insert(var.clone(), (var_off, Ty::I64));

                let is_float = expr.ty.is_float();
                let is_unsigned = expr.ty.is_unsigned();
                self.compile_expr(init)?;
                if is_float {
                    self.asm.fmov_x_from_d(9, 0);
                    self.asm.str_uoff(9, 31, acc_off);
                } else {
                    self.asm.str_uoff(0, 31, acc_off);
                }
                self.compile_expr(start)?;
                self.asm.str_uoff(0, 31, var_off);
                self.compile_expr(end)?;
                self.asm.str_uoff(0, 31, end_off);

                let l_head = self.fresh_label("pred_head");
                let l_end = self.fresh_label("pred_end");
                self.asm.bind_label(&l_head);
                self.asm.ldr_uoff(9, 31, var_off);
                self.asm.ldr_uoff(10, 31, end_off);
                self.asm.cmp_reg(9, 10);
                self.asm.b_cond(COND_GE, &l_end);
                self.compile_block(body)?;
                if is_float {
                    self.asm.ldr_uoff(9, 31, acc_off);
                    self.asm.fmov_d_from_x(1, 9);
                    match op {
                        ReduceOp::Add => self.asm.fadd_d(0, 1, 0),
                        ReduceOp::Mul => self.asm.fmul_d(0, 1, 0),
                        ReduceOp::Min => {
                            let l_keep = self.fresh_label("pred_fmin");
                            self.asm.fcmp_d(0, 1);
                            self.asm.b_cond(COND_LT, &l_keep);
                            self.asm.fmov_x_from_d(9, 1);
                            self.asm.fmov_d_from_x(0, 9);
                            self.asm.bind_label(&l_keep);
                        }
                        ReduceOp::Max => {
                            let l_keep = self.fresh_label("pred_fmax");
                            self.asm.fcmp_d(0, 1);
                            self.asm.b_cond(COND_GT, &l_keep);
                            self.asm.fmov_x_from_d(9, 1);
                            self.asm.fmov_d_from_x(0, 9);
                            self.asm.bind_label(&l_keep);
                        }
                        ReduceOp::BitXor => {
                            return Err("bitwise xor reduce on float unsupported in direct ARM64".into());
                        }
                    }
                    self.asm.fmov_x_from_d(9, 0);
                    self.asm.str_uoff(9, 31, acc_off);
                } else {
                    self.asm.ldr_uoff(9, 31, acc_off);
                    match op {
                        ReduceOp::Add => self.asm.add_reg(0, 9, 0),
                        ReduceOp::Mul => self.asm.mul_reg(0, 9, 0),
                        ReduceOp::BitXor => self.asm.eor_reg(0, 9, 0),
                        ReduceOp::Min => {
                            let l_keep = self.fresh_label("pred_min");
                            self.asm.cmp_reg(0, 9);
                            self.asm.b_cond(if is_unsigned { COND_CC } else { COND_LT }, &l_keep);
                            self.asm.mov_reg(0, 9);
                            self.asm.bind_label(&l_keep);
                        }
                        ReduceOp::Max => {
                            let l_keep = self.fresh_label("pred_max");
                            self.asm.cmp_reg(0, 9);
                            self.asm.b_cond(if is_unsigned { COND_HI } else { COND_GT }, &l_keep);
                            self.asm.mov_reg(0, 9);
                            self.asm.bind_label(&l_keep);
                        }
                    }
                    self.asm.str_uoff(0, 31, acc_off);
                }
                self.asm.ldr_uoff(9, 31, var_off);
                self.asm.add_imm(9, 9, 1);
                self.asm.str_uoff(9, 31, var_off);
                self.asm.b(&l_head);
                self.asm.bind_label(&l_end);

                if is_float {
                    self.asm.ldr_uoff(9, 31, acc_off);
                    self.asm.fmov_d_from_x(0, 9);
                } else {
                    self.asm.ldr_uoff(0, 31, acc_off);
                }
                self.locals = saved_locals;
                self.next_slot = saved_slot;
            }
            HirExprKind::VecNew { elem_ty, capacity, zeroed } => {
                if !arm64_elem_supported(elem_ty) {
                    return Err(format!("Vec<{:?}> element width deferred to LLVM backend", elem_ty));
                }
                let base_off = self.alloc_slots(3);
                match capacity {
                    Some(cap_expr) => {
                        self.compile_expr(cap_expr)?;
                        self.asm.cmp_imm(0, 0);
                        self.asm.b_cond(COND_LT, "__zelo_trap_alloc");
                    }
                    None => self.asm.movz(0, 8, 0),
                }
                self.asm.str_uoff(0, 31, base_off + 8);
                if *zeroed {
                    self.asm.str_uoff(0, 31, base_off);
                } else {
                    self.asm.movz(9, 0, 0);
                    self.asm.str_uoff(9, 31, base_off);
                }
                let esize = elem_ty.byte_size().max(1) as i64;
                self.asm.mov_imm64(1, esize);
                self.asm.mul_reg(0, 0, 1);
                self.asm.bl("__zelo_mmap_zero");
                self.asm.str_uoff(0, 31, base_off + 16);
                self.asm.add_imm(0, 31, base_off);
            }
            HirExprKind::ParReduce { .. }
            | HirExprKind::TableNew { .. }
            | HirExprKind::TablePush { .. }
            | HirExprKind::SharedIndex { .. } => {
                return Err("parallel/GPU/inline-aggregate expression defers to LLVM 22 + Metal backend".into());
            }
        }
        Ok(())
    }

    fn compile_call_raw(
        &mut self,
        callee: &str,
        args: &[(zelo_syntax::ast::ParamMode, HirExpr)],
        ret_ty: &Ty,
    ) -> Result<(), String> {
        match callee {
            "println_i64" | "println" if args.len() == 1 && args[0].1.ty.is_int() => {
                self.compile_expr(&args[0].1)?;
                self.asm.bl("__zelo_print_i64");
                return Ok(());
            }
            "println_f64" => {
                if args.len() == 1 {
                    self.compile_expr(&args[0].1)?;
                    self.asm.bl("__zelo_f64_to_str");
                    self.asm.bl("__zelo_println_str");
                    return Ok(());
                }
            }
            "print_f64" => {
                if args.len() == 1 {
                    self.compile_expr(&args[0].1)?;
                    self.asm.bl("__zelo_f64_to_str");
                    self.asm.bl("__zelo_print_str");
                    return Ok(());
                }
            }
            "println" if args.len() == 1 && args[0].1.ty.is_float() => {
                self.compile_expr(&args[0].1)?;
                self.asm.bl("__zelo_f64_to_str");
                self.asm.bl("__zelo_println_str");
                return Ok(());
            }
            "print" if args.len() == 1 && args[0].1.ty.is_float() => {
                self.compile_expr(&args[0].1)?;
                self.asm.bl("__zelo_f64_to_str");
                self.asm.bl("__zelo_print_str");
                return Ok(());
            }
            "arg_count" if args.is_empty() => {
                self.asm.ldr_uoff(0, 28, 0);
                return Ok(());
            }
            "arg_str" if args.len() == 1 => {
                self.compile_expr(&args[0].1)?;
                self.asm.bl("__zelo_arg_str");
                return Ok(());
            }
            "arg_i64" if args.len() == 1 => {
                self.compile_expr(&args[0].1)?;
                self.asm.bl("__zelo_arg_str");
                self.asm.bl("__zelo_str_to_i64");
                return Ok(());
            }
            "clock_ns" if args.is_empty() => {
                self.asm.bl("__zelo_clock_ns");
                return Ok(());
            }
            "print_str" | "print" if args.len() == 1 && args[0].1.ty == Ty::Str => {
                self.compile_expr(&args[0].1)?;
                self.asm.bl("__zelo_print_str");
                return Ok(());
            }
            "println_str" | "println" if args.len() == 1 && args[0].1.ty == Ty::Str => {
                self.compile_expr(&args[0].1)?;
                self.asm.bl("__zelo_println_str");
                return Ok(());
            }
            "str_len" if args.len() == 1 => {
                self.compile_expr(&args[0].1)?;
                self.asm.bl("__zelo_strlen");
                return Ok(());
            }
            "str_eq" if args.len() == 2 => {
                self.compile_expr(&args[0].1)?;
                let sp = self.alloc_slots(1);
                let top = self.next_slot;
                self.asm.str_uoff(0, 31, sp);
                self.compile_expr(&args[1].1)?;
                self.release_slots_if_top(top, 1);
                self.asm.mov_reg(1, 0);
                self.asm.ldr_uoff(0, 31, sp);
                self.asm.bl("__zelo_streq");
                return Ok(());
            }
            "str_byte_at" if args.len() == 2 => {
                self.compile_expr(&args[0].1)?;
                let sp = self.alloc_slots(1);
                let top = self.next_slot;
                self.asm.str_uoff(0, 31, sp);
                self.compile_expr(&args[1].1)?;
                self.release_slots_if_top(top, 1);
                self.asm.mov_reg(1, 0);
                self.asm.ldr_uoff(0, 31, sp);
                self.asm.bl("__zelo_str_byte_at");
                return Ok(());
            }
            "str_byte_unchecked" if args.len() == 2 => {
                self.compile_expr(&args[0].1)?;
                let sp = self.alloc_slots(1);
                let top = self.next_slot;
                self.asm.str_uoff(0, 31, sp);
                self.compile_expr(&args[1].1)?;
                self.release_slots_if_top(top, 1);
                self.asm.ldr_uoff(9, 31, sp);
                self.asm.ldrb_indexed(0, 9, 0);
                return Ok(());
            }
            "str_from_byte" if args.len() == 1 => {
                self.compile_expr(&args[0].1)?;
                self.asm.bl("__zelo_str_from_byte");
                return Ok(());
            }
            "str_hash" if args.len() == 1 => {
                self.compile_expr(&args[0].1)?;
                self.asm.bl("__zelo_str_hash");
                return Ok(());
            }
            "str_to_i64" if args.len() == 1 => {
                self.compile_expr(&args[0].1)?;
                self.asm.bl("__zelo_str_to_i64");
                return Ok(());
            }
            "str_find" if args.len() == 3 => {
                let base_off = self.alloc_slots(3);
                let top = self.next_slot;
                for (i, (_, a)) in args.iter().enumerate() {
                    self.compile_expr(a)?;
                    self.asm.str_uoff(0, 31, base_off + (i as u32) * 8);
                }
                self.release_slots_if_top(top, 3);
                self.asm.ldr_uoff(0, 31, base_off);
                self.asm.ldr_uoff(1, 31, base_off + 8);
                self.asm.ldr_uoff(2, 31, base_off + 16);
                self.asm.bl("__zelo_str_find");
                return Ok(());
            }
            "__map_new" if args.len() == 2 => {
                let sp = self.alloc_slots(1);
                let top = self.next_slot;
                self.compile_expr(&args[0].1)?;
                self.asm.str_uoff(0, 31, sp);
                self.compile_expr(&args[1].1)?;
                self.release_slots_if_top(top, 1);
                self.asm.mov_reg(1, 0);
                self.asm.ldr_uoff(0, 31, sp);
                self.asm.bl("__zelo_map_new");
                return Ok(());
            }
            "__map_len" if args.len() == 1 => {
                self.compile_expr(&args[0].1)?;
                self.asm.bl("__zelo_map_len");
                return Ok(());
            }
            "__map_insert" if args.len() == 4 => {
                let base_off = self.alloc_slots(4);
                let top = self.next_slot;
                for (i, (_, a)) in args.iter().enumerate() {
                    self.compile_expr(a)?;
                    if a.ty.is_float() {
                        self.asm.fmov_x_from_d(0, 0);
                    }
                    self.asm.str_uoff(0, 31, base_off + (i as u32) * 8);
                }
                self.release_slots_if_top(top, 4);
                self.asm.ldr_uoff(0, 31, base_off);
                self.asm.ldr_uoff(1, 31, base_off + 8);
                self.asm.ldr_uoff(2, 31, base_off + 16);
                self.asm.ldr_uoff(3, 31, base_off + 24);
                self.asm.bl("__zelo_map_insert");
                return Ok(());
            }
            "__map_get_or" if args.len() == 4 => {
                let base_off = self.alloc_slots(4);
                let top = self.next_slot;
                for (i, (_, a)) in args.iter().enumerate() {
                    self.compile_expr(a)?;
                    if a.ty.is_float() {
                        self.asm.fmov_x_from_d(0, 0);
                    }
                    self.asm.str_uoff(0, 31, base_off + (i as u32) * 8);
                }
                self.release_slots_if_top(top, 4);
                self.asm.ldr_uoff(0, 31, base_off);
                self.asm.ldr_uoff(1, 31, base_off + 8);
                self.asm.ldr_uoff(2, 31, base_off + 16);
                self.asm.ldr_uoff(3, 31, base_off + 24);
                self.asm.bl("__zelo_map_get_or");
                if ret_ty.is_float() {
                    self.asm.fmov_d_from_x(0, 0);
                }
                return Ok(());
            }
            "__map_contains" | "__map_remove" if args.len() == 3 => {
                let base_off = self.alloc_slots(3);
                let top = self.next_slot;
                for (i, (_, a)) in args.iter().enumerate() {
                    self.compile_expr(a)?;
                    if a.ty.is_float() {
                        self.asm.fmov_x_from_d(0, 0);
                    }
                    self.asm.str_uoff(0, 31, base_off + (i as u32) * 8);
                }
                self.release_slots_if_top(top, 3);
                self.asm.ldr_uoff(0, 31, base_off);
                self.asm.ldr_uoff(1, 31, base_off + 8);
                self.asm.ldr_uoff(2, 31, base_off + 16);
                if callee == "__map_contains" {
                    self.asm.bl("__zelo_map_contains");
                } else {
                    self.asm.bl("__zelo_map_remove");
                }
                return Ok(());
            }
            "sqrt" | "sqrt_f32" if args.len() == 1 => {
                self.compile_expr(&args[0].1)?;
                self.asm.fsqrt_d(0, 0);
                return Ok(());
            }
            "fma" | "fma_f32" if args.len() == 3 => {
                let base_off = self.alloc_slots(3);
                let top = self.next_slot;
                for (i, (_, a)) in args.iter().enumerate() {
                    self.compile_expr(a)?;
                    self.asm.fmov_x_from_d(9, 0);
                    self.asm.str_uoff(9, 31, base_off + (i as u32) * 8);
                }
                self.release_slots_if_top(top, 3);
                self.asm.ldr_uoff(9, 31, base_off);
                self.asm.fmov_d_from_x(0, 9);
                self.asm.ldr_uoff(9, 31, base_off + 8);
                self.asm.fmov_d_from_x(1, 9);
                self.asm.ldr_uoff(9, 31, base_off + 16);
                self.asm.fmov_d_from_x(2, 9);
                self.asm.fmadd_d(0, 0, 1, 2);
                return Ok(());
            }
            "splitmix64" if args.len() == 1 => {
                self.compile_expr(&args[0].1)?;
                self.asm.bl("splitmix64");
                return Ok(());
            }
            "__rt_prefetch_vec" if args.len() == 2 => {
                self.compile_expr(&args[1].1)?;
                return Ok(());
            }
            "__str_as_ptr" if args.len() == 1 => {
                self.compile_expr(&args[0].1)?;
                return Ok(());
            }
            "__as_ptr" | "__as_mut_ptr" if args.len() == 1 => {
                self.compile_expr(&args[0].1)?;
                self.asm.ldr_uoff(0, 0, 16);
                return Ok(());
            }
            "__ptr_null" if args.is_empty() => {
                self.asm.movz(0, 0, 0);
                return Ok(());
            }
            "__ptr_is_null" if args.len() == 1 => {
                self.compile_expr(&args[0].1)?;
                self.asm.cmp_imm(0, 0);
                self.asm.cset(0, COND_EQ);
                return Ok(());
            }
            "__ptr_addr" if args.len() == 1 => {
                self.compile_expr(&args[0].1)?;
                return Ok(());
            }
            "__ptr_from_addr" | "__ptr_cast" if args.len() == 1 => {
                self.compile_expr(&args[0].1)?;
                return Ok(());
            }
            "__ptr_offset" if args.len() == 2 => {
                let elem_ty = match &args[0].1.ty {
                    Ty::Ptr { inner, .. } => inner.as_ref().clone(),
                    _ => Ty::U8,
                };
                let stride = if elem_ty == Ty::Void {
                    1usize
                } else {
                    elem_ty.byte_size().max(1)
                };
                let sp = self.alloc_slots(2);
                let top = self.next_slot;
                self.compile_expr(&args[0].1)?;
                self.asm.str_uoff(0, 31, sp);
                self.compile_expr(&args[1].1)?;
                self.asm.str_uoff(0, 31, sp + 8);
                self.release_slots_if_top(top, 2);
                self.asm.ldr_uoff(0, 31, sp);
                self.asm.ldr_uoff(1, 31, sp + 8);
                match stride {
                    1 => self.asm.add_reg(0, 0, 1),
                    2 => self.asm.add_reg_lsl(0, 0, 1, 1),
                    4 => self.asm.add_reg_lsl(0, 0, 1, 2),
                    8 => self.asm.add_reg_lsl(0, 0, 1, 3),
                    s => {
                        self.asm.mov_imm64(2, s as i64);
                        self.asm.mul_reg(1, 1, 2);
                        self.asm.add_reg(0, 0, 1);
                    }
                }
                return Ok(());
            }
            "__ptr_read" if args.len() == 2 => {
                let elem_ty = match &args[0].1.ty {
                    Ty::Ptr { inner, .. } => inner.as_ref().clone(),
                    _ => Ty::I64,
                };
                let stride = elem_ty.byte_size().max(1);
                let sp = self.alloc_slots(2);
                let top = self.next_slot;
                self.compile_expr(&args[0].1)?;
                self.asm.str_uoff(0, 31, sp);
                self.compile_expr(&args[1].1)?;
                self.asm.str_uoff(0, 31, sp + 8);
                self.release_slots_if_top(top, 2);
                self.asm.ldr_uoff(1, 31, sp);
                self.asm.ldr_uoff(2, 31, sp + 8);
                match stride {
                    1 => self.asm.add_reg(1, 1, 2),
                    2 => self.asm.add_reg_lsl(1, 1, 2, 1),
                    4 => self.asm.add_reg_lsl(1, 1, 2, 2),
                    8 => self.asm.add_reg_lsl(1, 1, 2, 3),
                    s => {
                        self.asm.mov_imm64(3, s as i64);
                        self.asm.mul_reg(2, 2, 3);
                        self.asm.add_reg(1, 1, 2);
                    }
                }
                match elem_ty {
                    Ty::U8 | Ty::Bool => {
                        self.asm.ldrb_uoff(0, 1, 0);
                    }
                    Ty::I32 => {
                        // ldrsw x0, [x1]
                        self.asm.emit(0xb9800000 | (1 << 5) | 0);
                    }
                    Ty::U32 => {
                        // ldr w0, [x1]
                        self.asm.emit(0xb9400000 | (1 << 5) | 0);
                    }
                    Ty::F32 => {
                        self.asm.ldr_s_uoff(0, 1, 0);
                        self.asm.fcvt_d_s(0, 0);
                    }
                    Ty::F64 => {
                        self.asm.ldr_uoff(0, 1, 0);
                        self.asm.fmov_d_from_x(0, 0);
                    }
                    Ty::I64 | Ty::U64 | Ty::Ptr { .. } | Ty::Str => {
                        self.asm.ldr_uoff(0, 1, 0);
                    }
                    other => {
                        return Err(format!(
                            "direct ARM64 backend does not support Ptr::read for `{}`",
                            other.mangle()
                        ));
                    }
                }
                return Ok(());
            }
            "__ptr_write" if args.len() == 3 => {
                let elem_ty = match &args[0].1.ty {
                    Ty::Ptr { inner, .. } => inner.as_ref().clone(),
                    _ => args[2].1.ty.clone(),
                };
                let stride = elem_ty.byte_size().max(1);
                let sp = self.alloc_slots(3);
                let top = self.next_slot;
                self.compile_expr(&args[0].1)?;
                self.asm.str_uoff(0, 31, sp);
                self.compile_expr(&args[1].1)?;
                self.asm.str_uoff(0, 31, sp + 8);
                self.compile_expr(&args[2].1)?;
                if args[2].1.ty.is_float() {
                    self.asm.fmov_x_from_d(0, 0);
                }
                self.asm.str_uoff(0, 31, sp + 16);
                self.release_slots_if_top(top, 3);
                self.asm.ldr_uoff(1, 31, sp);
                self.asm.ldr_uoff(2, 31, sp + 8);
                match stride {
                    1 => self.asm.add_reg(1, 1, 2),
                    2 => self.asm.add_reg_lsl(1, 1, 2, 1),
                    4 => self.asm.add_reg_lsl(1, 1, 2, 2),
                    8 => self.asm.add_reg_lsl(1, 1, 2, 3),
                    s => {
                        self.asm.mov_imm64(3, s as i64);
                        self.asm.mul_reg(2, 2, 3);
                        self.asm.add_reg(1, 1, 2);
                    }
                }
                self.asm.ldr_uoff(2, 31, sp + 16);
                match elem_ty {
                    Ty::U8 | Ty::Bool => {
                        self.asm.strb_uoff(2, 1, 0);
                    }
                    Ty::I32 | Ty::U32 => {
                        // str w2, [x1]
                        self.asm.emit(0xb9000000 | (1 << 5) | 2);
                    }
                    Ty::F32 => {
                        self.asm.fmov_d_from_x(0, 2);
                        self.asm.fcvt_s_d(0, 0);
                        self.asm.str_s_uoff(0, 1, 0);
                    }
                    Ty::F64 | Ty::I64 | Ty::U64 | Ty::Ptr { .. } | Ty::Str => {
                        self.asm.str_uoff(2, 1, 0);
                    }
                    other => {
                        return Err(format!(
                            "direct ARM64 backend does not support MutPtr::write for `{}`",
                            other.mangle()
                        ));
                    }
                }
                self.asm.movz(0, 0, 0);
                return Ok(());
            }
            "sin" | "cos" | "exp" if args.len() == 1 => {
                self.compile_expr(&args[0].1)?;
                self.asm.bl_extern(callee, ExternDylib::LibSystem);
                return Ok(());
            }
            "exp_f32" | "ln_f32" if args.len() == 1 => {
                self.compile_expr(&args[0].1)?;
                self.asm.fcvt_s_d(0, 0);
                let sym = if callee == "exp_f32" { "expf" } else { "logf" };
                self.asm.bl_extern(sym, ExternDylib::LibSystem);
                self.asm.fcvt_d_s(0, 0);
                return Ok(());
            }
            // --- libzelo_rt.dylib direct dynamic calls (zero LLVM!) ---
            "fs_exists" | "json_validate" if args.len() == 1 => {
                let sym = if callee == "fs_exists" { "zelo_fs_exists" } else { "zelo_json_validate" };
                self.compile_expr(&args[0].1)?;
                self.asm.bl_extern(sym, ExternDylib::ZeloRuntime);
                self.asm.uxtb_x_w(0, 0);
                self.asm.cmp_imm(0, 0);
                self.asm.cset(0, COND_NE);
                return Ok(());
            }
            "fs_file_size" | "fs_read_str" | "json_count_keys" | "json_escape"
            | "__rt_regex_compile" | "__rt_regex_free"
            | "http_listen" | "http_local_port" | "http_accept"
            | "http_req_method" | "http_req_path" | "http_req_body"
            | "http_sse_begin" | "http_sse_end" | "http_close" if args.len() == 1 => {
                let sym = match callee {
                    "fs_file_size" => "zelo_fs_file_size",
                    "fs_read_str" => "zelo_fs_read_str",
                    "json_count_keys" => "zelo_json_count_keys",
                    "json_escape" => "zelo_json_escape",
                    "__rt_regex_compile" => "zelo_regex_compile",
                    "__rt_regex_free" => "zelo_regex_free",
                    "http_listen" => "zelo_http_listen",
                    "http_local_port" => "zelo_http_local_port",
                    "http_accept" => "zelo_http_accept",
                    "http_req_method" => "zelo_http_req_method",
                    "http_req_path" => "zelo_http_req_path",
                    "http_req_body" => "zelo_http_req_body",
                    "http_sse_begin" => "zelo_http_sse_begin",
                    "http_sse_end" => "zelo_http_sse_end",
                    _ => "zelo_http_close",
                };
                self.compile_expr(&args[0].1)?;
                self.asm.bl_extern(sym, ExternDylib::ZeloRuntime);
                return Ok(());
            }
            "fs_read_u64_le" | "fs_write_str" | "json_get_str"
            | "__rt_regex_grep_file_count" | "http_sse_send" | "http_post_local" if args.len() == 2 => {
                let sym = match callee {
                    "fs_read_u64_le" => "zelo_fs_read_u64_le",
                    "fs_write_str" => "zelo_fs_write_str",
                    "json_get_str" => "zelo_json_get_str",
                    "__rt_regex_grep_file_count" => "zelo_regex_grep_file_count",
                    "http_sse_send" => "zelo_http_sse_send",
                    _ => "zelo_http_post_local",
                };
                let sp = self.alloc_slots(2);
                let top = self.next_slot;
                self.compile_expr(&args[0].1)?;
                self.asm.str_uoff(0, 31, sp);
                self.compile_expr(&args[1].1)?;
                self.asm.str_uoff(0, 31, sp + 8);
                self.release_slots_if_top(top, 2);
                self.asm.ldr_uoff(0, 31, sp);
                self.asm.ldr_uoff(1, 31, sp + 8);
                self.asm.bl_extern(sym, ExternDylib::ZeloRuntime);
                return Ok(());
            }
            "fs_write_bytes" | "fs_write_f16_vec" | "fs_write_f32_vec" if args.len() == 2 => {
                let sym = match callee {
                    "fs_write_bytes" => "zelo_fs_write_bytes",
                    "fs_write_f16_vec" => "zelo_fs_write_f16_vec",
                    _ => "zelo_fs_write_f32_vec",
                };
                let sp = self.alloc_slots(2);
                let top = self.next_slot;
                self.compile_expr(&args[0].1)?;
                self.asm.str_uoff(0, 31, sp);
                self.compile_expr(&args[1].1)?;
                self.asm.str_uoff(0, 31, sp + 8);
                self.release_slots_if_top(top, 2);
                self.asm.ldr_uoff(0, 31, sp);
                self.asm.ldr_uoff(1, 31, sp + 8);
                self.asm.bl_extern(sym, ExternDylib::ZeloRuntime);
                return Ok(());
            }
            "fs_read_str_range" | "json_get_i64" if args.len() == 3 => {
                let sym = if callee == "fs_read_str_range" { "zelo_fs_read_str_range" } else { "zelo_json_get_i64" };
                let sp = self.alloc_slots(3);
                let top = self.next_slot;
                for i in 0..3 {
                    self.compile_expr(&args[i].1)?;
                    self.asm.str_uoff(0, 31, sp + (i as u32) * 8);
                }
                self.release_slots_if_top(top, 3);
                for i in 0..3u32 {
                    self.asm.ldr_uoff(i, 31, sp + i * 8);
                }
                self.asm.bl_extern(sym, ExternDylib::ZeloRuntime);
                return Ok(());
            }
            "http_respond" | "__rt_affine_pow_u64" | "__rt_arith_sum_i64" if args.len() == 4 => {
                let sym = match callee {
                    "http_respond" => "zelo_http_respond",
                    "__rt_affine_pow_u64" => "zelo_rt_affine_pow_u64",
                    _ => "zelo_rt_arith_sum_i64",
                };
                let sp = self.alloc_slots(4);
                let top = self.next_slot;
                for i in 0..4 {
                    self.compile_expr(&args[i].1)?;
                    self.asm.str_uoff(0, 31, sp + (i as u32) * 8);
                }
                self.release_slots_if_top(top, 4);
                for i in 0..4u32 {
                    self.asm.ldr_uoff(i, 31, sp + i * 8);
                }
                self.asm.bl_extern(sym, ExternDylib::ZeloRuntime);
                return Ok(());
            }
            "__rt_can_affine_mod_sum" | "__rt_affine_mod_sum" if args.len() == 5 => {
                let sym = if callee == "__rt_can_affine_mod_sum" {
                    "zelo_rt_can_affine_mod_sum"
                } else {
                    "zelo_rt_affine_mod_sum"
                };
                let sp = self.alloc_slots(5);
                let top = self.next_slot;
                for i in 0..5 {
                    self.compile_expr(&args[i].1)?;
                    self.asm.str_uoff(0, 31, sp + (i as u32) * 8);
                }
                self.release_slots_if_top(top, 5);
                for i in 0..5u32 {
                    self.asm.ldr_uoff(i, 31, sp + i * 8);
                }
                self.asm.bl_extern(sym, ExternDylib::ZeloRuntime);
                if callee == "__rt_can_affine_mod_sum" {
                    self.asm.uxtb_x_w(0, 0);
                    self.asm.cmp_imm(0, 0);
                    self.asm.cset(0, COND_NE);
                }
                return Ok(());
            }
            "__rt_empty_u8_slice" if args.is_empty() => {
                let out_off = self.alloc_slots(3);
                self.asm.add_imm(0, 31, out_off);
                self.asm.bl_extern("zelo_empty_u8_slice", ExternDylib::ZeloRuntime);
                self.asm.add_imm(0, 31, out_off);
                return Ok(());
            }
            "fs_read_bytes" | "__rt_str_to_u8_vec" if args.len() == 1 => {
                let sym = if callee == "fs_read_bytes" { "zelo_fs_read_bytes" } else { "zelo_str_to_u8_vec" };
                let out_off = self.alloc_slots(3);
                self.compile_expr(&args[0].1)?;
                self.asm.mov_reg(1, 0);
                self.asm.add_imm(0, 31, out_off);
                self.asm.bl_extern(sym, ExternDylib::ZeloRuntime);
                self.asm.add_imm(0, 31, out_off);
                return Ok(());
            }
            "fs_read_u8_slice" | "fs_read_f16_slice" | "fs_read_f32_slice" if args.len() == 3 => {
                let sym = match callee {
                    "fs_read_u8_slice" => "zelo_fs_read_u8_slice",
                    "fs_read_f16_slice" => "zelo_fs_read_f16_slice",
                    _ => "zelo_fs_read_f32_slice",
                };
                let out_off = self.alloc_slots(3);
                let sp = self.alloc_slots(3);
                let top = self.next_slot;
                for i in 0..3 {
                    self.compile_expr(&args[i].1)?;
                    self.asm.str_uoff(0, 31, sp + (i as u32) * 8);
                }
                self.release_slots_if_top(top, 3);
                self.asm.add_imm(0, 31, out_off);
                self.asm.ldr_uoff(1, 31, sp);
                self.asm.ldr_uoff(2, 31, sp + 8);
                self.asm.ldr_uoff(3, 31, sp + 16);
                self.asm.bl_extern(sym, ExternDylib::ZeloRuntime);
                self.asm.add_imm(0, 31, out_off);
                return Ok(());
            }
            "fs_read_u8_into" | "fs_read_f16_into" | "fs_read_f32_into" if args.len() == 5 => {
                let sym = match callee {
                    "fs_read_u8_into" => "zelo_fs_read_u8_into",
                    "fs_read_f16_into" => "zelo_fs_read_f16_into",
                    _ => "zelo_fs_read_f32_into",
                };
                let sp = self.alloc_slots(5);
                let top = self.next_slot;
                for i in 0..5 {
                    self.compile_expr(&args[i].1)?;
                    self.asm.str_uoff(0, 31, sp + (i as u32) * 8);
                }
                self.release_slots_if_top(top, 5);
                for i in 0..5u32 {
                    self.asm.ldr_uoff(i, 31, sp + i * 8);
                }
                self.asm.bl_extern(sym, ExternDylib::ZeloRuntime);
                return Ok(());
            }
            "__rt_crc32c_slice" | "__rt_sha256_hex"
            | "__rt_sort_i64_slice" | "__rt_sort_u32_slice"
            | "__rt_par_sort_i64_slice" | "__rt_par_sort_u32_slice" if args.len() == 1 => {
                let sym = match callee {
                    "__rt_crc32c_slice" => "zelo_crc32c_slice",
                    "__rt_sha256_hex" => "zelo_sha256_hex_slice",
                    "__rt_sort_i64_slice" => "zelo_sort_i64_slice",
                    "__rt_sort_u32_slice" => "zelo_sort_u32_slice",
                    "__rt_par_sort_i64_slice" => "zelo_par_sort_i64_slice",
                    _ => "zelo_par_sort_u32_slice",
                };
                self.compile_expr(&args[0].1)?;
                self.asm.ldr_uoff(1, 0, 0);  // len
                self.asm.ldr_uoff(0, 0, 16); // data_ptr
                self.asm.bl_extern(sym, ExternDylib::ZeloRuntime);
                if callee == "__rt_crc32c_slice" {
                    self.asm.uxtw_x_w(0, 0);
                }
                return Ok(());
            }
            "__rt_base64_encode_slice" | "__rt_base64_decode_slice" | "__rt_json_parse_tape" if args.len() == 1 => {
                let sym = match callee {
                    "__rt_base64_encode_slice" => "zelo_base64_encode_slice",
                    "__rt_base64_decode_slice" => "zelo_base64_decode_slice",
                    _ => "zelo_json_parse_tape",
                };
                let out_off = self.alloc_slots(3);
                self.compile_expr(&args[0].1)?;
                self.asm.ldr_uoff(2, 0, 0);  // len
                self.asm.ldr_uoff(1, 0, 16); // data_ptr
                self.asm.add_imm(0, 31, out_off);
                self.asm.bl_extern(sym, ExternDylib::ZeloRuntime);
                self.asm.add_imm(0, 31, out_off);
                return Ok(());
            }
            "__rt_sha256_into" if args.len() == 2 => {
                let sp = self.alloc_slots(2);
                let top = self.next_slot;
                self.compile_expr(&args[0].1)?;
                self.asm.str_uoff(0, 31, sp);
                self.compile_expr(&args[1].1)?;
                self.asm.str_uoff(0, 31, sp + 8);
                self.release_slots_if_top(top, 2);
                self.asm.ldr_uoff(9, 31, sp);
                self.asm.ldr_uoff(0, 9, 16); // dptr
                self.asm.ldr_uoff(1, 9, 0);  // dlen
                self.asm.ldr_uoff(10, 31, sp + 8);
                self.asm.ldr_uoff(2, 10, 16); // optr
                self.asm.ldr_uoff(3, 10, 0);  // olen
                self.asm.bl_extern("zelo_sha256_into_slice", ExternDylib::ZeloRuntime);
                return Ok(());
            }
            "__rt_regex_is_match_slice" | "__rt_regex_find_span_slice"
            | "__rt_regex_count_matches_slice" | "__rt_regex_count_lines_slice"
            | "__rt_regex_par_count_lines_slice" if args.len() == 2 => {
                let sym = match callee {
                    "__rt_regex_is_match_slice" => "zelo_regex_is_match_slice",
                    "__rt_regex_find_span_slice" => "zelo_regex_find_span_slice",
                    "__rt_regex_count_matches_slice" => "zelo_regex_count_matches_slice",
                    "__rt_regex_count_lines_slice" => "zelo_regex_count_lines_slice",
                    _ => "zelo_regex_par_count_lines_slice",
                };
                let sp = self.alloc_slots(2);
                let top = self.next_slot;
                self.compile_expr(&args[0].1)?;
                self.asm.str_uoff(0, 31, sp);
                self.compile_expr(&args[1].1)?;
                self.asm.str_uoff(0, 31, sp + 8);
                self.release_slots_if_top(top, 2);
                self.asm.ldr_uoff(0, 31, sp);     // handle
                self.asm.ldr_uoff(9, 31, sp + 8); // slice hdr
                self.asm.ldr_uoff(1, 9, 16);      // ptr
                self.asm.ldr_uoff(2, 9, 0);       // len
                self.asm.bl_extern(sym, ExternDylib::ZeloRuntime);
                if callee == "__rt_regex_is_match_slice" {
                    self.asm.uxtb_x_w(0, 0);
                    self.asm.cmp_imm(0, 0);
                    self.asm.cset(0, COND_NE);
                }
                return Ok(());
            }
            "__rt_json_tape_unescape" | "__rt_json_query_path_str" if args.len() == 2 => {
                let sym = if callee == "__rt_json_tape_unescape" {
                    "zelo_json_tape_unescape"
                } else {
                    "zelo_json_query_path_str"
                };
                let sp = self.alloc_slots(2);
                let top = self.next_slot;
                self.compile_expr(&args[0].1)?;
                self.asm.str_uoff(0, 31, sp);
                self.compile_expr(&args[1].1)?;
                self.asm.str_uoff(0, 31, sp + 8);
                self.release_slots_if_top(top, 2);
                self.asm.ldr_uoff(9, 31, sp);
                self.asm.ldr_uoff(0, 9, 16);
                self.asm.ldr_uoff(1, 9, 0);
                self.asm.ldr_uoff(2, 31, sp + 8);
                self.asm.bl_extern(sym, ExternDylib::ZeloRuntime);
                return Ok(());
            }
            "__rt_json_tape_key_eq" | "__rt_json_tape_i64" | "__rt_json_tape_f64"
            | "__rt_json_query_path_i64" | "__rt_json_stream_sum_i64"
            | "__rt_json_stream_sum_f64" if args.len() == 3 => {
                let sym = match callee {
                    "__rt_json_tape_key_eq" => "zelo_json_tape_key_eq",
                    "__rt_json_tape_i64" => "zelo_json_tape_i64",
                    "__rt_json_tape_f64" => "zelo_json_tape_f64",
                    "__rt_json_query_path_i64" => "zelo_json_query_path_i64",
                    "__rt_json_stream_sum_i64" => "zelo_json_stream_sum_i64",
                    _ => "zelo_json_stream_sum_f64",
                };
                let sp = self.alloc_slots(3);
                let top = self.next_slot;
                for i in 0..3 {
                    self.compile_expr(&args[i].1)?;
                    if args[i].1.ty.is_float() {
                        self.asm.fmov_x_from_d(0, 0);
                    }
                    self.asm.str_uoff(0, 31, sp + (i as u32) * 8);
                }
                self.release_slots_if_top(top, 3);
                self.asm.ldr_uoff(9, 31, sp);
                self.asm.ldr_uoff(0, 9, 16); // ptr
                self.asm.ldr_uoff(1, 9, 0);  // len
                self.asm.ldr_uoff(2, 31, sp + 8);
                if args[2].1.ty.is_float() {
                    self.asm.ldr_uoff(9, 31, sp + 16);
                    self.asm.fmov_d_from_x(0, 9);
                } else {
                    self.asm.ldr_uoff(3, 31, sp + 16);
                }
                self.asm.bl_extern(sym, ExternDylib::ZeloRuntime);
                if callee == "__rt_json_tape_key_eq" {
                    self.asm.uxtb_x_w(0, 0);
                    self.asm.cmp_imm(0, 0);
                    self.asm.cset(0, COND_NE);
                }
                return Ok(());
            }
            "__rt_json_stream_count_eq_str" | "__rt_json_par_ndjson_filter_sum_i64" if args.len() == 4 => {
                let sym = if callee == "__rt_json_stream_count_eq_str" {
                    "zelo_json_stream_count_eq_str"
                } else {
                    "zelo_json_par_ndjson_filter_sum_i64"
                };
                let sp = self.alloc_slots(4);
                let top = self.next_slot;
                for i in 0..4 {
                    self.compile_expr(&args[i].1)?;
                    self.asm.str_uoff(0, 31, sp + (i as u32) * 8);
                }
                self.release_slots_if_top(top, 4);
                self.asm.ldr_uoff(9, 31, sp);
                self.asm.ldr_uoff(0, 9, 16);
                self.asm.ldr_uoff(1, 9, 0);
                self.asm.ldr_uoff(2, 31, sp + 8);
                self.asm.ldr_uoff(3, 31, sp + 16);
                self.asm.ldr_uoff(4, 31, sp + 24);
                self.asm.bl_extern(sym, ExternDylib::ZeloRuntime);
                return Ok(());
            }
            "__rt_json_stream_filter_sum_i64" | "__rt_json_lazy_obj_get_i64" if args.len() == 5 => {
                let sym = if callee == "__rt_json_lazy_obj_get_i64" {
                    "zelo_json_lazy_obj_get_i64"
                } else {
                    "zelo_json_stream_filter_sum_i64"
                };
                let sp = self.alloc_slots(5);
                let top = self.next_slot;
                for i in 0..5 {
                    self.compile_expr(&args[i].1)?;
                    self.asm.str_uoff(0, 31, sp + (i as u32) * 8);
                }
                self.release_slots_if_top(top, 5);
                self.asm.ldr_uoff(9, 31, sp);
                self.asm.ldr_uoff(0, 9, 16);
                self.asm.ldr_uoff(1, 9, 0);
                self.asm.ldr_uoff(2, 31, sp + 8);
                self.asm.ldr_uoff(3, 31, sp + 16);
                self.asm.ldr_uoff(4, 31, sp + 24);
                self.asm.ldr_uoff(5, 31, sp + 32);
                self.asm.bl_extern(sym, ExternDylib::ZeloRuntime);
                return Ok(());
            }
            "crc32c_bench" | "sha256_bench" | "base64_bench" | "sort_bench" | "map_bench"
            | "heap_bench" | "json_bench" | "churn_bench" | "gpu_matmul_f32"
            | "gpu_matmul_f16" | "gpu_matmul_f16_off" | "gpu_matmul_q8_off" | "gpu_matmul_q4_off"
            | "gpu_matmul_gguf_off"
            | "gpu_matmul_gguf_qkv_off"
            | "gpu_matmul_gguf_gu_off"
            | "gpu_rms_norm_f16"
            | "gpu_residual_rms_norm_f16"
            | "gpu_qkv_rope_cache_f16"
            | "gpu_swiglu_f16"
            | "gpu_embed_one_f16"
            | "gpu_argmax_f32"
            | "gpu_flash_attn_f16kv" | "gpu_flash_attn_f32kv" | "gpu_sync" | "gpu_barrier"
            | "__map_new_generic" | "__map_clear" | "__map_next_slot"
            | "__map_slot_key" | "__map_slot_val" | "__map_insert_generic"
            | "__map_get_or_generic" | "__map_get_opt"
            | "__map_contains_generic" | "__map_remove_generic"
            | "__rt_json_tape_stringify"
            | "gguf_open" | "gguf_close" | "gguf_meta_i64" | "gguf_meta_f64" | "gguf_meta_str"
            | "gguf_has_tensor" | "gguf_tensor_dim" | "gguf_tensor_type" | "gguf_tensor_bytes"
            | "gguf_copy_raw_into" | "gguf_quant_mode" | "gguf_export_bpe_text"
            | "gguf_load_bpe_into" | "gguf_init_raw_arena_u8"
            | "gguf_load_1d_f32_into" | "gguf_load_embed_f16_into"
            | "gguf_load_mat_f16_into" | "gguf_load_mat_q8_into" | "gguf_load_mat_q4_into" => {
                return Err(format!("builtin `{}` requires Metal/generic-map runtime (LLVM backend)", callee));
            }
            _ => {}
        }

        // Scalar/pointer `extern "C" fn` bound directly via GOT!
        if let Some((ef, dylib)) = self.extern_map.get(callee).cloned() {
            let base = self.next_slot;
            let _ = self.alloc_slots(args.len() as u32);
            let top = self.next_slot;
            for (idx, (_, a)) in args.iter().enumerate() {
                let off = 16 + (base + idx as u32) * 8;
                self.compile_expr(a)?;
                if a.ty.is_float() {
                    self.asm.fmov_x_from_d(0, 0);
                }
                self.asm.str_uoff(0, 31, off);
            }
            self.release_slots_if_top(top, args.len() as u32);
            let mut gpr = 0u32;
            let mut fpr = 0u32;
            for (idx, p) in ef.params.iter().enumerate() {
                let off = 16 + (base + idx as u32) * 8;
                if p.ty.is_float() {
                    self.asm.ldr_uoff(9, 31, off);
                    self.asm.fmov_d_from_x(fpr, 9);
                    if p.ty == Ty::F32 {
                        self.asm.fcvt_s_d(fpr, fpr);
                    }
                    fpr += 1;
                } else {
                    self.asm.ldr_uoff(gpr, 31, off);
                    match p.ty {
                        Ty::I32 => self.asm.sxtw_x_w(gpr, gpr),
                        Ty::U32 => self.asm.uxtw_x_w(gpr, gpr),
                        Ty::U8 | Ty::Bool => self.asm.uxtb_x_w(gpr, gpr),
                        _ => {}
                    }
                    gpr += 1;
                }
            }
            self.asm.bl_extern(&ef.c_symbol, dylib);
            match ef.ret_ty {
                Ty::F32 => self.asm.fcvt_d_s(0, 0),
                Ty::I32 => self.asm.sxtw_x_w(0, 0),
                Ty::U32 => self.asm.uxtw_x_w(0, 0),
                Ty::U8 => self.asm.uxtb_x_w(0, 0),
                Ty::Bool => {
                    self.asm.uxtb_x_w(0, 0);
                    self.asm.cmp_imm(0, 0);
                    self.asm.cset(0, COND_NE);
                }
                _ => {}
            }
            return Ok(());
        }

        let sret_ret_off = if is_sret_ty(ret_ty) {
            let n_slots: u32 = match ret_ty {
                Ty::Vec(_) | Ty::Slice(_) => 3,
                Ty::Struct(sname) => self
                    .structs
                    .get(sname)
                    .map(|f| f.len() as u32)
                    .unwrap_or(1)
                    .max(1),
                _ => 0,
            };
            Some(self.alloc_slots(n_slots))
        } else {
            None
        };

        let base = self.next_slot;
        let _ = self.alloc_slots(args.len() as u32);
        let top = self.next_slot;
        for (idx, (mode, a)) in args.iter().enumerate() {
            let off = 16 + (base + idx as u32) * 8;
            if *mode == ParamMode::Mut && (a.ty.is_scalar() || a.ty == Ty::Str) {
                if let HirExprKind::Var(vname) = &a.kind {
                    if let Some(&(voff, _)) = self.locals.get(vname) {
                        if self.mut_scalar_locals.contains(vname) {
                            self.asm.ldr_uoff(0, 31, voff);
                        } else {
                            self.asm.add_imm(0, 31, voff);
                        }
                        self.asm.str_uoff(0, 31, off);
                        continue;
                    }
                }
            }
            self.compile_expr(a)?;
            if a.ty.is_float() {
                self.asm.fmov_x_from_d(0, 0);
            }
            self.asm.str_uoff(0, 31, off);
        }
        self.release_slots_if_top(top, args.len() as u32);

        let mut gpr = 0u32;
        let mut fpr = 0u32;
        for (idx, (mode, a)) in args.iter().enumerate() {
            let off = 16 + (base + idx as u32) * 8;
            if *mode == ParamMode::Mut && (a.ty.is_scalar() || a.ty == Ty::Str) {
                self.asm.ldr_uoff(gpr, 31, off);
                gpr += 1;
            } else if a.ty.is_float() {
                self.asm.ldr_uoff(9, 31, off);
                self.asm.fmov_d_from_x(fpr, 9);
                fpr += 1;
            } else {
                self.asm.ldr_uoff(gpr, 31, off);
                gpr += 1;
            }
        }

        if let Some(roff) = sret_ret_off {
            self.asm.add_imm(8, 31, roff);
        }
        let target = format!("fn__{}", callee);
        self.asm.bl(&target);
        if let Some(roff) = sret_ret_off {
            self.asm.add_imm(0, 31, roff);
        }
        Ok(())
    }
}

fn collect_neon_containers(
    expr: &HirExpr,
    tables: &mut HashSet<String>,
    vecs: &mut HashSet<String>,
) {
    match &expr.kind {
        HirExprKind::TableColIndex { table, .. } => {
            if let HirExprKind::Var(n) = &table.kind {
                tables.insert(n.clone());
            }
        }
        HirExprKind::VecIndex { vec, .. } => {
            if let HirExprKind::Var(n) = &vec.kind {
                vecs.insert(n.clone());
            }
        }
        HirExprKind::Binary { lhs, rhs, .. } => {
            collect_neon_containers(lhs, tables, vecs);
            collect_neon_containers(rhs, tables, vecs);
        }
        HirExprKind::Unary { operand, .. } | HirExprKind::Cast { expr: operand, .. } => {
            collect_neon_containers(operand, tables, vecs);
        }
        HirExprKind::Call { args, .. } => {
            for (_, a) in args {
                collect_neon_containers(a, tables, vecs);
            }
        }
        _ => {}
    }
}
