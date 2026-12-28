use std::collections::HashMap;

use zelo_syntax::ast::{AssignOp, BinOp, ExecSpace, UnaryOp};
use zelo_syntax::hir::*;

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
}

// ARM64 condition codes
pub const COND_EQ: u32 = 0x0;
pub const COND_NE: u32 = 0x1;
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
            neon_loops_emitted: 0,
        }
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

    pub fn fcvtzs_x_d(&mut self, xd: u32, dn: u32) {
        self.emit(0x9e780000 | ((dn & 31) << 5) | (xd & 31));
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
                BranchKind::B => 0x14000000 | ((rel as u32) & 0x03ff_ffff),
                BranchKind::Bl => 0x94000000 | ((rel as u32) & 0x03ff_ffff),
                BranchKind::BCond(cond) => 0x54000000 | (((rel as u32) & 0x7ffff) << 5) | (*cond & 0xf),
                BranchKind::Cbz(rt) => 0xb4000000 | (((rel as u32) & 0x7ffff) << 5) | (*rt & 31),
                BranchKind::Cbnz(rt) => 0xb5000000 | (((rel as u32) & 0x7ffff) << 5) | (*rt & 31),
            };
            self.code[*idx] = inst;
        }

        for (idx, ro_off) in &self.rodata_patches {
            let pc_byte = (*idx * 4) as isize;
            let target_byte = (code_byte_len + *ro_off) as isize;
            let delta = target_byte - pc_byte;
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

/// Compiles a Zelo `HirProgram` directly into native ARM64 + NEON 128-bit SIMD machine code
/// with ZERO LLVM, ZERO `clang`, ZERO `ld`, ZERO `codesign`!
///
/// Natively supports:
/// - Scalars (`i64`, `f64`, `f32`, `bool`), recursion, `become` O(1) tail calls
/// - Monomorphized `struct`s (unboxed stack layouts, struct literals, field reads/writes, pass-by-ptr)
/// - Monomorphized `Vec<T>` (`::new()`, `::with_capacity(n)`, `::zeroed(n)`, `.len()`, `.push(v)`, `v[i]` r/w, pass-by-ptr)
/// - First-class SoA `table` (`::zeroed(n)`, `.len()`, `p.col[i]` r/w) backed by zero-libc `SYS_mmap`
/// - **Auto-NEON 128-bit SIMD vectorization** (`V.2D` & `V.4S`, hardware `FMLA`) on BOTH `table` AND `Vec<T>` loops!
pub fn compile_program_arm64(prog: &HirProgram) -> Result<CompiledArm64, String> {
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

    asm.b("fn__main");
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

    let mut lbl_seq = 0usize;
    for func in &prog.functions {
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
            struct_locals: HashMap::new(),
            next_slot: 0,
            frame_size: 0,
            lbl_seq: &mut lbl_seq,
            loop_stack: Vec::new(),
        };
        cg.compile_fn(func)?;
    }

    asm.finish("fn__main")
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
    struct_locals: HashMap<String, StructLocalLayout>,
    next_slot: u32,
    frame_size: u32,
    lbl_seq: &'a mut usize,
    loop_stack: Vec<(String, String)>,
}

impl<'a> FnCodegen<'a> {
    fn fresh_label(&mut self, prefix: &str) -> String {
        let id = *self.lbl_seq;
        *self.lbl_seq += 1;
        format!("L_{}_{}", prefix, id)
    }

    fn alloc_slots(&mut self, count: u32) -> u32 {
        let off = 16 + self.next_slot * 8;
        self.next_slot += count;
        off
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

    fn count_slots_block(&self, blk: &HirBlock) -> u32 {
        let mut n = 0u32;
        for s in &blk.stmts {
            match s {
                HirStmt::Let { ty: Ty::Table(tname), .. } => {
                    let ncols = self.tables.get(tname).map(|c| c.len() as u32).unwrap_or(0);
                    n += 2 + ncols;
                }
                HirStmt::Let { ty: Ty::Vec(_), .. } => n += 3,
                HirStmt::Let { ty: Ty::Struct(sname), .. } => {
                    let nf = self.structs.get(sname).map(|f| f.len() as u32).unwrap_or(1);
                    n += nf.max(1);
                }
                HirStmt::Let { .. } => n += 1,
                HirStmt::If { then_block, else_block, .. } => {
                    n += self.count_slots_block(then_block);
                    if let Some(e) = else_block {
                        n += self.count_slots_block(e);
                    }
                }
                HirStmt::While { body, .. } => n += self.count_slots_block(body),
                HirStmt::ForRange { body, .. } => n += 3 + self.count_slots_block(body),
                HirStmt::Expr(e) => n += self.count_slots_expr(e),
                _ => {}
            }
            if let HirStmt::Let { value, .. } | HirStmt::Assign { value, .. } = s {
                n += self.count_slots_expr(value);
            }
        }
        if let Some(t) = &blk.tail_expr {
            n += self.count_slots_expr(t);
        }
        n
    }

    fn count_slots_expr(&self, e: &HirExpr) -> u32 {
        match &e.kind {
            HirExprKind::Match { scrutinee, arms } => {
                let mut n = 2 + self.count_slots_expr(scrutinee);
                for arm in arms {
                    if let HirPattern::Variant { bindings, .. } = &arm.pattern {
                        n += bindings.len() as u32;
                    }
                    n += self.count_slots_block(&arm.body);
                }
                n
            }
            HirExprKind::IfExpr { cond, then_block, else_block } => {
                self.count_slots_expr(cond)
                    + self.count_slots_block(then_block)
                    + self.count_slots_block(else_block)
            }
            HirExprKind::StrInterp { parts } => 4 + (parts.len() as u32) * 2,
            HirExprKind::EnumLit { payload, .. } => 2 + payload.len() as u32,
            _ => 0,
        }
    }

    fn compile_fn(&mut self, func: &HirFn) -> Result<(), String> {
        let num_vars = (func.params.len() as u32) + self.count_slots_block(&func.body) + 24;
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

        self.asm.bind_label(format!("fn_tail__{}", func.name));

        let mut gpr_idx = 0u32;
        let mut fpr_idx = 0u32;
        for p in &func.params {
            match &p.ty {
                Ty::Vec(elem_ty) | Ty::Slice(elem_ty) => {
                    let off = self.alloc_slots(1);
                    self.asm.str_uoff(gpr_idx, 31, off);
                    gpr_idx += 1;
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

        self.compile_block(&func.body)?;

        self.asm.bind_label(format!("fn_ret__{}", func.name));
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
                let base_off = self.alloc_slots(2 + col_types.len() as u32);

                self.compile_expr(capacity)?;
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
                let HirExprKind::VecNew { capacity, zeroed, .. } = &value.kind else {
                    return Err("direct ARM64 supports `Vec::new()` / `with_capacity(n)` / `zeroed(n)`".into());
                };
                let base_off = self.alloc_slots(3); // [len, cap, data_ptr]
                match capacity {
                    Some(cap_expr) => self.compile_expr(cap_expr)?,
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

                self.vec_locals.insert(
                    name.clone(),
                    VecLocalLayout {
                        slot_off: base_off,
                        is_ptr: false,
                        elem_ty: (**elem_ty).clone(),
                    },
                );
            }
            HirStmt::Let { name, ty: Ty::Struct(sname), value, .. } => {
                let fields_decl = self
                    .structs
                    .get(sname)
                    .ok_or_else(|| format!("unknown struct `{}`", sname))?
                    .clone();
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
                    _ => return Err("direct ARM64 supports struct literal or copy bindings".into()),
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
                    self.compile_expr(value)?;
                    if l_ty.is_float() || ty.is_float() {
                        if !matches!(op, AssignOp::Assign) {
                            self.asm.ldr_uoff(9, 31, off);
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
                        self.asm.str_uoff(0, 31, off);
                    } else {
                        if !matches!(op, AssignOp::Assign) {
                            self.asm.ldr_uoff(9, 31, off);
                            match op {
                                AssignOp::AddAssign => self.asm.add_reg(0, 9, 0),
                                AssignOp::SubAssign => self.asm.sub_reg(0, 9, 0),
                                AssignOp::MulAssign => self.asm.mul_reg(0, 9, 0),
                                AssignOp::DivAssign => self.asm.sdiv_reg(0, 9, 0),
                                AssignOp::Assign => {}
                            }
                        }
                        self.asm.str_uoff(0, 31, off);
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
                                AssignOp::DivAssign => self.asm.sdiv_reg(0, 9, 0),
                                AssignOp::Assign => {}
                            }
                        }
                        self.asm.str_uoff(0, 11, foff);
                    }
                }
                HirLValue::TableColIndex { table_var, col_idx, elem_ty, index, .. } => {
                    let layout = self
                        .table_locals
                        .get(table_var)
                        .cloned()
                        .ok_or_else(|| format!("unknown table `{}`", table_var))?;
                    self.compile_expr(value)?;
                    let v_spill = self.alloc_slots(1);
                    if elem_ty.is_float() {
                        self.asm.fmov_x_from_d(9, 0);
                        self.asm.str_uoff(9, 31, v_spill);
                    } else {
                        self.asm.str_uoff(0, 31, v_spill);
                    }
                    self.compile_expr(index)?;
                    self.next_slot -= 1;

                    self.load_table_hdr_ptr(12, &layout);
                    self.asm.ldr_uoff(11, 12, 16 + (*col_idx as u32) * 8);
                    self.emit_indexed_store(11, 0, v_spill, elem_ty, *op);
                }
                HirLValue::VecIndex { base, elem_ty, index, .. } => {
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
                    if elem_ty.is_float() {
                        self.asm.fmov_x_from_d(9, 0);
                        self.asm.str_uoff(9, 31, v_spill);
                    } else {
                        self.asm.str_uoff(0, 31, v_spill);
                    }
                    self.compile_expr(index)?;
                    self.next_slot -= 1;

                    self.load_vec_hdr_ptr(12, &layout);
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
                if !matches!(exec, ExecSpace::Seq) {
                    return Err("`par for` / `gpu for` requires multicore/Metal runtime (LLVM backend)".into());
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
                }
                let ret_lbl = format!("fn_ret__{}", self.fn_name);
                self.asm.b(&ret_lbl);
            }
            HirStmt::Become { callee, args, .. } => {
                if callee == self.fn_name {
                    let base = self.next_slot;
                    for (idx, (_, a)) in args.iter().enumerate() {
                        self.compile_expr(a)?;
                        let tmp_off = 16 + (base + idx as u32) * 8;
                        if a.ty.is_float() {
                            self.asm.fmov_x_from_d(0, 0);
                        }
                        self.asm.str_uoff(0, 31, tmp_off);
                    }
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
                    self.compile_call_raw(callee, args)?;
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
        if *elem_ty == Ty::F32 {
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
                        AssignOp::DivAssign => self.asm.sdiv_reg(9, 10, 9),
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
        let mut lane_ty: Option<Ty> = None;
        for stmt in &body.stmts {
            let (elem_ty, idx_expr, value) = match stmt {
                HirStmt::Assign {
                    target: HirLValue::TableColIndex { table_var, elem_ty, index, .. },
                    op: AssignOp::Assign,
                    value,
                    ..
                } if self.table_locals.contains_key(table_var) => (elem_ty, index, value),
                HirStmt::Assign {
                    target: HirLValue::VecIndex { base, elem_ty, index, .. },
                    op: AssignOp::Assign,
                    value,
                    ..
                } => {
                    let HirLValue::Var { name, .. } = base.as_ref() else {
                        return Ok(false);
                    };
                    if !self.vec_locals.contains_key(name) {
                        return Ok(false);
                    }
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
                    self.asm.ldr_uoff(0, 31, off);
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
                let HirExprKind::Var(vname) = &vec.kind else {
                    return Err("vec.len() requires local/param Vec var".into());
                };
                let layout = self
                    .vec_locals
                    .get(vname)
                    .cloned()
                    .ok_or_else(|| format!("unknown Vec `{}`", vname))?;
                self.load_vec_hdr_ptr(11, &layout);
                self.asm.ldr_uoff(0, 11, 0);
            }
            HirExprKind::VecIndex { vec, index } => {
                let HirExprKind::Var(vname) = &vec.kind else {
                    return Err("vec[i] requires local/param Vec var".into());
                };
                let layout = self
                    .vec_locals
                    .get(vname)
                    .cloned()
                    .ok_or_else(|| format!("unknown Vec `{}`", vname))?;
                self.compile_expr(index)?; // x0 = idx
                self.load_vec_hdr_ptr(12, &layout);
                self.asm.ldr_uoff(11, 12, 16); // data_ptr
                if layout.elem_ty == Ty::F32 {
                    self.asm.add_reg_lsl(11, 11, 0, 2);
                    self.asm.ldr_s_uoff(0, 11, 0);
                    self.asm.fcvt_d_from_s(0, 0);
                } else {
                    self.asm.ldr_indexed_8(0, 11, 0);
                    if layout.elem_ty.is_float() {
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
                self.asm.ldr_uoff(11, 12, 16 + (*col_idx as u32) * 8);
                if elem_ty == Ty::F32 {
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
                self.compile_expr(inner)?;
                if inner.ty.is_int() && to.is_float() {
                    self.asm.scvtf_d_x(0, 0);
                } else if inner.ty.is_float() && to.is_int() {
                    self.asm.fcvtzs_x_d(0, 0);
                }
            }
            HirExprKind::Binary { op, lhs, rhs } => {
                // First-class string concatenation (`+`) and equality (`==`, `!=`)!
                if lhs.ty == Ty::Str && rhs.ty == Ty::Str {
                    self.compile_expr(lhs)?;
                    let spill_off = self.alloc_slots(1);
                    self.asm.str_uoff(0, 31, spill_off);
                    self.compile_expr(rhs)?;
                    self.next_slot -= 1;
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
                let spill_off = 16 + self.next_slot * 8;
                self.next_slot += 1;
                if lhs.ty.is_float() {
                    self.asm.fmov_x_from_d(9, 0);
                    self.asm.str_uoff(9, 31, spill_off);
                } else {
                    self.asm.str_uoff(0, 31, spill_off);
                }
                self.compile_expr(rhs)?;
                self.next_slot -= 1;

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
                    self.asm.mov_reg(1, 0);
                    self.asm.ldr_uoff(0, 31, spill_off);
                    match op {
                        BinOp::Add => self.asm.add_reg(0, 0, 1),
                        BinOp::Sub => self.asm.sub_reg(0, 0, 1),
                        BinOp::Mul => self.asm.mul_reg(0, 0, 1),
                        BinOp::Div => self.asm.sdiv_reg(0, 0, 1),
                        BinOp::Rem => {
                            self.asm.sdiv_reg(2, 0, 1);
                            self.asm.msub_reg(0, 2, 1, 0);
                        }
                        BinOp::BitAnd => self.asm.and_reg(0, 0, 1),
                        BinOp::BitOr => self.asm.orr_reg(0, 0, 1),
                        BinOp::BitXor => self.asm.eor_reg(0, 0, 1),
                        BinOp::Shl => self.asm.lslv_reg(0, 0, 1),
                        BinOp::Shr => self.asm.asrv_reg(0, 0, 1),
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
                    }
                }
            }
            HirExprKind::EnumLit { enum_name, tag, payload } => {
                let max_p = self.enums.get(enum_name).copied().unwrap_or(payload.len());
                let total_bytes = ((1 + max_p.max(1)) * 8) as i64;
                self.asm.mov_imm64(0, total_bytes);
                self.asm.bl("__zelo_mmap_zero"); // x0 = ptr
                let ptr_spill = self.alloc_slots(1);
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
                self.next_slot -= 1;
            }
            HirExprKind::Match { scrutinee, arms } => {
                self.compile_expr(scrutinee)?;
                let scrut_spill = self.alloc_slots(1);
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
                self.next_slot -= 1;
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
                self.asm.str_uoff(0, 31, lo_off);
                self.compile_expr(end)?;
                self.asm.mov_reg(2, 0);
                self.asm.ldr_uoff(1, 31, lo_off);
                self.asm.ldr_uoff(0, 31, s_off);
                self.next_slot -= 2;
                self.asm.bl("__zelo_str_slice");
            }
            HirExprKind::StrInterp { parts } => {
                let acc_off = self.alloc_slots(1);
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
                self.next_slot -= 1;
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
                self.compile_call_raw(callee, args)?;
            }
            HirExprKind::ParReduce { .. }
            | HirExprKind::VecNew { .. }
            | HirExprKind::TableNew { .. }
            | HirExprKind::TablePush { .. }
            | HirExprKind::StructLit { .. }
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
    ) -> Result<(), String> {
        match callee {
            "println_i64" | "println" if args.len() == 1 && args[0].1.ty.is_int() => {
                self.compile_expr(&args[0].1)?;
                self.asm.bl("__zelo_print_i64");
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
                self.asm.str_uoff(0, 31, sp);
                self.compile_expr(&args[1].1)?;
                self.next_slot -= 1;
                self.asm.mov_reg(1, 0);
                self.asm.ldr_uoff(0, 31, sp);
                self.asm.bl("__zelo_streq");
                return Ok(());
            }
            "sqrt" | "sqrt_f32" if args.len() == 1 => {
                self.compile_expr(&args[0].1)?;
                self.asm.fsqrt_d(0, 0);
                return Ok(());
            }
            "fma" | "fma_f32" if args.len() == 3 => {
                let base = self.next_slot;
                self.next_slot += 3;
                for (i, (_, a)) in args.iter().enumerate() {
                    self.compile_expr(a)?;
                    self.asm.fmov_x_from_d(9, 0);
                    self.asm.str_uoff(9, 31, 16 + (base + i as u32) * 8);
                }
                self.next_slot -= 3;
                self.asm.ldr_uoff(9, 31, 16 + base * 8);
                self.asm.fmov_d_from_x(0, 9);
                self.asm.ldr_uoff(9, 31, 16 + (base + 1) * 8);
                self.asm.fmov_d_from_x(1, 9);
                self.asm.ldr_uoff(9, 31, 16 + (base + 2) * 8);
                self.asm.fmov_d_from_x(2, 9);
                self.asm.fmadd_d(0, 0, 1, 2);
                return Ok(());
            }
            "splitmix64" if args.len() == 1 => {
                self.compile_expr(&args[0].1)?;
                self.asm.bl("splitmix64");
                return Ok(());
            }
            "crc32c_bench" | "sha256_bench" | "base64_bench" | "sort_bench" | "map_bench"
            | "heap_bench" | "json_bench" | "churn_bench" | "clock_ns" | "arg_count"
            | "arg_i64" | "println_f64" | "print_f64" | "sin" | "cos" | "exp" | "exp_f32"
            | "json_validate" | "json_count_keys" | "gpu_matmul_f32" | "gpu_matmul_f16"
            | "gpu_sync" | "gpu_barrier" => {
                return Err(format!("builtin `{}` requires C/SIMD/Metal runtime (LLVM backend)", callee));
            }
            _ => {}
        }

        let base = self.next_slot;
        self.next_slot += args.len() as u32;
        for (idx, (_, a)) in args.iter().enumerate() {
            self.compile_expr(a)?;
            let off = 16 + (base + idx as u32) * 8;
            if a.ty.is_float() {
                self.asm.fmov_x_from_d(0, 0);
            }
            self.asm.str_uoff(0, 31, off);
        }
        self.next_slot -= args.len() as u32;

        let mut gpr = 0u32;
        let mut fpr = 0u32;
        for (idx, (_, a)) in args.iter().enumerate() {
            let off = 16 + (base + idx as u32) * 8;
            if a.ty.is_float() {
                self.asm.ldr_uoff(9, 31, off);
                self.asm.fmov_d_from_x(fpr, 9);
                fpr += 1;
            } else {
                self.asm.ldr_uoff(gpr, 31, off);
                gpr += 1;
            }
        }

        let target = format!("fn__{}", callee);
        self.asm.bl(&target);
        Ok(())
    }
}
