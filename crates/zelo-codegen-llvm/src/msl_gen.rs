use std::collections::{BTreeSet, HashMap};
use std::fmt::Write;

use zelo_syntax::ast::{AssignOp, BinOp, ReduceOp, UnaryOp};
use zelo_syntax::hir::*;

/// Generates Apple Metal Shading Language (MSL) compute kernels directly from Zelo HIR
/// for `gpu for` and `gpu reduce`, with zero-copy Unified Memory `table` column bindings,
/// inline helper functions (`@specialize` residuals), and hardware `simd_sum` + threadgroup reduction.
pub struct MslKernelOutput {
    pub kernel_name: String,
    pub msl_source: String,
    pub ptr_bindings: Vec<GpuPtrBinding>,
    pub scalar_bindings: Vec<(String, Ty)>,
    pub uses_shared: bool,
}

#[derive(Debug, Clone)]
pub enum GpuPtrBinding {
    TableCol {
        table_var: String,
        table_name: String,
        col_idx: usize,
        elem_ty: Ty,
        param_name: String,
    },
    VecBuf {
        vec_var: String,
        elem_ty: Ty,
        param_name: String,
    },
}

pub fn emit_msl_gpu_for(
    kernel_id: usize,
    loop_var: &str,
    body: &HirBlock,
    ptr_bindings: Vec<GpuPtrBinding>,
    scalar_bindings: Vec<(String, Ty)>,
    fn_map: &HashMap<String, &HirFn>,
) -> MslKernelOutput {
    let kernel_name = format!("zl_gpu_for_{}", kernel_id);
    let mut out = String::with_capacity(2048);
    out.push_str("#include <metal_stdlib>\nusing namespace metal;\n\n");
    emit_msl_builtins(&mut out);

    // Emit any called pure helper functions (e.g. `@specialize` residual functions!) as inline MSL helpers
    let mut called = BTreeSet::new();
    collect_called_fns_block(body, &mut called);
    for fname in &called {
        if let Some(&fdecl) = fn_map.get(fname) {
            emit_msl_helper_fn(&mut out, fdecl);
        }
    }

    let mut params = vec!["constant long *zl_range [[buffer(0)]]".to_string()];
    for (idx, pb) in ptr_bindings.iter().enumerate() {
        let (ety, pname) = match pb {
            GpuPtrBinding::TableCol { elem_ty, param_name, .. }
            | GpuPtrBinding::VecBuf { elem_ty, param_name, .. } => (elem_ty, param_name),
        };
        params.push(format!(
            "device {} *{} [[buffer({})]]",
            msl_ty(ety),
            pname,
            1 + idx
        ));
    }
    if !scalar_bindings.is_empty() {
        params.push(format!(
            "constant ulong *zl_scalars [[buffer({})]]",
            1 + ptr_bindings.len()
        ));
    }
    params.push("uint zl_gid [[thread_position_in_grid]]".to_string());

    let _ = writeln!(out, "kernel void {}({}) {{", kernel_name, params.join(", "));
    let _ = writeln!(out, "  long {} = zl_range[0] + (long)zl_gid;", loop_var);
    let _ = writeln!(out, "  if ({} >= zl_range[1]) return;", loop_var);
    for (idx, (sname, sty)) in scalar_bindings.iter().enumerate() {
        emit_unpack_scalar(&mut out, sname, sty, idx);
    }

    let ctx = MslCtx::new(&ptr_bindings);
    ctx.emit_block(&mut out, body, 2, false);
    out.push_str("}\n");

    MslKernelOutput {
        kernel_name,
        msl_source: out,
        ptr_bindings,
        scalar_bindings,
        uses_shared: false,
    }
}

pub fn emit_msl_gpu_for_2d(
    kernel_id: usize,
    row_var: &str,
    col_var: &str,
    body: &HirBlock,
    ptr_bindings: Vec<GpuPtrBinding>,
    scalar_bindings: Vec<(String, Ty)>,
    fn_map: &HashMap<String, &HirFn>,
) -> MslKernelOutput {
    let kernel_name = format!("zl_gpu_for2d_{}", kernel_id);
    let uses_shared = block_uses_shared_or_barrier(body);
    let mut out = String::with_capacity(2048);
    out.push_str("#include <metal_stdlib>\nusing namespace metal;\n\n");
    emit_msl_builtins(&mut out);

    let mut called = BTreeSet::new();
    collect_called_fns_block(body, &mut called);
    for fname in &called {
        if let Some(&fdecl) = fn_map.get(fname) {
            emit_msl_helper_fn(&mut out, fdecl);
        }
    }

    let mut params = vec!["constant long *zl_bounds [[buffer(0)]]".to_string()];
    for (idx, pb) in ptr_bindings.iter().enumerate() {
        let (ety, pname) = match pb {
            GpuPtrBinding::TableCol { elem_ty, param_name, .. }
            | GpuPtrBinding::VecBuf { elem_ty, param_name, .. } => (elem_ty, param_name),
        };
        params.push(format!(
            "device {} *{} [[buffer({})]]",
            msl_ty(ety),
            pname,
            1 + idx
        ));
    }
    if !scalar_bindings.is_empty() {
        params.push(format!(
            "constant ulong *zl_scalars [[buffer({})]]",
            1 + ptr_bindings.len()
        ));
    }
    params.push("uint2 zl_gid [[thread_position_in_grid]]".to_string());
    if uses_shared {
        params.push("uint2 zl_ltid [[thread_position_in_threadgroup]]".to_string());
        params.push("uint2 zl_tgid [[threadgroup_position_in_grid]]".to_string());
    }

    let _ = writeln!(out, "kernel void {}({}) {{", kernel_name, params.join(", "));
    let _ = writeln!(out, "  long {} = zl_bounds[0] + (long)zl_gid.y;", row_var);
    let _ = writeln!(out, "  long {} = zl_bounds[2] + (long)zl_gid.x;", col_var);
    // When using shared tiles / threadgroup barriers, never early-return before barriers!
    if !uses_shared {
        let _ = writeln!(out, "  if ({} >= zl_bounds[1] || {} >= zl_bounds[3]) return;", row_var, col_var);
    }
    for (idx, (sname, sty)) in scalar_bindings.iter().enumerate() {
        emit_unpack_scalar(&mut out, sname, sty, idx);
    }

    let ctx = MslCtx::new(&ptr_bindings);
    ctx.emit_block(&mut out, body, 2, false);
    out.push_str("}\n");

    MslKernelOutput {
        kernel_name,
        msl_source: out,
        ptr_bindings,
        scalar_bindings,
        uses_shared,
    }
}

pub fn emit_msl_gpu_reduce(
    kernel_id: usize,
    op: ReduceOp,
    ret_ty: &Ty,
    loop_var: &str,
    body: &HirBlock,
    ptr_bindings: Vec<GpuPtrBinding>,
    scalar_bindings: Vec<(String, Ty)>,
    fn_map: &HashMap<String, &HirFn>,
) -> MslKernelOutput {
    let kernel_name = format!("zl_gpu_red_{}", kernel_id);
    let is_fp = ret_ty.is_float();
    let acc_ty = if is_fp { "float" } else { "long" };

    let mut out = String::with_capacity(2048);
    out.push_str("#include <metal_stdlib>\nusing namespace metal;\n\n");
    emit_msl_builtins(&mut out);

    let mut called = BTreeSet::new();
    collect_called_fns_block(body, &mut called);
    for fname in &called {
        if let Some(&fdecl) = fn_map.get(fname) {
            emit_msl_helper_fn(&mut out, fdecl);
        }
    }

    let mut params = vec![
        "constant long *zl_range [[buffer(0)]]".to_string(),
        format!("device {} *zl_out [[buffer(1)]]", acc_ty),
    ];
    for (idx, pb) in ptr_bindings.iter().enumerate() {
        let (ety, pname) = match pb {
            GpuPtrBinding::TableCol { elem_ty, param_name, .. }
            | GpuPtrBinding::VecBuf { elem_ty, param_name, .. } => (elem_ty, param_name),
        };
        params.push(format!(
            "device {} *{} [[buffer({})]]",
            msl_ty(ety),
            pname,
            2 + idx
        ));
    }
    if !scalar_bindings.is_empty() {
        params.push(format!(
            "constant ulong *zl_scalars [[buffer({})]]",
            2 + ptr_bindings.len()
        ));
    }
    params.push("uint zl_gid [[thread_position_in_grid]]".to_string());
    params.push("uint zl_tid [[thread_position_in_threadgroup]]".to_string());
    params.push("uint zl_tgid [[threadgroup_position_in_grid]]".to_string());
    params.push("uint zl_grid [[threads_per_grid]]".to_string());

    let neutral = match (is_fp, op) {
        (true, ReduceOp::Add) => "0.0f",
        (true, ReduceOp::Mul) => "1.0f",
        (true, ReduceOp::Min) => "INFINITY",
        (true, ReduceOp::Max) => "-INFINITY",
        (true, ReduceOp::BitXor) => "0.0f",
        (false, ReduceOp::Add | ReduceOp::BitXor) => "0L",
        (false, ReduceOp::Mul) => "1L",
        (false, ReduceOp::Min) => "9223372036854775807L",
        (false, ReduceOp::Max) => "(-9223372036854775807L - 1L)",
    };

    let _ = writeln!(out, "kernel void {}({}) {{", kernel_name, params.join(", "));
    for (idx, (sname, sty)) in scalar_bindings.iter().enumerate() {
        emit_unpack_scalar(&mut out, sname, sty, idx);
    }
    let _ = writeln!(out, "  long zl_start = zl_range[0];");
    let _ = writeln!(out, "  long zl_end = zl_range[1];");
    let _ = writeln!(out, "  {} zl_acc = {};", acc_ty, neutral);
    let _ = writeln!(
        out,
        "  for (long {} = zl_start + (long)zl_gid; {} < zl_end; {} += (long)zl_grid) {{",
        loop_var, loop_var, loop_var
    );

    let ctx = MslCtx::new(&ptr_bindings);
    for stmt in &body.stmts {
        ctx.emit_stmt(&mut out, stmt, 4);
    }
    if let Some(tail) = &body.tail_expr {
        let item = ctx.emit_expr(tail);
        let combine_stmt = match (is_fp, op) {
            (_, ReduceOp::Add) => format!("zl_acc += ({})({});", acc_ty, item),
            (_, ReduceOp::Mul) => format!("zl_acc *= ({})({});", acc_ty, item),
            (true, ReduceOp::Min) => format!("zl_acc = fmin(zl_acc, (float)({}));", item),
            (true, ReduceOp::Max) => format!("zl_acc = fmax(zl_acc, (float)({}));", item),
            (false, ReduceOp::Min) => format!("{{ long _v = (long)({}); if (_v < zl_acc) zl_acc = _v; }}", item),
            (false, ReduceOp::Max) => format!("{{ long _v = (long)({}); if (_v > zl_acc) zl_acc = _v; }}", item),
            (_, ReduceOp::BitXor) => format!("zl_acc ^= (long)({});", item),
        };
        let _ = writeln!(out, "    {}", combine_stmt);
    }
    out.push_str("  }\n");

    // Fast 256-thread shared-memory tree reduction inside each threadgroup!
    let _ = writeln!(out, "  threadgroup {} zl_sh[256];", acc_ty);
    out.push_str("  zl_sh[zl_tid] = zl_acc;\n");
    out.push_str("  threadgroup_barrier(mem_flags::mem_threadgroup);\n");
    out.push_str("  for (uint s = 128; s > 0; s >>= 1) {\n");
    out.push_str("    if (zl_tid < s) {\n");
    let tree_op = match (is_fp, op) {
        (_, ReduceOp::Add) => "zl_sh[zl_tid] += zl_sh[zl_tid + s];",
        (_, ReduceOp::Mul) => "zl_sh[zl_tid] *= zl_sh[zl_tid + s];",
        (true, ReduceOp::Min) => "zl_sh[zl_tid] = fmin(zl_sh[zl_tid], zl_sh[zl_tid + s]);",
        (true, ReduceOp::Max) => "zl_sh[zl_tid] = fmax(zl_sh[zl_tid], zl_sh[zl_tid + s]);",
        (false, ReduceOp::Min) => "if (zl_sh[zl_tid + s] < zl_sh[zl_tid]) zl_sh[zl_tid] = zl_sh[zl_tid + s];",
        (false, ReduceOp::Max) => "if (zl_sh[zl_tid + s] > zl_sh[zl_tid]) zl_sh[zl_tid] = zl_sh[zl_tid + s];",
        (_, ReduceOp::BitXor) => "zl_sh[zl_tid] ^= zl_sh[zl_tid + s];",
    };
    let _ = writeln!(out, "      {}", tree_op);
    out.push_str("    }\n");
    out.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
    out.push_str("  }\n");
    out.push_str("  if (zl_tid == 0) zl_out[zl_tgid] = zl_sh[0];\n");
    out.push_str("}\n");

    MslKernelOutput {
        kernel_name,
        msl_source: out,
        ptr_bindings,
        scalar_bindings,
        uses_shared: false,
    }
}

fn block_uses_shared_or_barrier(blk: &HirBlock) -> bool {
    for s in &blk.stmts {
        match s {
            HirStmt::SharedTile { .. } => return true,
            HirStmt::If { then_block, else_block, .. } => {
                if block_uses_shared_or_barrier(then_block)
                    || else_block.as_ref().is_some_and(block_uses_shared_or_barrier)
                {
                    return true;
                }
            }
            HirStmt::While { body, .. } | HirStmt::ForRange { body, .. } => {
                if block_uses_shared_or_barrier(body) {
                    return true;
                }
            }
            HirStmt::Let { value, .. } | HirStmt::Assign { value, .. } | HirStmt::Expr(value) => {
                if expr_uses_gpu_tg_intrinsic(value) {
                    return true;
                }
            }
            _ => {}
        }
    }
    blk.tail_expr.as_ref().is_some_and(|e| expr_uses_gpu_tg_intrinsic(e))
}

fn expr_uses_gpu_tg_intrinsic(e: &HirExpr) -> bool {
    match &e.kind {
        HirExprKind::SharedIndex { .. } => true,
        HirExprKind::Call { callee, args } => {
            matches!(
                callee.as_str(),
                "gpu_barrier" | "gpu_local_r" | "gpu_local_c" | "gpu_group_r" | "gpu_group_c"
            ) || args.iter().any(|(_, a)| expr_uses_gpu_tg_intrinsic(a))
        }
        HirExprKind::Binary { lhs, rhs, .. } => {
            expr_uses_gpu_tg_intrinsic(lhs) || expr_uses_gpu_tg_intrinsic(rhs)
        }
        HirExprKind::Unary { operand, .. } | HirExprKind::Cast { expr: operand, .. } => {
            expr_uses_gpu_tg_intrinsic(operand)
        }
        _ => false,
    }
}

fn emit_msl_builtins(out: &mut String) {
    out.push_str(
        r#"[[maybe_unused]] static inline long zl_splitmix64(long x) {
  ulong z = (ulong)x + 0x9e3779b97f4a7c15UL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9UL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebUL;
  z = z ^ (z >> 31);
  return (long)z;
}
// --- ZELO_MSL_BODY ---
"#,
    );
}

fn emit_unpack_scalar(out: &mut String, name: &str, ty: &Ty, idx: usize) {
    match ty {
        Ty::F32 => {
            let _ = writeln!(out, "  float {} = as_type<float>((uint)zl_scalars[{}]);", name, idx);
        }
        Ty::F64 => {
            // CPU packs float32 conversion into the lower 32 bits for Metal FP kernels!
            let _ = writeln!(out, "  float {} = as_type<float>((uint)zl_scalars[{}]);", name, idx);
        }
        Ty::Bool => {
            let _ = writeln!(out, "  bool {} = zl_scalars[{}] != 0;", name, idx);
        }
        Ty::I32 | Ty::U32 => {
            let _ = writeln!(out, "  int {} = (int)zl_scalars[{}];", name, idx);
        }
        _ => {
            let _ = writeln!(out, "  long {} = (long)zl_scalars[{}];", name, idx);
        }
    }
}

fn emit_msl_helper_fn(out: &mut String, f: &HirFn) {
    let params: Vec<String> = f
        .params
        .iter()
        .map(|p| format!("{} {}", msl_ty(&p.ty), p.name))
        .collect();
    let _ = writeln!(
        out,
        "static inline {} zl_fn_{}({}) {{",
        msl_ty(&f.ret_ty),
        f.name,
        params.join(", ")
    );
    let ctx = MslCtx::new(&[]);
    ctx.emit_block(out, &f.body, 2, f.ret_ty != Ty::Void);
    out.push_str("}\n\n");
}

struct MslCtx {
    table_cols: HashMap<(String, usize), String>,
    vecs: HashMap<String, String>,
}

impl MslCtx {
    fn new(bindings: &[GpuPtrBinding]) -> Self {
        let mut table_cols = HashMap::new();
        let mut vecs = HashMap::new();
        for b in bindings {
            match b {
                GpuPtrBinding::TableCol { table_var, col_idx, param_name, .. } => {
                    table_cols.insert((table_var.clone(), *col_idx), param_name.clone());
                }
                GpuPtrBinding::VecBuf { vec_var, param_name, .. } => {
                    vecs.insert(vec_var.clone(), param_name.clone());
                }
            }
        }
        Self { table_cols, vecs }
    }

    fn emit_block(&self, out: &mut String, blk: &HirBlock, indent: usize, return_tail: bool) {
        let pad = " ".repeat(indent);
        for s in &blk.stmts {
            self.emit_stmt(out, s, indent);
        }
        if let Some(t) = &blk.tail_expr {
            let e = self.emit_expr(t);
            if return_tail {
                let _ = writeln!(out, "{}return {};", pad, e);
            } else {
                let _ = writeln!(out, "{}(void)({});", pad, e);
            }
        }
    }

    fn emit_stmt(&self, out: &mut String, stmt: &HirStmt, indent: usize) {
        let pad = " ".repeat(indent);
        match stmt {
            HirStmt::Let { name, ty, value, .. } => {
                let _ = writeln!(out, "{}{} {} = {};", pad, msl_ty(ty), name, self.emit_expr(value));
            }
            HirStmt::SharedTile { name, elem_ty, rows, cols, .. } => match cols {
                Some(c) => {
                    let _ = writeln!(out, "{}threadgroup {} {}[{}][{}];", pad, msl_ty(elem_ty), name, rows, c);
                }
                None => {
                    let _ = writeln!(out, "{}threadgroup {} {}[{}];", pad, msl_ty(elem_ty), name, rows);
                }
            },
            HirStmt::Assign { target, op, value, .. } => {
                let lhs = self.emit_lvalue(target);
                let rhs = self.emit_expr(value);
                let op_s = match op {
                    AssignOp::Assign => "=",
                    AssignOp::AddAssign => "+=",
                    AssignOp::SubAssign => "-=",
                    AssignOp::MulAssign => "*=",
                    AssignOp::DivAssign => "/=",
                };
                let _ = writeln!(out, "{}{} {} {};", pad, lhs, op_s, rhs);
            }
            HirStmt::If { cond, then_block, else_block, .. } => {
                let _ = writeln!(out, "{}if (bool({})) {{", pad, self.emit_expr(cond));
                self.emit_block(out, then_block, indent + 2, false);
                if let Some(eb) = else_block {
                    let _ = writeln!(out, "{}}} else {{", pad);
                    self.emit_block(out, eb, indent + 2, false);
                }
                let _ = writeln!(out, "{}}}", pad);
            }
            HirStmt::While { cond, body, .. } => {
                let _ = writeln!(out, "{}while ({}) {{", pad, self.emit_expr(cond));
                self.emit_block(out, body, indent + 2, false);
                let _ = writeln!(out, "{}}}", pad);
            }
            HirStmt::ForRange { var, start, end, inclusive, body, .. } => {
                let cmp = if *inclusive { "<=" } else { "<" };
                let _ = writeln!(
                    out,
                    "{}for (long {} = {}; {} {} {}; {}++) {{",
                    pad,
                    var,
                    self.emit_expr(start),
                    var,
                    cmp,
                    self.emit_expr(end),
                    var
                );
                self.emit_block(out, body, indent + 2, false);
                let _ = writeln!(out, "{}}}", pad);
            }
            HirStmt::Return { value, .. } => {
                if let Some(v) = value {
                    let _ = writeln!(out, "{}return {};", pad, self.emit_expr(v));
                } else {
                    let _ = writeln!(out, "{}return;", pad);
                }
            }
            HirStmt::Break(_) => {
                let _ = writeln!(out, "{}break;", pad);
            }
            HirStmt::Continue(_) => {
                let _ = writeln!(out, "{}continue;", pad);
            }
            HirStmt::Expr(e) => {
                let _ = writeln!(out, "{}{};", pad, self.emit_expr(e));
            }
            _ => {}
        }
    }

    fn emit_lvalue(&self, lv: &HirLValue) -> String {
        match lv {
            HirLValue::Var { name, .. } => name.clone(),
            HirLValue::TableColIndex { table_var, col_idx, index, .. } => {
                let p = self
                    .table_cols
                    .get(&(table_var.clone(), *col_idx))
                    .cloned()
                    .unwrap_or_else(|| format!("col_{}", col_idx));
                format!("{}[{}]", p, self.emit_expr(index))
            }
            HirLValue::VecIndex { base, index, .. } => {
                if let HirLValue::Var { name, .. } = base.as_ref() {
                    let p = self.vecs.get(name).cloned().unwrap_or_else(|| name.clone());
                    format!("{}[{}]", p, self.emit_expr(index))
                } else {
                    "0".into()
                }
            }
            HirLValue::SharedIndex { name, row, col, .. } => match col {
                Some(c) => format!("{}[{}][{}]", name, self.emit_expr(row), self.emit_expr(c)),
                None => format!("{}[{}]", name, self.emit_expr(row)),
            },
            HirLValue::Field { base, field, .. } => format!("{}.{}", self.emit_lvalue(base), field),
        }
    }

    fn emit_expr(&self, expr: &HirExpr) -> String {
        match &expr.kind {
            HirExprKind::IntLit(v) => format!("{}L", v),
            HirExprKind::FloatLit(v) => format!("({:.9e}f)", *v as f32),
            HirExprKind::BoolLit(b) => if *b { "true" } else { "false" }.to_string(),
            HirExprKind::Var(n) => n.clone(),
            HirExprKind::Unary { op, operand } => {
                let o = self.emit_expr(operand);
                match op {
                    UnaryOp::Neg => format!("(-({}))", o),
                    UnaryOp::Not => format!("(!({}))", o),
                    UnaryOp::BitNot => format!("(~({}))", o),
                }
            }
            HirExprKind::Cast { expr: inner, to } => {
                format!("(({})({}))", msl_ty(to), self.emit_expr(inner))
            }
            HirExprKind::Binary { op, lhs, rhs } => {
                let l = self.emit_expr(lhs);
                let r = self.emit_expr(rhs);
                let os = match op {
                    BinOp::Add => "+",
                    BinOp::Sub => "-",
                    BinOp::Mul => "*",
                    BinOp::Div => "/",
                    BinOp::Rem => "%",
                    BinOp::BitAnd => "&",
                    BinOp::BitOr => "|",
                    BinOp::BitXor => "^",
                    BinOp::Shl => "<<",
                    BinOp::Shr => ">>",
                    BinOp::Eq => "==",
                    BinOp::Ne => "!=",
                    BinOp::Lt => "<",
                    BinOp::Le => "<=",
                    BinOp::Gt => ">",
                    BinOp::Ge => ">=",
                    BinOp::And => "&&",
                    BinOp::Or => "||",
                };
                format!("(({}) {} ({}))", l, os, r)
            }
            HirExprKind::TableColIndex { table, col_idx, index, .. } => {
                if let HirExprKind::Var(tvar) = &table.kind {
                    let p = self
                        .table_cols
                        .get(&(tvar.clone(), *col_idx))
                        .cloned()
                        .unwrap_or_else(|| format!("col_{}", col_idx));
                    format!("{}[{}]", p, self.emit_expr(index))
                } else {
                    "0".into()
                }
            }
            HirExprKind::VecIndex { vec, index } => {
                if let HirExprKind::Var(vvar) = &vec.kind {
                    let p = self.vecs.get(vvar).cloned().unwrap_or_else(|| vvar.clone());
                    format!("{}[{}]", p, self.emit_expr(index))
                } else {
                    "0".into()
                }
            }
            HirExprKind::SharedIndex { name, row, col } => match col {
                Some(c) => format!("{}[{}][{}]", name, self.emit_expr(row), self.emit_expr(c)),
                None => format!("{}[{}]", name, self.emit_expr(row)),
            },
            HirExprKind::IfExpr { cond, then_block, else_block } => {
                let c = self.emit_expr(cond);
                let t = then_block
                    .tail_expr
                    .as_ref()
                    .map(|e| self.emit_expr(e))
                    .unwrap_or_else(|| "0".into());
                let e = else_block
                    .tail_expr
                    .as_ref()
                    .map(|e| self.emit_expr(e))
                    .unwrap_or_else(|| "0".into());
                format!("(({}) ? ({}) : ({}))", c, t, e)
            }
            HirExprKind::Call { callee, args } => {
                let a: Vec<String> = args.iter().map(|(_, e)| self.emit_expr(e)).collect();
                match callee.as_str() {
                    "gpu_barrier" => "threadgroup_barrier(mem_flags::mem_threadgroup)".to_string(),
                    "gpu_local_r" => "((long)zl_ltid.y)".to_string(),
                    "gpu_local_c" => "((long)zl_ltid.x)".to_string(),
                    "gpu_group_r" => "((long)zl_tgid.y)".to_string(),
                    "gpu_group_c" => "((long)zl_tgid.x)".to_string(),
                    "splitmix64" => format!("zl_splitmix64({})", a.join(", ")),
                    "fma" | "fma_f32" => format!("fma({})", a.join(", ")),
                    "sqrt" | "sqrt_f32" => format!("sqrt({})", a.join(", ")),
                    "abs_f64" => format!("fabs({})", a.join(", ")),
                    "sin" => format!("sin({})", a.join(", ")),
                    "cos" => format!("cos({})", a.join(", ")),
                    "exp" | "exp_f32" => format!("exp({})", a.join(", ")),
                    "ln_f32" => format!("log({})", a.join(", ")),
                    "min_f64" => format!("fmin({})", a.join(", ")),
                    "max_f64" => format!("fmax({})", a.join(", ")),
                    other => format!("zl_fn_{}({})", other, a.join(", ")),
                }
            }
            _ => "0".into(),
        }
    }
}

fn msl_ty(ty: &Ty) -> &'static str {
    match ty {
        Ty::F16 => "half",
        Ty::F32 | Ty::F64 => "float",
        Ty::I32 | Ty::U32 => "int",
        Ty::U8 => "uchar",
        Ty::Bool => "bool",
        Ty::Void => "void",
        _ => "long",
    }
}

fn collect_called_fns_block(blk: &HirBlock, out: &mut BTreeSet<String>) {
    for s in &blk.stmts {
        match s {
            HirStmt::Let { value, .. } | HirStmt::Expr(value) | HirStmt::Assert { cond: value, .. } => {
                collect_called_fns_expr(value, out);
            }
            HirStmt::Assign { value, .. } => collect_called_fns_expr(value, out),
            HirStmt::If { cond, then_block, else_block, .. } => {
                collect_called_fns_expr(cond, out);
                collect_called_fns_block(then_block, out);
                if let Some(eb) = else_block {
                    collect_called_fns_block(eb, out);
                }
            }
            HirStmt::While { cond, body, .. } => {
                collect_called_fns_expr(cond, out);
                collect_called_fns_block(body, out);
            }
            HirStmt::ForRange { start, end, body, .. } => {
                collect_called_fns_expr(start, out);
                collect_called_fns_expr(end, out);
                collect_called_fns_block(body, out);
            }
            HirStmt::Return { value, .. } => {
                if let Some(v) = value {
                    collect_called_fns_expr(v, out);
                }
            }
            _ => {}
        }
    }
    if let Some(t) = &blk.tail_expr {
        collect_called_fns_expr(t, out);
    }
}

fn collect_called_fns_expr(e: &HirExpr, out: &mut BTreeSet<String>) {
    match &e.kind {
        HirExprKind::Call { callee, args } => {
            out.insert(callee.clone());
            for (_, a) in args {
                collect_called_fns_expr(a, out);
            }
        }
        HirExprKind::Binary { lhs, rhs, .. } => {
            collect_called_fns_expr(lhs, out);
            collect_called_fns_expr(rhs, out);
        }
        HirExprKind::Unary { operand, .. } | HirExprKind::Cast { expr: operand, .. } => {
            collect_called_fns_expr(operand, out);
        }
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            collect_called_fns_expr(cond, out);
            collect_called_fns_block(then_block, out);
            collect_called_fns_block(else_block, out);
        }
        _ => {}
    }
}
