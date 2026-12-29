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
    if let Some(msl_source) = try_emit_msl_gpu_rowpar(
        kernel_id,
        loop_var,
        body,
        &ptr_bindings,
        &scalar_bindings,
        fn_map,
    ) {
        return MslKernelOutput {
            kernel_name: format!("zl_gpu_rowpar_{}", kernel_id),
            msl_source,
            ptr_bindings,
            scalar_bindings,
            uses_shared: false,
        };
    }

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
[[maybe_unused]] static inline long zl_simd_sum_i64(long v) {
  v += as_type<long>(simd_shuffle_down(as_type<uint2>(v), 16));
  v += as_type<long>(simd_shuffle_down(as_type<uint2>(v), 8));
  v += as_type<long>(simd_shuffle_down(as_type<uint2>(v), 4));
  v += as_type<long>(simd_shuffle_down(as_type<uint2>(v), 2));
  v += as_type<long>(simd_shuffle_down(as_type<uint2>(v), 1));
  return v;
}
[[maybe_unused]] static inline long zl_simd_max_i64(long v) {
  long o = as_type<long>(simd_shuffle_down(as_type<uint2>(v), 16)); if (o > v) v = o;
  o = as_type<long>(simd_shuffle_down(as_type<uint2>(v), 8)); if (o > v) v = o;
  o = as_type<long>(simd_shuffle_down(as_type<uint2>(v), 4)); if (o > v) v = o;
  o = as_type<long>(simd_shuffle_down(as_type<uint2>(v), 2)); if (o > v) v = o;
  o = as_type<long>(simd_shuffle_down(as_type<uint2>(v), 1)); if (o > v) v = o;
  return v;
}
[[maybe_unused]] static inline long zl_simd_min_i64(long v) {
  long o = as_type<long>(simd_shuffle_down(as_type<uint2>(v), 16)); if (o < v) v = o;
  o = as_type<long>(simd_shuffle_down(as_type<uint2>(v), 8)); if (o < v) v = o;
  o = as_type<long>(simd_shuffle_down(as_type<uint2>(v), 4)); if (o < v) v = o;
  o = as_type<long>(simd_shuffle_down(as_type<uint2>(v), 2)); if (o < v) v = o;
  o = as_type<long>(simd_shuffle_down(as_type<uint2>(v), 1)); if (o < v) v = o;
  return v;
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

// =============================================================================
// Automatic Sound Row-Parallel Simdgroup Reduction Lowering (`zl_gpu_rowpar_<id>`)
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RowRedOp {
    Sum,
    Max,
    Min,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum RowBufId {
    Vec(String),
    TableCol(String, usize),
}

/// Canonical unit-stride affine index `sum_i (+/- term_i) + 1 * ivar` where every `term_i`
/// is pure and invariant across `ivar` (only referencing threadgroup-uniform variables).
#[derive(Debug, Clone, PartialEq, Eq)]
struct CanonicalUnitIndex {
    terms: Vec<(bool, String)>,
}

enum RowParPhase<'a> {
    ScalarLet {
        name: &'a str,
        ty: &'a Ty,
        value: &'a HirExpr,
    },
    ScalarAssign {
        name: &'a str,
        op: AssignOp,
        value: &'a HirExpr,
    },
    SingleThreadBufWrite {
        target: &'a HirLValue,
        buf_id: RowBufId,
        op: AssignOp,
        value: &'a HirExpr,
    },
    ScalarIf(&'a HirStmt),
    ParLoop(ParLoopPlan<'a>),
}

struct ParLoopPlan<'a> {
    ivar: &'a str,
    start: &'a HirExpr,
    end: &'a HirExpr,
    inclusive: bool,
    body: &'a HirBlock,
    reductions: Vec<(String, Ty, RowRedOp)>,
    writes_device_mem: bool,
    written_buf_ids: BTreeSet<RowBufId>,
}

fn try_emit_msl_gpu_rowpar(
    kernel_id: usize,
    loop_var: &str,
    body: &HirBlock,
    ptr_bindings: &[GpuPtrBinding],
    scalar_bindings: &[(String, Ty)],
    fn_map: &HashMap<String, &HirFn>,
) -> Option<String> {
    if body.tail_expr.is_some() || block_uses_shared_or_barrier(body) {
        return None;
    }

    let ctx = MslCtx::new(ptr_bindings);
    let mut uniform_vars = BTreeSet::new();
    uniform_vars.insert(loop_var.to_string());
    for (sname, _) in scalar_bindings {
        uniform_vars.insert(sname.clone());
    }
    let mut top_locals: HashMap<String, (Ty, bool)> = HashMap::new();
    let mut phases: Vec<RowParPhase<'_>> = Vec::with_capacity(body.stmts.len());
    let mut num_par_loops = 0usize;

    for stmt in &body.stmts {
        match stmt {
            HirStmt::Let { name, mutable, ty, value, .. } => {
                if !ty.is_scalar() || uniform_vars.contains(name) || !expr_is_pure_gpu(value) {
                    return None;
                }
                top_locals.insert(name.clone(), (ty.clone(), *mutable));
                uniform_vars.insert(name.clone());
                phases.push(RowParPhase::ScalarLet { name, ty, value });
            }
            HirStmt::Assign { target, op, value, .. } => {
                if !expr_is_pure_gpu(value) {
                    return None;
                }
                match target {
                    HirLValue::Var { name, .. } => {
                        let Some((_, is_mut)) = top_locals.get(name) else {
                            return None;
                        };
                        if !*is_mut {
                            return None;
                        }
                        phases.push(RowParPhase::ScalarAssign { name, op: *op, value });
                    }
                    HirLValue::VecIndex { base, index, .. } => {
                        let HirLValue::Var { name: vname, .. } = base.as_ref() else {
                            return None;
                        };
                        if !expr_is_pure_gpu(index) {
                            return None;
                        }
                        phases.push(RowParPhase::SingleThreadBufWrite {
                            target,
                            buf_id: RowBufId::Vec(vname.clone()),
                            op: *op,
                            value,
                        });
                    }
                    HirLValue::TableColIndex { table_var, col_idx, index, .. } => {
                        if !expr_is_pure_gpu(index) {
                            return None;
                        }
                        phases.push(RowParPhase::SingleThreadBufWrite {
                            target,
                            buf_id: RowBufId::TableCol(table_var.clone(), *col_idx),
                            op: *op,
                            value,
                        });
                    }
                    _ => return None,
                }
            }
            HirStmt::If { cond, then_block, else_block, .. } => {
                if !top_if_is_uniform_scalar(cond, then_block, else_block.as_ref(), &top_locals) {
                    return None;
                }
                phases.push(RowParPhase::ScalarIf(stmt));
            }
            HirStmt::ForRange { var, start, end, inclusive, exec, body: lbody, .. } => {
                if *exec != zelo_syntax::ast::ExecSpace::Seq {
                    return None;
                }
                let plan = analyze_inner_par_loop(
                    &ctx,
                    var,
                    start,
                    end,
                    *inclusive,
                    lbody,
                    &top_locals,
                    &uniform_vars,
                )?;
                num_par_loops += 1;
                phases.push(RowParPhase::ParLoop(plan));
            }
            _ => return None,
        }
    }

    if num_par_loops == 0 {
        return None;
    }

    // Emit 256-thread (8-simdgroup) row-parallel threadgroup kernel `zl_gpu_rowpar_<id>`
    let kernel_name = format!("zl_gpu_rowpar_{}", kernel_id);
    let mut out = String::with_capacity(3072);
    out.push_str("#include <metal_stdlib>\nusing namespace metal;\n\n");
    emit_msl_builtins(&mut out);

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
    params.push("uint zl_tid [[thread_index_in_threadgroup]]".to_string());
    params.push("uint zl_tgid [[threadgroup_position_in_grid]]".to_string());
    params.push("uint zl_simd_lane [[thread_index_in_simdgroup]]".to_string());
    params.push("uint zl_simd_id [[simdgroup_index_in_threadgroup]]".to_string());

    let _ = writeln!(out, "kernel void {}({}) {{", kernel_name, params.join(", "));
    let _ = writeln!(out, "  long {} = zl_range[0] + (long)zl_tgid;", loop_var);
    let _ = writeln!(out, "  if ({} >= zl_range[1]) return;", loop_var);
    for (idx, (sname, sty)) in scalar_bindings.iter().enumerate() {
        emit_unpack_scalar(&mut out, sname, sty, idx);
    }

    let total_phases = phases.len();
    let mut par_loop_idx = 0usize;
    // Track device buffers read by uniform scalar phases (`ScalarLet`/`ScalarAssign`/`ScalarIf`)
    // since the last `mem_device` barrier so cross-simdgroup WAR hazards are fenced before any write!
    let mut unfenced_scalar_reads: BTreeSet<RowBufId> = BTreeSet::new();

    for (p_idx, phase) in phases.into_iter().enumerate() {
        let is_last = p_idx + 1 == total_phases;
        match phase {
            RowParPhase::ScalarLet { name, ty, value } => {
                collect_expr_buf_ids(value, &mut unfenced_scalar_reads);
                let _ = writeln!(out, "  {} {} = {};", msl_ty(ty), name, ctx.emit_expr(value));
            }
            RowParPhase::ScalarAssign { name, op, value } => {
                collect_expr_buf_ids(value, &mut unfenced_scalar_reads);
                let _ = writeln!(out, "  {} {} {};", name, assign_op_str(op), ctx.emit_expr(value));
            }
            RowParPhase::SingleThreadBufWrite { target, buf_id, op, value } => {
                if unfenced_scalar_reads.contains(&buf_id) {
                    out.push_str("  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n");
                    unfenced_scalar_reads.clear();
                }
                let lhs = ctx.emit_lvalue(target);
                let rhs = ctx.emit_expr(value);
                let _ = writeln!(out, "  if (zl_tid == 0u) {{ {} {} {}; }}", lhs, assign_op_str(op), rhs);
                if !is_last {
                    out.push_str("  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n");
                    unfenced_scalar_reads.clear();
                }
            }
            RowParPhase::ScalarIf(stmt) => {
                collect_stmt_buf_ids(stmt, &mut unfenced_scalar_reads);
                ctx.emit_stmt(&mut out, stmt, 2);
            }
            RowParPhase::ParLoop(plan) => {
                if plan.written_buf_ids.iter().any(|b| unfenced_scalar_reads.contains(b)) {
                    out.push_str("  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n");
                    unfenced_scalar_reads.clear();
                }
                emit_rowpar_loop(&ctx, &mut out, &plan, par_loop_idx, is_last);
                if !is_last {
                    // Every non-last `ParLoop` emits a `mem_device | mem_threadgroup` barrier at exit
                    unfenced_scalar_reads.clear();
                }
                par_loop_idx += 1;
            }
        }
    }

    out.push_str("}\n");
    Some(out)
}

fn assign_op_str(op: AssignOp) -> &'static str {
    match op {
        AssignOp::Assign => "=",
        AssignOp::AddAssign => "+=",
        AssignOp::SubAssign => "-=",
        AssignOp::MulAssign => "*=",
        AssignOp::DivAssign => "/=",
    }
}

fn is_supported_reduction_ty(ty: &Ty) -> bool {
    matches!(ty, Ty::F32 | Ty::F64 | Ty::I32 | Ty::I64)
}

fn collect_expr_buf_ids(e: &HirExpr, out: &mut BTreeSet<RowBufId>) {
    let mut reads = Vec::new();
    let mut vars = BTreeSet::new();
    collect_expr_reads(e, &mut reads, &mut vars);
    for (bid, _) in reads {
        out.insert(bid);
    }
}

fn collect_stmt_buf_ids(stmt: &HirStmt, out: &mut BTreeSet<RowBufId>) {
    match stmt {
        HirStmt::Let { value, .. } | HirStmt::Assign { value, .. } | HirStmt::Expr(value) => {
            collect_expr_buf_ids(value, out);
        }
        HirStmt::If { cond, then_block, else_block, .. } => {
            collect_expr_buf_ids(cond, out);
            for s in &then_block.stmts {
                collect_stmt_buf_ids(s, out);
            }
            if let Some(eb) = else_block {
                for s in &eb.stmts {
                    collect_stmt_buf_ids(s, out);
                }
            }
        }
        _ => {}
    }
}

fn top_if_is_uniform_scalar(
    cond: &HirExpr,
    then_blk: &HirBlock,
    else_blk: Option<&HirBlock>,
    top_locals: &HashMap<String, (Ty, bool)>,
) -> bool {
    if !expr_is_pure_gpu(cond) || then_blk.tail_expr.is_some() {
        return false;
    }
    let check_blk = |b: &HirBlock| -> bool {
        if b.tail_expr.is_some() {
            return false;
        }
        for s in &b.stmts {
            match s {
                HirStmt::Assign { target: HirLValue::Var { name, .. }, value, .. } => {
                    if !top_locals.get(name).is_some_and(|(_, m)| *m) || !expr_is_pure_gpu(value) {
                        return false;
                    }
                }
                HirStmt::If { cond: ic, then_block: tb, else_block: eb, .. } => {
                    if !top_if_is_uniform_scalar(ic, tb, eb.as_ref(), top_locals) {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        true
    };
    check_blk(then_blk) && else_blk.is_none_or(check_blk)
}

fn expr_is_pure_gpu(e: &HirExpr) -> bool {
    match &e.kind {
        HirExprKind::IntLit(_)
        | HirExprKind::FloatLit(_)
        | HirExprKind::BoolLit(_)
        | HirExprKind::Var(_) => true,
        HirExprKind::Unary { operand, .. } | HirExprKind::Cast { expr: operand, .. } => {
            expr_is_pure_gpu(operand)
        }
        HirExprKind::Binary { lhs, rhs, .. } => expr_is_pure_gpu(lhs) && expr_is_pure_gpu(rhs),
        HirExprKind::TableColIndex { table, index, .. } => {
            matches!(table.kind, HirExprKind::Var(_)) && expr_is_pure_gpu(index)
        }
        HirExprKind::VecIndex { vec, index } => {
            matches!(vec.kind, HirExprKind::Var(_)) && expr_is_pure_gpu(index)
        }
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            expr_is_pure_gpu(cond)
                && then_block.stmts.is_empty()
                && else_block.stmts.is_empty()
                && then_block.tail_expr.as_deref().is_some_and(expr_is_pure_gpu)
                && else_block.tail_expr.as_deref().is_some_and(expr_is_pure_gpu)
        }
        HirExprKind::Call { callee, args } => {
            !matches!(
                callee.as_str(),
                "gpu_barrier" | "gpu_local_r" | "gpu_local_c" | "gpu_group_r" | "gpu_group_c"
            ) && args
                .iter()
                .all(|(mode, a)| *mode == zelo_syntax::ast::ParamMode::Read && expr_is_pure_gpu(a))
        }
        _ => false,
    }
}

fn expr_mentions_var(e: &HirExpr, target: &str) -> bool {
    match &e.kind {
        HirExprKind::Var(n) => n == target,
        HirExprKind::Unary { operand, .. } | HirExprKind::Cast { expr: operand, .. } => {
            expr_mentions_var(operand, target)
        }
        HirExprKind::Binary { lhs, rhs, .. } => {
            expr_mentions_var(lhs, target) || expr_mentions_var(rhs, target)
        }
        HirExprKind::TableColIndex { table, index, .. } => {
            expr_mentions_var(table, target) || expr_mentions_var(index, target)
        }
        HirExprKind::VecIndex { vec, index } => {
            expr_mentions_var(vec, target) || expr_mentions_var(index, target)
        }
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            expr_mentions_var(cond, target)
                || then_block.tail_expr.as_deref().is_some_and(|x| expr_mentions_var(x, target))
                || else_block.tail_expr.as_deref().is_some_and(|x| expr_mentions_var(x, target))
        }
        HirExprKind::Call { args, .. } => args.iter().any(|(_, a)| expr_mentions_var(a, target)),
        _ => false,
    }
}

/// Checks that `e` only references variables in `allowed_uniform` (and contains NO buffer loads),
/// guaranteeing that `e` evaluates to the exact same loop-invariant integer across all 256 threads.
fn expr_is_uniform_scalar_only(e: &HirExpr, allowed_uniform: &BTreeSet<String>) -> bool {
    match &e.kind {
        HirExprKind::IntLit(_) | HirExprKind::BoolLit(_) => true,
        HirExprKind::Var(n) => allowed_uniform.contains(n),
        HirExprKind::Unary { operand, .. } | HirExprKind::Cast { expr: operand, .. } => {
            expr_is_uniform_scalar_only(operand, allowed_uniform)
        }
        HirExprKind::Binary { lhs, rhs, .. } => {
            expr_is_uniform_scalar_only(lhs, allowed_uniform)
                && expr_is_uniform_scalar_only(rhs, allowed_uniform)
        }
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            expr_is_uniform_scalar_only(cond, allowed_uniform)
                && then_block.stmts.is_empty()
                && else_block.stmts.is_empty()
                && then_block
                    .tail_expr
                    .as_deref()
                    .is_some_and(|x| expr_is_uniform_scalar_only(x, allowed_uniform))
                && else_block
                    .tail_expr
                    .as_deref()
                    .is_some_and(|x| expr_is_uniform_scalar_only(x, allowed_uniform))
        }
        _ => false,
    }
}

/// Decomposes `index_expr` into `(uniform_offset_terms) + 1 * ivar`.
/// Returns `None` if `index_expr` is not strictly unit-stride `+1 * ivar` with `ivar`-invariant uniform offset.
fn extract_unit_stride_index(
    ctx: &MslCtx,
    e: &HirExpr,
    ivar: &str,
    allowed_uniform: &BTreeSet<String>,
) -> Option<CanonicalUnitIndex> {
    let mut terms = Vec::new();
    if !decompose_unit_ivar(ctx, e, ivar, allowed_uniform, &mut terms) {
        return None;
    }
    terms.sort();
    Some(CanonicalUnitIndex { terms })
}

fn decompose_unit_ivar(
    ctx: &MslCtx,
    e: &HirExpr,
    ivar: &str,
    allowed_uniform: &BTreeSet<String>,
    terms: &mut Vec<(bool, String)>,
) -> bool {
    match &e.kind {
        HirExprKind::Var(n) if n == ivar => true,
        HirExprKind::Binary { op: BinOp::Add, lhs, rhs } => {
            if expr_is_uniform_scalar_only(lhs, allowed_uniform) {
                terms.push((false, ctx.emit_expr(lhs)));
                decompose_unit_ivar(ctx, rhs, ivar, allowed_uniform, terms)
            } else if expr_is_uniform_scalar_only(rhs, allowed_uniform) {
                terms.push((false, ctx.emit_expr(rhs)));
                decompose_unit_ivar(ctx, lhs, ivar, allowed_uniform, terms)
            } else {
                false
            }
        }
        HirExprKind::Binary { op: BinOp::Sub, lhs, rhs } => {
            // `lhs - uniform_rhs` where `lhs` contains `+1 * ivar`
            if expr_is_uniform_scalar_only(rhs, allowed_uniform) {
                terms.push((true, ctx.emit_expr(rhs)));
                decompose_unit_ivar(ctx, lhs, ivar, allowed_uniform, terms)
            } else {
                false
            }
        }
        _ => false,
    }
}

fn expr_structural_eq(ctx: &MslCtx, a: &HirExpr, b: &HirExpr) -> bool {
    expr_is_pure_gpu(a) && expr_is_pure_gpu(b) && ctx.emit_expr(a) == ctx.emit_expr(b)
}

/// Recognizes conditional `Max` / `Min` updates:
///   `if val > acc { acc = val }` / `if acc < val { acc = val }` (and `<` / `<=` / `>=` variants).
fn match_cond_minmax_stmt<'a>(
    ctx: &MslCtx,
    stmt: &'a HirStmt,
    top_locals: &HashMap<String, (Ty, bool)>,
) -> Option<(String, RowRedOp, &'a HirExpr)> {
    let HirStmt::If { cond, then_block, else_block: None, .. } = stmt else {
        return None;
    };
    if then_block.stmts.len() != 1 || then_block.tail_expr.is_some() {
        return None;
    }
    let HirStmt::Assign {
        target: HirLValue::Var { name, .. },
        op: AssignOp::Assign,
        value: rhs_val,
        ..
    } = &then_block.stmts[0]
    else {
        return None;
    };
    let (vty, is_mut) = top_locals.get(name)?;
    if !*is_mut || !is_supported_reduction_ty(vty) || expr_mentions_var(rhs_val, name) || !expr_is_pure_gpu(rhs_val) {
        return None;
    }
    let HirExprKind::Binary { op, lhs, rhs } = &cond.kind else {
        return None;
    };
    let lhs_is_acc = matches!(&lhs.kind, HirExprKind::Var(v) if v == name);
    let rhs_is_acc = matches!(&rhs.kind, HirExprKind::Var(v) if v == name);
    match op {
        BinOp::Gt | BinOp::Ge => {
            if rhs_is_acc && expr_structural_eq(ctx, lhs, rhs_val) {
                Some((name.clone(), RowRedOp::Max, rhs_val))
            } else if lhs_is_acc && expr_structural_eq(ctx, rhs, rhs_val) {
                Some((name.clone(), RowRedOp::Min, rhs_val))
            } else {
                None
            }
        }
        BinOp::Lt | BinOp::Le => {
            if rhs_is_acc && expr_structural_eq(ctx, lhs, rhs_val) {
                Some((name.clone(), RowRedOp::Min, rhs_val))
            } else if lhs_is_acc && expr_structural_eq(ctx, rhs, rhs_val) {
                Some((name.clone(), RowRedOp::Max, rhs_val))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Recognizes assignment-form reduction updates on `acc`:
///   - `acc += term` / `acc -= term` / `acc = acc + term` / `acc = term + acc` / `acc = acc - term` -> `Sum`
///   - `acc = max_f64(acc, term)` / `acc = if term > acc { term } else { acc }` -> `Max`
///   - `acc = min_f64(acc, term)` / `acc = if term < acc { term } else { acc }` -> `Min`
fn match_assign_reduction<'a>(
    ctx: &MslCtx,
    name: &str,
    op: AssignOp,
    value: &'a HirExpr,
) -> Option<(RowRedOp, bool /*is_sub*/, &'a HirExpr)> {
    if !expr_is_pure_gpu(value) {
        return None;
    }
    match op {
        AssignOp::AddAssign => {
            if !expr_mentions_var(value, name) {
                Some((RowRedOp::Sum, false, value))
            } else {
                None
            }
        }
        AssignOp::SubAssign => {
            if !expr_mentions_var(value, name) {
                Some((RowRedOp::Sum, true, value))
            } else {
                None
            }
        }
        AssignOp::Assign => match &value.kind {
            HirExprKind::Binary { op: BinOp::Add, lhs, rhs } => {
                if matches!(&lhs.kind, HirExprKind::Var(v) if v == name) && !expr_mentions_var(rhs, name) {
                    Some((RowRedOp::Sum, false, rhs))
                } else if matches!(&rhs.kind, HirExprKind::Var(v) if v == name) && !expr_mentions_var(lhs, name) {
                    Some((RowRedOp::Sum, false, lhs))
                } else {
                    None
                }
            }
            HirExprKind::Binary { op: BinOp::Sub, lhs, rhs } => {
                if matches!(&lhs.kind, HirExprKind::Var(v) if v == name) && !expr_mentions_var(rhs, name) {
                    Some((RowRedOp::Sum, true, rhs))
                } else {
                    None
                }
            }
            HirExprKind::Call { callee, args } if args.len() == 2 => {
                let rop = match callee.as_str() {
                    "max_f64" | "max_i64" => RowRedOp::Max,
                    "min_f64" | "min_i64" => RowRedOp::Min,
                    _ => return None,
                };
                let a0 = &args[0].1;
                let a1 = &args[1].1;
                if matches!(&a0.kind, HirExprKind::Var(v) if v == name) && !expr_mentions_var(a1, name) {
                    Some((rop, false, a1))
                } else if matches!(&a1.kind, HirExprKind::Var(v) if v == name) && !expr_mentions_var(a0, name) {
                    Some((rop, false, a0))
                } else {
                    None
                }
            }
            HirExprKind::Call { callee, args }
                if args.len() == 3 && matches!(callee.as_str(), "fma" | "fma_f32") =>
            {
                // E-graph FMA fusion rewrites `acc + a * b` -> `fma_f32(a, b, acc)`!
                if matches!(&args[2].1.kind, HirExprKind::Var(v) if v == name)
                    && !expr_mentions_var(&args[0].1, name)
                    && !expr_mentions_var(&args[1].1, name)
                {
                    // Return `value` itself; emitter recognizes `fma`/`fma_f32` and emits `fma(a, b, zl_priv_acc)`!
                    Some((RowRedOp::Sum, false, value))
                } else {
                    None
                }
            }
            HirExprKind::IfExpr { cond, then_block, else_block } => {
                let t_expr = then_block.tail_expr.as_deref()?;
                let e_expr = else_block.tail_expr.as_deref()?;
                if !matches!(&e_expr.kind, HirExprKind::Var(v) if v == name) || expr_mentions_var(t_expr, name) {
                    return None;
                }
                let HirExprKind::Binary { op: cop, lhs, rhs } = &cond.kind else {
                    return None;
                };
                let lhs_acc = matches!(&lhs.kind, HirExprKind::Var(v) if v == name);
                let rhs_acc = matches!(&rhs.kind, HirExprKind::Var(v) if v == name);
                match cop {
                    BinOp::Gt | BinOp::Ge if rhs_acc && expr_structural_eq(ctx, lhs, t_expr) => {
                        Some((RowRedOp::Max, false, t_expr))
                    }
                    BinOp::Lt | BinOp::Le if lhs_acc && expr_structural_eq(ctx, rhs, t_expr) => {
                        Some((RowRedOp::Max, false, t_expr))
                    }
                    BinOp::Lt | BinOp::Le if rhs_acc && expr_structural_eq(ctx, lhs, t_expr) => {
                        Some((RowRedOp::Min, false, t_expr))
                    }
                    BinOp::Gt | BinOp::Ge if lhs_acc && expr_structural_eq(ctx, rhs, t_expr) => {
                        Some((RowRedOp::Min, false, t_expr))
                    }
                    _ => None,
                }
            }
            _ => None,
        },
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn analyze_inner_par_loop<'a>(
    ctx: &MslCtx,
    ivar: &'a str,
    start: &'a HirExpr,
    end: &'a HirExpr,
    inclusive: bool,
    lbody: &'a HirBlock,
    top_locals: &HashMap<String, (Ty, bool)>,
    uniform_vars: &BTreeSet<String>,
) -> Option<ParLoopPlan<'a>> {
    if lbody.tail_expr.is_some()
        || uniform_vars.contains(ivar)
        || !expr_is_pure_gpu(start)
        || !expr_is_pure_gpu(end)
        || expr_mentions_var(start, ivar)
        || expr_mentions_var(end, ivar)
    {
        return None;
    }

    let mut reductions_map: std::collections::BTreeMap<String, (Ty, RowRedOp)> =
        std::collections::BTreeMap::new();
    let mut inner_locals: BTreeSet<String> = BTreeSet::new();
    let mut written_raw: Vec<(RowBufId, &HirExpr)> = Vec::new();
    let mut read_raw: Vec<(RowBufId, &HirExpr)> = Vec::new();
    let mut non_red_var_reads: BTreeSet<String> = BTreeSet::new();

    collect_expr_reads(start, &mut read_raw, &mut non_red_var_reads);
    collect_expr_reads(end, &mut read_raw, &mut non_red_var_reads);

    if !scan_par_loop_stmts(
        ctx,
        &lbody.stmts,
        0,
        ivar,
        top_locals,
        uniform_vars,
        &mut inner_locals,
        &mut reductions_map,
        &mut written_raw,
        &mut read_raw,
        &mut non_red_var_reads,
    ) {
        return None;
    }

    // Reduced outer variables MUST NOT be read anywhere outside their reduction update (rejects prefix sums!)
    // and MUST NOT be used inside affine buffer index offsets.
    let mut invariant_uniform = uniform_vars.clone();
    for rname in reductions_map.keys() {
        if non_red_var_reads.contains(rname) {
            return None;
        }
        invariant_uniform.remove(rname);
    }

    // Verify all container writes have injective unit-stride `offset + ivar` indices,
    // and any container read of a written buffer uses the EXACT SAME `offset + ivar` index (zero RAW/WAR/WAW!).
    let mut written_bufs: HashMap<RowBufId, CanonicalUnitIndex> = HashMap::new();
    for (bid, idx_expr) in &written_raw {
        let canon = extract_unit_stride_index(ctx, idx_expr, ivar, &invariant_uniform)?;
        if let Some(prev) = written_bufs.get(bid) {
            if prev != &canon {
                return None;
            }
        } else {
            written_bufs.insert(bid.clone(), canon);
        }
    }

    // Also ensure loop bounds `start` / `end` do not read any buffer written inside the loop,
    // and every in-loop read of a written buffer matches its canonical unit-stride index!
    let mut start_end_reads = Vec::new();
    let mut dummy_vars = BTreeSet::new();
    collect_expr_reads(start, &mut start_end_reads, &mut dummy_vars);
    collect_expr_reads(end, &mut start_end_reads, &mut dummy_vars);
    for (bid, _) in &start_end_reads {
        if written_bufs.contains_key(bid) {
            return None;
        }
    }
    for (bid, r_idx) in &read_raw {
        if let Some(w_canon) = written_bufs.get(bid) {
            let r_canon = extract_unit_stride_index(ctx, r_idx, ivar, &invariant_uniform)?;
            if &r_canon != w_canon {
                return None;
            }
        }
    }

    let reductions: Vec<(String, Ty, RowRedOp)> = reductions_map
        .into_iter()
        .map(|(k, (ty, op))| (k, ty, op))
        .collect();
    let writes_device_mem = !written_bufs.is_empty();
    let written_buf_ids: BTreeSet<RowBufId> = written_bufs.into_keys().collect();

    // Must do useful row-parallel work (either reduces >=1 outer accumulator or writes >=1 injective buffer)
    if reductions.is_empty() && !writes_device_mem {
        return None;
    }

    Some(ParLoopPlan {
        ivar,
        start,
        end,
        inclusive,
        body: lbody,
        reductions,
        writes_device_mem,
        written_buf_ids,
    })
}

#[allow(clippy::too_many_arguments)]
fn scan_par_loop_stmts<'a>(
    ctx: &MslCtx,
    stmts: &'a [HirStmt],
    loop_depth: usize,
    ivar: &str,
    top_locals: &HashMap<String, (Ty, bool)>,
    uniform_vars: &BTreeSet<String>,
    inner_locals: &mut BTreeSet<String>,
    reductions_map: &mut std::collections::BTreeMap<String, (Ty, RowRedOp)>,
    written_raw: &mut Vec<(RowBufId, &'a HirExpr)>,
    read_raw: &mut Vec<(RowBufId, &'a HirExpr)>,
    non_red_var_reads: &mut BTreeSet<String>,
) -> bool {
    for stmt in stmts {
        // First check if this is a conditional Max/Min reduction (`if val > max_v { max_v = val }`)
        if let Some((rname, rop, val_expr)) = match_cond_minmax_stmt(ctx, stmt, top_locals) {
            let (vty, _) = top_locals[&rname].clone();
            if let Some((_, prev_op)) = reductions_map.get(&rname) {
                if *prev_op != rop {
                    return false;
                }
            } else {
                reductions_map.insert(rname, (vty, rop));
            }
            collect_expr_reads(val_expr, read_raw, non_red_var_reads);
            continue;
        }

        match stmt {
            HirStmt::Let { name, ty, value, .. } => {
                if !ty.is_scalar()
                    || name == ivar
                    || uniform_vars.contains(name)
                    || !expr_is_pure_gpu(value)
                {
                    return false;
                }
                inner_locals.insert(name.clone());
                collect_expr_reads(value, read_raw, non_red_var_reads);
            }
            HirStmt::Assign { target, op, value, .. } => {
                if !expr_is_pure_gpu(value) {
                    return false;
                }
                match target {
                    HirLValue::Var { name, .. } => {
                        if inner_locals.contains(name) {
                            if *op != AssignOp::Assign {
                                non_red_var_reads.insert(name.clone());
                            }
                            collect_expr_reads(value, read_raw, non_red_var_reads);
                        } else if let Some((vty, is_mut)) = top_locals.get(name) {
                            if !*is_mut || !is_supported_reduction_ty(vty) {
                                return false;
                            }
                            let Some((rop, _, term_expr)) =
                                match_assign_reduction(ctx, name, *op, value)
                            else {
                                return false;
                            };
                            if let Some((_, prev_op)) = reductions_map.get(name) {
                                if *prev_op != rop {
                                    return false;
                                }
                            } else {
                                reductions_map.insert(name.clone(), (vty.clone(), rop));
                            }
                            if let HirExprKind::Call { callee, args } = &term_expr.kind {
                                if args.len() == 3
                                    && matches!(callee.as_str(), "fma" | "fma_f32")
                                    && matches!(&args[2].1.kind, HirExprKind::Var(v) if v == name)
                                {
                                    collect_expr_reads(&args[0].1, read_raw, non_red_var_reads);
                                    collect_expr_reads(&args[1].1, read_raw, non_red_var_reads);
                                } else {
                                    collect_expr_reads(term_expr, read_raw, non_red_var_reads);
                                }
                            } else {
                                collect_expr_reads(term_expr, read_raw, non_red_var_reads);
                            }
                        } else {
                            return false;
                        }
                    }
                    HirLValue::VecIndex { base, index, .. } => {
                        if loop_depth > 0 || !expr_is_pure_gpu(index) {
                            return false;
                        }
                        let HirLValue::Var { name: vname, .. } = base.as_ref() else {
                            return false;
                        };
                        let bid = RowBufId::Vec(vname.clone());
                        written_raw.push((bid.clone(), index));
                        if *op != AssignOp::Assign {
                            read_raw.push((bid, index));
                        }
                        collect_expr_reads(index, read_raw, non_red_var_reads);
                        collect_expr_reads(value, read_raw, non_red_var_reads);
                    }
                    HirLValue::TableColIndex { table_var, col_idx, index, .. } => {
                        if loop_depth > 0 || !expr_is_pure_gpu(index) {
                            return false;
                        }
                        let bid = RowBufId::TableCol(table_var.clone(), *col_idx);
                        written_raw.push((bid.clone(), index));
                        if *op != AssignOp::Assign {
                            read_raw.push((bid, index));
                        }
                        collect_expr_reads(index, read_raw, non_red_var_reads);
                        collect_expr_reads(value, read_raw, non_red_var_reads);
                    }
                    _ => return false,
                }
            }
            HirStmt::If { cond, then_block, else_block, .. } => {
                if !expr_is_pure_gpu(cond) || then_block.tail_expr.is_some() {
                    return false;
                }
                collect_expr_reads(cond, read_raw, non_red_var_reads);
                if !scan_par_loop_stmts(
                    ctx,
                    &then_block.stmts,
                    loop_depth,
                    ivar,
                    top_locals,
                    uniform_vars,
                    inner_locals,
                    reductions_map,
                    written_raw,
                    read_raw,
                    non_red_var_reads,
                ) {
                    return false;
                }
                if let Some(eb) = else_block {
                    if eb.tail_expr.is_some()
                        || !scan_par_loop_stmts(
                            ctx,
                            &eb.stmts,
                            loop_depth,
                            ivar,
                            top_locals,
                            uniform_vars,
                            inner_locals,
                            reductions_map,
                            written_raw,
                            read_raw,
                            non_red_var_reads,
                        )
                    {
                        return false;
                    }
                }
            }
            HirStmt::ForRange { var, start, end, exec, body: nb, .. } => {
                if *exec != zelo_syntax::ast::ExecSpace::Seq
                    || nb.tail_expr.is_some()
                    || var == ivar
                    || uniform_vars.contains(var)
                    || inner_locals.contains(var)
                    || !expr_is_pure_gpu(start)
                    || !expr_is_pure_gpu(end)
                {
                    return false;
                }
                collect_expr_reads(start, read_raw, non_red_var_reads);
                collect_expr_reads(end, read_raw, non_red_var_reads);
                inner_locals.insert(var.clone());
                if !scan_par_loop_stmts(
                    ctx,
                    &nb.stmts,
                    loop_depth + 1,
                    ivar,
                    top_locals,
                    uniform_vars,
                    inner_locals,
                    reductions_map,
                    written_raw,
                    read_raw,
                    non_red_var_reads,
                ) {
                    return false;
                }
            }
            HirStmt::While { cond, body: nb, .. } => {
                if nb.tail_expr.is_some() || !expr_is_pure_gpu(cond) {
                    return false;
                }
                collect_expr_reads(cond, read_raw, non_red_var_reads);
                if !scan_par_loop_stmts(
                    ctx,
                    &nb.stmts,
                    loop_depth + 1,
                    ivar,
                    top_locals,
                    uniform_vars,
                    inner_locals,
                    reductions_map,
                    written_raw,
                    read_raw,
                    non_red_var_reads,
                ) {
                    return false;
                }
            }
            HirStmt::Expr(e) => {
                if !expr_is_pure_gpu(e) {
                    return false;
                }
                collect_expr_reads(e, read_raw, non_red_var_reads);
            }
            _ => return false,
        }
    }
    true
}

fn collect_expr_reads<'a>(
    e: &'a HirExpr,
    buf_reads: &mut Vec<(RowBufId, &'a HirExpr)>,
    var_reads: &mut BTreeSet<String>,
) {
    match &e.kind {
        HirExprKind::Var(n) => {
            var_reads.insert(n.clone());
        }
        HirExprKind::Unary { operand, .. } | HirExprKind::Cast { expr: operand, .. } => {
            collect_expr_reads(operand, buf_reads, var_reads);
        }
        HirExprKind::Binary { lhs, rhs, .. } => {
            collect_expr_reads(lhs, buf_reads, var_reads);
            collect_expr_reads(rhs, buf_reads, var_reads);
        }
        HirExprKind::VecIndex { vec, index } => {
            if let HirExprKind::Var(vname) = &vec.kind {
                buf_reads.push((RowBufId::Vec(vname.clone()), index));
            } else {
                collect_expr_reads(vec, buf_reads, var_reads);
            }
            collect_expr_reads(index, buf_reads, var_reads);
        }
        HirExprKind::TableColIndex { table, col_idx, index, .. } => {
            if let HirExprKind::Var(tname) = &table.kind {
                buf_reads.push((RowBufId::TableCol(tname.clone(), *col_idx), index));
            } else {
                collect_expr_reads(table, buf_reads, var_reads);
            }
            collect_expr_reads(index, buf_reads, var_reads);
        }
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            collect_expr_reads(cond, buf_reads, var_reads);
            if let Some(t) = &then_block.tail_expr {
                collect_expr_reads(t, buf_reads, var_reads);
            }
            if let Some(el) = &else_block.tail_expr {
                collect_expr_reads(el, buf_reads, var_reads);
            }
        }
        HirExprKind::Call { args, .. } => {
            for (_, a) in args {
                collect_expr_reads(a, buf_reads, var_reads);
            }
        }
        _ => {}
    }
}

fn emit_rowpar_loop(
    ctx: &MslCtx,
    out: &mut String,
    plan: &ParLoopPlan<'_>,
    loop_idx: usize,
    is_last: bool,
) {
    let mut priv_map: HashMap<String, (String, Ty, RowRedOp)> = HashMap::new();
    for (vname, vty, rop) in &plan.reductions {
        let mty = msl_ty(vty);
        let priv_name = format!("zl_priv_{}_{}", loop_idx, vname);
        let init_val = match rop {
            RowRedOp::Sum => match mty {
                "float" | "half" => "0.0f",
                "int" => "0",
                _ => "0L",
            },
            // Max and Min are idempotent semilattices: initializing every lane to the pre-loop
            // uniform `vname` avoids +/-INFINITY under -ffast-math and handles empty ranges exactly!
            RowRedOp::Max | RowRedOp::Min => vname.as_str(),
        };
        let _ = writeln!(out, "  {} {} = {};", mty, priv_name, init_val);
        priv_map.insert(vname.clone(), (priv_name, vty.clone(), *rop));
    }

    let lo_var = format!("zl_lo_{}", loop_idx);
    let hi_var = format!("zl_hi_{}", loop_idx);
    let idx_var = format!("zl_i_{}", loop_idx);
    let _ = writeln!(out, "  long {} = {};", lo_var, ctx.emit_expr(plan.start));
    let _ = writeln!(out, "  long {} = {};", hi_var, ctx.emit_expr(plan.end));
    let cmp = if plan.inclusive { "<=" } else { "<" };
    let _ = writeln!(
        out,
        "  for (long {} = (long)zl_tid; {} {} {} && {} {} ({} - {}); {} += 256L) {{",
        idx_var, lo_var, cmp, hi_var, idx_var, cmp, hi_var, lo_var, idx_var
    );
    let _ = writeln!(out, "    long {} = {} + {};", plan.ivar, lo_var, idx_var);

    for stmt in &plan.body.stmts {
        emit_rowpar_inner_stmt(ctx, out, stmt, 4, &priv_map);
    }
    out.push_str("  }\n");

    if !plan.reductions.is_empty() {
        for (r_idx, (vname, vty, rop)) in plan.reductions.iter().enumerate() {
            let mty = msl_ty(vty);
            let priv_name = &priv_map[vname].0;
            let sh_name = format!("zl_red_sh_{}_{}", loop_idx, r_idx);
            let _ = writeln!(out, "  threadgroup {} {}[8];", mty, sh_name);
            let simd_expr = match (mty, rop) {
                ("long", RowRedOp::Sum) => format!("zl_simd_sum_i64({})", priv_name),
                ("long", RowRedOp::Max) => format!("zl_simd_max_i64({})", priv_name),
                ("long", RowRedOp::Min) => format!("zl_simd_min_i64({})", priv_name),
                (_, RowRedOp::Sum) => format!("simd_sum({})", priv_name),
                (_, RowRedOp::Max) => format!("simd_max({})", priv_name),
                (_, RowRedOp::Min) => format!("simd_min({})", priv_name),
            };
            let _ = writeln!(out, "  {} = {};", priv_name, simd_expr);
            let _ = writeln!(out, "  if (zl_simd_lane == 0u) {}[zl_simd_id] = {};", sh_name, priv_name);
        }
        if plan.writes_device_mem || !is_last {
            out.push_str("  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n");
        } else {
            out.push_str("  threadgroup_barrier(mem_flags::mem_threadgroup);\n");
        }
        for (r_idx, (vname, vty, rop)) in plan.reductions.iter().enumerate() {
            let mty = msl_ty(vty);
            let sh = format!("zl_red_sh_{}_{}", loop_idx, r_idx);
            match (mty, rop) {
                (_, RowRedOp::Sum) => {
                    let _ = writeln!(
                        out,
                        "  {} = {} + (({}[0] + {}[1]) + ({}[2] + {}[3]) + ({}[4] + {}[5]) + ({}[6] + {}[7]));",
                        vname, vname, sh, sh, sh, sh, sh, sh, sh, sh
                    );
                }
                ("float" | "half", RowRedOp::Max) => {
                    let _ = writeln!(
                        out,
                        "  {} = fmax(fmax(fmax({}[0], {}[1]), fmax({}[2], {}[3])), fmax(fmax({}[4], {}[5]), fmax({}[6], {}[7])));",
                        vname, sh, sh, sh, sh, sh, sh, sh, sh
                    );
                }
                ("float" | "half", RowRedOp::Min) => {
                    let _ = writeln!(
                        out,
                        "  {} = fmin(fmin(fmin({}[0], {}[1]), fmin({}[2], {}[3])), fmin(fmin({}[4], {}[5]), fmin({}[6], {}[7])));",
                        vname, sh, sh, sh, sh, sh, sh, sh, sh
                    );
                }
                (_, RowRedOp::Max) => {
                    let _ = writeln!(
                        out,
                        "  {{ {} _rt = {}[0]; for (uint _ri = 1u; _ri < 8u; _ri++) {{ if ({}[_ri] > _rt) _rt = {}[_ri]; }} {} = _rt; }}",
                        mty, sh, sh, sh, vname
                    );
                }
                (_, RowRedOp::Min) => {
                    let _ = writeln!(
                        out,
                        "  {{ {} _rt = {}[0]; for (uint _ri = 1u; _ri < 8u; _ri++) {{ if ({}[_ri] < _rt) _rt = {}[_ri]; }} {} = _rt; }}",
                        mty, sh, sh, sh, vname
                    );
                }
            }
        }
    } else if plan.writes_device_mem && !is_last {
        out.push_str("  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n");
    }
}

fn emit_rowpar_inner_stmt(
    ctx: &MslCtx,
    out: &mut String,
    stmt: &HirStmt,
    indent: usize,
    priv_map: &HashMap<String, (String, Ty, RowRedOp)>,
) {
    let pad = " ".repeat(indent);
    // Conditional Max/Min update check (`if val > max_v { max_v = val }`)
    if let HirStmt::If { cond, then_block, else_block: None, .. } = stmt {
        if then_block.stmts.len() == 1 && then_block.tail_expr.is_none() {
            if let HirStmt::Assign {
                target: HirLValue::Var { name, .. },
                op: AssignOp::Assign,
                value: rhs_val,
                ..
            } = &then_block.stmts[0]
            {
                if let Some((priv_name, vty, rop)) = priv_map.get(name) {
                    if matches!(rop, RowRedOp::Max | RowRedOp::Min) && !expr_mentions_var(rhs_val, name) {
                        let cond_matches = if let HirExprKind::Binary { op, lhs, rhs } = &cond.kind {
                            let lhs_is_acc = matches!(&lhs.kind, HirExprKind::Var(v) if v == name);
                            let rhs_is_acc = matches!(&rhs.kind, HirExprKind::Var(v) if v == name);
                            match (*rop, op) {
                                (RowRedOp::Max, BinOp::Gt | BinOp::Ge) => {
                                    rhs_is_acc && expr_structural_eq(ctx, lhs, rhs_val)
                                }
                                (RowRedOp::Max, BinOp::Lt | BinOp::Le) => {
                                    lhs_is_acc && expr_structural_eq(ctx, rhs, rhs_val)
                                }
                                (RowRedOp::Min, BinOp::Lt | BinOp::Le) => {
                                    rhs_is_acc && expr_structural_eq(ctx, lhs, rhs_val)
                                }
                                (RowRedOp::Min, BinOp::Gt | BinOp::Ge) => {
                                    lhs_is_acc && expr_structural_eq(ctx, rhs, rhs_val)
                                }
                                _ => false,
                            }
                        } else {
                            false
                        };
                        if cond_matches {
                            let mty = msl_ty(vty);
                            let cmp = if *rop == RowRedOp::Max { ">" } else { "<" };
                            let _ = writeln!(
                                out,
                                "{}{{ {} _zv = ({})({}); if (_zv {} {}) {} = _zv; }}",
                                pad,
                                mty,
                                mty,
                                ctx.emit_expr(rhs_val),
                                cmp,
                                priv_name,
                                priv_name
                            );
                            return;
                        }
                    }
                }
            }
        }
    }

    match stmt {
        HirStmt::Assign {
            target: HirLValue::Var { name, .. },
            op,
            value,
            ..
        } if priv_map.contains_key(name) => {
            let (priv_name, vty, _) = &priv_map[name];
            let mty = msl_ty(vty);
            if let Some((rop, is_sub, term_expr)) = match_assign_reduction(ctx, name, *op, value) {
                if let HirExprKind::Call { callee, args } = &term_expr.kind {
                    if rop == RowRedOp::Sum
                        && !is_sub
                        && args.len() == 3
                        && matches!(callee.as_str(), "fma" | "fma_f32")
                        && matches!(&args[2].1.kind, HirExprKind::Var(v) if v == name)
                    {
                        let a_s = ctx.emit_expr(&args[0].1);
                        let b_s = ctx.emit_expr(&args[1].1);
                        let _ = writeln!(
                            out,
                            "{}{} = fma(({})({}), ({})({}), {});",
                            pad, priv_name, mty, a_s, mty, b_s, priv_name
                        );
                        return;
                    }
                }
                let term_s = ctx.emit_expr(term_expr);
                match rop {
                    RowRedOp::Sum => {
                        let op_s = if is_sub { "-=" } else { "+=" };
                        let _ = writeln!(out, "{}{} {} ({})({});", pad, priv_name, op_s, mty, term_s);
                    }
                    RowRedOp::Max => {
                        if matches!(mty, "float" | "half") {
                            let _ = writeln!(out, "{}{} = fmax({}, ({})({}));", pad, priv_name, priv_name, mty, term_s);
                        } else {
                            let _ = writeln!(
                                out,
                                "{}{{ {} _zv = ({})({}); if (_zv > {}) {} = _zv; }}",
                                pad, mty, mty, term_s, priv_name, priv_name
                            );
                        }
                    }
                    RowRedOp::Min => {
                        if matches!(mty, "float" | "half") {
                            let _ = writeln!(out, "{}{} = fmin({}, ({})({}));", pad, priv_name, priv_name, mty, term_s);
                        } else {
                            let _ = writeln!(
                                out,
                                "{}{{ {} _zv = ({})({}); if (_zv < {}) {} = _zv; }}",
                                pad, mty, mty, term_s, priv_name, priv_name
                            );
                        }
                    }
                }
            }
        }
        HirStmt::If { cond, then_block, else_block, .. } => {
            let _ = writeln!(out, "{}if (bool({})) {{", pad, ctx.emit_expr(cond));
            for s in &then_block.stmts {
                emit_rowpar_inner_stmt(ctx, out, s, indent + 2, priv_map);
            }
            if let Some(eb) = else_block {
                let _ = writeln!(out, "{}}} else {{", pad);
                for s in &eb.stmts {
                    emit_rowpar_inner_stmt(ctx, out, s, indent + 2, priv_map);
                }
            }
            let _ = writeln!(out, "{}}}", pad);
        }
        HirStmt::ForRange { var, start, end, inclusive, body, .. } => {
            let cmp = if *inclusive { "<=" } else { "<" };
            let _ = writeln!(
                out,
                "{}for (long {} = {}; {} {} {}; {}++) {{",
                pad,
                var,
                ctx.emit_expr(start),
                var,
                cmp,
                ctx.emit_expr(end),
                var
            );
            for s in &body.stmts {
                emit_rowpar_inner_stmt(ctx, out, s, indent + 2, priv_map);
            }
            let _ = writeln!(out, "{}}}", pad);
        }
        HirStmt::While { cond, body, .. } => {
            let _ = writeln!(out, "{}while ({}) {{", pad, ctx.emit_expr(cond));
            for s in &body.stmts {
                emit_rowpar_inner_stmt(ctx, out, s, indent + 2, priv_map);
            }
            let _ = writeln!(out, "{}}}", pad);
        }
        _ => ctx.emit_stmt(out, stmt, indent),
    }
}
