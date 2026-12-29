use std::collections::{HashMap, HashSet};
use std::fmt::Write;

use zelo_syntax::ast::BinOp;
use zelo_syntax::diag::Span;
use zelo_syntax::hir::*;

/// Recursive RAII Drop Glue, Non-Owning View Disarming (`cap = 0` / `zelo_map_retain`),
/// Exact 64-Bit LLVM Aggregate Layout Sizing, and Transitive String-Arena Liveness Helpers.

pub fn sanitize_ident(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
        .collect()
}

pub fn llvm_ty_str(ty: &Ty) -> String {
    match ty {
        Ty::I64 | Ty::U64 => "i64".into(),
        Ty::I32 | Ty::U32 => "i32".into(),
        Ty::U8 => "i8".into(),
        Ty::F64 => "double".into(),
        Ty::F32 => "float".into(),
        Ty::F16 => "half".into(),
        Ty::Bool => "i1".into(),
        Ty::Str | Ty::Ptr { .. } | Ty::Ref { .. } | Ty::Map(_, _) => "ptr".into(),
        Ty::Void => "void".into(),
        Ty::Vec(_) | Ty::Slice(_) => "%ZeloVec".into(),
        Ty::Struct(s) => format!("%struct.{}", s),
        Ty::Enum(e) => format!("%enum.{}", e),
        Ty::Table(t) => format!("%table.{}", t),
        Ty::SharedTile { .. } => "ptr".into(),
    }
}

pub fn ty_is_llvm_aggregate(ty: &Ty) -> bool {
    matches!(
        ty,
        Ty::Vec(_) | Ty::Slice(_) | Ty::Struct(_) | Ty::Enum(_) | Ty::Table(_)
    )
}

pub fn enum_has_aggregate_payload(e: &HirEnum) -> bool {
    e.variants
        .iter()
        .any(|(_, fs)| fs.iter().any(ty_is_llvm_aggregate))
}

#[inline]
fn align_up(offset: usize, align: usize) -> usize {
    let a = align.max(1);
    (offset + a - 1) & !(a - 1)
}

/// Computes exact 64-bit LLVM data-layout `(byte_size, byte_align)` for any Zelo `Ty`,
/// including nested `Struct`, `Enum`, `Vec`, `Slice`, and `Table` aggregates.
pub fn llvm_abi_size_align(
    ty: &Ty,
    structs: &HashMap<String, &HirStruct>,
    enums: &HashMap<String, &HirEnum>,
    tables: &HashMap<String, &HirTable>,
) -> (usize, usize) {
    let mut visiting = HashSet::new();
    llvm_abi_size_align_inner(ty, structs, enums, tables, &mut visiting)
}

fn llvm_abi_size_align_inner(
    ty: &Ty,
    structs: &HashMap<String, &HirStruct>,
    enums: &HashMap<String, &HirEnum>,
    tables: &HashMap<String, &HirTable>,
    visiting: &mut HashSet<String>,
) -> (usize, usize) {
    match ty {
        Ty::Void => (0, 1),
        Ty::Bool | Ty::U8 => (1, 1),
        Ty::F16 => (2, 2),
        Ty::I32 | Ty::U32 | Ty::F32 => (4, 4),
        Ty::I64
        | Ty::U64
        | Ty::F64
        | Ty::Str
        | Ty::Ptr { .. }
        | Ty::Ref { .. }
        | Ty::Map(_, _)
        | Ty::SharedTile { .. } => (8, 8),
        Ty::Vec(_) | Ty::Slice(_) => (24, 8), // `%ZeloVec = type { i64, i64, ptr }`
        Ty::Table(tname) => {
            let ncols = tables.get(tname).map(|t| t.columns.len()).unwrap_or(0);
            ((2 + ncols) * 8, 8)
        }
        Ty::Struct(sname) => {
            let key = format!("S:{}", sname);
            if !visiting.insert(key.clone()) {
                return (8, 8);
            }
            let res = if let Some(sd) = structs.get(sname) {
                if sd.fields.is_empty() {
                    (0, 1)
                } else {
                    let mut off = 0usize;
                    let mut max_al = 1usize;
                    for (_, fty) in &sd.fields {
                        let (fsz, fal) =
                            llvm_abi_size_align_inner(fty, structs, enums, tables, visiting);
                        off = align_up(off, fal);
                        off += fsz;
                        max_al = max_al.max(fal);
                    }
                    (align_up(off, max_al), max_al)
                }
            } else {
                (8, 8)
            };
            visiting.remove(&key);
            res
        }
        Ty::Enum(ename) => {
            let key = format!("E:{}", ename);
            if !visiting.insert(key.clone()) {
                return (16, 8);
            }
            let slots = if let Some(ed) = enums.get(ename) {
                enum_max_i64_slots_inner(ed, structs, enums, tables, visiting)
            } else {
                1
            };
            visiting.remove(&key);
            ((1 + slots) * 8, 8)
        }
    }
}

pub fn ty_byte_size(
    ty: &Ty,
    structs: &HashMap<String, &HirStruct>,
    enums: &HashMap<String, &HirEnum>,
    tables: &HashMap<String, &HirTable>,
) -> usize {
    llvm_abi_size_align(ty, structs, enums, tables).0
}

pub fn ty_i64_slots(
    ty: &Ty,
    structs: &HashMap<String, &HirStruct>,
    enums: &HashMap<String, &HirEnum>,
    tables: &HashMap<String, &HirTable>,
) -> usize {
    let sz = ty_byte_size(ty, structs, enums, tables);
    sz.max(1).div_ceil(8)
}

fn enum_max_i64_slots_inner(
    ed: &HirEnum,
    structs: &HashMap<String, &HirStruct>,
    enums: &HashMap<String, &HirEnum>,
    tables: &HashMap<String, &HirTable>,
    visiting: &mut HashSet<String>,
) -> usize {
    ed.variants
        .iter()
        .map(|(_, fields)| {
            fields
                .iter()
                .map(|fty| {
                    let sz =
                        llvm_abi_size_align_inner(fty, structs, enums, tables, visiting).0;
                    sz.max(1).div_ceil(8)
                })
                .sum::<usize>()
        })
        .max()
        .unwrap_or(1)
        .max(1)
}

pub fn enum_max_i64_slots(
    ed: &HirEnum,
    structs: &HashMap<String, &HirStruct>,
    enums: &HashMap<String, &HirEnum>,
    tables: &HashMap<String, &HirTable>,
) -> usize {
    let mut visiting = HashSet::new();
    enum_max_i64_slots_inner(ed, structs, enums, tables, &mut visiting)
}

/// Returns `true` iff values of `ty` transitively own heap handles (`Vec`, `Table`, `Map`)
/// requiring deterministic RAII drop glue. Borrowed `Slice<T>` and arena-managed `str` return `false`.
pub fn ty_needs_drop(
    ty: &Ty,
    structs: &HashMap<String, &HirStruct>,
    enums: &HashMap<String, &HirEnum>,
) -> bool {
    let mut visiting = HashSet::new();
    ty_needs_drop_inner(ty, structs, enums, &mut visiting)
}

fn ty_needs_drop_inner(
    ty: &Ty,
    structs: &HashMap<String, &HirStruct>,
    enums: &HashMap<String, &HirEnum>,
    visiting: &mut HashSet<String>,
) -> bool {
    match ty {
        Ty::Vec(_) | Ty::Table(_) | Ty::Map(_, _) => true,
        Ty::Slice(_) => false,
        Ty::Struct(sname) => {
            let key = format!("S:{}", sname);
            if !visiting.insert(key.clone()) {
                return false;
            }
            let has = structs.get(sname).is_some_and(|sd| {
                sd.fields
                    .iter()
                    .any(|(_, fty)| ty_needs_drop_inner(fty, structs, enums, visiting))
            });
            visiting.remove(&key);
            has
        }
        Ty::Enum(ename) => {
            let key = format!("E:{}", ename);
            if !visiting.insert(key.clone()) {
                return false;
            }
            let has = enums.get(ename).is_some_and(|ed| {
                ed.variants.iter().any(|(_, fields)| {
                    fields
                        .iter()
                        .any(|fty| ty_needs_drop_inner(fty, structs, enums, visiting))
                })
            });
            visiting.remove(&key);
            has
        }
        _ => false,
    }
}

fn glue_type_key(ty: &Ty) -> String {
    match ty {
        Ty::Vec(inner) => format!("vec_{}", glue_type_key(inner)),
        Ty::Table(t) => format!("table_{}", sanitize_ident(t)),
        Ty::Map(k, v) => format!("map_{}_{}", glue_type_key(k), glue_type_key(v)),
        Ty::Struct(s) => format!("struct_{}", sanitize_ident(s)),
        Ty::Enum(e) => format!("enum_{}", sanitize_ident(e)),
        Ty::Slice(inner) => format!("slice_{}", glue_type_key(inner)),
        other => sanitize_ident(&other.mangle()),
    }
}

/// Deduplicating registry that emits recursive `@__zelo_drop_<ty>(ptr)`,
/// `@__zelo_disarm_<ty>(ptr)`, and `@__zelo_clone_<ty>(ptr)` helper functions in LLVM IR.
#[derive(Default)]
pub struct DropGlueRegistry {
    emitted_drop: HashSet<String>,
    emitted_disarm: HashSet<String>,
    emitted_clone: HashSet<String>,
    pub uses_gpu: bool,
    pub ir: String,
}

impl DropGlueRegistry {
    pub fn new(uses_gpu: bool) -> Self {
        Self {
            uses_gpu,
            ..Self::default()
        }
    }
    pub fn ensure_drop_fn(
        &mut self,
        ty: &Ty,
        structs: &HashMap<String, &HirStruct>,
        enums: &HashMap<String, &HirEnum>,
        tables: &HashMap<String, &HirTable>,
    ) -> String {
        let key = glue_type_key(ty);
        let sym = format!("@__zelo_drop_{}", key);
        if !self.emitted_drop.insert(key) {
            return sym;
        }

        let mut fn_ir = String::new();
        let _ = writeln!(fn_ir, "define internal void {}(ptr %slot) nounwind {{", sym);
        fn_ir.push_str("entry:\n");

        match ty {
            Ty::Vec(elem_ty) => {
                let _ = writeln!(
                    fn_ir,
                    "  %cap_p = getelementptr inbounds %ZeloVec, ptr %slot, i32 0, i32 1"
                );
                let _ = writeln!(fn_ir, "  %cap = load i64, ptr %cap_p");
                let _ = writeln!(
                    fn_ir,
                    "  %data_p = getelementptr inbounds %ZeloVec, ptr %slot, i32 0, i32 2"
                );
                let _ = writeln!(fn_ir, "  %data = load ptr, ptr %data_p");
                let _ = writeln!(fn_ir, "  %has_cap = icmp sgt i64 %cap, 0");
                let _ = writeln!(fn_ir, "  %non_null = icmp ne ptr %data, null");
                let _ = writeln!(fn_ir, "  %owned = and i1 %has_cap, %non_null");
                let _ = writeln!(fn_ir, "  br i1 %owned, label %drop_owned, label %done");
                fn_ir.push_str("drop_owned:\n");

                if ty_needs_drop(elem_ty, structs, enums) {
                    let child_sym = self.ensure_drop_fn(elem_ty, structs, enums, tables);
                    let elem_lty = llvm_ty_str(elem_ty);
                    let _ = writeln!(
                        fn_ir,
                        "  %len_p = getelementptr inbounds %ZeloVec, ptr %slot, i32 0, i32 0"
                    );
                    let _ = writeln!(fn_ir, "  %len = load i64, ptr %len_p");
                    let _ = writeln!(fn_ir, "  br label %elem_cond");
                    fn_ir.push_str("elem_cond:\n");
                    let _ = writeln!(
                        fn_ir,
                        "  %idx = phi i64 [ 0, %drop_owned ], [ %idx_next, %elem_body ]"
                    );
                    let _ = writeln!(fn_ir, "  %more = icmp slt i64 %idx, %len");
                    let _ = writeln!(fn_ir, "  br i1 %more, label %elem_body, label %free_buf");
                    fn_ir.push_str("elem_body:\n");
                    let _ = writeln!(
                        fn_ir,
                        "  %ep = getelementptr inbounds {}, ptr %data, i64 %idx",
                        elem_lty
                    );
                    let _ = writeln!(fn_ir, "  call void {}(ptr %ep)", child_sym);
                    let _ = writeln!(fn_ir, "  %idx_next = add nuw nsw i64 %idx, 1");
                    let _ = writeln!(fn_ir, "  br label %elem_cond");
                    fn_ir.push_str("free_buf:\n");
                }

                let _ = writeln!(fn_ir, "  call void @zelo_free_aligned(ptr %data)");
                let _ = writeln!(fn_ir, "  store %ZeloVec zeroinitializer, ptr %slot");
                let _ = writeln!(fn_ir, "  br label %done");
            }
            Ty::Table(tname) => {
                let ncols = tables.get(tname).map(|t| t.columns.len()).unwrap_or(0);
                let _ = writeln!(
                    fn_ir,
                    "  %cap_p = getelementptr inbounds %table.{}, ptr %slot, i32 0, i32 1",
                    tname
                );
                let _ = writeln!(fn_ir, "  %cap = load i64, ptr %cap_p");
                let _ = writeln!(fn_ir, "  %owned = icmp sgt i64 %cap, 0");
                let _ = writeln!(fn_ir, "  br i1 %owned, label %free_cols, label %done");
                fn_ir.push_str("free_cols:\n");
                for ci in 0..ncols {
                    let _ = writeln!(
                        fn_ir,
                        "  %cp_{} = getelementptr inbounds %table.{}, ptr %slot, i32 0, i32 {}",
                        ci,
                        tname,
                        ci + 2
                    );
                    let _ = writeln!(fn_ir, "  %cv_{} = load ptr, ptr %cp_{}", ci, ci);
                    let _ = writeln!(fn_ir, "  call void @zelo_free_aligned(ptr %cv_{})", ci);
                }
                let _ = writeln!(fn_ir, "  store %table.{} zeroinitializer, ptr %slot", tname);
                let _ = writeln!(fn_ir, "  br label %done");
            }
            Ty::Map(_, _) => {
                let _ = writeln!(fn_ir, "  %mp = load ptr, ptr %slot");
                let _ = writeln!(fn_ir, "  %non_null = icmp ne ptr %mp, null");
                let _ = writeln!(fn_ir, "  br i1 %non_null, label %free_map, label %done");
                fn_ir.push_str("free_map:\n");
                let _ = writeln!(fn_ir, "  call void @zelo_map_free(ptr %mp)");
                let _ = writeln!(fn_ir, "  store ptr null, ptr %slot");
                let _ = writeln!(fn_ir, "  br label %done");
            }
            Ty::Struct(sname) => {
                if let Some(sd) = structs.get(sname) {
                    for (fidx, (_, fty)) in sd.fields.iter().enumerate() {
                        if ty_needs_drop(fty, structs, enums) {
                            let child_sym = self.ensure_drop_fn(fty, structs, enums, tables);
                            let _ = writeln!(
                                fn_ir,
                                "  %fp_{} = getelementptr inbounds %struct.{}, ptr %slot, i32 0, i32 {}",
                                fidx, sname, fidx
                            );
                            let _ = writeln!(fn_ir, "  call void {}(ptr %fp_{})", child_sym, fidx);
                        }
                    }
                }
                let _ = writeln!(fn_ir, "  br label %done");
            }
            Ty::Enum(ename) => {
                if let Some(ed) = enums.get(ename) {
                    let mut owning_arms: Vec<(usize, Vec<(usize, String)>)> = Vec::new();
                    for (vtag, (_, vfields)) in ed.variants.iter().enumerate() {
                        let mut slot_off = 0usize;
                        let mut drops = Vec::new();
                        for fty in vfields {
                            let slots = ty_i64_slots(fty, structs, enums, tables);
                            if ty_needs_drop(fty, structs, enums) {
                                let child_sym = self.ensure_drop_fn(fty, structs, enums, tables);
                                drops.push((slot_off, child_sym));
                            }
                            slot_off += slots;
                        }
                        if !drops.is_empty() {
                            owning_arms.push((vtag, drops));
                        }
                    }
                    if owning_arms.is_empty() {
                        let _ = writeln!(fn_ir, "  br label %done");
                    } else {
                        let _ = writeln!(
                            fn_ir,
                            "  %tag_p = getelementptr inbounds %enum.{}, ptr %slot, i32 0, i32 0",
                            ename
                        );
                        let _ = writeln!(fn_ir, "  %tag = load i64, ptr %tag_p");
                        let _ = writeln!(fn_ir, "  switch i64 %tag, label %done [");
                        for (vtag, _) in &owning_arms {
                            let _ = writeln!(fn_ir, "    i64 {}, label %var_{}", vtag, vtag);
                        }
                        let _ = writeln!(fn_ir, "  ]");
                        for (vtag, drops) in &owning_arms {
                            let _ = writeln!(fn_ir, "var_{}:", vtag);
                            for (di, (slot_off, child_sym)) in drops.iter().enumerate() {
                                let _ = writeln!(
                                    fn_ir,
                                    "  %vp_{}_{} = getelementptr inbounds %enum.{}, ptr %slot, i32 0, i32 1, i64 {}",
                                    vtag, di, ename, slot_off
                                );
                                let _ = writeln!(
                                    fn_ir,
                                    "  call void {}(ptr %vp_{}_{})",
                                    child_sym, vtag, di
                                );
                            }
                            let _ = writeln!(fn_ir, "  br label %done");
                        }
                    }
                } else {
                    let _ = writeln!(fn_ir, "  br label %done");
                }
            }
            _ => {
                let _ = writeln!(fn_ir, "  br label %done");
            }
        }

        fn_ir.push_str("done:\n  ret void\n}\n\n");
        self.ir.push_str(&fn_ir);
        sym
    }

    pub fn ensure_disarm_fn(
        &mut self,
        ty: &Ty,
        structs: &HashMap<String, &HirStruct>,
        enums: &HashMap<String, &HirEnum>,
        tables: &HashMap<String, &HirTable>,
    ) -> String {
        let key = glue_type_key(ty);
        let sym = format!("@__zelo_disarm_{}", key);
        if !self.emitted_disarm.insert(key) {
            return sym;
        }

        let mut fn_ir = String::new();
        let _ = writeln!(fn_ir, "define internal void {}(ptr %slot) nounwind {{", sym);
        fn_ir.push_str("entry:\n");

        match ty {
            Ty::Vec(_) => {
                let _ = writeln!(
                    fn_ir,
                    "  %cap_p = getelementptr inbounds %ZeloVec, ptr %slot, i32 0, i32 1"
                );
                let _ = writeln!(fn_ir, "  store i64 0, ptr %cap_p");
                let _ = writeln!(fn_ir, "  br label %done");
            }
            Ty::Table(tname) => {
                let _ = writeln!(
                    fn_ir,
                    "  %cap_p = getelementptr inbounds %table.{}, ptr %slot, i32 0, i32 1",
                    tname
                );
                let _ = writeln!(fn_ir, "  store i64 0, ptr %cap_p");
                let _ = writeln!(fn_ir, "  br label %done");
            }
            Ty::Map(_, _) => {
                let _ = writeln!(fn_ir, "  %mp = load ptr, ptr %slot");
                let _ = writeln!(fn_ir, "  call void @zelo_map_retain(ptr %mp)");
                let _ = writeln!(fn_ir, "  br label %done");
            }
            Ty::Struct(sname) => {
                if let Some(sd) = structs.get(sname) {
                    for (fidx, (_, fty)) in sd.fields.iter().enumerate() {
                        if ty_needs_drop(fty, structs, enums) {
                            let child_sym = self.ensure_disarm_fn(fty, structs, enums, tables);
                            let _ = writeln!(
                                fn_ir,
                                "  %fp_{} = getelementptr inbounds %struct.{}, ptr %slot, i32 0, i32 {}",
                                fidx, sname, fidx
                            );
                            let _ = writeln!(fn_ir, "  call void {}(ptr %fp_{})", child_sym, fidx);
                        }
                    }
                }
                let _ = writeln!(fn_ir, "  br label %done");
            }
            Ty::Enum(ename) => {
                if let Some(ed) = enums.get(ename) {
                    let mut owning_arms: Vec<(usize, Vec<(usize, String)>)> = Vec::new();
                    for (vtag, (_, vfields)) in ed.variants.iter().enumerate() {
                        let mut slot_off = 0usize;
                        let mut ops = Vec::new();
                        for fty in vfields {
                            let slots = ty_i64_slots(fty, structs, enums, tables);
                            if ty_needs_drop(fty, structs, enums) {
                                let child_sym = self.ensure_disarm_fn(fty, structs, enums, tables);
                                ops.push((slot_off, child_sym));
                            }
                            slot_off += slots;
                        }
                        if !ops.is_empty() {
                            owning_arms.push((vtag, ops));
                        }
                    }
                    if owning_arms.is_empty() {
                        let _ = writeln!(fn_ir, "  br label %done");
                    } else {
                        let _ = writeln!(
                            fn_ir,
                            "  %tag_p = getelementptr inbounds %enum.{}, ptr %slot, i32 0, i32 0",
                            ename
                        );
                        let _ = writeln!(fn_ir, "  %tag = load i64, ptr %tag_p");
                        let _ = writeln!(fn_ir, "  switch i64 %tag, label %done [");
                        for (vtag, _) in &owning_arms {
                            let _ = writeln!(fn_ir, "    i64 {}, label %var_{}", vtag, vtag);
                        }
                        let _ = writeln!(fn_ir, "  ]");
                        for (vtag, ops) in &owning_arms {
                            let _ = writeln!(fn_ir, "var_{}:", vtag);
                            for (di, (slot_off, child_sym)) in ops.iter().enumerate() {
                                let _ = writeln!(
                                    fn_ir,
                                    "  %vp_{}_{} = getelementptr inbounds %enum.{}, ptr %slot, i32 0, i32 1, i64 {}",
                                    vtag, di, ename, slot_off
                                );
                                let _ = writeln!(
                                    fn_ir,
                                    "  call void {}(ptr %vp_{}_{})",
                                    child_sym, vtag, di
                                );
                            }
                            let _ = writeln!(fn_ir, "  br label %done");
                        }
                    }
                } else {
                    let _ = writeln!(fn_ir, "  br label %done");
                }
            }
            _ => {
                let _ = writeln!(fn_ir, "  br label %done");
            }
        }

        fn_ir.push_str("done:\n  ret void\n}\n\n");
        self.ir.push_str(&fn_ir);
        sym
    }

    pub fn ensure_clone_fn(
        &mut self,
        ty: &Ty,
        structs: &HashMap<String, &HirStruct>,
        enums: &HashMap<String, &HirEnum>,
        tables: &HashMap<String, &HirTable>,
    ) -> String {
        let key = glue_type_key(ty);
        let sym = format!("@__zelo_clone_{}", key);
        if !self.emitted_clone.insert(key) {
            return sym;
        }

        let mut fn_ir = String::new();
        let _ = writeln!(fn_ir, "define internal void {}(ptr %slot) nounwind {{", sym);
        fn_ir.push_str("entry:\n");

        match ty {
            Ty::Vec(elem_ty) => {
                let esize = ty_byte_size(elem_ty, structs, enums, tables).max(1);
                let alloc_fn = if self.uses_gpu && elem_ty.is_scalar() {
                    "@zelo_alloc_aligned"
                } else {
                    "@zelo_alloc_cpu"
                };
                let _ = writeln!(
                    fn_ir,
                    "  %len_p = getelementptr inbounds %ZeloVec, ptr %slot, i32 0, i32 0"
                );
                let _ = writeln!(fn_ir, "  %len = load i64, ptr %len_p");
                let _ = writeln!(
                    fn_ir,
                    "  %data_p = getelementptr inbounds %ZeloVec, ptr %slot, i32 0, i32 2"
                );
                let _ = writeln!(fn_ir, "  %old_data = load ptr, ptr %data_p");
                let _ = writeln!(fn_ir, "  %pos_len = icmp sgt i64 %len, 0");
                let _ = writeln!(fn_ir, "  %non_null = icmp ne ptr %old_data, null");
                let _ = writeln!(fn_ir, "  %need_buf = and i1 %pos_len, %non_null");
                let _ = writeln!(fn_ir, "  br i1 %need_buf, label %clone_buf, label %empty_vec");
                fn_ir.push_str("empty_vec:\n");
                let _ = writeln!(fn_ir, "  store %ZeloVec zeroinitializer, ptr %slot");
                let _ = writeln!(fn_ir, "  br label %done");
                fn_ir.push_str("clone_buf:\n");
                let _ = writeln!(fn_ir, "  %bytes = mul i64 %len, {}", esize);
                let _ = writeln!(fn_ir, "  %new_data = call ptr {}(i64 %bytes)", alloc_fn);
                let _ = writeln!(
                    fn_ir,
                    "  call void @llvm.memcpy.p0.p0.i64(ptr %new_data, ptr %old_data, i64 %bytes, i1 false)"
                );
                let _ = writeln!(
                    fn_ir,
                    "  %cap_p = getelementptr inbounds %ZeloVec, ptr %slot, i32 0, i32 1"
                );
                let _ = writeln!(fn_ir, "  store i64 %len, ptr %cap_p");
                let _ = writeln!(fn_ir, "  store ptr %new_data, ptr %data_p");

                if ty_needs_drop(elem_ty, structs, enums) {
                    let child_sym = self.ensure_clone_fn(elem_ty, structs, enums, tables);
                    let elem_lty = llvm_ty_str(elem_ty);
                    let _ = writeln!(fn_ir, "  br label %elem_cond");
                    fn_ir.push_str("elem_cond:\n");
                    let _ = writeln!(
                        fn_ir,
                        "  %idx = phi i64 [ 0, %clone_buf ], [ %idx_next, %elem_body ]"
                    );
                    let _ = writeln!(fn_ir, "  %more = icmp slt i64 %idx, %len");
                    let _ = writeln!(fn_ir, "  br i1 %more, label %elem_body, label %done");
                    fn_ir.push_str("elem_body:\n");
                    let _ = writeln!(
                        fn_ir,
                        "  %ep = getelementptr inbounds {}, ptr %new_data, i64 %idx",
                        elem_lty
                    );
                    let _ = writeln!(fn_ir, "  call void {}(ptr %ep)", child_sym);
                    let _ = writeln!(fn_ir, "  %idx_next = add nuw nsw i64 %idx, 1");
                    let _ = writeln!(fn_ir, "  br label %elem_cond");
                } else {
                    let _ = writeln!(fn_ir, "  br label %done");
                }
            }
            Ty::Table(tname) => {
                let cols: Vec<Ty> = tables
                    .get(tname)
                    .map(|t| t.columns.iter().map(|(_, ct)| ct.clone()).collect())
                    .unwrap_or_default();
                if cols.is_empty() {
                    let _ = writeln!(fn_ir, "  store %table.{} zeroinitializer, ptr %slot", tname);
                    let _ = writeln!(fn_ir, "  br label %done");
                } else {
                    let _ = writeln!(
                        fn_ir,
                        "  %len_p = getelementptr inbounds %table.{}, ptr %slot, i32 0, i32 0",
                        tname
                    );
                    let _ = writeln!(fn_ir, "  %len = load i64, ptr %len_p");
                    let _ = writeln!(
                        fn_ir,
                        "  %cap_p = getelementptr inbounds %table.{}, ptr %slot, i32 0, i32 1",
                        tname
                    );
                    let _ = writeln!(fn_ir, "  %old_cap = load i64, ptr %cap_p");
                    let _ = writeln!(fn_ir, "  %use_len = icmp sgt i64 %len, %old_cap");
                    let _ = writeln!(
                        fn_ir,
                        "  %new_cap = select i1 %use_len, i64 %len, i64 %old_cap"
                    );
                    let _ = writeln!(fn_ir, "  %has_rows = icmp sgt i64 %new_cap, 0");
                    let _ = writeln!(
                        fn_ir,
                        "  br i1 %has_rows, label %clone_cols, label %empty_tbl"
                    );
                    fn_ir.push_str("empty_tbl:\n");
                    let _ = writeln!(fn_ir, "  store %table.{} zeroinitializer, ptr %slot", tname);
                    let _ = writeln!(fn_ir, "  br label %done");
                    fn_ir.push_str("clone_cols:\n");
                    let _ = writeln!(fn_ir, "  store i64 %new_cap, ptr %cap_p");
                    let _ = writeln!(fn_ir, "  %pos_len = icmp sgt i64 %len, 0");
                    for (ci, cty) in cols.iter().enumerate() {
                        let csz = cty.byte_size().max(1);
                        let _ = writeln!(
                            fn_ir,
                            "  %cp_{} = getelementptr inbounds %table.{}, ptr %slot, i32 0, i32 {}",
                            ci,
                            tname,
                            ci + 2
                        );
                        let _ = writeln!(fn_ir, "  %old_c_{} = load ptr, ptr %cp_{}", ci, ci);
                        let _ = writeln!(fn_ir, "  %ab_{} = mul i64 %new_cap, {}", ci, csz);
                        let _ = writeln!(
                            fn_ir,
                            "  %new_c_{} = call ptr @zelo_alloc_zeroed(i64 %ab_{})",
                            ci, ci
                        );
                        let _ = writeln!(fn_ir, "  %nn_{} = icmp ne ptr %old_c_{}, null", ci, ci);
                        let _ = writeln!(fn_ir, "  %do_cp_{} = and i1 %pos_len, %nn_{}", ci, ci);
                        let _ = writeln!(
                            fn_ir,
                            "  br i1 %do_cp_{}, label %cp_yes_{}, label %cp_done_{}",
                            ci, ci, ci
                        );
                        let _ = writeln!(fn_ir, "cp_yes_{}:", ci);
                        let _ = writeln!(fn_ir, "  %cb_{} = mul i64 %len, {}", ci, csz);
                        let _ = writeln!(
                            fn_ir,
                            "  call void @llvm.memcpy.p0.p0.i64(ptr %new_c_{}, ptr %old_c_{}, i64 %cb_{}, i1 false)",
                            ci, ci, ci
                        );
                        let _ = writeln!(fn_ir, "  br label %cp_done_{}", ci);
                        let _ = writeln!(fn_ir, "cp_done_{}:", ci);
                        let _ = writeln!(fn_ir, "  store ptr %new_c_{}, ptr %cp_{}", ci, ci);
                    }
                    let _ = writeln!(fn_ir, "  br label %done");
                }
            }
            Ty::Map(_, _) => {
                let _ = writeln!(fn_ir, "  %mp = load ptr, ptr %slot");
                let _ = writeln!(fn_ir, "  call void @zelo_map_retain(ptr %mp)");
                let _ = writeln!(fn_ir, "  br label %done");
            }
            Ty::Struct(sname) => {
                if let Some(sd) = structs.get(sname) {
                    for (fidx, (_, fty)) in sd.fields.iter().enumerate() {
                        if ty_needs_drop(fty, structs, enums) {
                            let child_sym = self.ensure_clone_fn(fty, structs, enums, tables);
                            let _ = writeln!(
                                fn_ir,
                                "  %fp_{} = getelementptr inbounds %struct.{}, ptr %slot, i32 0, i32 {}",
                                fidx, sname, fidx
                            );
                            let _ = writeln!(fn_ir, "  call void {}(ptr %fp_{})", child_sym, fidx);
                        }
                    }
                }
                let _ = writeln!(fn_ir, "  br label %done");
            }
            Ty::Enum(ename) => {
                if let Some(ed) = enums.get(ename) {
                    let mut owning_arms: Vec<(usize, Vec<(usize, String)>)> = Vec::new();
                    for (vtag, (_, vfields)) in ed.variants.iter().enumerate() {
                        let mut slot_off = 0usize;
                        let mut ops = Vec::new();
                        for fty in vfields {
                            let slots = ty_i64_slots(fty, structs, enums, tables);
                            if ty_needs_drop(fty, structs, enums) {
                                let child_sym = self.ensure_clone_fn(fty, structs, enums, tables);
                                ops.push((slot_off, child_sym));
                            }
                            slot_off += slots;
                        }
                        if !ops.is_empty() {
                            owning_arms.push((vtag, ops));
                        }
                    }
                    if owning_arms.is_empty() {
                        let _ = writeln!(fn_ir, "  br label %done");
                    } else {
                        let _ = writeln!(
                            fn_ir,
                            "  %tag_p = getelementptr inbounds %enum.{}, ptr %slot, i32 0, i32 0",
                            ename
                        );
                        let _ = writeln!(fn_ir, "  %tag = load i64, ptr %tag_p");
                        let _ = writeln!(fn_ir, "  switch i64 %tag, label %done [");
                        for (vtag, _) in &owning_arms {
                            let _ = writeln!(fn_ir, "    i64 {}, label %var_{}", vtag, vtag);
                        }
                        let _ = writeln!(fn_ir, "  ]");
                        for (vtag, ops) in &owning_arms {
                            let _ = writeln!(fn_ir, "var_{}:", vtag);
                            for (di, (slot_off, child_sym)) in ops.iter().enumerate() {
                                let _ = writeln!(
                                    fn_ir,
                                    "  %vp_{}_{} = getelementptr inbounds %enum.{}, ptr %slot, i32 0, i32 1, i64 {}",
                                    vtag, di, ename, slot_off
                                );
                                let _ = writeln!(
                                    fn_ir,
                                    "  call void {}(ptr %vp_{}_{})",
                                    child_sym, vtag, di
                                );
                            }
                            let _ = writeln!(fn_ir, "  br label %done");
                        }
                    }
                } else {
                    let _ = writeln!(fn_ir, "  br label %done");
                }
            }
            _ => {
                let _ = writeln!(fn_ir, "  br label %done");
            }
        }

        fn_ir.push_str("done:\n  ret void\n}\n\n");
        self.ir.push_str(&fn_ir);
        sym
    }
}

/// Computes the exact set of user functions that can transitively allocate strings in the
/// thread-local string arena (preventing bogus `zelo_str_mark`/`zelo_str_release` calls in
/// pure numeric/struct loops like `vec_struct_hash`).
pub fn compute_str_allocating_fns(prog: &HirProgram) -> HashSet<String> {
    let fn_names: HashSet<&str> = prog.functions.iter().map(|f| f.name.as_str()).collect();
    let mut allocating = HashSet::new();
    loop {
        let mut changed = false;
        for f in &prog.functions {
            if !allocating.contains(&f.name)
                && block_allocates_strings_known(&f.body, &fn_names, &allocating)
            {
                allocating.insert(f.name.clone());
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    allocating
}

pub fn block_allocates_strings_with_fns(blk: &HirBlock, str_fns: &HashSet<String>) -> bool {
    let empty = HashSet::new();
    block_allocates_strings_known(blk, &empty, str_fns)
}

fn block_allocates_strings_known(
    blk: &HirBlock,
    known_user_fns: &HashSet<&str>,
    str_fns: &HashSet<String>,
) -> bool {
    for stmt in &blk.stmts {
        match stmt {
            HirStmt::Let { value, .. }
            | HirStmt::Assign { value, .. }
            | HirStmt::Expr(value)
            | HirStmt::Assert { cond: value, .. } => {
                if expr_allocates_strings_known(value, known_user_fns, str_fns) {
                    return true;
                }
            }
            HirStmt::Return { value: Some(v), .. } => {
                if expr_allocates_strings_known(v, known_user_fns, str_fns) {
                    return true;
                }
            }
            HirStmt::Become { callee, args, .. } => {
                if str_fns.contains(callee)
                    || args
                        .iter()
                        .any(|(_, a)| expr_allocates_strings_known(a, known_user_fns, str_fns))
                {
                    return true;
                }
            }
            HirStmt::If { cond, then_block, else_block, .. } => {
                if expr_allocates_strings_known(cond, known_user_fns, str_fns)
                    || block_allocates_strings_known(then_block, known_user_fns, str_fns)
                    || else_block
                        .as_ref()
                        .is_some_and(|eb| block_allocates_strings_known(eb, known_user_fns, str_fns))
                {
                    return true;
                }
            }
            HirStmt::While { cond, body, .. } => {
                if expr_allocates_strings_known(cond, known_user_fns, str_fns)
                    || block_allocates_strings_known(body, known_user_fns, str_fns)
                {
                    return true;
                }
            }
            HirStmt::ForRange { start, end, body, .. } => {
                if expr_allocates_strings_known(start, known_user_fns, str_fns)
                    || expr_allocates_strings_known(end, known_user_fns, str_fns)
                    || block_allocates_strings_known(body, known_user_fns, str_fns)
                {
                    return true;
                }
            }
            HirStmt::GpuFor2D { r_start, r_end, c_start, c_end, body, .. } => {
                if expr_allocates_strings_known(r_start, known_user_fns, str_fns)
                    || expr_allocates_strings_known(r_end, known_user_fns, str_fns)
                    || expr_allocates_strings_known(c_start, known_user_fns, str_fns)
                    || expr_allocates_strings_known(c_end, known_user_fns, str_fns)
                    || block_allocates_strings_known(body, known_user_fns, str_fns)
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    blk.tail_expr
        .as_deref()
        .is_some_and(|t| expr_allocates_strings_known(t, known_user_fns, str_fns))
}

fn expr_allocates_strings_known(
    expr: &HirExpr,
    known_user_fns: &HashSet<&str>,
    str_fns: &HashSet<String>,
) -> bool {
    match &expr.kind {
        HirExprKind::StrInterp { .. } | HirExprKind::StrSlice { .. } => true,
        HirExprKind::Binary { op: BinOp::Add, .. } if expr.ty == Ty::Str => true,
        HirExprKind::Binary { lhs, rhs, .. } => {
            expr_allocates_strings_known(lhs, known_user_fns, str_fns)
                || expr_allocates_strings_known(rhs, known_user_fns, str_fns)
        }
        HirExprKind::Unary { operand, .. }
        | HirExprKind::Cast { expr: operand, .. }
        | HirExprKind::Field { base: operand, .. }
        | HirExprKind::VecLen { vec: operand }
        | HirExprKind::TableLen { table: operand, .. }
        | HirExprKind::StrLen { str_expr: operand } => {
            expr_allocates_strings_known(operand, known_user_fns, str_fns)
        }
        HirExprKind::Call { callee, args } => {
            let is_str_alloc_builtin = matches!(
                callee.as_str(),
                "str_from_byte"
                    | "fs_read_str"
                    | "fs_read_str_range"
                    | "json_get_str"
                    | "json_escape"
                    | "http_req_method"
                    | "http_req_path"
                    | "http_req_body"
                    | "http_post_local"
                    | "__rt_sha256_hex"
            );
            let callee_allocs = is_str_alloc_builtin
                || str_fns.contains(callee)
                || (!known_user_fns.is_empty()
                    && !known_user_fns.contains(callee.as_str())
                    && expr.ty == Ty::Str
                    && callee != "arg_str");
            callee_allocs
                || args
                    .iter()
                    .any(|(_, a)| expr_allocates_strings_known(a, known_user_fns, str_fns))
        }
        HirExprKind::StructLit { fields, .. } => fields
            .iter()
            .any(|(_, v)| expr_allocates_strings_known(v, known_user_fns, str_fns)),
        HirExprKind::EnumLit { payload, .. } => payload
            .iter()
            .any(|v| expr_allocates_strings_known(v, known_user_fns, str_fns)),
        HirExprKind::VecNew { capacity, .. } => capacity
            .as_deref()
            .is_some_and(|c| expr_allocates_strings_known(c, known_user_fns, str_fns)),
        HirExprKind::TableNew { capacity, .. } => {
            expr_allocates_strings_known(capacity, known_user_fns, str_fns)
        }
        HirExprKind::VecPush { vec, value } | HirExprKind::VecIndex { vec, index: value } => {
            expr_allocates_strings_known(vec, known_user_fns, str_fns)
                || expr_allocates_strings_known(value, known_user_fns, str_fns)
        }
        HirExprKind::TablePush { table, values, .. } => {
            expr_allocates_strings_known(table, known_user_fns, str_fns)
                || values
                    .iter()
                    .any(|v| expr_allocates_strings_known(v, known_user_fns, str_fns))
        }
        HirExprKind::TableColIndex { table, index, .. } => {
            expr_allocates_strings_known(table, known_user_fns, str_fns)
                || expr_allocates_strings_known(index, known_user_fns, str_fns)
        }
        HirExprKind::VecSlice { base, start, end } => {
            expr_allocates_strings_known(base, known_user_fns, str_fns)
                || expr_allocates_strings_known(start, known_user_fns, str_fns)
                || expr_allocates_strings_known(end, known_user_fns, str_fns)
        }
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            expr_allocates_strings_known(cond, known_user_fns, str_fns)
                || block_allocates_strings_known(then_block, known_user_fns, str_fns)
                || block_allocates_strings_known(else_block, known_user_fns, str_fns)
        }
        HirExprKind::Match { scrutinee, arms } => {
            expr_allocates_strings_known(scrutinee, known_user_fns, str_fns)
                || arms
                    .iter()
                    .any(|a| block_allocates_strings_known(&a.body, known_user_fns, str_fns))
        }
        HirExprKind::ParReduce { init, start, end, body, .. } => {
            expr_allocates_strings_known(init, known_user_fns, str_fns)
                || expr_allocates_strings_known(start, known_user_fns, str_fns)
                || expr_allocates_strings_known(end, known_user_fns, str_fns)
                || block_allocates_strings_known(body, known_user_fns, str_fns)
        }
        _ => false,
    }
}

/// Collects all variable names referenced anywhere in `ensures` postcondition expressions.
pub fn collect_ensures_vars(ensures: &[HirExpr]) -> HashSet<String> {
    let mut vars = HashSet::new();
    for e in ensures {
        collect_all_var_names_expr(e, &mut vars);
    }
    vars
}

/// Returns `true` iff `ty` transitively embeds a `Slice<T>` view (which can write through to an
/// outer backing buffer even without `mut` parameter mode!).
pub fn ty_contains_slice(
    ty: &Ty,
    structs: &HashMap<String, &HirStruct>,
    enums: &HashMap<String, &HirEnum>,
) -> bool {
    let mut visiting = HashSet::new();
    ty_contains_slice_inner(ty, structs, enums, &mut visiting)
}

fn ty_contains_slice_inner(
    ty: &Ty,
    structs: &HashMap<String, &HirStruct>,
    enums: &HashMap<String, &HirEnum>,
    visiting: &mut HashSet<String>,
) -> bool {
    match ty {
        Ty::Slice(_) => true,
        Ty::Vec(t) | Ty::Ref { inner: t, .. } => {
            ty_contains_slice_inner(t, structs, enums, visiting)
        }
        Ty::Map(k, v) => {
            ty_contains_slice_inner(k, structs, enums, visiting)
                || ty_contains_slice_inner(v, structs, enums, visiting)
        }
        Ty::Struct(sname) => {
            let key = format!("S:{}", sname);
            if !visiting.insert(key.clone()) {
                return false;
            }
            let has = structs.get(sname).is_some_and(|sd| {
                sd.fields
                    .iter()
                    .any(|(_, ft)| ty_contains_slice_inner(ft, structs, enums, visiting))
            });
            visiting.remove(&key);
            has
        }
        Ty::Enum(ename) => {
            let key = format!("E:{}", ename);
            if !visiting.insert(key.clone()) {
                return false;
            }
            let has = enums.get(ename).is_some_and(|ed| {
                ed.variants.iter().any(|(_, fs)| {
                    fs.iter()
                        .any(|ft| ty_contains_slice_inner(ft, structs, enums, visiting))
                })
            });
            visiting.remove(&key);
            has
        }
        _ => false,
    }
}

/// Returns `true` iff `ty` transitively embeds a mutable raw pointer (`MutPtr<T>`).
pub fn ty_contains_mut_ptr(
    ty: &Ty,
    structs: &HashMap<String, &HirStruct>,
    enums: &HashMap<String, &HirEnum>,
) -> bool {
    let mut visiting = HashSet::new();
    ty_contains_mut_ptr_inner(ty, structs, enums, &mut visiting)
}

fn ty_contains_mut_ptr_inner(
    ty: &Ty,
    structs: &HashMap<String, &HirStruct>,
    enums: &HashMap<String, &HirEnum>,
    visiting: &mut HashSet<String>,
) -> bool {
    match ty {
        Ty::Ptr { is_mut: true, .. } => true,
        Ty::Vec(t) | Ty::Slice(t) | Ty::Ref { inner: t, .. } => {
            ty_contains_mut_ptr_inner(t, structs, enums, visiting)
        }
        Ty::Map(k, v) => {
            ty_contains_mut_ptr_inner(k, structs, enums, visiting)
                || ty_contains_mut_ptr_inner(v, structs, enums, visiting)
        }
        Ty::Struct(sname) => {
            let key = format!("S:{}", sname);
            if !visiting.insert(key.clone()) {
                return false;
            }
            let has = structs.get(sname).is_some_and(|sd| {
                sd.fields
                    .iter()
                    .any(|(_, ft)| ty_contains_mut_ptr_inner(ft, structs, enums, visiting))
            });
            visiting.remove(&key);
            has
        }
        Ty::Enum(ename) => {
            let key = format!("E:{}", ename);
            if !visiting.insert(key.clone()) {
                return false;
            }
            let has = enums.get(ename).is_some_and(|ed| {
                ed.variants.iter().any(|(_, fs)| {
                    fs.iter()
                        .any(|ft| ty_contains_mut_ptr_inner(ft, structs, enums, visiting))
                })
            });
            visiting.remove(&key);
            has
        }
        _ => false,
    }
}

/// Returns `true` iff `ty` transitively embeds an interior-mutable `Map` pointer.
pub fn ty_contains_map(
    ty: &Ty,
    structs: &HashMap<String, &HirStruct>,
    enums: &HashMap<String, &HirEnum>,
) -> bool {
    let mut visiting = HashSet::new();
    ty_contains_map_inner(ty, structs, enums, &mut visiting)
}

fn ty_contains_map_inner(
    ty: &Ty,
    structs: &HashMap<String, &HirStruct>,
    enums: &HashMap<String, &HirEnum>,
    visiting: &mut HashSet<String>,
) -> bool {
    match ty {
        Ty::Map(_, _) => true,
        Ty::Vec(t) | Ty::Slice(t) | Ty::Ref { inner: t, .. } => {
            ty_contains_map_inner(t, structs, enums, visiting)
        }
        Ty::Struct(sname) => {
            let key = format!("S:{}", sname);
            if !visiting.insert(key.clone()) {
                return false;
            }
            let has = structs.get(sname).is_some_and(|sd| {
                sd.fields
                    .iter()
                    .any(|(_, ft)| ty_contains_map_inner(ft, structs, enums, visiting))
            });
            visiting.remove(&key);
            has
        }
        Ty::Enum(ename) => {
            let key = format!("E:{}", ename);
            if !visiting.insert(key.clone()) {
                return false;
            }
            let has = enums.get(ename).is_some_and(|ed| {
                ed.variants.iter().any(|(_, fs)| {
                    fs.iter()
                        .any(|ft| ty_contains_map_inner(ft, structs, enums, visiting))
                })
            });
            visiting.remove(&key);
            has
        }
        _ => false,
    }
}

/// Computes the exact set of `Var` expression `Span`s in `func` that are provably dead after
/// evaluation (same lexical scope as their declaration, unshadowed, never sliced into a `Slice<T>`,
/// single final occurrence in the block outside any subscope/loop/`ParReduce`, unique positive `Span`).
/// All other value copies of owning aggregates deep-clone via `@__zelo_clone_<ty>` so live bindings
/// never experience Use-After-Free.
pub fn compute_dead_move_spans(func: &HirFn) -> HashSet<Span> {
    let param_names: HashSet<&str> = func.params.iter().map(|p| p.name.as_str()).collect();
    let mut span_counts: HashMap<Span, usize> = HashMap::new();
    let mut decl_counts: HashMap<String, usize> = HashMap::new();
    let mut sliced_vars: HashSet<String> = HashSet::new();
    let mut ensures_vars: HashSet<String> = HashSet::new();

    for req in &func.requires {
        index_fn_expr(req, &mut span_counts, &mut decl_counts, &mut sliced_vars);
    }
    for ens in &func.ensures {
        index_fn_expr(ens, &mut span_counts, &mut decl_counts, &mut sliced_vars);
        collect_all_var_names_expr(ens, &mut ensures_vars);
    }
    index_fn_block(&func.body, &mut span_counts, &mut decl_counts, &mut sliced_vars);

    let mut dead_spans = HashSet::new();
    analyze_block_dead_moves(
        &func.body,
        &[],
        &param_names,
        &ensures_vars,
        &span_counts,
        &decl_counts,
        &sliced_vars,
        &mut dead_spans,
    );
    dead_spans
}

fn record_span(sp: Span, span_counts: &mut HashMap<Span, usize>) {
    if sp.line > 0 && sp.end > sp.start {
        *span_counts.entry(sp).or_insert(0) += 1;
    }
}

fn index_fn_block(
    blk: &HirBlock,
    span_counts: &mut HashMap<Span, usize>,
    decl_counts: &mut HashMap<String, usize>,
    sliced_vars: &mut HashSet<String>,
) {
    for stmt in &blk.stmts {
        match stmt {
            HirStmt::Let { name, value, .. } => {
                *decl_counts.entry(name.clone()).or_insert(0) += 1;
                index_fn_expr(value, span_counts, decl_counts, sliced_vars);
            }
            HirStmt::Assign { target, value, .. } => {
                index_fn_lvalue(target, span_counts, decl_counts, sliced_vars);
                index_fn_expr(value, span_counts, decl_counts, sliced_vars);
            }
            HirStmt::If { cond, then_block, else_block, .. } => {
                index_fn_expr(cond, span_counts, decl_counts, sliced_vars);
                index_fn_block(then_block, span_counts, decl_counts, sliced_vars);
                if let Some(eb) = else_block {
                    index_fn_block(eb, span_counts, decl_counts, sliced_vars);
                }
            }
            HirStmt::While { cond, body, .. } => {
                index_fn_expr(cond, span_counts, decl_counts, sliced_vars);
                index_fn_block(body, span_counts, decl_counts, sliced_vars);
            }
            HirStmt::ForRange { var, start, end, body, .. } => {
                *decl_counts.entry(var.clone()).or_insert(0) += 1;
                index_fn_expr(start, span_counts, decl_counts, sliced_vars);
                index_fn_expr(end, span_counts, decl_counts, sliced_vars);
                index_fn_block(body, span_counts, decl_counts, sliced_vars);
            }
            HirStmt::GpuFor2D { row_var, col_var, r_start, r_end, c_start, c_end, body, .. } => {
                *decl_counts.entry(row_var.clone()).or_insert(0) += 1;
                *decl_counts.entry(col_var.clone()).or_insert(0) += 1;
                index_fn_expr(r_start, span_counts, decl_counts, sliced_vars);
                index_fn_expr(r_end, span_counts, decl_counts, sliced_vars);
                index_fn_expr(c_start, span_counts, decl_counts, sliced_vars);
                index_fn_expr(c_end, span_counts, decl_counts, sliced_vars);
                index_fn_block(body, span_counts, decl_counts, sliced_vars);
            }
            HirStmt::Return { value: Some(v), .. }
            | HirStmt::Assert { cond: v, .. }
            | HirStmt::Expr(v) => {
                index_fn_expr(v, span_counts, decl_counts, sliced_vars);
            }
            HirStmt::Become { args, .. } => {
                for (_, a) in args {
                    index_fn_expr(a, span_counts, decl_counts, sliced_vars);
                }
            }
            _ => {}
        }
    }
    if let Some(t) = &blk.tail_expr {
        index_fn_expr(t, span_counts, decl_counts, sliced_vars);
    }
}

fn index_fn_lvalue(
    lv: &HirLValue,
    span_counts: &mut HashMap<Span, usize>,
    decl_counts: &mut HashMap<String, usize>,
    sliced_vars: &mut HashSet<String>,
) {
    match lv {
        HirLValue::Field { base, .. } => index_fn_lvalue(base, span_counts, decl_counts, sliced_vars),
        HirLValue::VecIndex { base, index, .. } => {
            index_fn_lvalue(base, span_counts, decl_counts, sliced_vars);
            index_fn_expr(index, span_counts, decl_counts, sliced_vars);
        }
        HirLValue::TableColIndex { index, .. } => {
            index_fn_expr(index, span_counts, decl_counts, sliced_vars);
        }
        HirLValue::SharedIndex { row, col, .. } => {
            index_fn_expr(row, span_counts, decl_counts, sliced_vars);
            if let Some(c) = col {
                index_fn_expr(c, span_counts, decl_counts, sliced_vars);
            }
        }
        HirLValue::Var { .. } => {}
    }
}

fn index_fn_expr(
    expr: &HirExpr,
    span_counts: &mut HashMap<Span, usize>,
    decl_counts: &mut HashMap<String, usize>,
    sliced_vars: &mut HashSet<String>,
) {
    record_span(expr.span, span_counts);
    match &expr.kind {
        HirExprKind::VecSlice { base, start, end } => {
            collect_all_var_names_expr(base, sliced_vars);
            index_fn_expr(base, span_counts, decl_counts, sliced_vars);
            index_fn_expr(start, span_counts, decl_counts, sliced_vars);
            index_fn_expr(end, span_counts, decl_counts, sliced_vars);
        }
        HirExprKind::Binary { lhs, rhs, .. } => {
            index_fn_expr(lhs, span_counts, decl_counts, sliced_vars);
            index_fn_expr(rhs, span_counts, decl_counts, sliced_vars);
        }
        HirExprKind::Unary { operand, .. }
        | HirExprKind::Cast { expr: operand, .. }
        | HirExprKind::Field { base: operand, .. }
        | HirExprKind::VecLen { vec: operand }
        | HirExprKind::TableLen { table: operand, .. }
        | HirExprKind::StrLen { str_expr: operand } => {
            index_fn_expr(operand, span_counts, decl_counts, sliced_vars);
        }
        HirExprKind::Call { args, .. } => {
            for (_, a) in args {
                index_fn_expr(a, span_counts, decl_counts, sliced_vars);
            }
        }
        HirExprKind::StructLit { fields, .. } => {
            for (_, fe) in fields {
                index_fn_expr(fe, span_counts, decl_counts, sliced_vars);
            }
        }
        HirExprKind::EnumLit { payload, .. } => {
            for pe in payload {
                index_fn_expr(pe, span_counts, decl_counts, sliced_vars);
            }
        }
        HirExprKind::VecNew { capacity, .. } => {
            if let Some(c) = capacity {
                index_fn_expr(c, span_counts, decl_counts, sliced_vars);
            }
        }
        HirExprKind::TableNew { capacity, .. } => {
            index_fn_expr(capacity, span_counts, decl_counts, sliced_vars);
        }
        HirExprKind::VecPush { vec, value } | HirExprKind::VecIndex { vec, index: value } => {
            index_fn_expr(vec, span_counts, decl_counts, sliced_vars);
            index_fn_expr(value, span_counts, decl_counts, sliced_vars);
        }
        HirExprKind::TablePush { table, values, .. } => {
            index_fn_expr(table, span_counts, decl_counts, sliced_vars);
            for v in values {
                index_fn_expr(v, span_counts, decl_counts, sliced_vars);
            }
        }
        HirExprKind::TableColIndex { table, index, .. } => {
            index_fn_expr(table, span_counts, decl_counts, sliced_vars);
            index_fn_expr(index, span_counts, decl_counts, sliced_vars);
        }
        HirExprKind::SharedIndex { row, col, .. } => {
            index_fn_expr(row, span_counts, decl_counts, sliced_vars);
            if let Some(c) = col {
                index_fn_expr(c, span_counts, decl_counts, sliced_vars);
            }
        }
        HirExprKind::StrSlice { base, start, end } => {
            index_fn_expr(base, span_counts, decl_counts, sliced_vars);
            index_fn_expr(start, span_counts, decl_counts, sliced_vars);
            index_fn_expr(end, span_counts, decl_counts, sliced_vars);
        }
        HirExprKind::StrInterp { parts } => {
            for p in parts {
                if let HirInterpPart::Expr(e) = p {
                    index_fn_expr(e, span_counts, decl_counts, sliced_vars);
                }
            }
        }
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            index_fn_expr(cond, span_counts, decl_counts, sliced_vars);
            index_fn_block(then_block, span_counts, decl_counts, sliced_vars);
            index_fn_block(else_block, span_counts, decl_counts, sliced_vars);
        }
        HirExprKind::Match { scrutinee, arms } => {
            index_fn_expr(scrutinee, span_counts, decl_counts, sliced_vars);
            for arm in arms {
                if let HirPattern::Variant { bindings, .. } = &arm.pattern {
                    for (bname, _) in bindings {
                        if bname != "_" {
                            *decl_counts.entry(bname.clone()).or_insert(0) += 1;
                        }
                    }
                }
                index_fn_block(&arm.body, span_counts, decl_counts, sliced_vars);
            }
        }
        HirExprKind::ParReduce { var, init, start, end, body, .. } => {
            *decl_counts.entry(var.clone()).or_insert(0) += 1;
            index_fn_expr(init, span_counts, decl_counts, sliced_vars);
            index_fn_expr(start, span_counts, decl_counts, sliced_vars);
            index_fn_expr(end, span_counts, decl_counts, sliced_vars);
            index_fn_block(body, span_counts, decl_counts, sliced_vars);
        }
        _ => {}
    }
}

fn collect_all_var_names_expr(expr: &HirExpr, out: &mut HashSet<String>) {
    match &expr.kind {
        HirExprKind::Var(n) => {
            out.insert(n.clone());
        }
        HirExprKind::Binary { lhs, rhs, .. }
        | HirExprKind::VecPush { vec: lhs, value: rhs }
        | HirExprKind::VecIndex { vec: lhs, index: rhs }
        | HirExprKind::TableColIndex { table: lhs, index: rhs, .. } => {
            collect_all_var_names_expr(lhs, out);
            collect_all_var_names_expr(rhs, out);
        }
        HirExprKind::SharedIndex { row, col, .. } => {
            collect_all_var_names_expr(row, out);
            if let Some(c) = col {
                collect_all_var_names_expr(c, out);
            }
        }
        HirExprKind::Unary { operand, .. }
        | HirExprKind::Cast { expr: operand, .. }
        | HirExprKind::Field { base: operand, .. }
        | HirExprKind::VecLen { vec: operand }
        | HirExprKind::TableLen { table: operand, .. }
        | HirExprKind::StrLen { str_expr: operand } => {
            collect_all_var_names_expr(operand, out);
        }
        HirExprKind::Call { args, .. } => {
            for (_, a) in args {
                collect_all_var_names_expr(a, out);
            }
        }
        HirExprKind::StructLit { fields, .. } => {
            for (_, fe) in fields {
                collect_all_var_names_expr(fe, out);
            }
        }
        HirExprKind::EnumLit { payload, .. } | HirExprKind::TablePush { values: payload, .. } => {
            for pe in payload {
                collect_all_var_names_expr(pe, out);
            }
        }
        HirExprKind::VecSlice { base, start, end } | HirExprKind::StrSlice { base, start, end } => {
            collect_all_var_names_expr(base, out);
            collect_all_var_names_expr(start, out);
            collect_all_var_names_expr(end, out);
        }
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            collect_all_var_names_expr(cond, out);
            collect_all_var_names_block(then_block, out);
            collect_all_var_names_block(else_block, out);
        }
        HirExprKind::Match { scrutinee, arms } => {
            collect_all_var_names_expr(scrutinee, out);
            for arm in arms {
                collect_all_var_names_block(&arm.body, out);
            }
        }
        HirExprKind::StrInterp { parts } => {
            for p in parts {
                if let HirInterpPart::Expr(e) = p {
                    collect_all_var_names_expr(e, out);
                }
            }
        }
        HirExprKind::ParReduce { init, start, end, body, .. } => {
            collect_all_var_names_expr(init, out);
            collect_all_var_names_expr(start, out);
            collect_all_var_names_expr(end, out);
            collect_all_var_names_block(body, out);
        }
        _ => {}
    }
}

fn collect_all_var_names_block(blk: &HirBlock, out: &mut HashSet<String>) {
    for s in &blk.stmts {
        match s {
            HirStmt::Let { value, .. }
            | HirStmt::Assign { value, .. }
            | HirStmt::Expr(value)
            | HirStmt::Assert { cond: value, .. }
            | HirStmt::Return { value: Some(value), .. } => collect_all_var_names_expr(value, out),
            HirStmt::If { cond, then_block, else_block, .. } => {
                collect_all_var_names_expr(cond, out);
                collect_all_var_names_block(then_block, out);
                if let Some(eb) = else_block {
                    collect_all_var_names_block(eb, out);
                }
            }
            HirStmt::While { cond, body, .. } => {
                collect_all_var_names_expr(cond, out);
                collect_all_var_names_block(body, out);
            }
            HirStmt::ForRange { start, end, body, .. } => {
                collect_all_var_names_expr(start, out);
                collect_all_var_names_expr(end, out);
                collect_all_var_names_block(body, out);
            }
            HirStmt::GpuFor2D { body, .. } => collect_all_var_names_block(body, out),
            HirStmt::Become { args, .. } => {
                for (_, a) in args {
                    collect_all_var_names_expr(a, out);
                }
            }
            _ => {}
        }
    }
    if let Some(t) = &blk.tail_expr {
        collect_all_var_names_expr(t, out);
    }
}

/// `(rvalue_var_span_if_var_expr, in_subscope_or_loop)`
type VarMention = (Option<Span>, bool);

#[allow(clippy::too_many_arguments)]
fn analyze_block_dead_moves(
    blk: &HirBlock,
    arm_bindings: &[String],
    param_names: &HashSet<&str>,
    ensures_vars: &HashSet<String>,
    span_counts: &HashMap<Span, usize>,
    decl_counts: &HashMap<String, usize>,
    sliced_vars: &HashSet<String>,
    dead_spans: &mut HashSet<Span>,
) {
    let check_candidate = |name: &str, after_stmts: &[HirStmt], tail: Option<&HirExpr>, out: &mut HashSet<Span>| {
        if param_names.contains(name)
            || ensures_vars.contains(name)
            || sliced_vars.contains(name)
            || decl_counts.get(name).copied() != Some(1)
        {
            return;
        }
        let mut tail_mentions = Vec::new();
        if let Some(t) = tail {
            collect_mentions_expr(t, name, false, &mut tail_mentions);
        }
        if !tail_mentions.is_empty() {
            if tail_mentions.len() == 1 {
                if let (Some(sp), false) = tail_mentions[0] {
                    if span_counts.get(&sp).copied() == Some(1) {
                        out.insert(sp);
                    }
                }
            }
            return;
        }
        for stmt in after_stmts.iter().rev() {
            let mut m = Vec::new();
            collect_mentions_stmt(stmt, name, false, &mut m);
            if !m.is_empty() {
                if m.len() == 1 {
                    if let (Some(sp), false) = m[0] {
                        if span_counts.get(&sp).copied() == Some(1) {
                            out.insert(sp);
                        }
                    }
                }
                return;
            }
        }
    };

    for bname in arm_bindings {
        check_candidate(bname, &blk.stmts, blk.tail_expr.as_deref(), dead_spans);
    }

    for (idx, stmt) in blk.stmts.iter().enumerate() {
        if let HirStmt::Let { name, .. } = stmt {
            check_candidate(
                name,
                &blk.stmts[(idx + 1)..],
                blk.tail_expr.as_deref(),
                dead_spans,
            );
        }
        recurse_stmt_blocks(
            stmt,
            param_names,
            ensures_vars,
            span_counts,
            decl_counts,
            sliced_vars,
            dead_spans,
        );
    }
    if let Some(t) = &blk.tail_expr {
        recurse_expr_blocks(
            t,
            param_names,
            ensures_vars,
            span_counts,
            decl_counts,
            sliced_vars,
            dead_spans,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn recurse_stmt_blocks(
    stmt: &HirStmt,
    param_names: &HashSet<&str>,
    ensures_vars: &HashSet<String>,
    span_counts: &HashMap<Span, usize>,
    decl_counts: &HashMap<String, usize>,
    sliced_vars: &HashSet<String>,
    dead_spans: &mut HashSet<Span>,
) {
    match stmt {
        HirStmt::Let { value, .. }
        | HirStmt::Assign { value, .. }
        | HirStmt::Expr(value)
        | HirStmt::Assert { cond: value, .. }
        | HirStmt::Return { value: Some(value), .. } => {
            recurse_expr_blocks(
                value,
                param_names,
                ensures_vars,
                span_counts,
                decl_counts,
                sliced_vars,
                dead_spans,
            );
        }
        HirStmt::If { cond, then_block, else_block, .. } => {
            recurse_expr_blocks(
                cond,
                param_names,
                ensures_vars,
                span_counts,
                decl_counts,
                sliced_vars,
                dead_spans,
            );
            analyze_block_dead_moves(
                then_block,
                &[],
                param_names,
                ensures_vars,
                span_counts,
                decl_counts,
                sliced_vars,
                dead_spans,
            );
            if let Some(eb) = else_block {
                analyze_block_dead_moves(
                    eb,
                    &[],
                    param_names,
                    ensures_vars,
                    span_counts,
                    decl_counts,
                    sliced_vars,
                    dead_spans,
                );
            }
        }
        HirStmt::While { cond, body, .. } => {
            recurse_expr_blocks(
                cond,
                param_names,
                ensures_vars,
                span_counts,
                decl_counts,
                sliced_vars,
                dead_spans,
            );
            analyze_block_dead_moves(
                body,
                &[],
                param_names,
                ensures_vars,
                span_counts,
                decl_counts,
                sliced_vars,
                dead_spans,
            );
        }
        HirStmt::ForRange { start, end, body, .. } => {
            recurse_expr_blocks(start, param_names, ensures_vars, span_counts, decl_counts, sliced_vars, dead_spans);
            recurse_expr_blocks(end, param_names, ensures_vars, span_counts, decl_counts, sliced_vars, dead_spans);
            analyze_block_dead_moves(
                body,
                &[],
                param_names,
                ensures_vars,
                span_counts,
                decl_counts,
                sliced_vars,
                dead_spans,
            );
        }
        HirStmt::GpuFor2D { body, .. } => {
            analyze_block_dead_moves(
                body,
                &[],
                param_names,
                ensures_vars,
                span_counts,
                decl_counts,
                sliced_vars,
                dead_spans,
            );
        }
        HirStmt::Become { args, .. } => {
            for (_, a) in args {
                recurse_expr_blocks(a, param_names, ensures_vars, span_counts, decl_counts, sliced_vars, dead_spans);
            }
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn recurse_expr_blocks(
    expr: &HirExpr,
    param_names: &HashSet<&str>,
    ensures_vars: &HashSet<String>,
    span_counts: &HashMap<Span, usize>,
    decl_counts: &HashMap<String, usize>,
    sliced_vars: &HashSet<String>,
    dead_spans: &mut HashSet<Span>,
) {
    match &expr.kind {
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            recurse_expr_blocks(cond, param_names, ensures_vars, span_counts, decl_counts, sliced_vars, dead_spans);
            analyze_block_dead_moves(then_block, &[], param_names, ensures_vars, span_counts, decl_counts, sliced_vars, dead_spans);
            analyze_block_dead_moves(else_block, &[], param_names, ensures_vars, span_counts, decl_counts, sliced_vars, dead_spans);
        }
        HirExprKind::Match { scrutinee, arms } => {
            recurse_expr_blocks(scrutinee, param_names, ensures_vars, span_counts, decl_counts, sliced_vars, dead_spans);
            for arm in arms {
                let mut bnames = Vec::new();
                if let HirPattern::Variant { bindings, .. } = &arm.pattern {
                    for (bn, _) in bindings {
                        if bn != "_" {
                            bnames.push(bn.clone());
                        }
                    }
                }
                analyze_block_dead_moves(&arm.body, &bnames, param_names, ensures_vars, span_counts, decl_counts, sliced_vars, dead_spans);
            }
        }
        HirExprKind::Binary { lhs, rhs, .. }
        | HirExprKind::VecPush { vec: lhs, value: rhs }
        | HirExprKind::VecIndex { vec: lhs, index: rhs }
        | HirExprKind::TableColIndex { table: lhs, index: rhs, .. } => {
            recurse_expr_blocks(lhs, param_names, ensures_vars, span_counts, decl_counts, sliced_vars, dead_spans);
            recurse_expr_blocks(rhs, param_names, ensures_vars, span_counts, decl_counts, sliced_vars, dead_spans);
        }
        HirExprKind::Unary { operand, .. }
        | HirExprKind::Cast { expr: operand, .. }
        | HirExprKind::Field { base: operand, .. }
        | HirExprKind::VecLen { vec: operand }
        | HirExprKind::TableLen { table: operand, .. }
        | HirExprKind::StrLen { str_expr: operand } => {
            recurse_expr_blocks(operand, param_names, ensures_vars, span_counts, decl_counts, sliced_vars, dead_spans);
        }
        HirExprKind::Call { args, .. } => {
            for (_, a) in args {
                recurse_expr_blocks(a, param_names, ensures_vars, span_counts, decl_counts, sliced_vars, dead_spans);
            }
        }
        HirExprKind::StructLit { fields, .. } => {
            for (_, fe) in fields {
                recurse_expr_blocks(fe, param_names, ensures_vars, span_counts, decl_counts, sliced_vars, dead_spans);
            }
        }
        HirExprKind::EnumLit { payload, .. } => {
            for pe in payload {
                recurse_expr_blocks(pe, param_names, ensures_vars, span_counts, decl_counts, sliced_vars, dead_spans);
            }
        }
        _ => {}
    }
}

fn collect_mentions_stmt(
    stmt: &HirStmt,
    target: &str,
    in_subscope: bool,
    out: &mut Vec<VarMention>,
) {
    match stmt {
        HirStmt::Let { value, .. }
        | HirStmt::Expr(value)
        | HirStmt::Assert { cond: value, .. }
        | HirStmt::Return { value: Some(value), .. } => {
            collect_mentions_expr(value, target, in_subscope, out);
        }
        HirStmt::Assign { target: lv, value, .. } => {
            collect_mentions_lvalue(lv, target, in_subscope, out);
            collect_mentions_expr(value, target, in_subscope, out);
        }
        HirStmt::If { cond, then_block, else_block, .. } => {
            collect_mentions_expr(cond, target, in_subscope, out);
            collect_mentions_block(then_block, target, true, out);
            if let Some(eb) = else_block {
                collect_mentions_block(eb, target, true, out);
            }
        }
        HirStmt::While { cond, body, .. } => {
            collect_mentions_expr(cond, target, true, out);
            collect_mentions_block(body, target, true, out);
        }
        HirStmt::ForRange { start, end, body, .. } => {
            collect_mentions_expr(start, target, in_subscope, out);
            collect_mentions_expr(end, target, in_subscope, out);
            collect_mentions_block(body, target, true, out);
        }
        HirStmt::GpuFor2D { r_start, r_end, c_start, c_end, body, .. } => {
            collect_mentions_expr(r_start, target, in_subscope, out);
            collect_mentions_expr(r_end, target, in_subscope, out);
            collect_mentions_expr(c_start, target, in_subscope, out);
            collect_mentions_expr(c_end, target, in_subscope, out);
            collect_mentions_block(body, target, true, out);
        }
        HirStmt::Become { args, .. } => {
            for (_, a) in args {
                collect_mentions_expr(a, target, in_subscope, out);
            }
        }
        _ => {}
    }
}

fn collect_mentions_block(
    blk: &HirBlock,
    target: &str,
    in_subscope: bool,
    out: &mut Vec<VarMention>,
) {
    for s in &blk.stmts {
        collect_mentions_stmt(s, target, in_subscope, out);
    }
    if let Some(t) = &blk.tail_expr {
        collect_mentions_expr(t, target, in_subscope, out);
    }
}

fn collect_mentions_lvalue(
    lv: &HirLValue,
    target: &str,
    in_subscope: bool,
    out: &mut Vec<VarMention>,
) {
    match lv {
        HirLValue::Var { name, .. } => {
            if name == target {
                out.push((None, in_subscope));
            }
        }
        HirLValue::Field { base, .. } => collect_mentions_lvalue(base, target, in_subscope, out),
        HirLValue::VecIndex { base, index, .. } => {
            collect_mentions_lvalue(base, target, in_subscope, out);
            collect_mentions_expr(index, target, in_subscope, out);
        }
        HirLValue::TableColIndex { table_var, index, .. } => {
            if table_var == target {
                out.push((None, in_subscope));
            }
            collect_mentions_expr(index, target, in_subscope, out);
        }
        HirLValue::SharedIndex { row, col, .. } => {
            collect_mentions_expr(row, target, in_subscope, out);
            if let Some(c) = col {
                collect_mentions_expr(c, target, in_subscope, out);
            }
        }
    }
}

fn collect_mentions_expr(
    expr: &HirExpr,
    target: &str,
    in_subscope: bool,
    out: &mut Vec<VarMention>,
) {
    match &expr.kind {
        HirExprKind::Var(n) => {
            if n == target {
                out.push((Some(expr.span), in_subscope));
            }
        }
        HirExprKind::Binary { lhs, rhs, .. }
        | HirExprKind::VecPush { vec: lhs, value: rhs }
        | HirExprKind::VecIndex { vec: lhs, index: rhs }
        | HirExprKind::TableColIndex { table: lhs, index: rhs, .. } => {
            collect_mentions_expr(lhs, target, in_subscope, out);
            collect_mentions_expr(rhs, target, in_subscope, out);
        }
        HirExprKind::SharedIndex { row, col, .. } => {
            collect_mentions_expr(row, target, in_subscope, out);
            if let Some(c) = col {
                collect_mentions_expr(c, target, in_subscope, out);
            }
        }
        HirExprKind::Unary { operand, .. }
        | HirExprKind::Cast { expr: operand, .. }
        | HirExprKind::Field { base: operand, .. }
        | HirExprKind::VecLen { vec: operand }
        | HirExprKind::TableLen { table: operand, .. }
        | HirExprKind::StrLen { str_expr: operand } => {
            collect_mentions_expr(operand, target, in_subscope, out);
        }
        HirExprKind::Call { args, .. } => {
            for (_, a) in args {
                collect_mentions_expr(a, target, in_subscope, out);
            }
        }
        HirExprKind::StructLit { fields, .. } => {
            for (_, fe) in fields {
                collect_mentions_expr(fe, target, in_subscope, out);
            }
        }
        HirExprKind::EnumLit { payload, .. } => {
            for pe in payload {
                collect_mentions_expr(pe, target, in_subscope, out);
            }
        }
        HirExprKind::VecNew { capacity, .. } => {
            if let Some(c) = capacity {
                collect_mentions_expr(c, target, in_subscope, out);
            }
        }
        HirExprKind::TableNew { capacity, .. } => {
            collect_mentions_expr(capacity, target, in_subscope, out);
        }
        HirExprKind::TablePush { table, values, .. } => {
            collect_mentions_expr(table, target, in_subscope, out);
            for v in values {
                collect_mentions_expr(v, target, in_subscope, out);
            }
        }
        HirExprKind::VecSlice { base, start, end } | HirExprKind::StrSlice { base, start, end } => {
            collect_mentions_expr(base, target, in_subscope, out);
            collect_mentions_expr(start, target, in_subscope, out);
            collect_mentions_expr(end, target, in_subscope, out);
        }
        HirExprKind::StrInterp { parts } => {
            for p in parts {
                if let HirInterpPart::Expr(e) = p {
                    collect_mentions_expr(e, target, in_subscope, out);
                }
            }
        }
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            collect_mentions_expr(cond, target, in_subscope, out);
            collect_mentions_block(then_block, target, true, out);
            collect_mentions_block(else_block, target, true, out);
        }
        HirExprKind::Match { scrutinee, arms } => {
            collect_mentions_expr(scrutinee, target, in_subscope, out);
            for arm in arms {
                collect_mentions_block(&arm.body, target, true, out);
            }
        }
        HirExprKind::ParReduce { init, start, end, body, .. } => {
            collect_mentions_expr(init, target, in_subscope, out);
            collect_mentions_expr(start, target, in_subscope, out);
            collect_mentions_expr(end, target, in_subscope, out);
            collect_mentions_block(body, target, true, out);
        }
        _ => {}
    }
}
