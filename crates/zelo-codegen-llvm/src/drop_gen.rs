use std::collections::{HashMap, HashSet};
use std::fmt::Write;

use zelo_syntax::ast::BinOp;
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
        Ty::Str | Ty::Ref { .. } | Ty::Map(_, _) => "ptr".into(),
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
        Ty::I64 | Ty::U64 | Ty::F64 | Ty::Str | Ty::Ref { .. } | Ty::Map(_, _) | Ty::SharedTile { .. } => {
            (8, 8)
        }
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

/// Deduplicating registry that emits recursive `@__zelo_drop_<ty>(ptr)` and
/// `@__zelo_disarm_<ty>(ptr)` helper functions in LLVM IR.
#[derive(Default)]
pub struct DropGlueRegistry {
    emitted_drop: HashSet<String>,
    emitted_disarm: HashSet<String>,
    pub ir: String,
}

impl DropGlueRegistry {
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

/// Collects all local `let`/`var` binding names declared inside `func.body` (excluding parameters)
/// so `block_may_escape_str` permits function-scoped string arenas when local `var s: str` is mutated.
pub fn collect_fn_local_names(func: &HirFn) -> HashSet<String> {
    let param_names: HashSet<&str> = func.params.iter().map(|p| p.name.as_str()).collect();
    let mut locals = HashSet::new();
    collect_locals_in_block(&func.body, &param_names, &mut locals);
    locals
}

fn collect_locals_in_block(
    blk: &HirBlock,
    param_names: &HashSet<&str>,
    out: &mut HashSet<String>,
) {
    for stmt in &blk.stmts {
        match stmt {
            HirStmt::Let { name, value, .. } => {
                let aliases_param =
                    matches!(&value.kind, HirExprKind::Var(n) if param_names.contains(n.as_str()));
                if !param_names.contains(name.as_str()) && !aliases_param {
                    out.insert(name.clone());
                }
            }
            HirStmt::If { then_block, else_block, .. } => {
                collect_locals_in_block(then_block, param_names, out);
                if let Some(eb) = else_block {
                    collect_locals_in_block(eb, param_names, out);
                }
            }
            HirStmt::While { body, .. }
            | HirStmt::ForRange { body, .. }
            | HirStmt::GpuFor2D { body, .. } => {
                collect_locals_in_block(body, param_names, out);
            }
            _ => {}
        }
    }
}

/// Finds `var v` Vec variables that are copied by value into another binding AND THEN subsequently
/// mutated via `v.push(...)` (so `v` retains ownership on copy rather than transferring ownership).
pub fn vars_pushed_after_value_copy(func: &HirFn) -> HashSet<String> {
    let mut copied = HashSet::new();
    let mut pinned_owners = HashSet::new();
    scan_push_after_copy_block(&func.body, &mut copied, &mut pinned_owners);
    pinned_owners
}

fn scan_push_after_copy_block(
    blk: &HirBlock,
    copied: &mut HashSet<String>,
    pinned: &mut HashSet<String>,
) {
    for stmt in &blk.stmts {
        match stmt {
            HirStmt::Let { value, .. } => {
                if let HirExprKind::Var(n) = &value.kind {
                    if matches!(value.ty, Ty::Vec(_)) {
                        copied.insert(n.clone());
                    }
                }
                scan_push_after_copy_expr(value, copied, pinned);
            }
            HirStmt::Assign { target, value, .. } => {
                if let HirLValue::Var { name, .. } = target {
                    copied.remove(name);
                }
                if let HirExprKind::Var(n) = &value.kind {
                    if matches!(value.ty, Ty::Vec(_)) {
                        copied.insert(n.clone());
                    }
                }
                scan_push_after_copy_expr(value, copied, pinned);
            }
            HirStmt::If { cond, then_block, else_block, .. } => {
                scan_push_after_copy_expr(cond, copied, pinned);
                scan_push_after_copy_block(then_block, copied, pinned);
                if let Some(eb) = else_block {
                    scan_push_after_copy_block(eb, copied, pinned);
                }
            }
            HirStmt::While { cond, body, .. } => {
                scan_push_after_copy_expr(cond, copied, pinned);
                scan_push_after_copy_block(body, copied, pinned);
                // Second pass over loop body catches copy-after-push across iterations
                scan_push_after_copy_block(body, copied, pinned);
            }
            HirStmt::ForRange { start, end, body, .. } => {
                scan_push_after_copy_expr(start, copied, pinned);
                scan_push_after_copy_expr(end, copied, pinned);
                scan_push_after_copy_block(body, copied, pinned);
                scan_push_after_copy_block(body, copied, pinned);
            }
            HirStmt::Expr(e) | HirStmt::Assert { cond: e, .. } | HirStmt::Return { value: Some(e), .. } => {
                scan_push_after_copy_expr(e, copied, pinned);
            }
            _ => {}
        }
    }
    if let Some(t) = &blk.tail_expr {
        scan_push_after_copy_expr(t, copied, pinned);
    }
}

fn scan_push_after_copy_expr(
    expr: &HirExpr,
    copied: &mut HashSet<String>,
    pinned: &mut HashSet<String>,
) {
    match &expr.kind {
        HirExprKind::VecPush { vec, value } => {
            if let HirExprKind::Var(n) = &vec.kind {
                if copied.contains(n) {
                    pinned.insert(n.clone());
                }
            }
            if let HirExprKind::Var(n) = &value.kind {
                if matches!(value.ty, Ty::Vec(_)) {
                    copied.insert(n.clone());
                }
            }
            scan_push_after_copy_expr(value, copied, pinned);
        }
        HirExprKind::StructLit { fields, .. } => {
            for (_, fe) in fields {
                if let HirExprKind::Var(n) = &fe.kind {
                    if matches!(fe.ty, Ty::Vec(_)) {
                        copied.insert(n.clone());
                    }
                }
                scan_push_after_copy_expr(fe, copied, pinned);
            }
        }
        HirExprKind::EnumLit { payload, .. } => {
            for pe in payload {
                if let HirExprKind::Var(n) = &pe.kind {
                    if matches!(pe.ty, Ty::Vec(_)) {
                        copied.insert(n.clone());
                    }
                }
                scan_push_after_copy_expr(pe, copied, pinned);
            }
        }
        HirExprKind::Binary { lhs, rhs, .. } => {
            scan_push_after_copy_expr(lhs, copied, pinned);
            scan_push_after_copy_expr(rhs, copied, pinned);
        }
        HirExprKind::Unary { operand, .. } | HirExprKind::Cast { expr: operand, .. } => {
            scan_push_after_copy_expr(operand, copied, pinned);
        }
        HirExprKind::Call { args, .. } => {
            for (_, a) in args {
                scan_push_after_copy_expr(a, copied, pinned);
            }
        }
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            scan_push_after_copy_expr(cond, copied, pinned);
            scan_push_after_copy_block(then_block, copied, pinned);
            scan_push_after_copy_block(else_block, copied, pinned);
        }
        HirExprKind::Match { scrutinee, arms } => {
            scan_push_after_copy_expr(scrutinee, copied, pinned);
            for a in arms {
                scan_push_after_copy_block(&a.body, copied, pinned);
            }
        }
        _ => {}
    }
}
