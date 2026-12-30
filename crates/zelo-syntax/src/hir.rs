use std::collections::{HashMap, HashSet};

use crate::ast::*;
use crate::diag::{Diagnostic, Span};

/// Concrete monomorphized type after parametric generic instantiation.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Ty {
    I64,
    I32,
    U64,
    U32,
    U8,
    F64,
    F32,
    F16,
    Bool,
    Str,
    Void,
    Vec(Box<Ty>),
    Map(Box<Ty>, Box<Ty>),
    Slice(Box<Ty>),
    Ptr { inner: Box<Ty>, is_mut: bool },
    Ref { inner: Box<Ty>, is_mut: bool },
    Struct(String),
    Enum(String),
    Table(String),
    SharedTile { elem: Box<Ty>, rows: usize, cols: Option<usize> },
}

impl Ty {
    pub fn is_int(&self) -> bool {
        matches!(self, Ty::I64 | Ty::I32 | Ty::U64 | Ty::U32 | Ty::U8)
    }

    pub fn is_unsigned(&self) -> bool {
        matches!(self, Ty::U8 | Ty::U32 | Ty::U64)
    }

    pub fn is_float(&self) -> bool {
        matches!(self, Ty::F64 | Ty::F32 | Ty::F16)
    }

    pub fn is_scalar(&self) -> bool {
        self.is_int() || self.is_float() || matches!(self, Ty::Bool)
    }

    pub fn mangle(&self) -> String {
        match self {
            Ty::I64 => "i64".into(),
            Ty::I32 => "i32".into(),
            Ty::U64 => "u64".into(),
            Ty::U32 => "u32".into(),
            Ty::U8 => "u8".into(),
            Ty::F64 => "f64".into(),
            Ty::F32 => "f32".into(),
            Ty::F16 => "f16".into(),
            Ty::Bool => "bool".into(),
            Ty::Str => "str".into(),
            Ty::Void => "void".into(),
            Ty::Vec(t) => format!("Vec_{}", t.mangle()),
            Ty::Map(k, v) => format!("Map_{}_{}", k.mangle(), v.mangle()),
            Ty::Slice(t) => format!("Slice_{}", t.mangle()),
            Ty::Ptr { inner, is_mut } => {
                if *is_mut {
                    format!("MutPtr_{}", inner.mangle())
                } else {
                    format!("Ptr_{}", inner.mangle())
                }
            }
            Ty::Ref { inner, is_mut } => {
                if *is_mut {
                    format!("RefMut_{}", inner.mangle())
                } else {
                    format!("Ref_{}", inner.mangle())
                }
            }
            Ty::Struct(s) | Ty::Enum(s) | Ty::Table(s) => s.clone(),
            Ty::SharedTile { elem, rows, cols } => match cols {
                Some(c) => format!("Shared_{}_{}x{}", elem.mangle(), rows, c),
                None => format!("Shared_{}_{}", elem.mangle(), rows),
            },
        }
    }

    pub fn byte_size(&self) -> usize {
        match self {
            Ty::Void => 0,
            Ty::Bool | Ty::U8 => 1,
            Ty::F16 => 2,
            Ty::I32 | Ty::U32 | Ty::F32 => 4,
            Ty::I64
            | Ty::U64
            | Ty::F64
            | Ty::Str
            | Ty::Ptr { .. }
            | Ty::Ref { .. }
            | Ty::Map(_, _) => 8,
            Ty::Slice(_) => 16,
            Ty::Vec(_) => 24,
            Ty::Struct(_) | Ty::Enum(_) | Ty::Table(_) | Ty::SharedTile { .. } => 8,
        }
    }
}

#[derive(Debug, Clone)]
pub struct HirStruct {
    pub name: String,
    pub fields: Vec<(String, Ty)>,
}

#[derive(Debug, Clone)]
pub struct HirEnum {
    pub name: String,
    pub variants: Vec<(String, Vec<Ty>)>,
}

#[derive(Debug, Clone)]
pub struct HirTable {
    pub name: String,
    pub columns: Vec<(String, Ty)>,
}

#[derive(Debug, Clone)]
pub struct HirConst {
    pub name: String,
    pub ty: Ty,
    pub value: HirExpr,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct HirParam {
    pub name: String,
    pub mode: ParamMode,
    pub ty: Ty,
    pub split_fields: Vec<String>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct HirFn {
    pub name: String,
    pub is_pub: bool,
    pub params: Vec<HirParam>,
    pub ret_ty: Ty,
    pub provenance_of: Vec<String>,
    pub effects: Vec<String>,
    pub requires: Vec<HirExpr>,
    pub ensures: Vec<HirExpr>,
    pub specialize: bool,
    pub is_test: bool,
    pub is_bench: bool,
    pub package_origin: Option<String>,
    pub allowed_caps: Option<Vec<String>>,
    pub effect_insert_pos: Option<usize>,
    pub body: HirBlock,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct HirExternFn {
    pub name: String,
    pub c_symbol: String,
    pub is_pub: bool,
    pub link_libs: Vec<String>,
    pub link_frameworks: Vec<String>,
    pub params: Vec<HirParam>,
    pub ret_ty: Ty,
    pub package_origin: Option<String>,
    pub allowed_caps: Option<Vec<String>>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct HirProgram {
    pub consts: Vec<HirConst>,
    pub structs: Vec<HirStruct>,
    pub enums: Vec<HirEnum>,
    pub tables: Vec<HirTable>,
    pub extern_fns: Vec<HirExternFn>,
    pub functions: Vec<HirFn>,
    pub generic_map_fns: HashMap<(Ty, Ty), (String, String)>,
    pub user_effects: HashSet<String>,
}

#[derive(Debug, Clone)]
pub struct HirBlock {
    pub stmts: Vec<HirStmt>,
    pub tail_expr: Option<Box<HirExpr>>,
    pub ty: Ty,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub enum HirLValue {
    Var { name: String, ty: Ty, span: Span },
    Field { base: Box<HirLValue>, field: String, ty: Ty, span: Span },
    TableColIndex {
        table_var: String,
        table_name: String,
        col: String,
        col_idx: usize,
        elem_ty: Ty,
        index: HirExpr,
        span: Span,
    },
    VecIndex {
        base: Box<HirLValue>,
        elem_ty: Ty,
        index: HirExpr,
        span: Span,
    },
    SharedIndex {
        name: String,
        elem_ty: Ty,
        row: HirExpr,
        col: Option<HirExpr>,
        span: Span,
    },
}

#[derive(Debug, Clone)]
pub enum HirPattern {
    Variant {
        enum_name: String,
        tag: usize,
        bindings: Vec<(String, Ty)>,
    },
    IntLit(i64),
    BoolLit(bool),
    Wildcard,
}

#[derive(Debug, Clone)]
pub struct HirMatchArm {
    pub pattern: HirPattern,
    pub body: HirBlock,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub enum HirInterpPart {
    Lit(String),
    Expr(HirExpr),
}

#[derive(Debug, Clone)]
pub enum HirStmt {
    Let {
        name: String,
        mutable: bool,
        ty: Ty,
        value: HirExpr,
        span: Span,
    },
    Assign {
        target: HirLValue,
        op: AssignOp,
        value: HirExpr,
        span: Span,
    },
    If {
        cond: HirExpr,
        then_block: HirBlock,
        else_block: Option<HirBlock>,
        span: Span,
    },
    While {
        cond: HirExpr,
        body: HirBlock,
        span: Span,
    },
    ForRange {
        var: String,
        start: HirExpr,
        end: HirExpr,
        inclusive: bool,
        exec: ExecSpace,
        body: HirBlock,
        span: Span,
    },
    GpuFor2D {
        row_var: String,
        col_var: String,
        r_start: HirExpr,
        r_end: HirExpr,
        c_start: HirExpr,
        c_end: HirExpr,
        body: HirBlock,
        span: Span,
    },
    SharedTile {
        name: String,
        elem_ty: Ty,
        rows: usize,
        cols: Option<usize>,
        span: Span,
    },
    Return {
        value: Option<HirExpr>,
        span: Span,
    },
    Become {
        callee: String,
        args: Vec<(ParamMode, HirExpr)>,
        span: Span,
    },
    Assert {
        cond: HirExpr,
        span: Span,
    },
    Break(Span),
    Continue(Span),
    Expr(HirExpr),
}

#[derive(Debug, Clone)]
pub struct HirExpr {
    pub kind: HirExprKind,
    pub ty: Ty,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub enum HirExprKind {
    IntLit(i64),
    FloatLit(f64),
    BoolLit(bool),
    StrLit(String),
    Var(String),
    Binary {
        op: BinOp,
        lhs: Box<HirExpr>,
        rhs: Box<HirExpr>,
    },
    Unary {
        op: UnaryOp,
        operand: Box<HirExpr>,
    },
    Cast {
        expr: Box<HirExpr>,
        to: Ty,
    },
    Call {
        callee: String,
        args: Vec<(ParamMode, HirExpr)>,
    },
    StructLit {
        name: String,
        fields: Vec<(String, HirExpr)>,
    },
    Field {
        base: Box<HirExpr>,
        field: String,
        field_idx: usize,
    },
    VecNew {
        elem_ty: Ty,
        capacity: Option<Box<HirExpr>>,
        zeroed: bool,
    },
    VecLen {
        vec: Box<HirExpr>,
    },
    VecPush {
        vec: Box<HirExpr>,
        value: Box<HirExpr>,
    },
    VecIndex {
        vec: Box<HirExpr>,
        index: Box<HirExpr>,
    },
    TableNew {
        table_name: String,
        capacity: Box<HirExpr>,
        zeroed: bool,
    },
    TableLen {
        table: Box<HirExpr>,
        table_name: String,
    },
    TablePush {
        table: Box<HirExpr>,
        table_name: String,
        values: Vec<HirExpr>,
    },
    TableColIndex {
        table: Box<HirExpr>,
        table_name: String,
        col: String,
        col_idx: usize,
        index: Box<HirExpr>,
    },
    SharedIndex {
        name: String,
        row: Box<HirExpr>,
        col: Option<Box<HirExpr>>,
    },
    EnumLit {
        enum_name: String,
        tag: usize,
        payload: Vec<HirExpr>,
    },
    Match {
        scrutinee: Box<HirExpr>,
        arms: Vec<HirMatchArm>,
    },
    StrLen {
        str_expr: Box<HirExpr>,
    },
    StrSlice {
        base: Box<HirExpr>,
        start: Box<HirExpr>,
        end: Box<HirExpr>,
    },
    VecSlice {
        base: Box<HirExpr>,
        start: Box<HirExpr>,
        end: Box<HirExpr>,
    },
    StrInterp {
        parts: Vec<HirInterpPart>,
    },
    IfExpr {
        cond: Box<HirExpr>,
        then_block: HirBlock,
        else_block: HirBlock,
    },
    ParReduce {
        op: ReduceOp,
        init: Box<HirExpr>,
        var: String,
        start: Box<HirExpr>,
        end: Box<HirExpr>,
        exec: ExecSpace,
        body: HirBlock,
    },
}

pub fn lower_and_monomorphize(prog: &Program) -> Result<HirProgram, Vec<Diagnostic>> {
    // Resolve `use std.<mod>` imports and splice embedded stdlib declarations cleanly
    let mut merged = prog.clone();
    let mut module_aliases: HashMap<String, String> = HashMap::new(); // alias -> prefix e.g. "std_math"
    for (alias, prefix) in &prog.resolved_modules {
        module_aliases.insert(alias.clone(), prefix.clone());
    }
    let mut loaded_std: HashSet<String> = HashSet::new();
    let mut import_errors = Vec::new();

    for imp in &prog.imports {
        if imp.path.len() >= 2 && imp.path[0] == "std" {
            let mod_name = &imp.path[1];
            if let Some(spec) = crate::stdlib::find_std_module(mod_name) {
                let alias = imp.alias.clone().unwrap_or_else(|| mod_name.clone());
                let prefix = format!("std_{}", mod_name);
                module_aliases.insert(alias, prefix);
                if loaded_std.insert(mod_name.clone()) {
                    let std_src = crate::stdlib::load_std_module_source(mod_name)
                        .unwrap_or_else(|| spec.source.to_string());
                    match crate::parser::parse_program(&std_src) {
                        Ok(std_prog) => {
                            for c in std_prog.consts {
                                if !merged.consts.iter().any(|x| x.name == c.name) {
                                    merged.consts.push(c);
                                }
                            }
                            for s in std_prog.structs {
                                if !merged.structs.iter().any(|x| x.name == s.name) {
                                    merged.structs.push(s);
                                }
                            }
                            for e in std_prog.enums {
                                if !merged.enums.iter().any(|x| x.name == e.name) {
                                    merged.enums.push(e);
                                }
                            }
                            for tr in std_prog.traits {
                                if !merged.traits.iter().any(|x| x.name == tr.name) {
                                    merged.traits.push(tr);
                                }
                            }
                            for ef in std_prog.extern_fns {
                                if !merged.extern_fns.iter().any(|x| x.name == ef.name) {
                                    merged.extern_fns.push(ef);
                                }
                            }
                            merged.impls.extend(std_prog.impls);
                            merged.functions.extend(std_prog.functions);
                        }
                        Err(diags) => {
                            import_errors.extend(diags);
                        }
                    }
                }
            } else {
                import_errors.push(Diagnostic::error(
                    "E0214",
                    format!("unknown standard library module `std.{}`", mod_name),
                    imp.span,
                ));
            }
        }
    }
    if !import_errors.is_empty() {
        return Err(import_errors);
    }

    // Auto-provide built-in generic `Option<T>` and `Result<T, E>` unless user declared their own
    if !merged.enums.iter().any(|e| e.name == "Option") {
        merged.enums.push(EnumDecl {
            name: "Option".to_string(),
            type_params: vec!["T".to_string()],
            variants: vec![
                EnumVariantDecl {
                    name: "Some".to_string(),
                    fields: vec![TypeExpr::Named { name: "T".to_string(), type_args: Vec::new() }],
                    span: Span::default(),
                },
                EnumVariantDecl {
                    name: "None".to_string(),
                    fields: Vec::new(),
                    span: Span::default(),
                },
            ],
            span: Span::default(),
        });
    }
    if !merged.enums.iter().any(|e| e.name == "Result") {
        merged.enums.push(EnumDecl {
            name: "Result".to_string(),
            type_params: vec!["T".to_string(), "E".to_string()],
            variants: vec![
                EnumVariantDecl {
                    name: "Ok".to_string(),
                    fields: vec![TypeExpr::Named { name: "T".to_string(), type_args: Vec::new() }],
                    span: Span::default(),
                },
                EnumVariantDecl {
                    name: "Err".to_string(),
                    fields: vec![TypeExpr::Named { name: "E".to_string(), type_args: Vec::new() }],
                    span: Span::default(),
                },
            ],
            span: Span::default(),
        });
    }
    // Auto-provide built-in `Ord`, `Eq`, `Hash` traits and primitive implementations
    for (tr_name, origin, prelude) in [
        ("Ord", "__builtin_ord", crate::stdlib::BUILTIN_ORD_PRELUDE),
        ("Eq", "__builtin_eq", crate::stdlib::BUILTIN_EQ_PRELUDE),
        ("Hash", "__builtin_hash", crate::stdlib::BUILTIN_HASH_PRELUDE),
    ] {
        if !merged.traits.iter().any(|t| t.name == tr_name) {
            if let Ok(mut tr_prog) = crate::parser::parse_program(prelude) {
                for tr in &mut tr_prog.traits {
                    tr.package_origin = Some(origin.to_string());
                }
                for im in &mut tr_prog.impls {
                    for m in &mut im.methods {
                        m.package_origin = Some(origin.to_string());
                    }
                }
                merged.traits.extend(tr_prog.traits);
                merged.impls.extend(tr_prog.impls);
            }
        }
    }

    // Validate traits, synthesize default trait methods, record `(trait, target)` impls,
    // and desugar both inherent `impl Type` and `impl Trait for Type` into `Type__method`.
    let mut trait_errors: Vec<Diagnostic> = Vec::new();
    let mut trait_map: HashMap<String, TraitDecl> = HashMap::new();
    for tr in &merged.traits {
        trait_map.insert(tr.name.clone(), tr.clone());
    }
    let trait_names: HashSet<String> = trait_map.keys().cloned().collect();
    let mut trait_impls: HashMap<(String, String), Vec<TraitImplEntry>> = HashMap::new();

    let impls = std::mem::take(&mut merged.impls);
    for mut im in impls {
        let self_ty_expr = impl_self_type_expr(&im.target_name, &im.target_type_args);
        let impl_prefix = if im.type_params.is_empty() && !im.target_type_args.is_empty() {
            mangle_type_expr_prefix(&im.target_name, &im.target_type_args)
        } else {
            im.target_name.clone()
        };
        if let Some(ref tr_name) = im.trait_name {
            if let Some(tr_decl) = trait_map.get(tr_name) {
                trait_impls
                    .entry((tr_name.clone(), im.target_name.clone()))
                    .or_default()
                    .push(TraitImplEntry {
                        type_params: im.type_params.clone(),
                        type_param_bounds: im.type_param_bounds.clone(),
                        target_type_args: im.target_type_args.clone(),
                    });
                let mut impl_method_map: HashMap<String, &FnDecl> = HashMap::new();
                for m in &im.methods {
                    impl_method_map.insert(m.name.clone(), m);
                }
                let mut synthesized: Vec<FnDecl> = Vec::new();
                for tm in &tr_decl.methods {
                    let expected_params: Vec<Param> = tm
                        .params
                        .iter()
                        .map(|p| {
                            let mut cp = p.clone();
                            cp.ty = subst_self_type(&cp.ty, &self_ty_expr);
                            cp
                        })
                        .collect();
                    let expected_ret = subst_self_type(&tm.ret_ty, &self_ty_expr);
                    if let Some(provided) = impl_method_map.get(&tm.name) {
                        let prov_ret = subst_self_type(&provided.ret_ty, &self_ty_expr);
                        let mut sig_ok = provided.params.len() == expected_params.len()
                            && prov_ret == expected_ret;
                        if sig_ok {
                            for (pp, ep) in provided.params.iter().zip(expected_params.iter()) {
                                let pty = subst_self_type(&pp.ty, &self_ty_expr);
                                if pp.mode != ep.mode || pty != ep.ty {
                                    sig_ok = false;
                                    break;
                                }
                            }
                        }
                        if !sig_ok {
                            trait_errors.push(Diagnostic::error(
                                "E0229",
                                format!(
                                    "method `{}` in `impl {} for {}` does not match trait signature",
                                    tm.name, tr_name, im.target_name
                                ),
                                provided.span,
                            ));
                        }
                    } else if let Some(ref def_body) = tm.default_body {
                        synthesized.push(FnDecl {
                            name: tm.name.clone(),
                            is_pub: false,
                            type_params: tm.type_params.clone(),
                            type_param_bounds: tm.type_param_bounds.clone(),
                            params: expected_params,
                            ret_ty: expected_ret,
                            provenance_of: Vec::new(),
                            effects: tm.effects.clone(),
                            requires: Vec::new(),
                            ensures: Vec::new(),
                            specialize: false,
                            is_test: false,
                            is_bench: false,
                            package_origin: tr_decl.package_origin.clone(),
                            allowed_caps: tr_decl.allowed_caps.clone(),
                            effect_insert_pos: None,
                            body: def_body.clone(),
                            span: tm.span,
                        });
                    } else {
                        trait_errors.push(Diagnostic::error(
                            "E0228",
                            format!(
                                "missing required method `{}` in `impl {} for {}`",
                                tm.name, tr_name, im.target_name
                            ),
                            im.span,
                        ));
                    }
                }
                im.methods.extend(synthesized);
            } else {
                trait_errors.push(Diagnostic::error(
                    "E0227",
                    format!("unknown trait `{}` in `impl {} for {}`", tr_name, tr_name, im.target_name),
                    im.span,
                ));
            }
        }

        for mut m in im.methods {
            for p in &mut m.params {
                p.ty = subst_self_type(&p.ty, &self_ty_expr);
            }
            m.ret_ty = subst_self_type(&m.ret_ty, &self_ty_expr);
            subst_self_block(&mut m.body, &self_ty_expr, &im.target_name, &im.target_type_args);
            let mut combined_tps = im.type_params.clone();
            for tp in &m.type_params {
                if !combined_tps.contains(tp) {
                    combined_tps.push(tp.clone());
                }
            }
            let mut combined_bounds = im.type_param_bounds.clone();
            for (tp, bs) in &m.type_param_bounds {
                combined_bounds.push((tp.clone(), bs.clone()));
            }
            m.type_params = combined_tps;
            m.type_param_bounds = combined_bounds;
            m.name = format!("{}__{}", impl_prefix, m.name);
            merged.functions.push(m);
        }
    }
    if !trait_errors.is_empty() {
        return Err(trait_errors);
    }

    // Rewrite `fn(A, B) -> R` function-typed parameters into zero-cost monomorphized type parameters
    // while recording signature hints so call-site closures like `apply(10, |x| x + 1)` infer types!
    let mut fn_param_sig_hints: HashMap<(String, usize), (Vec<TypeExpr>, TypeExpr)> = HashMap::new();
    for f in &mut merged.functions {
        for (pidx, p) in f.params.iter_mut().enumerate() {
            if let TypeExpr::Fn { params, ret } = p.ty.clone() {
                let synth_tp = format!("__FnP{}", pidx);
                fn_param_sig_hints.insert((f.name.clone(), pidx), (params, *ret));
                p.ty = TypeExpr::Named {
                    name: synth_tp.clone(),
                    type_args: Vec::new(),
                };
                if !f.type_params.contains(&synth_tp) {
                    f.type_params.push(synth_tp);
                }
            }
        }
    }

    let mut lowerer = Lowerer::new(
        &merged,
        module_aliases,
        trait_names,
        trait_impls,
        fn_param_sig_hints,
    );
    lowerer.run()?;
    Ok(HirProgram {
        consts: lowerer.hir_consts,
        structs: lowerer.hir_structs,
        enums: lowerer.hir_enums,
        tables: lowerer.hir_tables,
        extern_fns: lowerer.hir_extern_fns,
        functions: lowerer.hir_fns,
        generic_map_fns: lowerer.generic_map_fns,
        user_effects: lowerer.effect_decls.keys().cloned().collect(),
    })
}

#[derive(Debug, Clone)]
struct TraitImplEntry {
    type_params: Vec<String>,
    type_param_bounds: Vec<(String, Vec<String>)>,
    target_type_args: Vec<TypeExpr>,
}

#[derive(Debug, Clone)]
struct ActiveHandler {
    id: usize,
    effect_name: String,
    clauses: HashMap<String, EffectHandlerClause>,
    captures: Vec<(String, Ty, bool)>,
}

struct Lowerer<'a> {
    prog: &'a Program,
    module_aliases: HashMap<String, String>,
    trait_names: HashSet<String>,
    trait_impls: HashMap<(String, String), Vec<TraitImplEntry>>,
    fn_param_sig_hints: HashMap<(String, usize), (Vec<TypeExpr>, TypeExpr)>,
    mangled_to_template: HashMap<String, String>,
    struct_templates: HashMap<String, &'a StructDecl>,
    enum_templates: HashMap<String, &'a EnumDecl>,
    table_decls: HashMap<String, &'a TableDecl>,
    extern_decls: HashMap<String, &'a ExternFnDecl>,
    effect_decls: HashMap<String, &'a EffectDecl>,
    active_handlers: Vec<ActiveHandler>,
    handler_seq: usize,
    fn_templates: HashMap<String, &'a FnDecl>,
    const_types: HashMap<String, Ty>,

    monomorphized_structs: HashMap<String, HirStruct>,
    monomorphized_enums: HashMap<String, HirEnum>,
    type_origins: HashMap<String, (String, Vec<Ty>)>,
    closure_call_sigs: HashMap<String, (Vec<Ty>, Ty)>,
    closure_seq: usize,
    synth_id: usize,
    generic_map_fns: HashMap<(Ty, Ty), (String, String)>,
    current_ret_ty: Ty,
    current_fn_effects: Vec<String>,
    current_fn_origin: Option<String>,
    current_fn_allowed_caps: Option<Vec<String>>,
    hir_structs: Vec<HirStruct>,
    hir_enums: Vec<HirEnum>,
    hir_tables: Vec<HirTable>,
    hir_consts: Vec<HirConst>,
    hir_extern_fns: Vec<HirExternFn>,
    hir_fns: Vec<HirFn>,

    instantiated_fns: HashSet<String>,
    pending_fn_insts: Vec<(String, Vec<Ty>, Span)>,
    fn_sigs: HashMap<String, (Vec<Ty>, Ty)>,
    errors: Vec<Diagnostic>,
}

impl<'a> Lowerer<'a> {
    fn new(
        prog: &'a Program,
        module_aliases: HashMap<String, String>,
        trait_names: HashSet<String>,
        trait_impls: HashMap<(String, String), Vec<TraitImplEntry>>,
        fn_param_sig_hints: HashMap<(String, usize), (Vec<TypeExpr>, TypeExpr)>,
    ) -> Self {
        let mut struct_templates = HashMap::new();
        for s in &prog.structs {
            struct_templates.insert(s.name.clone(), s);
        }
        let mut enum_templates = HashMap::new();
        for e in &prog.enums {
            enum_templates.insert(e.name.clone(), e);
        }
        let mut table_decls = HashMap::new();
        for t in &prog.tables {
            table_decls.insert(t.name.clone(), t);
        }
        let mut extern_decls = HashMap::new();
        for ef in &prog.extern_fns {
            extern_decls.insert(ef.name.clone(), ef);
        }
        let mut effect_decls = HashMap::new();
        for eff in &prog.effects {
            effect_decls.insert(eff.name.clone(), eff);
        }
        let mut fn_templates = HashMap::new();
        for f in &prog.functions {
            fn_templates.insert(f.name.clone(), f);
        }
        Self {
            prog,
            module_aliases,
            trait_names,
            trait_impls,
            fn_param_sig_hints,
            mangled_to_template: HashMap::new(),
            struct_templates,
            enum_templates,
            table_decls,
            extern_decls,
            effect_decls,
            active_handlers: Vec::new(),
            handler_seq: 0,
            fn_templates,
            const_types: HashMap::new(),
            monomorphized_structs: HashMap::new(),
            monomorphized_enums: HashMap::new(),
            type_origins: HashMap::new(),
            closure_call_sigs: HashMap::new(),
            closure_seq: 0,
            synth_id: 0,
            generic_map_fns: HashMap::new(),
            current_ret_ty: Ty::Void,
            current_fn_effects: Vec::new(),
            current_fn_origin: None,
            current_fn_allowed_caps: None,
            hir_structs: Vec::new(),
            hir_enums: Vec::new(),
            hir_tables: Vec::new(),
            hir_consts: Vec::new(),
            hir_extern_fns: Vec::new(),
            hir_fns: Vec::new(),
            instantiated_fns: HashSet::new(),
            pending_fn_insts: Vec::new(),
            fn_sigs: HashMap::new(),
            errors: Vec::new(),
        }
    }

    fn run(&mut self) -> Result<(), Vec<Diagnostic>> {
        // 1. Lower tables (always concrete)
        for t in &self.prog.tables {
            let mut cols = Vec::new();
            let empty_subst = HashMap::new();
            for c in &t.columns {
                let ty = self.resolve_type(&c.ty, &empty_subst, c.span);
                cols.push((c.name.clone(), ty));
            }
            self.hir_tables.push(HirTable {
                name: t.name.clone(),
                columns: cols,
            });
        }

        // 2. Lower non-generic structs & enums up front
        for s in &self.prog.structs {
            if s.type_params.is_empty() {
                self.instantiate_struct(&s.name, &[], s.span);
            }
        }
        for e in &self.prog.enums {
            if e.type_params.is_empty() {
                self.instantiate_enum(&e.name, &[], e.span);
            }
        }

        // 3. Lower consts
        let empty_subst = HashMap::new();
        for c in &self.prog.consts {
            let ty = self.resolve_type(&c.ty, &empty_subst, c.span);
            self.const_types.insert(c.name.clone(), ty.clone());
            let mut env = TypeEnv::new(&self.const_types);
            let val = self.lower_expr(&c.value, &mut env, &empty_subst);
            self.hir_consts.push(HirConst {
                name: c.name.clone(),
                ty,
                value: val,
                span: c.span,
            });
        }

        // 3b. Lower & validate `extern "C" fn` declarations (including C-ABI symbol consistency)
        let mut seen_extern_names: HashSet<String> = HashSet::new();
        let mut seen_c_symbols: HashMap<String, (Vec<String>, String, String)> = HashMap::new();
        for ef in &self.prog.extern_fns {
            if !seen_extern_names.insert(ef.name.clone()) || self.fn_templates.contains_key(&ef.name) {
                self.errors.push(Diagnostic::error(
                    "E0233",
                    format!(
                        "duplicate or conflicting function name `{}` in `extern \"C\"` declaration",
                        ef.name
                    ),
                    ef.span,
                ));
            }
            let mut params = Vec::with_capacity(ef.params.len());
            let mut param_tys = Vec::with_capacity(ef.params.len());
            let mut param_abi_keys = Vec::with_capacity(ef.params.len());
            for p in &ef.params {
                let ty = self.resolve_type(&p.ty, &empty_subst, p.span);
                self.validate_extern_c_ty(&ty, false, p.mode, p.span);
                param_abi_keys.push(extern_c_param_abi_key(p.mode, &ty));
                param_tys.push(ty.clone());
                params.push(HirParam {
                    name: p.name.clone(),
                    mode: p.mode,
                    ty,
                    split_fields: Vec::new(),
                    span: p.span,
                });
            }
            let ret_ty = self.resolve_type(&ef.ret_ty, &empty_subst, ef.span);
            self.validate_extern_c_ty(&ret_ty, true, ParamMode::Read, ef.span);
            let ret_abi_key = extern_c_ret_abi_key(&ret_ty);
            self.fn_sigs.insert(ef.name.clone(), (param_tys, ret_ty.clone()));
            let c_symbol = ef.link_name.clone().unwrap_or_else(|| ef.name.clone());
            if let Some((prev_params, prev_ret, prev_decl)) = seen_c_symbols.get(&c_symbol) {
                if *prev_params != param_abi_keys || *prev_ret != ret_abi_key {
                    self.errors.push(
                        Diagnostic::error(
                            "E0233",
                            format!(
                                "conflicting `extern \"C\"` ABI signature for C symbol `{}`: `{}` lowers to `({}) -> {}`, but earlier `{}` lowered to `({}) -> {}`",
                                c_symbol,
                                ef.name,
                                param_abi_keys.join(", "),
                                ret_abi_key,
                                prev_decl,
                                prev_params.join(", "),
                                prev_ret
                            ),
                            ef.span,
                        )
                        .with_hint(format!(
                            "ensure all `extern \"C\"` declarations targeting `{}` share compatible C-ABI parameter and return shapes",
                            c_symbol
                        )),
                    );
                }
            } else {
                seen_c_symbols.insert(
                    c_symbol.clone(),
                    (param_abi_keys, ret_abi_key, ef.name.clone()),
                );
            }
            self.hir_extern_fns.push(HirExternFn {
                name: ef.name.clone(),
                c_symbol,
                is_pub: ef.is_pub,
                link_libs: ef.link_libs.clone(),
                link_frameworks: ef.link_frameworks.clone(),
                params,
                ret_ty,
                package_origin: ef.package_origin.clone(),
                allowed_caps: ef.allowed_caps.clone(),
                span: ef.span,
            });
        }

        // 4. Pre-register non-generic function signatures (lazy-skipping unused built-in prelude impls)
        for f in &self.prog.functions {
            if f.type_params.is_empty()
                && !matches!(
                    f.package_origin.as_deref(),
                    Some("__builtin_ord" | "__builtin_eq" | "__builtin_hash")
                )
            {
                let param_tys: Vec<Ty> = f
                    .params
                    .iter()
                    .map(|p| self.resolve_type(&p.ty, &empty_subst, p.span))
                    .collect();
                let ret_ty = self.resolve_type(&f.ret_ty, &empty_subst, f.span);
                self.fn_sigs.insert(f.name.clone(), (param_tys, ret_ty));
                self.pending_fn_insts.push((f.name.clone(), Vec::new(), f.span));
            }
        }

        // 5. Worklist monomorphization (instantiates concrete & generic functions on demand)
        while let Some((name, type_args, call_span)) = self.pending_fn_insts.pop() {
            let mangled = mangle_fn_name(&name, &type_args);
            if self.instantiated_fns.contains(&mangled) {
                continue;
            }
            let Some(&decl) = self.fn_templates.get(&name) else {
                self.errors.push(Diagnostic::error(
                    "E0201",
                    format!("undefined function `{}`", name),
                    call_span,
                ));
                continue;
            };
            if decl.type_params.len() != type_args.len() {
                self.errors.push(Diagnostic::error(
                    "E0202",
                    format!(
                        "function `{}` expects {} type argument(s), got {}",
                        name,
                        decl.type_params.len(),
                        type_args.len()
                    ),
                    call_span,
                ));
                continue;
            }
            self.instantiated_fns.insert(mangled.clone());
            let mut subst = HashMap::new();
            for (tp, concrete) in decl.type_params.iter().zip(type_args.iter()) {
                subst.insert(tp.clone(), concrete.clone());
            }
            // Enforce trait bounds on generic type parameters (`<T: TraitA + TraitB>`),
            // recursively checking conditional generic impl bounds (`impl<T: Bound> Trait for Wrap<T>`)!
            for (tp, req_traits) in &decl.type_param_bounds {
                if let Some(concrete) = subst.get(tp) {
                    for req_tr in req_traits {
                        if !self.trait_names.contains(req_tr) {
                            self.errors.push(Diagnostic::error(
                                "E0227",
                                format!("unknown trait `{}` in bound on type parameter `{}` of `{}`", req_tr, tp, name),
                                call_span,
                            ));
                        } else if !self.type_implements_trait(concrete, req_tr, 0) {
                            self.errors.push(Diagnostic::error(
                                "E0230",
                                format!(
                                    "type `{}` does not implement trait `{}` required by `{}`",
                                    concrete.mangle(), req_tr, name
                                ),
                                call_span,
                            ));
                        }
                    }
                }
            }

            let mut params = Vec::new();
            let mut param_tys = Vec::new();
            let mut env = TypeEnv::new(&self.const_types);
            for p in &decl.params {
                let ty = self.resolve_type(&p.ty, &subst, p.span);
                param_tys.push(ty.clone());
                if p.mode == ParamMode::Mut {
                    env.define_mut(p.name.clone(), ty.clone());
                } else {
                    env.define(p.name.clone(), ty.clone());
                }
                params.push(HirParam {
                    name: p.name.clone(),
                    mode: p.mode,
                    ty,
                    split_fields: p.split_fields.clone(),
                    span: p.span,
                });
            }
            let ret_ty = self.resolve_type(&decl.ret_ty, &subst, decl.span);
            self.fn_sigs.insert(mangled.clone(), (param_tys, ret_ty.clone()));
            let prev_ret_ty = std::mem::replace(&mut self.current_ret_ty, ret_ty.clone());
            let prev_effects = std::mem::replace(&mut self.current_fn_effects, decl.effects.clone());
            let prev_origin = std::mem::replace(&mut self.current_fn_origin, decl.package_origin.clone());
            let prev_caps = std::mem::replace(&mut self.current_fn_allowed_caps, decl.allowed_caps.clone());

            let requires: Vec<HirExpr> = decl
                .requires
                .iter()
                .map(|r| guard_requires_mul_overflow(self.lower_expr(r, &mut env, &subst)))
                .collect();
            env.push_scope();
            env.define("result".to_string(), ret_ty.clone());
            let ensures: Vec<HirExpr> = decl
                .ensures
                .iter()
                .map(|e| self.lower_expr(e, &mut env, &subst))
                .collect();
            env.pop_scope();
            let mut body = self.lower_block(&decl.body, &mut env, &subst);
            if let Some(ref mut t) = body.tail_expr {
                coerce_expr_to_expected(t, &ret_ty);
                body.ty = t.ty.clone();
            }
            self.current_ret_ty = prev_ret_ty;
            self.current_fn_effects = prev_effects;
            self.current_fn_origin = prev_origin;
            self.current_fn_allowed_caps = prev_caps;

            let clean_origin = if matches!(
                decl.package_origin.as_deref(),
                Some("__builtin_ord" | "__builtin_eq" | "__builtin_hash")
            ) {
                None
            } else {
                decl.package_origin.clone()
            };
            self.hir_fns.push(HirFn {
                name: mangled,
                is_pub: decl.is_pub,
                params,
                ret_ty,
                provenance_of: decl.provenance_of.clone(),
                effects: decl.effects.clone(),
                requires,
                ensures,
                specialize: decl.specialize,
                is_test: decl.is_test,
                is_bench: decl.is_bench,
                package_origin: clean_origin,
                allowed_caps: decl.allowed_caps.clone(),
                effect_insert_pos: decl.effect_insert_pos,
                body,
                span: decl.span,
            });
        }

        if self.errors.is_empty() {
            Ok(())
        } else {
            Err(std::mem::take(&mut self.errors))
        }
    }

    fn resolve_type(&mut self, te: &TypeExpr, subst: &HashMap<String, Ty>, span: Span) -> Ty {
        match te {
            TypeExpr::I64 => Ty::I64,
            TypeExpr::I32 => Ty::I32,
            TypeExpr::U64 => Ty::U64,
            TypeExpr::U32 => Ty::U32,
            TypeExpr::U8 => Ty::U8,
            TypeExpr::F64 => Ty::F64,
            TypeExpr::F32 => Ty::F32,
            TypeExpr::F16 => Ty::F16,
            TypeExpr::Bool => Ty::Bool,
            TypeExpr::Str => Ty::Str,
            TypeExpr::Void => Ty::Void,
            TypeExpr::Vec(inner) => Ty::Vec(Box::new(self.resolve_type(inner, subst, span))),
            TypeExpr::Map(k, v) => Ty::Map(
                Box::new(self.resolve_type(k, subst, span)),
                Box::new(self.resolve_type(v, subst, span)),
            ),
            TypeExpr::Slice(inner) => Ty::Slice(Box::new(self.resolve_type(inner, subst, span))),
            TypeExpr::Fn { .. } => {
                self.errors.push(Diagnostic::error(
                    "E0231",
                    "`fn(...) -> ...` function types are only supported as function parameters",
                    span,
                ));
                Ty::I64
            }
            TypeExpr::Ref { inner, is_mut } => Ty::Ref {
                inner: Box::new(self.resolve_type(inner, subst, span)),
                is_mut: *is_mut,
            },
            TypeExpr::Named { name, type_args } => {
                if name == "Ptr" || name == "MutPtr" {
                    let is_mut = name == "MutPtr";
                    if type_args.len() != 1 {
                        self.errors.push(Diagnostic::error(
                            "E0204",
                            format!("`{}<T>` expects 1 type argument, got {}", name, type_args.len()),
                            span,
                        ));
                        return Ty::Ptr {
                            inner: Box::new(Ty::U8),
                            is_mut,
                        };
                    }
                    let inner = self.resolve_type(&type_args[0], subst, span);
                    return Ty::Ptr {
                        inner: Box::new(inner),
                        is_mut,
                    };
                }
                if type_args.is_empty() {
                    if let Some(bound) = subst.get(name) {
                        return bound.clone();
                    }
                    if self.table_decls.contains_key(name) {
                        return Ty::Table(name.clone());
                    }
                }
                let concrete_args: Vec<Ty> = type_args
                    .iter()
                    .map(|a| self.resolve_type(a, subst, span))
                    .collect();
                if self.enum_templates.contains_key(name) {
                    let mangled = self.instantiate_enum(name, &concrete_args, span);
                    return Ty::Enum(mangled);
                }
                let mangled = self.instantiate_struct(name, &concrete_args, span);
                Ty::Struct(mangled)
            }
        }
    }

    fn instantiate_struct(&mut self, name: &str, type_args: &[Ty], span: Span) -> String {
        let mangled = mangle_type_name(name, type_args);
        if self.monomorphized_structs.contains_key(&mangled) {
            return mangled;
        }
        let Some(&decl) = self.struct_templates.get(name) else {
            self.errors.push(Diagnostic::error(
                "E0203",
                format!("unknown type `{}`", name),
                span,
            ));
            return mangled;
        };
        if decl.type_params.len() != type_args.len() {
            self.errors.push(Diagnostic::error(
                "E0204",
                format!(
                    "struct `{}` expects {} type argument(s), got {}",
                    name,
                    decl.type_params.len(),
                    type_args.len()
                ),
                span,
            ));
            return mangled;
        }
        let mut subst = HashMap::new();
        for (tp, c) in decl.type_params.iter().zip(type_args.iter()) {
            subst.insert(tp.clone(), c.clone());
        }
        let mut fields = Vec::new();
        for f in &decl.fields {
            let fty = self.resolve_type(&f.ty, &subst, f.span);
            fields.push((f.name.clone(), fty));
        }
        let hs = HirStruct {
            name: mangled.clone(),
            fields,
        };
        self.monomorphized_structs.insert(mangled.clone(), hs.clone());
        self.type_origins.insert(mangled.clone(), (name.to_string(), type_args.to_vec()));
        self.hir_structs.push(hs);
        mangled
    }

    fn instantiate_enum(&mut self, name: &str, type_args: &[Ty], span: Span) -> String {
        let mangled = mangle_type_name(name, type_args);
        if self.monomorphized_enums.contains_key(&mangled) {
            return mangled;
        }
        let Some(&decl) = self.enum_templates.get(name) else {
            self.errors.push(Diagnostic::error(
                "E0203",
                format!("unknown enum `{}`", name),
                span,
            ));
            return mangled;
        };
        if decl.type_params.len() != type_args.len() {
            self.errors.push(Diagnostic::error(
                "E0204",
                format!(
                    "enum `{}` expects {} type argument(s), got {}",
                    name,
                    decl.type_params.len(),
                    type_args.len()
                ),
                span,
            ));
            return mangled;
        }
        let mut subst = HashMap::new();
        for (tp, c) in decl.type_params.iter().zip(type_args.iter()) {
            subst.insert(tp.clone(), c.clone());
        }
        let mut variants = Vec::new();
        for v in &decl.variants {
            let ftys: Vec<Ty> = v
                .fields
                .iter()
                .map(|t| self.resolve_type(t, &subst, v.span))
                .collect();
            variants.push((v.name.clone(), ftys));
        }
        let he = HirEnum {
            name: mangled.clone(),
            variants,
        };
        self.monomorphized_enums.insert(mangled.clone(), he.clone());
        self.type_origins.insert(mangled.clone(), (name.to_string(), type_args.to_vec()));
        self.hir_enums.push(he);
        mangled
    }

    fn lower_block(&mut self, blk: &Block, env: &mut TypeEnv, subst: &HashMap<String, Ty>) -> HirBlock {
        env.push_scope();
        let mut stmts = Vec::with_capacity(blk.stmts.len());
        for s in &blk.stmts {
            stmts.push(self.lower_stmt(s, env, subst));
        }
        let (tail_expr, ty) = match &blk.tail_expr {
            Some(e) => {
                let he = self.lower_expr(e, env, subst);
                let t = he.ty.clone();
                (Some(Box::new(he)), t)
            }
            None => (None, Ty::Void),
        };
        env.pop_scope();
        HirBlock {
            stmts,
            tail_expr,
            ty,
            span: blk.span,
        }
    }

    fn lower_stmt(&mut self, stmt: &Stmt, env: &mut TypeEnv, subst: &HashMap<String, Ty>) -> HirStmt {
        match stmt {
            Stmt::Let { name, mutable, ty, value, span } => {
                let mut hval = self.lower_expr(value, env, subst);
                let resolved_ty = match ty {
                    Some(te) => self.resolve_type(te, subst, *span),
                    None => hval.ty.clone(),
                };
                coerce_expr_to_expected(&mut hval, &resolved_ty);
                if *mutable {
                    env.define_mut(name.clone(), resolved_ty.clone());
                } else {
                    env.define(name.clone(), resolved_ty.clone());
                }
                HirStmt::Let {
                    name: name.clone(),
                    mutable: *mutable,
                    ty: resolved_ty,
                    value: hval,
                    span: *span,
                }
            }
            Stmt::Assign { target, op, value, span } => {
                let htarget = self.lower_lvalue(target, env, subst);
                let mut hval = self.lower_expr(value, env, subst);
                let target_ty = lvalue_ty(&htarget);
                coerce_expr_to_expected(&mut hval, &target_ty);
                HirStmt::Assign {
                    target: htarget,
                    op: *op,
                    value: hval,
                    span: *span,
                }
            }
            Stmt::If { cond, then_block, else_block, span } => {
                let hcond = self.lower_expr(cond, env, subst);
                let hthen = self.lower_block(then_block, env, subst);
                let helse = else_block.as_ref().map(|b| self.lower_block(b, env, subst));
                HirStmt::If {
                    cond: hcond,
                    then_block: hthen,
                    else_block: helse,
                    span: *span,
                }
            }
            Stmt::While { cond, body, span } => {
                let hcond = self.lower_expr(cond, env, subst);
                let hbody = self.lower_block(body, env, subst);
                HirStmt::While {
                    cond: hcond,
                    body: hbody,
                    span: *span,
                }
            }
            Stmt::ForRange { var, start, end, inclusive, exec, body, span } => {
                let hstart = self.lower_expr(start, env, subst);
                let hend = self.lower_expr(end, env, subst);
                env.push_scope();
                env.define(var.clone(), Ty::I64);
                let hbody = self.lower_block(body, env, subst);
                env.pop_scope();
                HirStmt::ForRange {
                    var: var.clone(),
                    start: hstart,
                    end: hend,
                    inclusive: *inclusive,
                    exec: *exec,
                    body: hbody,
                    span: *span,
                }
            }
            Stmt::ForEach { var, iter, exec, body, span } => {
                let hiter = self.lower_expr(iter, env, subst);
                let sid = self.synth_id;
                self.synth_id += 1;
                match hiter.ty.clone() {
                    Ty::Vec(elem_ty) => {
                        let is_var = matches!(hiter.kind, HirExprKind::Var(_));
                        let view_name = format!("__zl_fe_view_{}", sid);
                        let idx_name = format!("__zl_fe_idx_{}", sid);
                        let mut setup_stmts = Vec::new();
                        env.push_scope();
                        let base_expr = if is_var {
                            hiter
                        } else {
                            let own_name = format!("__zl_fe_own_{}", sid);
                            let own_ty = hiter.ty.clone();
                            env.define(own_name.clone(), own_ty.clone());
                            setup_stmts.push(HirStmt::Let {
                                name: own_name.clone(),
                                mutable: false,
                                ty: own_ty.clone(),
                                value: hiter,
                                span: *span,
                            });
                            HirExpr {
                                kind: HirExprKind::Var(own_name),
                                ty: own_ty,
                                span: *span,
                            }
                        };
                        let slice_ty = Ty::Slice(elem_ty.clone());
                        let view_val = HirExpr {
                            kind: HirExprKind::VecSlice {
                                base: Box::new(base_expr.clone()),
                                start: Box::new(HirExpr {
                                    kind: HirExprKind::IntLit(0),
                                    ty: Ty::I64,
                                    span: *span,
                                }),
                                end: Box::new(HirExpr {
                                    kind: HirExprKind::VecLen {
                                        vec: Box::new(base_expr),
                                    },
                                    ty: Ty::I64,
                                    span: *span,
                                }),
                            },
                            ty: slice_ty.clone(),
                            span: *span,
                        };
                        env.define(view_name.clone(), slice_ty.clone());
                        setup_stmts.push(HirStmt::Let {
                            name: view_name.clone(),
                            mutable: false,
                            ty: slice_ty.clone(),
                            value: view_val,
                            span: *span,
                        });
                        let view_var = HirExpr {
                            kind: HirExprKind::Var(view_name),
                            ty: slice_ty,
                            span: *span,
                        };
                        let end_expr = HirExpr {
                            kind: HirExprKind::VecLen {
                                vec: Box::new(view_var.clone()),
                            },
                            ty: Ty::I64,
                            span: *span,
                        };
                        env.push_scope();
                        env.define(idx_name.clone(), Ty::I64);
                        env.define(var.clone(), (*elem_ty).clone());
                        let elem_bind = HirStmt::Let {
                            name: var.clone(),
                            mutable: false,
                            ty: (*elem_ty).clone(),
                            value: HirExpr {
                                kind: HirExprKind::VecIndex {
                                    vec: Box::new(view_var),
                                    index: Box::new(HirExpr {
                                        kind: HirExprKind::Var(idx_name.clone()),
                                        ty: Ty::I64,
                                        span: *span,
                                    }),
                                },
                                ty: (*elem_ty).clone(),
                                span: *span,
                            },
                            span: *span,
                        };
                        let mut hbody = self.lower_block(body, env, subst);
                        hbody.stmts.insert(0, elem_bind);
                        env.pop_scope();
                        env.pop_scope();
                        setup_stmts.push(HirStmt::ForRange {
                            var: idx_name,
                            start: HirExpr {
                                kind: HirExprKind::IntLit(0),
                                ty: Ty::I64,
                                span: *span,
                            },
                            end: end_expr,
                            inclusive: false,
                            exec: *exec,
                            body: hbody,
                            span: *span,
                        });
                        HirStmt::If {
                            cond: HirExpr {
                                kind: HirExprKind::BoolLit(true),
                                ty: Ty::Bool,
                                span: *span,
                            },
                            then_block: HirBlock {
                                stmts: setup_stmts,
                                tail_expr: None,
                                ty: Ty::Void,
                                span: *span,
                            },
                            else_block: None,
                            span: *span,
                        }
                    }
                    Ty::Slice(elem_ty) => {
                        let view_name = format!("__zl_fe_view_{}", sid);
                        let idx_name = format!("__zl_fe_idx_{}", sid);
                        let slice_ty = Ty::Slice(elem_ty.clone());
                        env.push_scope();
                        env.define(view_name.clone(), slice_ty.clone());
                        let view_var = HirExpr {
                            kind: HirExprKind::Var(view_name.clone()),
                            ty: slice_ty.clone(),
                            span: *span,
                        };
                        let end_expr = HirExpr {
                            kind: HirExprKind::VecLen {
                                vec: Box::new(view_var.clone()),
                            },
                            ty: Ty::I64,
                            span: *span,
                        };
                        env.push_scope();
                        env.define(idx_name.clone(), Ty::I64);
                        env.define(var.clone(), (*elem_ty).clone());
                        let elem_bind = HirStmt::Let {
                            name: var.clone(),
                            mutable: false,
                            ty: (*elem_ty).clone(),
                            value: HirExpr {
                                kind: HirExprKind::VecIndex {
                                    vec: Box::new(view_var),
                                    index: Box::new(HirExpr {
                                        kind: HirExprKind::Var(idx_name.clone()),
                                        ty: Ty::I64,
                                        span: *span,
                                    }),
                                },
                                ty: (*elem_ty).clone(),
                                span: *span,
                            },
                            span: *span,
                        };
                        let mut hbody = self.lower_block(body, env, subst);
                        hbody.stmts.insert(0, elem_bind);
                        env.pop_scope();
                        env.pop_scope();
                        HirStmt::If {
                            cond: HirExpr {
                                kind: HirExprKind::BoolLit(true),
                                ty: Ty::Bool,
                                span: *span,
                            },
                            then_block: HirBlock {
                                stmts: vec![
                                    HirStmt::Let {
                                        name: view_name,
                                        mutable: false,
                                        ty: slice_ty,
                                        value: hiter,
                                        span: *span,
                                    },
                                    HirStmt::ForRange {
                                        var: idx_name,
                                        start: HirExpr {
                                            kind: HirExprKind::IntLit(0),
                                            ty: Ty::I64,
                                            span: *span,
                                        },
                                        end: end_expr,
                                        inclusive: false,
                                        exec: *exec,
                                        body: hbody,
                                        span: *span,
                                    },
                                ],
                                tail_expr: None,
                                ty: Ty::Void,
                                span: *span,
                            },
                            else_block: None,
                            span: *span,
                        }
                    }
                    other => {
                        self.errors.push(Diagnostic::error(
                            "E0205",
                            format!(
                                "cannot iterate `for {} in ...` over type `{}` (expected `Vec<T>` or `Slice<T>`, or use `for (k, v) in map`)",
                                var,
                                other.mangle()
                            ),
                            *span,
                        ));
                        HirStmt::Expr(HirExpr {
                            kind: HirExprKind::IntLit(0),
                            ty: Ty::Void,
                            span: *span,
                        })
                    }
                }
            }
            Stmt::ForEachKV { key_var, val_var, iter, body, span } => {
                let hiter = self.lower_expr(iter, env, subst);
                let sid = self.synth_id;
                self.synth_id += 1;
                match hiter.ty.clone() {
                    Ty::Map(kt, vt) => {
                        let m_name = format!("__zl_fm_map_{}", sid);
                        let cur_name = format!("__zl_fm_cur_{}", sid);
                        let slot_name = format!("__zl_fm_slot_{}", sid);
                        let map_ty = hiter.ty.clone();
                        if !is_fast_scalar_map(&kt, &vt) {
                            self.ensure_generic_map_fns(&kt, &vt, *span);
                        }
                        let m_var = HirExpr {
                            kind: HirExprKind::Var(m_name.clone()),
                            ty: map_ty.clone(),
                            span: *span,
                        };
                        let cur_var = HirExpr {
                            kind: HirExprKind::Var(cur_name.clone()),
                            ty: Ty::I64,
                            span: *span,
                        };
                        let slot_var = HirExpr {
                            kind: HirExprKind::Var(slot_name.clone()),
                            ty: Ty::I64,
                            span: *span,
                        };
                        let next_0 = HirExpr {
                            kind: HirExprKind::Call {
                                callee: "__map_next_slot".to_string(),
                                args: vec![
                                    (ParamMode::Read, m_var.clone()),
                                    (
                                        ParamMode::Read,
                                        HirExpr {
                                            kind: HirExprKind::IntLit(0),
                                            ty: Ty::I64,
                                            span: *span,
                                        },
                                    ),
                                ],
                            },
                            ty: Ty::I64,
                            span: *span,
                        };
                        let next_step = HirExpr {
                            kind: HirExprKind::Call {
                                callee: "__map_next_slot".to_string(),
                                args: vec![
                                    (ParamMode::Read, m_var.clone()),
                                    (
                                        ParamMode::Read,
                                        HirExpr {
                                            kind: HirExprKind::Binary {
                                                op: BinOp::Add,
                                                lhs: Box::new(slot_var.clone()),
                                                rhs: Box::new(HirExpr {
                                                    kind: HirExprKind::IntLit(1),
                                                    ty: Ty::I64,
                                                    span: *span,
                                                }),
                                            },
                                            ty: Ty::I64,
                                            span: *span,
                                        },
                                    ),
                                ],
                            },
                            ty: Ty::I64,
                            span: *span,
                        };
                        let key_expr = HirExpr {
                            kind: HirExprKind::Call {
                                callee: "__map_slot_key".to_string(),
                                args: vec![
                                    (ParamMode::Read, m_var.clone()),
                                    (ParamMode::Read, slot_var.clone()),
                                ],
                            },
                            ty: (*kt).clone(),
                            span: *span,
                        };
                        let val_expr = HirExpr {
                            kind: HirExprKind::Call {
                                callee: "__map_slot_val".to_string(),
                                args: vec![
                                    (ParamMode::Read, m_var),
                                    (ParamMode::Read, slot_var),
                                ],
                            },
                            ty: (*vt).clone(),
                            span: *span,
                        };
                        env.push_scope();
                        env.define(m_name.clone(), map_ty.clone());
                        env.define(cur_name.clone(), Ty::I64);
                        env.push_scope();
                        env.define(slot_name.clone(), Ty::I64);
                        env.define(key_var.clone(), (*kt).clone());
                        env.define(val_var.clone(), (*vt).clone());
                        let mut hbody = self.lower_block(body, env, subst);
                        let prefix = vec![
                            HirStmt::Let {
                                name: slot_name.clone(),
                                mutable: false,
                                ty: Ty::I64,
                                value: cur_var.clone(),
                                span: *span,
                            },
                            HirStmt::Assign {
                                target: HirLValue::Var {
                                    name: cur_name.clone(),
                                    ty: Ty::I64,
                                    span: *span,
                                },
                                op: AssignOp::Assign,
                                value: next_step,
                                span: *span,
                            },
                            HirStmt::Let {
                                name: key_var.clone(),
                                mutable: false,
                                ty: (*kt).clone(),
                                value: key_expr,
                                span: *span,
                            },
                            HirStmt::Let {
                                name: val_var.clone(),
                                mutable: false,
                                ty: (*vt).clone(),
                                value: val_expr,
                                span: *span,
                            },
                        ];
                        let mut merged_stmts = prefix;
                        merged_stmts.append(&mut hbody.stmts);
                        hbody.stmts = merged_stmts;
                        env.pop_scope();
                        env.pop_scope();
                        HirStmt::If {
                            cond: HirExpr {
                                kind: HirExprKind::BoolLit(true),
                                ty: Ty::Bool,
                                span: *span,
                            },
                            then_block: HirBlock {
                                stmts: vec![
                                    HirStmt::Let {
                                        name: m_name,
                                        mutable: false,
                                        ty: map_ty,
                                        value: hiter,
                                        span: *span,
                                    },
                                    HirStmt::Let {
                                        name: cur_name,
                                        mutable: true,
                                        ty: Ty::I64,
                                        value: next_0,
                                        span: *span,
                                    },
                                    HirStmt::While {
                                        cond: HirExpr {
                                            kind: HirExprKind::Binary {
                                                op: BinOp::Ge,
                                                lhs: Box::new(cur_var),
                                                rhs: Box::new(HirExpr {
                                                    kind: HirExprKind::IntLit(0),
                                                    ty: Ty::I64,
                                                    span: *span,
                                                }),
                                            },
                                            ty: Ty::Bool,
                                            span: *span,
                                        },
                                        body: hbody,
                                        span: *span,
                                    },
                                ],
                                tail_expr: None,
                                ty: Ty::Void,
                                span: *span,
                            },
                            else_block: None,
                            span: *span,
                        }
                    }
                    other => {
                        self.errors.push(Diagnostic::error(
                            "E0205",
                            format!(
                                "cannot iterate `for ({}, {}) in ...` over type `{}` (expected `Map<K, V>`)",
                                key_var,
                                val_var,
                                other.mangle()
                            ),
                            *span,
                        ));
                        HirStmt::Expr(HirExpr {
                            kind: HirExprKind::IntLit(0),
                            ty: Ty::Void,
                            span: *span,
                        })
                    }
                }
            }
            Stmt::GpuFor2D { row_var, col_var, r_start, r_end, c_start, c_end, body, span } => {
                let hrs = self.lower_expr(r_start, env, subst);
                let hre = self.lower_expr(r_end, env, subst);
                let hcs = self.lower_expr(c_start, env, subst);
                let hce = self.lower_expr(c_end, env, subst);
                env.push_scope();
                env.define(row_var.clone(), Ty::I64);
                env.define(col_var.clone(), Ty::I64);
                let hbody = self.lower_block(body, env, subst);
                env.pop_scope();
                HirStmt::GpuFor2D {
                    row_var: row_var.clone(),
                    col_var: col_var.clone(),
                    r_start: hrs,
                    r_end: hre,
                    c_start: hcs,
                    c_end: hce,
                    body: hbody,
                    span: *span,
                }
            }
            Stmt::SharedTile { name, elem_ty, rows, cols, span } => {
                let et = self.resolve_type(elem_ty, subst, *span);
                env.define(
                    name.clone(),
                    Ty::SharedTile {
                        elem: Box::new(et.clone()),
                        rows: *rows,
                        cols: *cols,
                    },
                );
                HirStmt::SharedTile {
                    name: name.clone(),
                    elem_ty: et,
                    rows: *rows,
                    cols: *cols,
                    span: *span,
                }
            }
            Stmt::Return { value, span } => {
                let hval = value.as_ref().map(|e| {
                    let mut hv = self.lower_expr(e, env, subst);
                    let exp = self.current_ret_ty.clone();
                    coerce_expr_to_expected(&mut hv, &exp);
                    hv
                });
                HirStmt::Return { value: hval, span: *span }
            }
            Stmt::Become { callee, type_args, args, span } => {
                let concrete_targs: Vec<Ty> = type_args
                    .iter()
                    .map(|t| self.resolve_type(t, subst, *span))
                    .collect();
                let mangled = mangle_fn_name(callee, &concrete_targs);
                if self.extern_decls.contains_key(&mangled) {
                    let mut hargs: Vec<(ParamMode, HirExpr)> = args
                        .iter()
                        .map(|a| (a.mode, self.lower_expr(&a.expr, env, subst)))
                        .collect();
                    let ret_ty = self.validate_and_coerce_extern_call_args(&mangled, &mut hargs, *span);
                    let call_expr = HirExpr {
                        kind: HirExprKind::Call {
                            callee: mangled,
                            args: hargs,
                        },
                        ty: ret_ty.clone(),
                        span: *span,
                    };
                    return HirStmt::Return {
                        value: if ret_ty == Ty::Void { None } else { Some(call_expr) },
                        span: *span,
                    };
                }
                if self.fn_templates.contains_key(callee) && !self.instantiated_fns.contains(&mangled) {
                    self.pending_fn_insts.push((callee.clone(), concrete_targs, *span));
                }
                let hargs = args
                    .iter()
                    .map(|a| (a.mode, self.lower_expr(&a.expr, env, subst)))
                    .collect();
                HirStmt::Become {
                    callee: mangled,
                    args: hargs,
                    span: *span,
                }
            }
            Stmt::Assert { cond, span } => {
                let hcond = self.lower_expr(cond, env, subst);
                HirStmt::Assert { cond: hcond, span: *span }
            }
            Stmt::Break(sp) => HirStmt::Break(*sp),
            Stmt::Continue(sp) => HirStmt::Continue(*sp),
            Stmt::Expr(e) => HirStmt::Expr(self.lower_expr(e, env, subst)),
        }
    }

    fn lower_lvalue(&mut self, lv: &LValue, env: &mut TypeEnv, subst: &HashMap<String, Ty>) -> HirLValue {
        match lv {
            LValue::Var(name, span) => {
                let ty = env.lookup(name).unwrap_or(Ty::I64);
                HirLValue::Var {
                    name: name.clone(),
                    ty,
                    span: *span,
                }
            }
            LValue::Field { base, field, span } => {
                let hbase = self.lower_lvalue(base, env, subst);
                let base_ty = lvalue_ty(&hbase);
                let fty = self.lookup_field_ty(&base_ty, field, *span).0;
                HirLValue::Field {
                    base: Box::new(hbase),
                    field: field.clone(),
                    ty: fty,
                    span: *span,
                }
            }
            LValue::Index { base, index, span } => {
                let hidx = self.lower_expr(index, env, subst);
                // Detect SoA table column assignment `p.x[i] = ...`
                if let LValue::Field { base: tbl_base, field: col, .. } = base.as_ref() {
                    if let LValue::Var(tvar, _) = tbl_base.as_ref() {
                        if let Some(Ty::Table(tname)) = env.lookup(tvar) {
                            let (col_idx, elem_ty) = self.lookup_table_col(&tname, col, *span);
                            return HirLValue::TableColIndex {
                                table_var: tvar.clone(),
                                table_name: tname,
                                col: col.clone(),
                                col_idx,
                                elem_ty,
                                index: hidx,
                                span: *span,
                            };
                        }
                    }
                }
                let hbase = self.lower_lvalue(base, env, subst);
                if let HirLValue::Var { name, ty: Ty::SharedTile { elem, .. }, .. } = &hbase {
                    return HirLValue::SharedIndex {
                        name: name.clone(),
                        elem_ty: (**elem).clone(),
                        row: hidx,
                        col: None,
                        span: *span,
                    };
                }
                let elem_ty = match lvalue_ty(&hbase) {
                    Ty::Vec(t) | Ty::Slice(t) => *t,
                    _ => Ty::I64,
                };
                HirLValue::VecIndex {
                    base: Box::new(hbase),
                    elem_ty,
                    index: hidx,
                    span: *span,
                }
            }
            LValue::Index2D { base, row, col, span } => {
                let hrow = self.lower_expr(row, env, subst);
                let hcol = self.lower_expr(col, env, subst);
                let hbase = self.lower_lvalue(base, env, subst);
                if let HirLValue::Var { name, ty: Ty::SharedTile { elem, .. }, .. } = &hbase {
                    return HirLValue::SharedIndex {
                        name: name.clone(),
                        elem_ty: (**elem).clone(),
                        row: hrow,
                        col: Some(hcol),
                        span: *span,
                    };
                }
                self.errors.push(Diagnostic::error(
                    "E0216",
                    "2D `[r, c]` indexing is only supported on `shared` tile arrays",
                    *span,
                ));
                HirLValue::VecIndex {
                    base: Box::new(hbase),
                    elem_ty: Ty::I64,
                    index: hrow,
                    span: *span,
                }
            }
        }
    }

    fn lower_expr(&mut self, expr: &Expr, env: &mut TypeEnv, subst: &HashMap<String, Ty>) -> HirExpr {
        let span = expr.span;
        match &expr.kind {
            ExprKind::IntLit(v) => HirExpr {
                kind: HirExprKind::IntLit(*v),
                ty: Ty::I64,
                span,
            },
            ExprKind::FloatLit(v) => HirExpr {
                kind: HirExprKind::FloatLit(*v),
                ty: Ty::F64,
                span,
            },
            ExprKind::BoolLit(v) => HirExpr {
                kind: HirExprKind::BoolLit(*v),
                ty: Ty::Bool,
                span,
            },
            ExprKind::StrLit(s) => HirExpr {
                kind: HirExprKind::StrLit(s.clone()),
                ty: Ty::Str,
                span,
            },
            ExprKind::Var(name) => {
                if let Some(ty) = env.lookup(name) {
                    return HirExpr {
                        kind: HirExprKind::Var(name.clone()),
                        ty,
                        span,
                    };
                }
                // First-class named function reference (e.g. `apply(10, double)`)
                if let Some(&fdecl) = self.fn_templates.get(name) {
                    if fdecl.type_params.is_empty() {
                        return self.lower_named_fn_ref(name, fdecl, span);
                    }
                }
                if let Some(&efdecl) = self.extern_decls.get(name) {
                    return self.lower_named_extern_fn_ref(name, efdecl, span);
                }
                self.errors.push(Diagnostic::error(
                    "E0205",
                    format!("undefined variable `{}`", name),
                    span,
                ));
                HirExpr {
                    kind: HirExprKind::Var(name.clone()),
                    ty: Ty::I64,
                    span,
                }
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let mut hl = self.lower_expr(lhs, env, subst);
                let mut hr = self.lower_expr(rhs, env, subst);
                // Ergonomic float literal coercion when paired with `f32` expressions
                if hl.ty == Ty::F32 && matches!(hr.kind, HirExprKind::FloatLit(_)) {
                    hr.ty = Ty::F32;
                } else if hr.ty == Ty::F32 && matches!(hl.kind, HirExprKind::FloatLit(_)) {
                    hl.ty = Ty::F32;
                }
                let ty = match op {
                    BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::And | BinOp::Or => {
                        Ty::Bool
                    }
                    _ => {
                        if hl.ty.is_float() || hr.ty.is_float() {
                            if hl.ty == Ty::F32 && hr.ty == Ty::F32 {
                                Ty::F32
                            } else {
                                Ty::F64
                            }
                        } else {
                            hl.ty.clone()
                        }
                    }
                };
                HirExpr {
                    kind: HirExprKind::Binary {
                        op: *op,
                        lhs: Box::new(hl),
                        rhs: Box::new(hr),
                    },
                    ty,
                    span,
                }
            }
            ExprKind::Unary { op, operand } => {
                let ho = self.lower_expr(operand, env, subst);
                let ty = match op {
                    UnaryOp::Not => Ty::Bool,
                    _ => ho.ty.clone(),
                };
                HirExpr {
                    kind: HirExprKind::Unary {
                        op: *op,
                        operand: Box::new(ho),
                    },
                    ty,
                    span,
                }
            }
            ExprKind::Cast { expr: inner, ty } => {
                let hi = self.lower_expr(inner, env, subst);
                let to = self.resolve_type(ty, subst, span);
                HirExpr {
                    kind: HirExprKind::Cast {
                        expr: Box::new(hi),
                        to: to.clone(),
                    },
                    ty: to,
                    span,
                }
            }
            ExprKind::Call { callee, type_args, args } => {
                // Check if `callee` is a local closure / function value variable (`f(x, y)`)
                if type_args.is_empty() {
                    if let Some(Ty::Struct(sname)) = env.lookup(callee) {
                        if let Some((exp_ptys, ret_ty)) = self.closure_call_sigs.get(&sname).cloned() {
                            let hargs: Vec<(ParamMode, HirExpr)> = args
                                .iter()
                                .map(|a| (a.mode, self.lower_expr(&a.expr, env, subst)))
                                .collect();
                            if hargs.len() != exp_ptys.len() {
                                self.errors.push(Diagnostic::error(
                                    "E0204",
                                    format!(
                                        "closure `{}` expects {} argument(s), got {}",
                                        callee,
                                        exp_ptys.len(),
                                        hargs.len()
                                    ),
                                    span,
                                ));
                            } else {
                                for ((_, ha), exp_t) in hargs.iter().zip(exp_ptys.iter()) {
                                    if &ha.ty != exp_t {
                                        self.errors.push(Diagnostic::error(
                                            "E0205",
                                            format!(
                                                "closure `{}` argument type mismatch: expected `{:?}`, got `{:?}`",
                                                callee, exp_t, ha.ty
                                            ),
                                            ha.span,
                                        ));
                                    }
                                }
                            }
                            let mut call_args = Vec::with_capacity(hargs.len() + 1);
                            call_args.push((
                                ParamMode::Read,
                                HirExpr {
                                    kind: HirExprKind::Var(callee.clone()),
                                    ty: Ty::Struct(sname.clone()),
                                    span,
                                },
                            ));
                            call_args.extend(hargs);
                            return HirExpr {
                                kind: HirExprKind::Call {
                                    callee: format!("{}__call", sname),
                                    args: call_args,
                                },
                                ty: ret_ty,
                                span,
                            };
                        }
                    }
                }
                // Lower arguments, passing expected `fn(...) -> ...` parameter signature hints to inline closures!
                let mut hargs: Vec<(ParamMode, HirExpr)> = Vec::with_capacity(args.len());
                let mut prelim_subst: HashMap<String, Ty> = HashMap::new();
                if let Some(&decl) = self.fn_templates.get(callee) {
                    for (tp, ta) in decl.type_params.iter().zip(type_args.iter()) {
                        prelim_subst.insert(tp.clone(), self.resolve_type(ta, subst, span));
                    }
                }
                for (aidx, a) in args.iter().enumerate() {
                    let hint = if matches!(a.expr.kind, ExprKind::Closure { .. }) {
                        self.fn_param_sig_hints.get(&(callee.clone(), aidx)).cloned().map(|(pts, rt)| {
                            let mut csub = subst.clone();
                            csub.extend(prelim_subst.clone());
                            let rpts: Vec<Ty> = pts.iter().map(|t| self.resolve_type(t, &csub, a.span)).collect();
                            let rrt = self.resolve_type(&rt, &csub, a.span);
                            (rpts, Some(rrt))
                        })
                    } else {
                        None
                    };
                    let he = if let (ExprKind::Closure { params, ret_ty, body }, Some(sig_hint)) = (&a.expr.kind, hint) {
                        self.lower_closure(params, ret_ty, body, Some(sig_hint), env, subst, a.expr.span)
                    } else {
                        self.lower_expr(&a.expr, env, subst)
                    };
                    // Feed already-lowered non-closure args into `prelim_subst` so later closure args can infer generic types!
                    if let Some(&decl) = self.fn_templates.get(callee) {
                        if let Some(p) = decl.params.get(aidx) {
                            infer_type_param_bindings(&p.ty, &he.ty, &decl.type_params, &mut prelim_subst);
                        }
                    }
                    hargs.push((a.mode, he));
                }
                if let Some(ret_ty) = builtin_return_type(callee, &hargs) {
                    return HirExpr {
                        kind: HirExprKind::Call {
                            callee: callee.clone(),
                            args: hargs,
                        },
                        ty: ret_ty,
                        span,
                    };
                }
                let mut concrete_targs: Vec<Ty> = type_args
                    .iter()
                    .map(|t| self.resolve_type(t, subst, span))
                    .collect();
                // Type-argument inference (direct `T`, `Vec<T>`, `Slice<T>`, and implicit `__FnP` params)
                if let Some(&decl) = self.fn_templates.get(callee) {
                    if concrete_targs.len() < decl.type_params.len() {
                        let mut inferred: HashMap<String, Ty> = HashMap::new();
                        for (tp, ct) in decl.type_params.iter().zip(concrete_targs.iter()) {
                            inferred.insert(tp.clone(), ct.clone());
                        }
                        for (p, (_, arg_expr)) in decl.params.iter().zip(hargs.iter()) {
                            infer_type_param_bindings(&p.ty, &arg_expr.ty, &decl.type_params, &mut inferred);
                        }
                        let mut full = Vec::new();
                        for tp in &decl.type_params {
                            if let Some(t) = inferred.get(tp) {
                                full.push(t.clone());
                            }
                        }
                        if full.len() == decl.type_params.len() {
                            concrete_targs = full;
                        }
                    }
                    // Validate closure arguments against `fn(...) -> ...` parameter signature hints
                    let mut fsubst = HashMap::new();
                    for (tp, ct) in decl.type_params.iter().zip(concrete_targs.iter()) {
                        fsubst.insert(tp.clone(), ct.clone());
                    }
                    for (aidx, (_, ha)) in hargs.iter().enumerate() {
                        if let Some((exp_pts, exp_rt)) = self.fn_param_sig_hints.get(&(callee.clone(), aidx)).cloned() {
                            let rpts: Vec<Ty> = exp_pts.iter().map(|t| self.resolve_type(t, &fsubst, ha.span)).collect();
                            let rrt = self.resolve_type(&exp_rt, &fsubst, ha.span);
                            let sig_ok = match &ha.ty {
                                Ty::Struct(sname) => self
                                    .closure_call_sigs
                                    .get(sname)
                                    .is_some_and(|(ap, ar)| ap == &rpts && ar == &rrt),
                                _ => false,
                            };
                            if !sig_ok {
                                self.errors.push(Diagnostic::error(
                                    "E0205",
                                    format!(
                                        "argument {} to `{}` must match `fn({:?}) -> {:?}`",
                                        aidx + 1,
                                        callee,
                                        rpts,
                                        rrt
                                    ),
                                    ha.span,
                                ));
                            }
                        }
                    }
                }
                let mangled = mangle_fn_name(callee, &concrete_targs);
                if let Some(spec_call) = self.try_specialize_effectful_call(
                    callee,
                    &concrete_targs,
                    &mangled,
                    hargs.clone(),
                    span,
                ) {
                    return spec_call;
                }
                let ret_ty = if self.extern_decls.contains_key(&mangled) {
                    self.validate_and_coerce_extern_call_args(&mangled, &mut hargs, span)
                } else if let Some((ptys, r)) = self.fn_sigs.get(&mangled).cloned() {
                    for ((_, ha), exp_t) in hargs.iter_mut().zip(ptys.iter()) {
                        coerce_expr_to_expected(ha, exp_t);
                    }
                    r
                } else if let Some(&decl) = self.fn_templates.get(callee) {
                    let mut fsubst = HashMap::new();
                    for (tp, ct) in decl.type_params.iter().zip(concrete_targs.iter()) {
                        fsubst.insert(tp.clone(), ct.clone());
                    }
                    for (p, (_, ha)) in decl.params.iter().zip(hargs.iter_mut()) {
                        let exp_t = self.resolve_type(&p.ty, &fsubst, ha.span);
                        coerce_expr_to_expected(ha, &exp_t);
                    }
                    let r = self.resolve_type(&decl.ret_ty, &fsubst, span);
                    self.mangled_to_template.insert(mangled.clone(), callee.clone());
                    self.pending_fn_insts.push((callee.clone(), concrete_targs, span));
                    r
                } else {
                    self.errors.push(Diagnostic::error(
                        "E0206",
                        format!("unknown function `{}`", callee),
                        span,
                    ));
                    Ty::I64
                };
                HirExpr {
                    kind: HirExprKind::Call {
                        callee: mangled,
                        args: hargs,
                    },
                    ty: ret_ty,
                    span,
                }
            }
            ExprKind::StaticCall { type_name, type_args, method, args } => {
                // 0. Imported module call with explicit type args: `sort.sort_slice<i64>(mut s)`
                if let Some(prefix) = self.module_aliases.get(type_name).cloned() {
                    let mangled = format!("{}__{}", prefix, method);
                    let explicit_targs: Vec<Ty> = type_args
                        .iter()
                        .map(|t| self.resolve_type(t, subst, span))
                        .collect();
                    if self.fn_templates.contains_key(&mangled) {
                        return self.lower_template_call(&mangled, explicit_targs, None, args, env, subst, span);
                    }
                    if self.extern_decls.contains_key(&mangled) {
                        let mut hargs: Vec<(ParamMode, HirExpr)> = args
                            .iter()
                            .map(|a| (a.mode, self.lower_expr(&a.expr, env, subst)))
                            .collect();
                        let ret_ty = self.validate_and_coerce_extern_call_args(&mangled, &mut hargs, span);
                        return HirExpr {
                            kind: HirExprKind::Call {
                                callee: mangled,
                                args: hargs,
                            },
                            ty: ret_ty,
                            span,
                        };
                    }
                }
                // 0b. `Ptr<T>::{null, from_addr, cast, size, align}` / `MutPtr<T>::{...}`
                if (type_name == "Ptr" || type_name == "MutPtr")
                    && matches!(method.as_str(), "null" | "from_addr" | "cast" | "size" | "align")
                {
                    let is_mut = type_name == "MutPtr";
                    let inner = type_args
                        .first()
                        .map(|t| self.resolve_type(t, subst, span))
                        .unwrap_or(Ty::U8);
                    let ret_ptr_ty = Ty::Ptr {
                        inner: Box::new(inner.clone()),
                        is_mut,
                    };
                    match method.as_str() {
                        "null" => {
                            if !args.is_empty() {
                                self.errors.push(Diagnostic::error(
                                    "E0204",
                                    format!("`{}::null()` expects 0 arguments, got {}", type_name, args.len()),
                                    span,
                                ));
                            }
                            return HirExpr {
                                kind: HirExprKind::Call {
                                    callee: "__ptr_null".to_string(),
                                    args: Vec::new(),
                                },
                                ty: ret_ptr_ty,
                                span,
                            };
                        }
                        "from_addr" => {
                            if args.len() != 1 {
                                self.errors.push(Diagnostic::error(
                                    "E0204",
                                    format!("`{}::from_addr(addr)` expects 1 argument, got {}", type_name, args.len()),
                                    span,
                                ));
                            }
                            let hargs: Vec<(ParamMode, HirExpr)> = args
                                .iter()
                                .map(|a| (ParamMode::Read, self.lower_expr(&a.expr, env, subst)))
                                .collect();
                            return HirExpr {
                                kind: HirExprKind::Call {
                                    callee: "__ptr_from_addr".to_string(),
                                    args: hargs,
                                },
                                ty: ret_ptr_ty,
                                span,
                            };
                        }
                        "cast" => {
                            if args.len() != 1 {
                                self.errors.push(Diagnostic::error(
                                    "E0204",
                                    format!("`{}::cast(p)` expects 1 argument, got {}", type_name, args.len()),
                                    span,
                                ));
                            }
                            let harg = args
                                .first()
                                .map(|a| self.lower_expr(&a.expr, env, subst));
                            if let Some(ref ha) = harg {
                                match &ha.ty {
                                    Ty::Ptr { is_mut: src_mut, .. } => {
                                        if is_mut && !*src_mut {
                                            self.errors.push(Diagnostic::error(
                                                "E0204",
                                                "cannot cast const `Ptr<T>` to mutable `MutPtr<U>`",
                                                span,
                                            ));
                                        }
                                    }
                                    other => {
                                        self.errors.push(Diagnostic::error(
                                            "E0204",
                                            format!(
                                                "`{}::cast` expects a pointer argument, got `{}`",
                                                type_name,
                                                other.mangle()
                                            ),
                                            span,
                                        ));
                                    }
                                }
                            }
                            return HirExpr {
                                kind: HirExprKind::Call {
                                    callee: "__ptr_cast".to_string(),
                                    args: harg.into_iter().map(|e| (ParamMode::Read, e)).collect(),
                                },
                                ty: ret_ptr_ty,
                                span,
                            };
                        }
                        "size" => {
                            if !args.is_empty() {
                                self.errors.push(Diagnostic::error(
                                    "E0204",
                                    format!("`{}::size()` expects 0 arguments, got {}", type_name, args.len()),
                                    span,
                                ));
                            }
                            let sz = if inner == Ty::Void {
                                1
                            } else {
                                inner.byte_size().max(1) as i64
                            };
                            return HirExpr {
                                kind: HirExprKind::IntLit(sz),
                                ty: Ty::I64,
                                span,
                            };
                        }
                        "align" => {
                            if !args.is_empty() {
                                self.errors.push(Diagnostic::error(
                                    "E0204",
                                    format!("`{}::align()` expects 0 arguments, got {}", type_name, args.len()),
                                    span,
                                ));
                            }
                            let al = if inner == Ty::Void {
                                1
                            } else {
                                inner.byte_size().clamp(1, 8) as i64
                            };
                            return HirExpr {
                                kind: HirExprKind::IntLit(al),
                                ty: Ty::I64,
                                span,
                            };
                        }
                        _ => unreachable!(),
                    }
                }
                // 1. Generic type parameter static call `T::assoc(...)` inside `<T: Trait>`
                if let Some(sub_ty) = subst.get(type_name).cloned() {
                    let (resolved_base, resolved_args) = self.ty_origin_and_args(&sub_ty);
                    if let Some((tpl, init_targs)) =
                        self.resolve_impl_template(&resolved_base, &resolved_args, method)
                    {
                        return self.lower_template_call(&tpl, init_targs, None, args, env, subst, span);
                    }
                    self.errors.push(Diagnostic::error(
                        "E0209",
                        format!(
                            "unknown static call `{}::{}` (for substituted type `{}`)",
                            type_name,
                            method,
                            sub_ty.mangle()
                        ),
                        span,
                    ));
                    return HirExpr {
                        kind: HirExprKind::IntLit(0),
                        ty: Ty::I64,
                        span,
                    };
                }
                if type_name == "Vec" {
                    let hargs: Vec<HirExpr> = args
                        .iter()
                        .map(|a| self.lower_expr(&a.expr, env, subst))
                        .collect();
                    let elem_ty = if let Some(ta) = type_args.first() {
                        self.resolve_type(ta, subst, span)
                    } else {
                        Ty::I64
                    };
                    let (capacity, zeroed) = match method.as_str() {
                        "new" => (None, false),
                        "with_capacity" => (hargs.into_iter().next().map(Box::new), false),
                        "zeroed" => (hargs.into_iter().next().map(Box::new), true),
                        _ => {
                            self.errors.push(Diagnostic::error(
                                "E0207",
                                format!("unknown Vec static method `{}`", method),
                                span,
                            ));
                            (None, false)
                        }
                    };
                    return HirExpr {
                        kind: HirExprKind::VecNew {
                            elem_ty: elem_ty.clone(),
                            capacity,
                            zeroed,
                        },
                        ty: Ty::Vec(Box::new(elem_ty)),
                        span,
                    };
                }
                if type_name == "Map" {
                    let hargs: Vec<HirExpr> = args
                        .iter()
                        .map(|a| self.lower_expr(&a.expr, env, subst))
                        .collect();
                    let key_ty = type_args
                        .first()
                        .map(|t| self.resolve_type(t, subst, span))
                        .unwrap_or(Ty::I64);
                    let val_ty = type_args
                        .get(1)
                        .map(|t| self.resolve_type(t, subst, span))
                        .unwrap_or(Ty::I64);
                    let cap_expr = match method.as_str() {
                        "new" => HirExpr {
                            kind: HirExprKind::IntLit(16),
                            ty: Ty::I64,
                            span,
                        },
                        "with_capacity" => hargs.into_iter().next().unwrap_or(HirExpr {
                            kind: HirExprKind::IntLit(16),
                            ty: Ty::I64,
                            span,
                        }),
                        _ => {
                            self.errors.push(Diagnostic::error(
                                "E0207",
                                format!("unknown Map static method `{}`", method),
                                span,
                            ));
                            HirExpr {
                                kind: HirExprKind::IntLit(16),
                                ty: Ty::I64,
                                span,
                            }
                        }
                    };
                    let key_is_str = if key_ty == Ty::Str { 1 } else { 0 };
                    if !self.type_implements_trait(&key_ty, "Hash", 0)
                        || !self.type_implements_trait(&key_ty, "Eq", 0)
                    {
                        self.errors.push(Diagnostic::error(
                            "E0230",
                            format!(
                                "Map key type `{}` must implement both `Hash` and `Eq`",
                                key_ty.mangle()
                            ),
                            span,
                        ));
                    }
                    let is_fast = is_fast_scalar_map(&key_ty, &val_ty);
                    if !is_fast {
                        self.ensure_generic_map_fns(&key_ty, &val_ty, span);
                    }
                    let callee_name = if is_fast {
                        "__map_new".to_string()
                    } else {
                        "__map_new_generic".to_string()
                    };
                    return HirExpr {
                        kind: HirExprKind::Call {
                            callee: callee_name,
                            args: vec![
                                (ParamMode::Read, cap_expr),
                                (
                                    ParamMode::Read,
                                    HirExpr {
                                        kind: HirExprKind::IntLit(key_is_str),
                                        ty: Ty::I64,
                                        span,
                                    },
                                ),
                            ],
                        },
                        ty: Ty::Map(Box::new(key_ty), Box::new(val_ty)),
                        span,
                    };
                }
                if self.table_decls.contains_key(type_name) {
                    let hargs: Vec<HirExpr> = args
                        .iter()
                        .map(|a| self.lower_expr(&a.expr, env, subst))
                        .collect();
                    let (cap, zeroed) = match method.as_str() {
                        "with_capacity" => (
                            hargs.into_iter().next().unwrap_or(HirExpr {
                                kind: HirExprKind::IntLit(0),
                                ty: Ty::I64,
                                span,
                            }),
                            false,
                        ),
                        "zeroed" => (
                            hargs.into_iter().next().unwrap_or(HirExpr {
                                kind: HirExprKind::IntLit(0),
                                ty: Ty::I64,
                                span,
                            }),
                            true,
                        ),
                        _ => {
                            self.errors.push(Diagnostic::error(
                                "E0208",
                                format!("unknown table `{}` static method `{}`", type_name, method),
                                span,
                            ));
                            (
                                HirExpr {
                                    kind: HirExprKind::IntLit(0),
                                    ty: Ty::I64,
                                    span,
                                },
                                false,
                            )
                        }
                    };
                    return HirExpr {
                        kind: HirExprKind::TableNew {
                            table_name: type_name.clone(),
                            capacity: Box::new(cap),
                            zeroed,
                        },
                        ty: Ty::Table(type_name.clone()),
                        span,
                    };
                }
                if self.enum_templates.contains_key(type_name) {
                    let hargs: Vec<HirExpr> = args
                        .iter()
                        .map(|a| self.lower_expr(&a.expr, env, subst))
                        .collect();
                    let concrete_args: Vec<Ty> = type_args
                        .iter()
                        .map(|t| self.resolve_type(t, subst, span))
                        .collect();
                    let mangled = self.instantiate_enum(type_name, &concrete_args, span);
                    let mut found_tag = None;
                    if let Some(he) = self.monomorphized_enums.get(&mangled) {
                        for (idx, (vname, _)) in he.variants.iter().enumerate() {
                            if vname == method {
                                found_tag = Some(idx);
                                break;
                            }
                        }
                    }
                    if let Some(tag) = found_tag {
                        return HirExpr {
                            kind: HirExprKind::EnumLit {
                                enum_name: mangled.clone(),
                                tag,
                                payload: hargs,
                            },
                            ty: Ty::Enum(mangled),
                            span,
                        };
                    }
                }
                // Check trait static call `TraitName::method(receiver, ...)`
                if self.trait_names.contains(type_name) {
                    if let Some(first_ast) = args.first() {
                        let first = self.lower_expr(&first_ast.expr, env, subst);
                        if !self.type_implements_trait(&first.ty, type_name, 0) {
                            self.errors.push(Diagnostic::error(
                                "E0230",
                                format!(
                                    "type `{}` does not implement trait `{}`",
                                    first.ty.mangle(),
                                    type_name
                                ),
                                span,
                            ));
                            return HirExpr {
                                kind: HirExprKind::IntLit(0),
                                ty: Ty::I64,
                                span,
                            };
                        }
                        let (base_name, concrete_args) = self.ty_origin_and_args(&first.ty);
                        if let Some((tpl, init_targs)) =
                            self.resolve_impl_template(&base_name, &concrete_args, method)
                        {
                            return self.lower_template_call(
                                &tpl,
                                init_targs,
                                Some(first),
                                &args[1..],
                                env,
                                subst,
                                span,
                            );
                        }
                    }
                }
                // Check `impl TypeName { fn associated_method(...) }`
                let concrete_args: Vec<Ty> = type_args
                    .iter()
                    .map(|t| self.resolve_type(t, subst, span))
                    .collect();
                if let Some((tpl, init_targs)) =
                    self.resolve_impl_template(type_name, &concrete_args, method)
                {
                    return self.lower_template_call(&tpl, init_targs, None, args, env, subst, span);
                }
                self.errors.push(Diagnostic::error(
                    "E0209",
                    format!("unknown static call `{}::{}`", type_name, method),
                    span,
                ));
                HirExpr {
                    kind: HirExprKind::IntLit(0),
                    ty: Ty::I64,
                    span,
                }
            }
            ExprKind::MethodCall { receiver, method, args } => {
                if let Some(fused) = self.try_lower_stream_pipeline(receiver, method, args, env, subst, span) {
                    return fused;
                }
                // Check for imported module namespace call: `math.gcd(a, b)`, `sort.sort_slice(mut s)`, `blas.cblas_sdot(...)`
                if let ExprKind::Var(mod_alias) = &receiver.kind {
                    if let Some(prefix) = self.module_aliases.get(mod_alias).cloned() {
                        let mangled = format!("{}__{}", prefix, method);
                        if self.fn_templates.contains_key(&mangled) {
                            return self.lower_template_call(&mangled, Vec::new(), None, args, env, subst, span);
                        }
                        let mut hargs: Vec<(ParamMode, HirExpr)> = args
                            .iter()
                            .map(|a| (a.mode, self.lower_expr(&a.expr, env, subst)))
                            .collect();
                        let ret_ty = if self.extern_decls.contains_key(&mangled) {
                            self.validate_and_coerce_extern_call_args(&mangled, &mut hargs, span)
                        } else if let Some((ptys, r)) = self.fn_sigs.get(&mangled).cloned() {
                            for ((_, ha), exp_t) in hargs.iter_mut().zip(ptys.iter()) {
                                coerce_expr_to_expected(ha, exp_t);
                            }
                            r
                        } else {
                            self.errors.push(Diagnostic::error(
                                "E0215",
                                format!("module `{}` has no exported function `{}`", mod_alias, method),
                                span,
                            ));
                            Ty::I64
                        };
                        return HirExpr {
                            kind: HirExprKind::Call {
                                callee: mangled,
                                args: hargs,
                            },
                            ty: ret_ty,
                            span,
                        };
                    }
                }
                let hrec = self.lower_expr(receiver, env, subst);
                if matches!(
                    (&hrec.ty, method.as_str()),
                    (Ty::Vec(_) | Ty::Slice(_), "as_ptr" | "as_mut_ptr")
                        | (Ty::Str, "as_ptr")
                        | (Ty::Ptr { .. }, "is_null" | "addr" | "as_const" | "offset" | "read" | "write")
                ) {
                    if !matches!(method.as_str(), "offset" | "read" | "write") && !args.is_empty() {
                        self.errors.push(Diagnostic::error(
                            "E0204",
                            format!("`.{}()` takes 0 arguments, got {}", method, args.len()),
                            span,
                        ));
                    }
                    return match (&hrec.ty.clone(), method.as_str()) {
                        (Ty::Vec(inner) | Ty::Slice(inner), "as_ptr") => HirExpr {
                            kind: HirExprKind::Call {
                                callee: "__as_ptr".to_string(),
                                args: vec![(ParamMode::Read, hrec)],
                            },
                            ty: Ty::Ptr {
                                inner: inner.clone(),
                                is_mut: false,
                            },
                            span,
                        },
                        (Ty::Vec(inner) | Ty::Slice(inner), "as_mut_ptr") => HirExpr {
                            kind: HirExprKind::Call {
                                callee: "__as_mut_ptr".to_string(),
                                args: vec![(ParamMode::Mut, hrec)],
                            },
                            ty: Ty::Ptr {
                                inner: inner.clone(),
                                is_mut: true,
                            },
                            span,
                        },
                        (Ty::Str, "as_ptr") => HirExpr {
                            kind: HirExprKind::Call {
                                callee: "__str_as_ptr".to_string(),
                                args: vec![(ParamMode::Read, hrec)],
                            },
                            ty: Ty::Ptr {
                                inner: Box::new(Ty::U8),
                                is_mut: false,
                            },
                            span,
                        },
                        (Ty::Ptr { .. }, "is_null") => HirExpr {
                            kind: HirExprKind::Call {
                                callee: "__ptr_is_null".to_string(),
                                args: vec![(ParamMode::Read, hrec)],
                            },
                            ty: Ty::Bool,
                            span,
                        },
                        (Ty::Ptr { .. }, "addr") => HirExpr {
                            kind: HirExprKind::Call {
                                callee: "__ptr_addr".to_string(),
                                args: vec![(ParamMode::Read, hrec)],
                            },
                            ty: Ty::I64,
                            span,
                        },
                        (Ty::Ptr { inner, .. }, "as_const") => HirExpr {
                            kind: hrec.kind,
                            ty: Ty::Ptr {
                                inner: inner.clone(),
                                is_mut: false,
                            },
                            span,
                        },
                        (Ty::Ptr { inner, is_mut }, "offset") => {
                            if args.len() != 1 {
                                self.errors.push(Diagnostic::error(
                                    "E0204",
                                    format!("`.offset(idx)` takes 1 argument, got {}", args.len()),
                                    span,
                                ));
                            }
                            let idx = args
                                .first()
                                .map(|a| self.lower_expr(&a.expr, env, subst))
                                .unwrap_or(HirExpr {
                                    kind: HirExprKind::IntLit(0),
                                    ty: Ty::I64,
                                    span,
                                });
                            HirExpr {
                                kind: HirExprKind::Call {
                                    callee: "__ptr_offset".to_string(),
                                    args: vec![(ParamMode::Read, hrec), (ParamMode::Read, idx)],
                                },
                                ty: Ty::Ptr {
                                    inner: inner.clone(),
                                    is_mut: *is_mut,
                                },
                                span,
                            }
                        }
                        (Ty::Ptr { inner, .. }, "read") => {
                            if args.len() != 1 {
                                self.errors.push(Diagnostic::error(
                                    "E0204",
                                    format!("`.read(idx)` takes 1 argument, got {}", args.len()),
                                    span,
                                ));
                            }
                            let allowed = matches!(
                                inner.as_ref(),
                                Ty::I64
                                    | Ty::U64
                                    | Ty::I32
                                    | Ty::U32
                                    | Ty::U8
                                    | Ty::Bool
                                    | Ty::F64
                                    | Ty::F32
                                    | Ty::Ptr { .. }
                            );
                            if !allowed {
                                self.errors.push(Diagnostic::error(
                                    "E0204",
                                    format!(
                                        "`Ptr::read` does not support element type `{}` (allowed: i64, u64, i32, u32, u8, bool, f64, f32, Ptr<U>, MutPtr<U>)",
                                        inner.mangle()
                                    ),
                                    span,
                                ));
                            }
                            let idx = args
                                .first()
                                .map(|a| self.lower_expr(&a.expr, env, subst))
                                .unwrap_or(HirExpr {
                                    kind: HirExprKind::IntLit(0),
                                    ty: Ty::I64,
                                    span,
                                });
                            HirExpr {
                                kind: HirExprKind::Call {
                                    callee: "__ptr_read".to_string(),
                                    args: vec![(ParamMode::Read, hrec), (ParamMode::Read, idx)],
                                },
                                ty: (**inner).clone(),
                                span,
                            }
                        }
                        (Ty::Ptr { inner, is_mut }, "write") => {
                            if !*is_mut {
                                self.errors.push(Diagnostic::error(
                                    "E0204",
                                    "cannot call `.write()` on immutable `Ptr<T>`; use `MutPtr<T>`",
                                    span,
                                ));
                            }
                            if args.len() != 2 {
                                self.errors.push(Diagnostic::error(
                                    "E0204",
                                    format!("`.write(idx, val)` takes 2 arguments, got {}", args.len()),
                                    span,
                                ));
                            }
                            let allowed = matches!(
                                inner.as_ref(),
                                Ty::I64
                                    | Ty::U64
                                    | Ty::I32
                                    | Ty::U32
                                    | Ty::U8
                                    | Ty::Bool
                                    | Ty::F64
                                    | Ty::F32
                                    | Ty::Ptr { .. }
                            );
                            if !allowed {
                                self.errors.push(Diagnostic::error(
                                    "E0204",
                                    format!(
                                        "`MutPtr::write` does not support element type `{}` (allowed: i64, u64, i32, u32, u8, bool, f64, f32, Ptr<U>, MutPtr<U>)",
                                        inner.mangle()
                                    ),
                                    span,
                                ));
                            }
                            let idx = args
                                .first()
                                .map(|a| self.lower_expr(&a.expr, env, subst))
                                .unwrap_or(HirExpr {
                                    kind: HirExprKind::IntLit(0),
                                    ty: Ty::I64,
                                    span,
                                });
                            let val = args
                                .get(1)
                                .map(|a| self.lower_expr(&a.expr, env, subst))
                                .unwrap_or(HirExpr {
                                    kind: HirExprKind::IntLit(0),
                                    ty: (**inner).clone(),
                                    span,
                                });
                            if args.len() >= 2 && val.ty != **inner {
                                self.errors.push(Diagnostic::error(
                                    "E0204",
                                    format!(
                                        "`MutPtr<{}>::write` value type mismatch: expected `{}`, got `{}`",
                                        inner.mangle(),
                                        inner.mangle(),
                                        val.ty.mangle()
                                    ),
                                    val.span,
                                ));
                            }
                            HirExpr {
                                kind: HirExprKind::Call {
                                    callee: "__ptr_write".to_string(),
                                    args: vec![
                                        (ParamMode::Read, hrec),
                                        (ParamMode::Read, idx),
                                        (ParamMode::Read, val),
                                    ],
                                },
                                ty: Ty::Void,
                                span,
                            }
                        }
                        _ => unreachable!(),
                    };
                }
                let is_builtin_method = matches!(
                    (&hrec.ty, method.as_str()),
                    (Ty::Str, "len")
                        | (Ty::Vec(_) | Ty::Slice(_), "len" | "push")
                        | (Ty::Table(_), "len" | "push")
                        | (Ty::Map(_, _), "len" | "is_empty" | "clear" | "insert" | "set" | "get" | "get_or" | "contains" | "remove" | "keys" | "values")
                );
                if !is_builtin_method {
                    let (base_name, concrete_args) = self.ty_origin_and_args(&hrec.ty);
                    if let Some((tpl, init_targs)) =
                        self.resolve_impl_template(&base_name, &concrete_args, method)
                    {
                        return self.lower_template_call(
                            &tpl,
                            init_targs,
                            Some(hrec),
                            args,
                            env,
                            subst,
                            span,
                        );
                    }
                    self.errors.push(Diagnostic::error(
                        "E0210",
                        format!("type `{}` has no method `{}`", hrec.ty.mangle(), method),
                        span,
                    ));
                    return HirExpr {
                        kind: HirExprKind::IntLit(0),
                        ty: Ty::I64,
                        span,
                    };
                }
                let hargs: Vec<HirExpr> = args
                    .iter()
                    .map(|a| self.lower_expr(&a.expr, env, subst))
                    .collect();
                match (&hrec.ty, method.as_str()) {
                    (Ty::Str, "len") => HirExpr {
                        kind: HirExprKind::StrLen { str_expr: Box::new(hrec) },
                        ty: Ty::I64,
                        span,
                    },
                    (Ty::Vec(_) | Ty::Slice(_), "len") => HirExpr {
                        kind: HirExprKind::VecLen { vec: Box::new(hrec) },
                        ty: Ty::I64,
                        span,
                    },
                    (Ty::Vec(_), "push") => {
                        let val = hargs.into_iter().next().unwrap_or(HirExpr {
                            kind: HirExprKind::IntLit(0),
                            ty: Ty::I64,
                            span,
                        });
                        HirExpr {
                            kind: HirExprKind::VecPush {
                                vec: Box::new(hrec),
                                value: Box::new(val),
                            },
                            ty: Ty::Void,
                            span,
                        }
                    }
                    (Ty::Slice(_), "push") => {
                        self.errors.push(Diagnostic::error(
                            "E0210",
                            "cannot call `.push()` on a fixed-length zero-copy `Slice<T>` view",
                            span,
                        ));
                        HirExpr {
                            kind: HirExprKind::IntLit(0),
                            ty: Ty::Void,
                            span,
                        }
                    }
                    (Ty::Table(tname), "len") => {
                        let tn = tname.clone();
                        HirExpr {
                            kind: HirExprKind::TableLen {
                                table: Box::new(hrec),
                                table_name: tn,
                            },
                            ty: Ty::I64,
                            span,
                        }
                    }
                    (Ty::Table(tname), "push") => {
                        let tn = tname.clone();
                        let col_tys: Option<Vec<Ty>> = self
                            .hir_tables
                            .iter()
                            .find(|t| t.name == tn)
                            .map(|t| t.columns.iter().map(|(_, ty)| ty.clone()).collect());
                        let mut coerced = hargs;
                        if let Some(cols) = col_tys {
                            if coerced.len() != cols.len() {
                                self.errors.push(Diagnostic::error(
                                    "E0204",
                                    format!(
                                        "`{}.push` expects {} column value(s), got {}",
                                        tn,
                                        cols.len(),
                                        coerced.len()
                                    ),
                                    span,
                                ));
                            } else {
                                for (arg, cty) in coerced.iter_mut().zip(cols.iter()) {
                                    if &arg.ty != cty {
                                        if (arg.ty.is_int() && cty.is_int())
                                            || (arg.ty.is_float() && cty.is_float())
                                        {
                                            let orig = arg.clone();
                                            *arg = HirExpr {
                                                kind: HirExprKind::Cast {
                                                    expr: Box::new(orig),
                                                    to: cty.clone(),
                                                },
                                                ty: cty.clone(),
                                                span: arg.span,
                                            };
                                        } else {
                                            self.errors.push(Diagnostic::error(
                                                "E0205",
                                                format!(
                                                    "`{}.push` column type mismatch: expected `{:?}`, got `{:?}`",
                                                    tn, cty, arg.ty
                                                ),
                                                arg.span,
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                        HirExpr {
                            kind: HirExprKind::TablePush {
                                table: Box::new(hrec),
                                table_name: tn,
                                values: coerced,
                            },
                            ty: Ty::Void,
                            span,
                        }
                    }
                    (Ty::Map(kt, _vt), "len") => {
                        let _ = kt;
                        HirExpr {
                            kind: HirExprKind::Call {
                                callee: "__map_len".to_string(),
                                args: vec![(ParamMode::Read, hrec)],
                            },
                            ty: Ty::I64,
                            span,
                        }
                    }
                    (Ty::Map(_, _), "is_empty") => HirExpr {
                        kind: HirExprKind::Binary {
                            op: BinOp::Eq,
                            lhs: Box::new(HirExpr {
                                kind: HirExprKind::Call {
                                    callee: "__map_len".to_string(),
                                    args: vec![(ParamMode::Read, hrec)],
                                },
                                ty: Ty::I64,
                                span,
                            }),
                            rhs: Box::new(HirExpr {
                                kind: HirExprKind::IntLit(0),
                                ty: Ty::I64,
                                span,
                            }),
                        },
                        ty: Ty::Bool,
                        span,
                    },
                    (Ty::Map(_, _), "clear") => HirExpr {
                        kind: HirExprKind::Call {
                            callee: "__map_clear".to_string(),
                            args: vec![(ParamMode::Read, hrec)],
                        },
                        ty: Ty::Void,
                        span,
                    },
                    (Ty::Map(kt, vt), "get") => {
                        let vty = (**vt).clone();
                        let opt_name = self.instantiate_enum("Option", &[vty.clone()], span);
                        let opt_ty = Ty::Enum(opt_name);
                        let k_expr = hargs.into_iter().next().unwrap_or(HirExpr {
                            kind: HirExprKind::IntLit(0),
                            ty: (**kt).clone(),
                            span,
                        });
                        if !is_fast_scalar_map(kt, vt) {
                            self.ensure_generic_map_fns(kt, vt, span);
                        }
                        HirExpr {
                            kind: HirExprKind::Call {
                                callee: "__map_get_opt".to_string(),
                                args: vec![(ParamMode::Read, hrec), (ParamMode::Read, k_expr)],
                            },
                            ty: opt_ty,
                            span,
                        }
                    }
                    (Ty::Map(kt, vt), "keys" | "values") => {
                        let is_keys = method == "keys";
                        let item_ty = if is_keys { (**kt).clone() } else { (**vt).clone() };
                        if !is_fast_scalar_map(kt, vt) {
                            self.ensure_generic_map_fns(kt, vt, span);
                        }
                        let sid = self.synth_id;
                        self.synth_id += 1;
                        let m_name = format!("__zl_mk_map_{}", sid);
                        let out_name = format!("__zl_mk_out_{}", sid);
                        let cur_name = format!("__zl_mk_cur_{}", sid);
                        let slot_name = format!("__zl_mk_slot_{}", sid);
                        let map_ty = hrec.ty.clone();
                        let vec_ty = Ty::Vec(Box::new(item_ty.clone()));
                        let m_var = HirExpr { kind: HirExprKind::Var(m_name.clone()), ty: map_ty.clone(), span };
                        let out_var = HirExpr { kind: HirExprKind::Var(out_name.clone()), ty: vec_ty.clone(), span };
                        let cur_var = HirExpr { kind: HirExprKind::Var(cur_name.clone()), ty: Ty::I64, span };
                        let slot_var = HirExpr { kind: HirExprKind::Var(slot_name.clone()), ty: Ty::I64, span };
                        let cap_expr = HirExpr {
                            kind: HirExprKind::Call {
                                callee: "__map_len".to_string(),
                                args: vec![(ParamMode::Read, m_var.clone())],
                            },
                            ty: Ty::I64,
                            span,
                        };
                        let next_0 = HirExpr {
                            kind: HirExprKind::Call {
                                callee: "__map_next_slot".to_string(),
                                args: vec![
                                    (ParamMode::Read, m_var.clone()),
                                    (ParamMode::Read, HirExpr { kind: HirExprKind::IntLit(0), ty: Ty::I64, span }),
                                ],
                            },
                            ty: Ty::I64,
                            span,
                        };
                        let next_step = HirExpr {
                            kind: HirExprKind::Call {
                                callee: "__map_next_slot".to_string(),
                                args: vec![
                                    (ParamMode::Read, m_var.clone()),
                                    (
                                        ParamMode::Read,
                                        HirExpr {
                                            kind: HirExprKind::Binary {
                                                op: BinOp::Add,
                                                lhs: Box::new(slot_var.clone()),
                                                rhs: Box::new(HirExpr { kind: HirExprKind::IntLit(1), ty: Ty::I64, span }),
                                            },
                                            ty: Ty::I64,
                                            span,
                                        },
                                    ),
                                ],
                            },
                            ty: Ty::I64,
                            span,
                        };
                        let slot_item = HirExpr {
                            kind: HirExprKind::Call {
                                callee: if is_keys { "__map_slot_key" } else { "__map_slot_val" }.to_string(),
                                args: vec![(ParamMode::Read, m_var), (ParamMode::Read, slot_var)],
                            },
                            ty: item_ty.clone(),
                            span,
                        };
                        HirExpr {
                            kind: HirExprKind::IfExpr {
                                cond: Box::new(HirExpr { kind: HirExprKind::BoolLit(true), ty: Ty::Bool, span }),
                                then_block: HirBlock {
                                    stmts: vec![
                                        HirStmt::Let { name: m_name, mutable: false, ty: map_ty, value: hrec, span },
                                        HirStmt::Let {
                                            name: out_name,
                                            mutable: true,
                                            ty: vec_ty.clone(),
                                            value: HirExpr {
                                                kind: HirExprKind::VecNew {
                                                    elem_ty: item_ty.clone(),
                                                    capacity: Some(Box::new(cap_expr)),
                                                    zeroed: false,
                                                },
                                                ty: vec_ty.clone(),
                                                span,
                                            },
                                            span,
                                        },
                                        HirStmt::Let { name: cur_name.clone(), mutable: true, ty: Ty::I64, value: next_0, span },
                                        HirStmt::While {
                                            cond: HirExpr {
                                                kind: HirExprKind::Binary {
                                                    op: BinOp::Ge,
                                                    lhs: Box::new(cur_var.clone()),
                                                    rhs: Box::new(HirExpr { kind: HirExprKind::IntLit(0), ty: Ty::I64, span }),
                                                },
                                                ty: Ty::Bool,
                                                span,
                                            },
                                            body: HirBlock {
                                                stmts: vec![
                                                    HirStmt::Let { name: slot_name, mutable: false, ty: Ty::I64, value: cur_var.clone(), span },
                                                    HirStmt::Assign {
                                                        target: HirLValue::Var { name: cur_name, ty: Ty::I64, span },
                                                        op: AssignOp::Assign,
                                                        value: next_step,
                                                        span,
                                                    },
                                                    HirStmt::Expr(HirExpr {
                                                        kind: HirExprKind::VecPush {
                                                            vec: Box::new(out_var.clone()),
                                                            value: Box::new(slot_item),
                                                        },
                                                        ty: Ty::Void,
                                                        span,
                                                    }),
                                                ],
                                                tail_expr: None,
                                                ty: Ty::Void,
                                                span,
                                            },
                                            span,
                                        },
                                    ],
                                    tail_expr: Some(Box::new(out_var)),
                                    ty: vec_ty.clone(),
                                    span,
                                },
                                else_block: HirBlock {
                                    stmts: Vec::new(),
                                    tail_expr: Some(Box::new(HirExpr {
                                        kind: HirExprKind::VecNew {
                                            elem_ty: item_ty,
                                            capacity: Some(Box::new(HirExpr { kind: HirExprKind::IntLit(0), ty: Ty::I64, span })),
                                            zeroed: false,
                                        },
                                        ty: vec_ty.clone(),
                                        span,
                                    })),
                                    ty: vec_ty.clone(),
                                    span,
                                },
                            },
                            ty: vec_ty,
                            span,
                        }
                    }
                    (Ty::Map(kt, vt), "insert" | "set") => {
                        let key_is_str = if **kt == Ty::Str { 1 } else { 0 };
                        let is_fast = is_fast_scalar_map(kt, vt);
                        let mut it = hargs.into_iter();
                        let k_expr = it.next().unwrap_or(HirExpr {
                            kind: HirExprKind::IntLit(0),
                            ty: (**kt).clone(),
                            span,
                        });
                        let v_expr = it.next().unwrap_or(HirExpr {
                            kind: HirExprKind::IntLit(0),
                            ty: (**vt).clone(),
                            span,
                        });
                        if !is_fast {
                            self.ensure_generic_map_fns(kt, vt, span);
                        }
                        HirExpr {
                            kind: HirExprKind::Call {
                                callee: if is_fast { "__map_insert" } else { "__map_insert_generic" }.to_string(),
                                args: vec![
                                    (ParamMode::Read, hrec),
                                    (ParamMode::Read, k_expr),
                                    (ParamMode::Read, v_expr),
                                    (
                                        ParamMode::Read,
                                        HirExpr {
                                            kind: HirExprKind::IntLit(key_is_str),
                                            ty: Ty::I64,
                                            span,
                                        },
                                    ),
                                ],
                            },
                            ty: Ty::Void,
                            span,
                        }
                    }
                    (Ty::Map(kt, vt), "get_or") => {
                        let key_is_str = if **kt == Ty::Str { 1 } else { 0 };
                        let vty = (**vt).clone();
                        let is_fast = is_fast_scalar_map(kt, vt);
                        let mut it = hargs.into_iter();
                        let k_expr = it.next().unwrap_or(HirExpr {
                            kind: HirExprKind::IntLit(0),
                            ty: (**kt).clone(),
                            span,
                        });
                        let def_expr = it.next().unwrap_or(HirExpr {
                            kind: HirExprKind::IntLit(0),
                            ty: vty.clone(),
                            span,
                        });
                        if !is_fast {
                            self.ensure_generic_map_fns(kt, vt, span);
                        }
                        HirExpr {
                            kind: HirExprKind::Call {
                                callee: if is_fast { "__map_get_or" } else { "__map_get_or_generic" }.to_string(),
                                args: vec![
                                    (ParamMode::Read, hrec),
                                    (ParamMode::Read, k_expr),
                                    (ParamMode::Read, def_expr),
                                    (
                                        ParamMode::Read,
                                        HirExpr {
                                            kind: HirExprKind::IntLit(key_is_str),
                                            ty: Ty::I64,
                                            span,
                                        },
                                    ),
                                ],
                            },
                            ty: vty,
                            span,
                        }
                    }
                    (Ty::Map(kt, vt), "contains") => {
                        let key_is_str = if **kt == Ty::Str { 1 } else { 0 };
                        let is_fast = is_fast_scalar_map(kt, vt);
                        let k_expr = hargs.into_iter().next().unwrap_or(HirExpr {
                            kind: HirExprKind::IntLit(0),
                            ty: (**kt).clone(),
                            span,
                        });
                        if !is_fast {
                            self.ensure_generic_map_fns(kt, vt, span);
                        }
                        HirExpr {
                            kind: HirExprKind::Call {
                                callee: if is_fast { "__map_contains" } else { "__map_contains_generic" }.to_string(),
                                args: vec![
                                    (ParamMode::Read, hrec),
                                    (ParamMode::Read, k_expr),
                                    (
                                        ParamMode::Read,
                                        HirExpr {
                                            kind: HirExprKind::IntLit(key_is_str),
                                            ty: Ty::I64,
                                            span,
                                        },
                                    ),
                                ],
                            },
                            ty: Ty::Bool,
                            span,
                        }
                    }
                    (Ty::Map(kt, vt), "remove") => {
                        let key_is_str = if **kt == Ty::Str { 1 } else { 0 };
                        let is_fast = is_fast_scalar_map(kt, vt);
                        let k_expr = hargs.into_iter().next().unwrap_or(HirExpr {
                            kind: HirExprKind::IntLit(0),
                            ty: (**kt).clone(),
                            span,
                        });
                        if !is_fast {
                            self.ensure_generic_map_fns(kt, vt, span);
                        }
                        HirExpr {
                            kind: HirExprKind::Call {
                                callee: if is_fast { "__map_remove" } else { "__map_remove_generic" }.to_string(),
                                args: vec![
                                    (ParamMode::Read, hrec),
                                    (ParamMode::Read, k_expr),
                                    (
                                        ParamMode::Read,
                                        HirExpr {
                                            kind: HirExprKind::IntLit(key_is_str),
                                            ty: Ty::I64,
                                            span,
                                        },
                                    ),
                                ],
                            },
                            ty: Ty::Bool,
                            span,
                        }
                    }
                    (Ty::Struct(_) | Ty::Enum(_) | Ty::Table(_), _) | _ => unreachable!(),
                }
            }
            ExprKind::Field { base, field } => {
                let hbase = self.lower_expr(base, env, subst);
                let (fty, fidx) = self.lookup_field_ty(&hbase.ty, field, span);
                HirExpr {
                    kind: HirExprKind::Field {
                        base: Box::new(hbase),
                        field: field.clone(),
                        field_idx: fidx,
                    },
                    ty: fty,
                    span,
                }
            }
            ExprKind::Index { base, index } => {
                let hidx = self.lower_expr(index, env, subst);
                // Check for SoA table column read: `p.x[i]`
                if let ExprKind::Field { base: tbl_expr, field: col } = &base.kind {
                    let htbl = self.lower_expr(tbl_expr, env, subst);
                    if let Ty::Table(tname) = &htbl.ty {
                        let tname = tname.clone();
                        let (col_idx, elem_ty) = self.lookup_table_col(&tname, col, span);
                        return HirExpr {
                            kind: HirExprKind::TableColIndex {
                                table: Box::new(htbl),
                                table_name: tname,
                                col: col.clone(),
                                col_idx,
                                index: Box::new(hidx),
                            },
                            ty: elem_ty,
                            span,
                        };
                    }
                }
                let hbase = self.lower_expr(base, env, subst);
                if let (HirExprKind::Var(sname), Ty::SharedTile { elem, .. }) = (&hbase.kind, &hbase.ty) {
                    return HirExpr {
                        kind: HirExprKind::SharedIndex {
                            name: sname.clone(),
                            row: Box::new(hidx),
                            col: None,
                        },
                        ty: (**elem).clone(),
                        span,
                    };
                }
                let elem_ty = match &hbase.ty {
                    Ty::Vec(t) | Ty::Slice(t) => (**t).clone(),
                    _ => Ty::I64,
                };
                HirExpr {
                    kind: HirExprKind::VecIndex {
                        vec: Box::new(hbase),
                        index: Box::new(hidx),
                    },
                    ty: elem_ty,
                    span,
                }
            }
            ExprKind::Index2D { base, row, col } => {
                let hbase = self.lower_expr(base, env, subst);
                let hrow = self.lower_expr(row, env, subst);
                let hcol = self.lower_expr(col, env, subst);
                if let (HirExprKind::Var(sname), Ty::SharedTile { elem, .. }) = (&hbase.kind, &hbase.ty) {
                    return HirExpr {
                        kind: HirExprKind::SharedIndex {
                            name: sname.clone(),
                            row: Box::new(hrow),
                            col: Some(Box::new(hcol)),
                        },
                        ty: (**elem).clone(),
                        span,
                    };
                }
                self.errors.push(Diagnostic::error(
                    "E0216",
                    "2D `[r, c]` indexing is only supported on `shared` tile arrays",
                    span,
                ));
                HirExpr {
                    kind: HirExprKind::IntLit(0),
                    ty: Ty::I64,
                    span,
                }
            }
            ExprKind::Slice { base, start, end } => {
                let hbase = self.lower_expr(base, env, subst);
                let hstart = self.lower_expr(start, env, subst);
                let hend = self.lower_expr(end, env, subst);
                match &hbase.ty {
                    Ty::Str => HirExpr {
                        kind: HirExprKind::StrSlice {
                            base: Box::new(hbase),
                            start: Box::new(hstart),
                            end: Box::new(hend),
                        },
                        ty: Ty::Str,
                        span,
                    },
                    Ty::Vec(elem) | Ty::Slice(elem) => {
                        let slice_ty = Ty::Slice(elem.clone());
                        HirExpr {
                            kind: HirExprKind::VecSlice {
                                base: Box::new(hbase),
                                start: Box::new(hstart),
                                end: Box::new(hend),
                            },
                            ty: slice_ty,
                            span,
                        }
                    }
                    other => {
                        self.errors.push(Diagnostic::error(
                            "E0205",
                            format!("slicing `[a..b]` requires `str`, `Vec<T>`, or `Slice<T>`, got `{:?}`", other),
                            span,
                        ));
                        HirExpr {
                            kind: HirExprKind::IntLit(0),
                            ty: Ty::I64,
                            span,
                        }
                    }
                }
            }
            ExprKind::Closure { params, ret_ty, body } => {
                self.lower_closure(params, ret_ty, body, None, env, subst, span)
            }
            ExprKind::Perform { effect_name, op_name, args } => {
                self.lower_perform(effect_name, op_name, args, env, subst, span)
            }
            ExprKind::Handle { body, effect_name, clauses } => {
                self.lower_handle(body, effect_name, clauses, env, subst, span)
            }
            ExprKind::Range { .. } => {
                self.errors.push(Diagnostic::error(
                    "E0234",
                    "range expression `a..b` must be consumed by a stream method (e.g. `.map(...)`, `.sum()`, `.collect()`) or `for` loop",
                    span,
                ));
                HirExpr {
                    kind: HirExprKind::IntLit(0),
                    ty: Ty::I64,
                    span,
                }
            }
            ExprKind::Try(inner) => {
                let he = self.lower_expr(inner, env, subst);
                let Ty::Enum(in_ename) = &he.ty else {
                    self.errors.push(Diagnostic::error(
                        "E0225",
                        format!("`?` operator requires a `Result`/`Option` enum, found `{:?}`", he.ty),
                        span,
                    ));
                    return he;
                };
                let in_ename = in_ename.clone();
                let Some(in_enum) = self.monomorphized_enums.get(&in_ename).cloned() else {
                    self.errors.push(Diagnostic::error("E0225", format!("unknown enum `{}` in `?`", in_ename), span));
                    return he;
                };
                if in_enum.variants.len() < 2 || in_enum.variants[0].1.len() != 1 {
                    self.errors.push(Diagnostic::error(
                        "E0225",
                        format!("enum `{}` cannot be used with `?` (expected Ok(T)/Err(E) or Some(T)/None)", in_ename),
                        span,
                    ));
                    return he;
                }
                let ok_ty = in_enum.variants[0].1[0].clone();
                let err_fields = in_enum.variants[1].1.clone();
                let Ty::Enum(ret_ename) = self.current_ret_ty.clone() else {
                    self.errors.push(Diagnostic::error(
                        "E0226",
                        format!("`?` operator used in function returning `{:?}` instead of a compatible `Result`/`Option` enum", self.current_ret_ty),
                        span,
                    ));
                    return HirExpr { kind: HirExprKind::IntLit(0), ty: ok_ty, span };
                };
                let ret_ok = self
                    .monomorphized_enums
                    .get(&ret_ename)
                    .map(|re| re.variants.len() >= 2 && re.variants[1].1.len() == err_fields.len())
                    .unwrap_or(false);
                if !ret_ok {
                    self.errors.push(Diagnostic::error(
                        "E0226",
                        format!("incompatible `?` error propagation from `{}` into return type `{}`", in_ename, ret_ename),
                        span,
                    ));
                    return HirExpr { kind: HirExprKind::IntLit(0), ty: ok_ty, span };
                }

                let ok_arm = HirMatchArm {
                    pattern: HirPattern::Variant {
                        enum_name: in_ename.clone(),
                        tag: 0,
                        bindings: vec![("__try_ok".to_string(), ok_ty.clone())],
                    },
                    body: HirBlock {
                        stmts: Vec::new(),
                        tail_expr: Some(Box::new(HirExpr {
                            kind: HirExprKind::Var("__try_ok".to_string()),
                            ty: ok_ty.clone(),
                            span,
                        })),
                        ty: ok_ty.clone(),
                        span,
                    },
                    span,
                };
                let (err_bindings, err_payload) = if let Some(ety) = err_fields.first() {
                    (
                        vec![("__try_err".to_string(), ety.clone())],
                        vec![HirExpr {
                            kind: HirExprKind::Var("__try_err".to_string()),
                            ty: ety.clone(),
                            span,
                        }],
                    )
                } else {
                    (Vec::new(), Vec::new())
                };
                let err_arm = HirMatchArm {
                    pattern: HirPattern::Variant {
                        enum_name: in_ename,
                        tag: 1,
                        bindings: err_bindings,
                    },
                    body: HirBlock {
                        stmts: vec![HirStmt::Return {
                            value: Some(HirExpr {
                                kind: HirExprKind::EnumLit {
                                    enum_name: ret_ename.clone(),
                                    tag: 1,
                                    payload: err_payload,
                                },
                                ty: Ty::Enum(ret_ename),
                                span,
                            }),
                            span,
                        }],
                        tail_expr: None,
                        ty: Ty::Void,
                        span,
                    },
                    span,
                };
                HirExpr {
                    kind: HirExprKind::Match {
                        scrutinee: Box::new(he),
                        arms: vec![ok_arm, err_arm],
                    },
                    ty: ok_ty,
                    span,
                }
            }
            ExprKind::StrInterp { parts } => {
                let mut hparts = Vec::with_capacity(parts.len());
                for p in parts {
                    match p {
                        InterpPart::Lit(s) => hparts.push(HirInterpPart::Lit(s.clone())),
                        InterpPart::Expr(e) => hparts.push(HirInterpPart::Expr(self.lower_expr(e, env, subst))),
                    }
                }
                HirExpr {
                    kind: HirExprKind::StrInterp { parts: hparts },
                    ty: Ty::Str,
                    span,
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                let hscrut = self.lower_expr(scrutinee, env, subst);
                let mut harms = Vec::with_capacity(arms.len());
                let mut covered_tags: HashSet<usize> = HashSet::new();
                let mut has_wildcard = false;
                let mut result_ty = Ty::Void;

                for arm in arms {
                    env.push_scope();
                    let hpat = match &arm.pattern {
                        Pattern::Wildcard(_) => {
                            has_wildcard = true;
                            HirPattern::Wildcard
                        }
                        Pattern::IntLit(v, _) => HirPattern::IntLit(*v),
                        Pattern::BoolLit(b, _) => HirPattern::BoolLit(*b),
                        Pattern::Variant { enum_name: _, variant, bindings, span: pspan } => {
                            if let Ty::Enum(ename) = &hscrut.ty {
                                let ename = ename.clone();
                                let mut found = None;
                                if let Some(he) = self.monomorphized_enums.get(&ename) {
                                    for (idx, (vn, ftys)) in he.variants.iter().enumerate() {
                                        if vn == variant {
                                            found = Some((idx, ftys.clone()));
                                            break;
                                        }
                                    }
                                }
                                if let Some((tag, ftys)) = found {
                                    covered_tags.insert(tag);
                                    let mut typed_binds = Vec::new();
                                    for (bname, fty) in bindings.iter().zip(ftys.iter()) {
                                        if bname != "_" {
                                            env.define(bname.clone(), fty.clone());
                                        }
                                        typed_binds.push((bname.clone(), fty.clone()));
                                    }
                                    HirPattern::Variant {
                                        enum_name: ename,
                                        tag,
                                        bindings: typed_binds,
                                    }
                                } else {
                                    self.errors.push(Diagnostic::error(
                                        "E0218",
                                        format!("enum `{}` has no variant `{}`", ename, variant),
                                        *pspan,
                                    ));
                                    HirPattern::Wildcard
                                }
                            } else {
                                self.errors.push(Diagnostic::error(
                                    "E0219",
                                    format!("cannot match variant `{}` against non-enum type `{:?}`", variant, hscrut.ty),
                                    *pspan,
                                ));
                                HirPattern::Wildcard
                            }
                        }
                    };
                    let hbody = self.lower_block(&arm.body, env, subst);
                    env.pop_scope();
                    if result_ty == Ty::Void && hbody.ty != Ty::Void {
                        result_ty = hbody.ty.clone();
                    } else if result_ty != Ty::Void && hbody.ty != Ty::Void {
                        if let (Ty::Struct(a), Ty::Struct(b)) = (&result_ty, &hbody.ty) {
                            if a != b {
                                self.errors.push(Diagnostic::error(
                                    "E0205",
                                    format!(
                                        "match arms have incompatible types `{}` and `{}` (distinct closures cannot share a branch type)",
                                        a, b
                                    ),
                                    arm.span,
                                ));
                            }
                        }
                    }
                    harms.push(HirMatchArm {
                        pattern: hpat,
                        body: hbody,
                        span: arm.span,
                    });
                }

                // Exhaustiveness check for enum, bool, and value-producing integer matches!
                if let Ty::Enum(ename) = &hscrut.ty {
                    if !has_wildcard {
                        if let Some(he) = self.monomorphized_enums.get(ename) {
                            let missing: Vec<&str> = he
                                .variants
                                .iter()
                                .enumerate()
                                .filter(|(idx, _)| !covered_tags.contains(idx))
                                .map(|(_, (vn, _))| vn.as_str())
                                .collect();
                            if !missing.is_empty() {
                                self.errors.push(Diagnostic::error(
                                    "E0220",
                                    format!(
                                        "non-exhaustive match on `{}`: missing variant(s) {}",
                                        ename,
                                        missing.join(", ")
                                    ),
                                    span,
                                ));
                            }
                        }
                    }
                } else if result_ty != Ty::Void && !has_wildcard {
                    if hscrut.ty.is_int() {
                        self.errors.push(Diagnostic::error(
                            "E0220",
                            "non-exhaustive value match on integer requires wildcard `_` arm",
                            span,
                        ));
                    } else if hscrut.ty == Ty::Bool {
                        let has_t = harms.iter().any(|a| matches!(a.pattern, HirPattern::BoolLit(true)));
                        let has_f = harms.iter().any(|a| matches!(a.pattern, HirPattern::BoolLit(false)));
                        if !has_t || !has_f {
                            self.errors.push(Diagnostic::error(
                                "E0220",
                                "non-exhaustive value match on `bool` requires both `true` and `false` (or `_`)",
                                span,
                            ));
                        }
                    }
                }

                // For value-producing matches, every non-diverging arm must produce a value.
                if result_ty != Ty::Void {
                    for arm in &harms {
                        if arm.body.ty == Ty::Void && !hir_block_diverges(&arm.body) {
                            self.errors.push(Diagnostic::error(
                                "E0205",
                                format!(
                                    "match arm falls through without a value in `{:?}` match expression",
                                    result_ty
                                ),
                                arm.span,
                            ));
                        }
                    }
                }

                HirExpr {
                    kind: HirExprKind::Match {
                        scrutinee: Box::new(hscrut),
                        arms: harms,
                    },
                    ty: result_ty,
                    span,
                }
            }
            ExprKind::StructLit { name, type_args, fields } => {
                let concrete_args: Vec<Ty> = type_args
                    .iter()
                    .map(|t| self.resolve_type(t, subst, span))
                    .collect();
                let mangled = self.instantiate_struct(name, &concrete_args, span);
                let field_ty_map: HashMap<String, Ty> = self
                    .monomorphized_structs
                    .get(&mangled)
                    .map(|hs| hs.fields.iter().cloned().collect())
                    .unwrap_or_default();
                let mut hfields = Vec::new();
                for (fname, fexpr) in fields {
                    let mut hf = self.lower_expr(fexpr, env, subst);
                    if let Some(exp_ty) = field_ty_map.get(fname) {
                        coerce_expr_to_expected(&mut hf, exp_ty);
                    }
                    hfields.push((fname.clone(), hf));
                }
                HirExpr {
                    kind: HirExprKind::StructLit {
                        name: mangled.clone(),
                        fields: hfields,
                    },
                    ty: Ty::Struct(mangled),
                    span,
                }
            }
            ExprKind::IfExpr { cond, then_block, else_block } => {
                let hcond = self.lower_expr(cond, env, subst);
                let hthen = self.lower_block(then_block, env, subst);
                let helse = self.lower_block(else_block, env, subst);
                let ty = if hthen.ty == Ty::Void && helse.ty != Ty::Void {
                    if !hir_block_diverges(&hthen) {
                        self.errors.push(Diagnostic::error(
                            "E0205",
                            format!("`if` branch falls through without a value while `else` produces `{:?}`", helse.ty),
                            span,
                        ));
                    }
                    helse.ty.clone()
                } else if helse.ty == Ty::Void && hthen.ty != Ty::Void {
                    if !hir_block_diverges(&helse) {
                        self.errors.push(Diagnostic::error(
                            "E0205",
                            format!("`else` branch falls through without a value while `if` produces `{:?}`", hthen.ty),
                            span,
                        ));
                    }
                    hthen.ty.clone()
                } else {
                    if let (Ty::Struct(a), Ty::Struct(b)) = (&hthen.ty, &helse.ty) {
                        if a != b {
                            self.errors.push(Diagnostic::error(
                                "E0205",
                                format!(
                                    "`if` branches have incompatible types `{}` and `{}` (distinct closures cannot share a branch type)",
                                    a, b
                                ),
                                span,
                            ));
                        }
                    }
                    hthen.ty.clone()
                };
                HirExpr {
                    kind: HirExprKind::IfExpr {
                        cond: Box::new(hcond),
                        then_block: hthen,
                        else_block: helse,
                    },
                    ty,
                    span,
                }
            }
            ExprKind::ParReduce { op, init, var, start, end, exec, body } => {
                let hinit = self.lower_expr(init, env, subst);
                let hstart = self.lower_expr(start, env, subst);
                let hend = self.lower_expr(end, env, subst);
                env.push_scope();
                env.define(var.clone(), Ty::I64);
                let hbody = self.lower_block(body, env, subst);
                env.pop_scope();
                let ty = hinit.ty.clone();
                HirExpr {
                    kind: HirExprKind::ParReduce {
                        op: *op,
                        init: Box::new(hinit),
                        var: var.clone(),
                        start: Box::new(hstart),
                        end: Box::new(hend),
                        exec: *exec,
                        body: hbody,
                    },
                    ty,
                    span,
                }
            }
        }
    }

    fn lookup_field_ty(&mut self, base_ty: &Ty, field: &str, span: Span) -> (Ty, usize) {
        match base_ty {
            Ty::Struct(sname) => {
                if let Some(hs) = self.monomorphized_structs.get(sname) {
                    for (idx, (fname, fty)) in hs.fields.iter().enumerate() {
                        if fname == field {
                            return (fty.clone(), idx);
                        }
                    }
                }
                self.errors.push(Diagnostic::error(
                    "E0211",
                    format!("struct `{}` has no field `{}`", sname, field),
                    span,
                ));
                (Ty::I64, 0)
            }
            Ty::Ref { inner, .. } => self.lookup_field_ty(inner, field, span),
            Ty::Table(tname) => {
                let (idx, ty) = self.lookup_table_col(tname, field, span);
                (Ty::Slice(Box::new(ty)), idx)
            }
            _ => {
                self.errors.push(Diagnostic::error(
                    "E0212",
                    format!("cannot access field `{}` on non-struct type `{:?}`", field, base_ty),
                    span,
                ));
                (Ty::I64, 0)
            }
        }
    }

    fn lookup_table_col(&mut self, table_name: &str, col: &str, span: Span) -> (usize, Ty) {
        if let Some(ht) = self.hir_tables.iter().find(|t| t.name == table_name) {
            for (idx, (cname, cty)) in ht.columns.iter().enumerate() {
                if cname == col {
                    return (idx, cty.clone());
                }
            }
        }
        self.errors.push(Diagnostic::error(
            "E0213",
            format!("table `{}` has no column `{}`", table_name, col),
            span,
        ));
        (0, Ty::I64)
    }

    fn ty_origin_and_args(&self, ty: &Ty) -> (String, Vec<Ty>) {
        match ty {
            Ty::Struct(n) | Ty::Enum(n) => self
                .type_origins
                .get(n)
                .cloned()
                .unwrap_or_else(|| (n.clone(), Vec::new())),
            Ty::Table(n) => (n.clone(), Vec::new()),
            Ty::I64 => ("i64".into(), Vec::new()),
            Ty::I32 => ("i32".into(), Vec::new()),
            Ty::U64 => ("u64".into(), Vec::new()),
            Ty::U32 => ("u32".into(), Vec::new()),
            Ty::U8 => ("u8".into(), Vec::new()),
            Ty::F64 => ("f64".into(), Vec::new()),
            Ty::F32 => ("f32".into(), Vec::new()),
            Ty::F16 => ("f16".into(), Vec::new()),
            Ty::Bool => ("bool".into(), Vec::new()),
            Ty::Str => ("str".into(), Vec::new()),
            Ty::Void => ("void".into(), Vec::new()),
            Ty::Vec(t) => ("Vec".into(), vec![(**t).clone()]),
            Ty::Slice(t) => ("Slice".into(), vec![(**t).clone()]),
            Ty::Ptr { inner, is_mut } => (
                if *is_mut { "MutPtr".into() } else { "Ptr".into() },
                vec![(**inner).clone()],
            ),
            Ty::Map(k, v) => ("Map".into(), vec![(**k).clone(), (**v).clone()]),
            Ty::Ref { inner, .. } => self.ty_origin_and_args(inner),
            Ty::SharedTile { .. } => ("shared".into(), Vec::new()),
        }
    }

    fn ensure_generic_map_fns(&mut self, key_ty: &Ty, val_ty: &Ty, span: Span) {
        let pair = (key_ty.clone(), val_ty.clone());
        if self.generic_map_fns.contains_key(&pair) {
            return;
        }
        let (base_name, concrete_args) = self.ty_origin_and_args(key_ty);
        let Some((hash_tpl, hash_targs)) = self.resolve_impl_template(&base_name, &concrete_args, "hash") else {
            return;
        };
        let Some((eq_tpl, eq_targs)) = self.resolve_impl_template(&base_name, &concrete_args, "eq") else {
            return;
        };
        let hash_mangled = mangle_fn_name(&hash_tpl, &hash_targs);
        let eq_mangled = mangle_fn_name(&eq_tpl, &eq_targs);
        self.mangled_to_template.insert(hash_mangled.clone(), hash_tpl.clone());
        if !self.instantiated_fns.contains(&hash_mangled) {
            self.pending_fn_insts.push((hash_tpl, hash_targs, span));
        }
        self.mangled_to_template.insert(eq_mangled.clone(), eq_tpl.clone());
        if !self.instantiated_fns.contains(&eq_mangled) {
            self.pending_fn_insts.push((eq_tpl, eq_targs, span));
        }
        self.generic_map_fns.insert(pair, (hash_mangled, eq_mangled));
    }

    fn resolve_impl_template(
        &self,
        base_name: &str,
        concrete_args: &[Ty],
        method: &str,
    ) -> Option<(String, Vec<Ty>)> {
        if !concrete_args.is_empty() {
            let concrete_tpl = format!("{}__{}", mangle_type_name(base_name, concrete_args), method);
            if self.fn_templates.contains_key(&concrete_tpl) {
                return Some((concrete_tpl, Vec::new()));
            }
        }
        let generic_tpl = format!("{}__{}", base_name, method);
        if self.fn_templates.contains_key(&generic_tpl) {
            return Some((generic_tpl, concrete_args.to_vec()));
        }
        None
    }

    fn match_type_expr_against_ty(
        &self,
        pat: &TypeExpr,
        concrete: &Ty,
        type_params: &[String],
        bindings: &mut HashMap<String, Ty>,
    ) -> bool {
        match (pat, concrete) {
            (TypeExpr::Named { name, type_args }, c)
                if type_args.is_empty() && type_params.contains(name) =>
            {
                if let Some(prev) = bindings.get(name) {
                    prev == c
                } else {
                    bindings.insert(name.clone(), c.clone());
                    true
                }
            }
            (TypeExpr::I64, Ty::I64)
            | (TypeExpr::I32, Ty::I32)
            | (TypeExpr::U64, Ty::U64)
            | (TypeExpr::U32, Ty::U32)
            | (TypeExpr::U8, Ty::U8)
            | (TypeExpr::F64, Ty::F64)
            | (TypeExpr::F32, Ty::F32)
            | (TypeExpr::F16, Ty::F16)
            | (TypeExpr::Bool, Ty::Bool)
            | (TypeExpr::Str, Ty::Str)
            | (TypeExpr::Void, Ty::Void) => true,
            (TypeExpr::Vec(pi), Ty::Vec(ci)) | (TypeExpr::Slice(pi), Ty::Slice(ci)) => {
                self.match_type_expr_against_ty(pi, ci, type_params, bindings)
            }
            (TypeExpr::Map(pk, pv), Ty::Map(ck, cv)) => {
                self.match_type_expr_against_ty(pk, ck, type_params, bindings)
                    && self.match_type_expr_against_ty(pv, cv, type_params, bindings)
            }
            (TypeExpr::Named { name, type_args }, c) => {
                let (cbase, cargs) = self.ty_origin_and_args(c);
                if &cbase != name || type_args.len() != cargs.len() {
                    return false;
                }
                for (pa, ca) in type_args.iter().zip(cargs.iter()) {
                    if !self.match_type_expr_against_ty(pa, ca, type_params, bindings) {
                        return false;
                    }
                }
                true
            }
            _ => false,
        }
    }

    fn type_implements_trait(&self, ty: &Ty, trait_name: &str, depth: usize) -> bool {
        if depth > 16 {
            return false;
        }
        let (base_name, concrete_args) = self.ty_origin_and_args(ty);
        let Some(entries) = self.trait_impls.get(&(trait_name.to_string(), base_name)) else {
            return false;
        };
        for entry in entries {
            if entry.target_type_args.len() != concrete_args.len() {
                continue;
            }
            let mut bindings = HashMap::new();
            let mut matched = true;
            for (pat, cty) in entry.target_type_args.iter().zip(concrete_args.iter()) {
                if !self.match_type_expr_against_ty(pat, cty, &entry.type_params, &mut bindings) {
                    matched = false;
                    break;
                }
            }
            if !matched {
                continue;
            }
            let mut bounds_ok = true;
            for (tp, req_traits) in &entry.type_param_bounds {
                let Some(bound_ty) = bindings.get(tp) else {
                    bounds_ok = false;
                    break;
                };
                for req_tr in req_traits {
                    if !self.type_implements_trait(bound_ty, req_tr, depth + 1) {
                        bounds_ok = false;
                        break;
                    }
                }
                if !bounds_ok {
                    break;
                }
            }
            if bounds_ok {
                return true;
            }
        }
        false
    }

    fn lower_template_call(
        &mut self,
        template_name: &str,
        init_targs: Vec<Ty>,
        receiver: Option<HirExpr>,
        ast_args: &[CallArg],
        env: &mut TypeEnv,
        subst: &HashMap<String, Ty>,
        span: Span,
    ) -> HirExpr {
        let Some(&decl) = self.fn_templates.get(template_name) else {
            self.errors.push(Diagnostic::error(
                "E0206",
                format!("unknown function `{}`", template_name),
                span,
            ));
            return HirExpr {
                kind: HirExprKind::IntLit(0),
                ty: Ty::I64,
                span,
            };
        };
        let mut prelim_subst: HashMap<String, Ty> = HashMap::new();
        for (tp, ct) in decl.type_params.iter().zip(init_targs.iter()) {
            prelim_subst.insert(tp.clone(), ct.clone());
        }
        let mut all_args: Vec<(ParamMode, HirExpr)> = Vec::with_capacity(ast_args.len() + usize::from(receiver.is_some()));
        let arg_offset = if let Some(rec) = receiver {
            if let Some(p0) = decl.params.first() {
                infer_type_param_bindings(&p0.ty, &rec.ty, &decl.type_params, &mut prelim_subst);
            }
            let self_mode = decl.params.first().map(|p| p.mode).unwrap_or(ParamMode::Read);
            all_args.push((self_mode, rec));
            1usize
        } else {
            0usize
        };
        for (aidx, a) in ast_args.iter().enumerate() {
            let pidx = aidx + arg_offset;
            let hint = if matches!(a.expr.kind, ExprKind::Closure { .. }) {
                self.fn_param_sig_hints
                    .get(&(template_name.to_string(), pidx))
                    .cloned()
                    .map(|(pts, rt)| {
                        let mut csub = subst.clone();
                        csub.extend(prelim_subst.clone());
                        let rpts: Vec<Ty> = pts.iter().map(|t| self.resolve_type(t, &csub, a.span)).collect();
                        let rrt = self.resolve_type(&rt, &csub, a.span);
                        (rpts, Some(rrt))
                    })
            } else {
                None
            };
            let he = if let (ExprKind::Closure { params, ret_ty, body }, Some(sig_hint)) = (&a.expr.kind, hint) {
                self.lower_closure(params, ret_ty, body, Some(sig_hint), env, subst, a.expr.span)
            } else {
                self.lower_expr(&a.expr, env, subst)
            };
            if let Some(p) = decl.params.get(pidx) {
                infer_type_param_bindings(&p.ty, &he.ty, &decl.type_params, &mut prelim_subst);
            }
            let pmode = decl.params.get(pidx).map(|p| p.mode).unwrap_or(a.mode);
            all_args.push((pmode, he));
        }

        let mut concrete_targs = init_targs;
        if concrete_targs.len() < decl.type_params.len() {
            let mut inferred = prelim_subst.clone();
            for (p, (_, arg_expr)) in decl.params.iter().zip(all_args.iter()) {
                infer_type_param_bindings(&p.ty, &arg_expr.ty, &decl.type_params, &mut inferred);
            }
            let mut full = Vec::new();
            for tp in &decl.type_params {
                if let Some(t) = inferred.get(tp) {
                    full.push(t.clone());
                }
            }
            if full.len() == decl.type_params.len() {
                concrete_targs = full;
            }
        }
        let mut fsubst = HashMap::new();
        for (tp, ct) in decl.type_params.iter().zip(concrete_targs.iter()) {
            fsubst.insert(tp.clone(), ct.clone());
        }
        for (pidx, (_, ha)) in all_args.iter_mut().enumerate() {
            if let Some(p) = decl.params.get(pidx) {
                let exp_t = self.resolve_type(&p.ty, &fsubst, ha.span);
                coerce_expr_to_expected(ha, &exp_t);
            }
            if let Some((exp_pts, exp_rt)) = self
                .fn_param_sig_hints
                .get(&(template_name.to_string(), pidx))
                .cloned()
            {
                let rpts: Vec<Ty> = exp_pts.iter().map(|t| self.resolve_type(t, &fsubst, ha.span)).collect();
                let rrt = self.resolve_type(&exp_rt, &fsubst, ha.span);
                let sig_ok = match &ha.ty {
                    Ty::Struct(sname) => self
                        .closure_call_sigs
                        .get(sname)
                        .is_some_and(|(ap, ar)| ap == &rpts && ar == &rrt),
                    _ => false,
                };
                if !sig_ok {
                    self.errors.push(Diagnostic::error(
                        "E0205",
                        format!(
                            "argument {} to `{}` must match `fn({:?}) -> {:?}`",
                            pidx + 1,
                            template_name,
                            rpts,
                            rrt
                        ),
                        ha.span,
                    ));
                }
            }
        }
        let mangled = mangle_fn_name(template_name, &concrete_targs);
        let ret_ty = self.resolve_type(&decl.ret_ty, &fsubst, span);
        self.mangled_to_template
            .insert(mangled.clone(), template_name.to_string());
        if !self.instantiated_fns.contains(&mangled) {
            self.pending_fn_insts
                .push((template_name.to_string(), concrete_targs, span));
        }
        HirExpr {
            kind: HirExprKind::Call {
                callee: mangled,
                args: all_args,
            },
            ty: ret_ty,
            span,
        }
    }

    fn lower_named_fn_ref(&mut self, name: &str, fdecl: &'a FnDecl, span: Span) -> HirExpr {
        if fdecl.params.iter().any(|p| !matches!(p.mode, ParamMode::Read)) {
            self.errors.push(Diagnostic::error(
                "E0232",
                format!(
                    "cannot use function `{}` with `mut`/`take`/`ref` parameters as a read-only `fn(...)` value",
                    name
                ),
                span,
            ));
            return HirExpr {
                kind: HirExprKind::IntLit(0),
                ty: Ty::I64,
                span,
            };
        }
        let struct_name = format!("__FnRef_{}", name);
        let call_name = format!("{}__call", struct_name);
        if !self.monomorphized_structs.contains_key(&struct_name) {
            let empty_subst = HashMap::new();
            let param_tys: Vec<Ty> = fdecl
                .params
                .iter()
                .map(|p| self.resolve_type(&p.ty, &empty_subst, p.span))
                .collect();
            let ret_ty = self.resolve_type(&fdecl.ret_ty, &empty_subst, fdecl.span);
            let hs = HirStruct {
                name: struct_name.clone(),
                fields: vec![("__dummy".to_string(), Ty::I64)],
            };
            self.monomorphized_structs.insert(struct_name.clone(), hs.clone());
            self.hir_structs.push(hs);
            self.closure_call_sigs
                .insert(struct_name.clone(), (param_tys.clone(), ret_ty.clone()));

            let mut hir_params = Vec::with_capacity(param_tys.len() + 1);
            hir_params.push(HirParam {
                name: "__env".to_string(),
                mode: ParamMode::Read,
                ty: Ty::Struct(struct_name.clone()),
                split_fields: Vec::new(),
                span,
            });
            let mut fwd_args = Vec::with_capacity(param_tys.len());
            for (idx, (p, pty)) in fdecl.params.iter().zip(param_tys.iter()).enumerate() {
                let pname = format!("__a{}", idx);
                hir_params.push(HirParam {
                    name: pname.clone(),
                    mode: p.mode,
                    ty: pty.clone(),
                    split_fields: Vec::new(),
                    span: p.span,
                });
                fwd_args.push((
                    p.mode,
                    HirExpr {
                        kind: HirExprKind::Var(pname),
                        ty: pty.clone(),
                        span,
                    },
                ));
            }
            let call_expr = HirExpr {
                kind: HirExprKind::Call {
                    callee: name.to_string(),
                    args: fwd_args,
                },
                ty: ret_ty.clone(),
                span,
            };
            let body = if ret_ty == Ty::Void {
                HirBlock {
                    stmts: vec![HirStmt::Expr(call_expr)],
                    tail_expr: None,
                    ty: Ty::Void,
                    span,
                }
            } else {
                HirBlock {
                    stmts: Vec::new(),
                    tail_expr: Some(Box::new(call_expr)),
                    ty: ret_ty.clone(),
                    span,
                }
            };
            let mut full_ptys = vec![Ty::Struct(struct_name.clone())];
            full_ptys.extend(param_tys);
            self.fn_sigs.insert(call_name.clone(), (full_ptys, ret_ty.clone()));
            self.hir_fns.push(HirFn {
                name: call_name,
                is_pub: false,
                params: hir_params,
                ret_ty,
                provenance_of: Vec::new(),
                effects: fdecl.effects.clone(),
                requires: Vec::new(),
                ensures: Vec::new(),
                specialize: false,
                is_test: false,
                is_bench: false,
                package_origin: fdecl.package_origin.clone(),
                allowed_caps: fdecl.allowed_caps.clone(),
                effect_insert_pos: None,
                body,
                span,
            });
        }
        HirExpr {
            kind: HirExprKind::StructLit {
                name: struct_name.clone(),
                fields: vec![(
                    "__dummy".to_string(),
                    HirExpr {
                        kind: HirExprKind::IntLit(0),
                        ty: Ty::I64,
                        span,
                    },
                )],
            },
            ty: Ty::Struct(struct_name),
            span,
        }
    }

    fn lower_stream_closure_inline(
        &mut self,
        closure_expr: &Expr,
        bindings: Vec<(String, HirExpr)>,
        env: &mut TypeEnv,
        subst: &HashMap<String, Ty>,
    ) -> Option<(Vec<HirStmt>, HirExpr)> {
        let ExprKind::Closure { params, ret_ty, body } = &closure_expr.kind else {
            return None;
        };
        if params.len() != bindings.len() {
            self.errors.push(Diagnostic::error(
                "E0234",
                format!(
                    "stream closure expects {} parameter(s), got {}",
                    bindings.len(),
                    params.len()
                ),
                closure_expr.span,
            ));
            return None;
        }
        env.push_scope();
        let mut prelude = Vec::with_capacity(bindings.len());
        for (p, (_role, val_expr)) in params.iter().zip(bindings.into_iter()) {
            let mut v = val_expr;
            if let Some(ref pte) = p.ty {
                let exp_ty = self.resolve_type(pte, subst, p.span);
                coerce_expr_to_expected(&mut v, &exp_ty);
            }
            let bty = v.ty.clone();
            prelude.push(HirStmt::Let {
                name: p.name.clone(),
                mutable: false,
                ty: bty.clone(),
                value: v,
                span: p.span,
            });
            env.define(p.name.clone(), bty);
        }
        let mut hbody = self.lower_block(body, env, subst);
        env.pop_scope();
        if let Some(rte) = ret_ty {
            let exp_ret = self.resolve_type(rte, subst, closure_expr.span);
            if let Some(ref mut t) = hbody.tail_expr {
                coerce_expr_to_expected(t, &exp_ret);
                hbody.ty = t.ty.clone();
            }
        }
        let out_ty = hbody.ty.clone();
        let tail = if let Some(t) = hbody.tail_expr.take() {
            prelude.extend(hbody.stmts);
            *t
        } else {
            prelude.extend(hbody.stmts);
            HirExpr {
                kind: HirExprKind::IntLit(0),
                ty: out_ty,
                span: closure_expr.span,
            }
        };
        Some((prelude, tail))
    }

    fn try_lower_stream_pipeline(
        &mut self,
        receiver: &Expr,
        term_method: &str,
        term_args: &[CallArg],
        env: &mut TypeEnv,
        subst: &HashMap<String, Ty>,
        span: Span,
    ) -> Option<HirExpr> {
        let is_terminal = matches!(
            term_method,
            "fold"
                | "sum"
                | "count"
                | "min_or"
                | "max_or"
                | "any"
                | "all"
                | "for_each"
                | "collect"
                | "par_sum"
                | "par_count"
                | "par_min"
                | "par_max"
        );
        if !is_terminal {
            return None;
        }

        enum StreamAdapter<'a> {
            Map(&'a Expr),
            Filter(&'a Expr),
            Take(&'a Expr),
            Skip(&'a Expr),
            Enumerate,
            Inspect(&'a Expr),
        }
        let mut adapters_rev: Vec<StreamAdapter<'_>> = Vec::new();
        let mut cur: &Expr = receiver;
        loop {
            match &cur.kind {
                ExprKind::MethodCall { receiver: inner, method, args } => match method.as_str() {
                    "map" if args.len() == 1 => {
                        adapters_rev.push(StreamAdapter::Map(&args[0].expr));
                        cur = inner;
                    }
                    "filter" if args.len() == 1 => {
                        adapters_rev.push(StreamAdapter::Filter(&args[0].expr));
                        cur = inner;
                    }
                    "take" if args.len() == 1 => {
                        adapters_rev.push(StreamAdapter::Take(&args[0].expr));
                        cur = inner;
                    }
                    "skip" if args.len() == 1 => {
                        adapters_rev.push(StreamAdapter::Skip(&args[0].expr));
                        cur = inner;
                    }
                    "enumerate" if args.is_empty() => {
                        adapters_rev.push(StreamAdapter::Enumerate);
                        cur = inner;
                    }
                    "inspect" if args.len() == 1 => {
                        adapters_rev.push(StreamAdapter::Inspect(&args[0].expr));
                        cur = inner;
                    }
                    "iter" if args.is_empty() => break,
                    "bytes" if args.is_empty() => break,
                    _ => return None,
                },
                ExprKind::Range { .. } => break,
                _ => return None,
            }
        }

        let sid = self.synth_id;
        self.synth_id += 1;
        let iv_name = format!("__sf_iv_{}", sid);
        let mut outer_stmts: Vec<HirStmt> = Vec::new();

        enum SourceKind {
            Range,
            VecOrSlice(String, Ty),
            StrBytes(String),
        }
        let (src_kind, mut start_expr, mut end_expr, inclusive, elem_ty) = match &cur.kind {
            ExprKind::Range { start, end, inclusive } => {
                let hs = self.lower_expr(start, env, subst);
                let he = self.lower_expr(end, env, subst);
                let ety = if hs.ty.is_int() { hs.ty.clone() } else { Ty::I64 };
                (SourceKind::Range, hs, he, *inclusive, ety)
            }
            ExprKind::MethodCall { receiver: src_rec, method, args }
                if args.is_empty() && method == "iter" =>
            {
                let hsrc = self.lower_expr(src_rec, env, subst);
                let ety = match &hsrc.ty {
                    Ty::Vec(t) | Ty::Slice(t) => (**t).clone(),
                    _ => return None,
                };
                let src_var_name = format!("__sf_src_{}", sid);
                let src_ty = hsrc.ty.clone();
                outer_stmts.push(HirStmt::Let {
                    name: src_var_name.clone(),
                    mutable: false,
                    ty: src_ty.clone(),
                    value: hsrc,
                    span,
                });
                let len_expr = HirExpr {
                    kind: HirExprKind::VecLen {
                        vec: Box::new(HirExpr {
                            kind: HirExprKind::Var(src_var_name.clone()),
                            ty: src_ty,
                            span,
                        }),
                    },
                    ty: Ty::I64,
                    span,
                };
                (
                    SourceKind::VecOrSlice(src_var_name, ety.clone()),
                    HirExpr { kind: HirExprKind::IntLit(0), ty: Ty::I64, span },
                    len_expr,
                    false,
                    ety,
                )
            }
            ExprKind::MethodCall { receiver: src_rec, method, args }
                if args.is_empty() && method == "bytes" =>
            {
                let hsrc = self.lower_expr(src_rec, env, subst);
                if hsrc.ty != Ty::Str {
                    return None;
                }
                let src_var_name = format!("__sf_src_{}", sid);
                outer_stmts.push(HirStmt::Let {
                    name: src_var_name.clone(),
                    mutable: false,
                    ty: Ty::Str,
                    value: hsrc,
                    span,
                });
                let len_expr = HirExpr {
                    kind: HirExprKind::StrLen {
                        str_expr: Box::new(HirExpr {
                            kind: HirExprKind::Var(src_var_name.clone()),
                            ty: Ty::Str,
                            span,
                        }),
                    },
                    ty: Ty::I64,
                    span,
                };
                (
                    SourceKind::StrBytes(src_var_name),
                    HirExpr { kind: HirExprKind::IntLit(0), ty: Ty::I64, span },
                    len_expr,
                    false,
                    Ty::I64,
                )
            }
            _ => return None,
        };

        let mut adapters: Vec<StreamAdapter<'_>> = adapters_rev;
        adapters.reverse();

        let is_par = matches!(term_method, "par_sum" | "par_count" | "par_min" | "par_max");
        if is_par {
            let mut par_end = if inclusive {
                HirExpr {
                    kind: HirExprKind::Binary {
                        op: BinOp::Add,
                        lhs: Box::new(end_expr),
                        rhs: Box::new(HirExpr { kind: HirExprKind::IntLit(1), ty: Ty::I64, span }),
                    },
                    ty: Ty::I64,
                    span,
                }
            } else {
                end_expr
            };
            let mut par_start = start_expr;
            let mut leading_open = true;
            let mut par_body_stmts: Vec<HirStmt> = Vec::new();
            let mut par_conds: Vec<HirExpr> = Vec::new();
            let mut cur_elem = match &src_kind {
                SourceKind::Range => HirExpr {
                    kind: HirExprKind::Var(iv_name.clone()),
                    ty: elem_ty.clone(),
                    span,
                },
                SourceKind::VecOrSlice(sv, et) => HirExpr {
                    kind: HirExprKind::VecIndex {
                        vec: Box::new(HirExpr {
                            kind: HirExprKind::Var(sv.clone()),
                            ty: Ty::Vec(Box::new(et.clone())),
                            span,
                        }),
                        index: Box::new(HirExpr {
                            kind: HirExprKind::Var(iv_name.clone()),
                            ty: Ty::I64,
                            span,
                        }),
                    },
                    ty: et.clone(),
                    span,
                },
                SourceKind::StrBytes(sv) => HirExpr {
                    kind: HirExprKind::Call {
                        callee: "str_byte_at".to_string(),
                        args: vec![
                            (ParamMode::Read, HirExpr { kind: HirExprKind::Var(sv.clone()), ty: Ty::Str, span }),
                            (ParamMode::Read, HirExpr { kind: HirExprKind::Var(iv_name.clone()), ty: Ty::I64, span }),
                        ],
                    },
                    ty: Ty::I64,
                    span,
                },
            };
            let mut a_seq = 0usize;
            for ad in adapters {
                match ad {
                    StreamAdapter::Skip(kexpr) if leading_open => {
                        let hk = self.lower_expr(kexpr, env, subst);
                        let sk_name = format!("__sf_psk_{}_{}", sid, a_seq);
                        a_seq += 1;
                        outer_stmts.push(HirStmt::Let { name: sk_name.clone(), mutable: false, ty: Ty::I64, value: hk, span });
                        let skv = HirExpr { kind: HirExprKind::Var(sk_name), ty: Ty::I64, span };
                        let safe_sk = HirExpr {
                            kind: HirExprKind::IfExpr {
                                cond: Box::new(HirExpr {
                                    kind: HirExprKind::Binary { op: BinOp::Gt, lhs: Box::new(skv.clone()), rhs: Box::new(HirExpr { kind: HirExprKind::IntLit(0), ty: Ty::I64, span }) },
                                    ty: Ty::Bool,
                                    span,
                                }),
                                then_block: HirBlock { stmts: Vec::new(), tail_expr: Some(Box::new(skv)), ty: Ty::I64, span },
                                else_block: HirBlock { stmts: Vec::new(), tail_expr: Some(Box::new(HirExpr { kind: HirExprKind::IntLit(0), ty: Ty::I64, span })), ty: Ty::I64, span },
                            },
                            ty: Ty::I64,
                            span,
                        };
                        let cand = HirExpr {
                            kind: HirExprKind::Binary { op: BinOp::Add, lhs: Box::new(par_start), rhs: Box::new(safe_sk) },
                            ty: Ty::I64,
                            span,
                        };
                        let sn = format!("__sf_ps_{}_{}", sid, a_seq);
                        a_seq += 1;
                        outer_stmts.push(HirStmt::Let { name: sn.clone(), mutable: false, ty: Ty::I64, value: cand, span });
                        par_start = HirExpr { kind: HirExprKind::Var(sn), ty: Ty::I64, span };
                    }
                    StreamAdapter::Take(kexpr) if leading_open => {
                        let hk = self.lower_expr(kexpr, env, subst);
                        let tk_name = format!("__sf_ptk_{}_{}", sid, a_seq);
                        a_seq += 1;
                        outer_stmts.push(HirStmt::Let { name: tk_name.clone(), mutable: false, ty: Ty::I64, value: hk, span });
                        let tkv = HirExpr { kind: HirExprKind::Var(tk_name), ty: Ty::I64, span };
                        let lim = HirExpr {
                            kind: HirExprKind::Binary {
                                op: BinOp::Add,
                                lhs: Box::new(par_start.clone()),
                                rhs: Box::new(HirExpr {
                                    kind: HirExprKind::IfExpr {
                                        cond: Box::new(HirExpr {
                                            kind: HirExprKind::Binary { op: BinOp::Gt, lhs: Box::new(tkv.clone()), rhs: Box::new(HirExpr { kind: HirExprKind::IntLit(0), ty: Ty::I64, span }) },
                                            ty: Ty::Bool,
                                            span,
                                        }),
                                        then_block: HirBlock { stmts: Vec::new(), tail_expr: Some(Box::new(tkv)), ty: Ty::I64, span },
                                        else_block: HirBlock { stmts: Vec::new(), tail_expr: Some(Box::new(HirExpr { kind: HirExprKind::IntLit(0), ty: Ty::I64, span })), ty: Ty::I64, span },
                                    },
                                    ty: Ty::I64,
                                    span,
                                }),
                            },
                            ty: Ty::I64,
                            span,
                        };
                        let en = format!("__sf_pe_{}_{}", sid, a_seq);
                        a_seq += 1;
                        outer_stmts.push(HirStmt::Let { name: en.clone(), mutable: false, ty: Ty::I64, value: lim, span });
                        let env_v = HirExpr { kind: HirExprKind::Var(en), ty: Ty::I64, span };
                        par_end = HirExpr {
                            kind: HirExprKind::IfExpr {
                                cond: Box::new(HirExpr {
                                    kind: HirExprKind::Binary { op: BinOp::Lt, lhs: Box::new(env_v.clone()), rhs: Box::new(par_end.clone()) },
                                    ty: Ty::Bool,
                                    span,
                                }),
                                then_block: HirBlock { stmts: Vec::new(), tail_expr: Some(Box::new(env_v)), ty: Ty::I64, span },
                                else_block: HirBlock { stmts: Vec::new(), tail_expr: Some(Box::new(par_end)), ty: Ty::I64, span },
                            },
                            ty: Ty::I64,
                            span,
                        };
                    }
                    StreamAdapter::Map(c) => {
                        leading_open = false;
                        let (pre, val) = self.lower_stream_closure_inline(c, vec![("x".into(), cur_elem.clone())], env, subst)?;
                        let mn = format!("__sf_pm_{}_{}", sid, a_seq);
                        a_seq += 1;
                        let mty = val.ty.clone();
                        par_body_stmts.extend(pre);
                        par_body_stmts.push(HirStmt::Let { name: mn.clone(), mutable: false, ty: mty.clone(), value: val, span });
                        cur_elem = HirExpr { kind: HirExprKind::Var(mn), ty: mty, span };
                    }
                    StreamAdapter::Filter(c) => {
                        leading_open = false;
                        let (pre, pred) = self.lower_stream_closure_inline(c, vec![("x".into(), cur_elem.clone())], env, subst)?;
                        par_body_stmts.extend(pre);
                        par_conds.push(pred);
                    }
                    StreamAdapter::Take(_) | StreamAdapter::Skip(_) | StreamAdapter::Enumerate | StreamAdapter::Inspect(_) => {
                        self.errors.push(Diagnostic::error(
                            "E0234",
                            format!("stateful/side-effect adapter cannot be used inside `.{}()`; use sequential `.fold()`/`.sum()`/`.count()`", term_method),
                            span,
                        ));
                        return Some(HirExpr { kind: HirExprKind::IntLit(0), ty: Ty::I64, span });
                    }
                }
            }
            let (op, init_expr, raw_val) = match term_method {
                "par_sum" => {
                    let id = if cur_elem.ty.is_float() {
                        HirExpr { kind: HirExprKind::FloatLit(0.0), ty: cur_elem.ty.clone(), span }
                    } else {
                        HirExpr { kind: HirExprKind::IntLit(0), ty: cur_elem.ty.clone(), span }
                    };
                    (ReduceOp::Add, id, cur_elem)
                }
                "par_count" => (
                    ReduceOp::Add,
                    HirExpr { kind: HirExprKind::IntLit(0), ty: Ty::I64, span },
                    HirExpr { kind: HirExprKind::IntLit(1), ty: Ty::I64, span },
                ),
                "par_min" | "par_max" => {
                    let init_e = term_args
                        .first()
                        .map(|a| self.lower_expr(&a.expr, env, subst))
                        .unwrap_or(HirExpr { kind: HirExprKind::IntLit(0), ty: cur_elem.ty.clone(), span });
                    let rop = if term_method == "par_min" { ReduceOp::Min } else { ReduceOp::Max };
                    (rop, init_e, cur_elem)
                }
                _ => unreachable!(),
            };
            let res_ty = init_expr.ty.clone();
            let mut val_expr = raw_val;
            coerce_expr_to_expected(&mut val_expr, &res_ty);
            let combined_tail = if par_conds.is_empty() {
                val_expr
            } else {
                let mut cond = par_conds.remove(0);
                for c in par_conds {
                    cond = HirExpr {
                        kind: HirExprKind::Binary { op: BinOp::And, lhs: Box::new(cond), rhs: Box::new(c) },
                        ty: Ty::Bool,
                        span,
                    };
                }
                HirExpr {
                    kind: HirExprKind::IfExpr {
                        cond: Box::new(cond),
                        then_block: HirBlock { stmts: Vec::new(), tail_expr: Some(Box::new(val_expr)), ty: res_ty.clone(), span },
                        else_block: HirBlock { stmts: Vec::new(), tail_expr: Some(Box::new(init_expr.clone())), ty: res_ty.clone(), span },
                    },
                    ty: res_ty.clone(),
                    span,
                }
            };
            let pr = HirExpr {
                kind: HirExprKind::ParReduce {
                    op,
                    init: Box::new(init_expr),
                    var: iv_name,
                    start: Box::new(par_start),
                    end: Box::new(par_end),
                    exec: ExecSpace::Par,
                    body: HirBlock { stmts: par_body_stmts, tail_expr: Some(Box::new(combined_tail)), ty: res_ty.clone(), span },
                },
                ty: res_ty.clone(),
                span,
            };
            return Some(HirExpr {
                kind: HirExprKind::IfExpr {
                    cond: Box::new(HirExpr { kind: HirExprKind::BoolLit(true), ty: Ty::Bool, span }),
                    then_block: HirBlock { stmts: outer_stmts, tail_expr: Some(Box::new(pr)), ty: res_ty.clone(), span },
                    else_block: HirBlock {
                        stmts: Vec::new(),
                        tail_expr: Some(Box::new(if res_ty.is_float() {
                            HirExpr { kind: HirExprKind::FloatLit(0.0), ty: res_ty.clone(), span }
                        } else {
                            HirExpr { kind: HirExprKind::IntLit(0), ty: res_ty.clone(), span }
                        })),
                        ty: res_ty.clone(),
                        span,
                    },
                },
                ty: res_ty,
                span,
            });
        }

        let mut loop_stmts: Vec<HirStmt> = Vec::new();
        let mut leading_open = true;
        let mut enumerated = false;
        let mut enum_var_name = String::new();
        let mut cur_elem = match &src_kind {
            SourceKind::Range => HirExpr { kind: HirExprKind::Var(iv_name.clone()), ty: elem_ty.clone(), span },
            SourceKind::VecOrSlice(sv, et) => HirExpr {
                kind: HirExprKind::VecIndex {
                    vec: Box::new(HirExpr { kind: HirExprKind::Var(sv.clone()), ty: Ty::Vec(Box::new(et.clone())), span }),
                    index: Box::new(HirExpr { kind: HirExprKind::Var(iv_name.clone()), ty: Ty::I64, span }),
                },
                ty: et.clone(),
                span,
            },
            SourceKind::StrBytes(sv) => HirExpr {
                kind: HirExprKind::Call {
                    callee: "str_byte_at".to_string(),
                    args: vec![
                        (ParamMode::Read, HirExpr { kind: HirExprKind::Var(sv.clone()), ty: Ty::Str, span }),
                        (ParamMode::Read, HirExpr { kind: HirExprKind::Var(iv_name.clone()), ty: Ty::I64, span }),
                    ],
                },
                ty: Ty::I64,
                span,
            },
        };
        let mut a_seq = 0usize;
        let mut loop_inclusive = inclusive;
        for ad in adapters {
            match ad {
                StreamAdapter::Skip(kexpr) if leading_open => {
                    let hk = self.lower_expr(kexpr, env, subst);
                    let sk_name = format!("__sf_sk_{}_{}", sid, a_seq);
                    a_seq += 1;
                    outer_stmts.push(HirStmt::Let { name: sk_name.clone(), mutable: false, ty: Ty::I64, value: hk, span });
                    let skv = HirExpr { kind: HirExprKind::Var(sk_name), ty: Ty::I64, span };
                    let pos_sk = HirExpr {
                        kind: HirExprKind::IfExpr {
                            cond: Box::new(HirExpr { kind: HirExprKind::Binary { op: BinOp::Gt, lhs: Box::new(skv.clone()), rhs: Box::new(HirExpr { kind: HirExprKind::IntLit(0), ty: Ty::I64, span }) }, ty: Ty::Bool, span }),
                            then_block: HirBlock { stmts: Vec::new(), tail_expr: Some(Box::new(skv)), ty: Ty::I64, span },
                            else_block: HirBlock { stmts: Vec::new(), tail_expr: Some(Box::new(HirExpr { kind: HirExprKind::IntLit(0), ty: Ty::I64, span })), ty: Ty::I64, span },
                        },
                        ty: Ty::I64,
                        span,
                    };
                    let sn = format!("__sf_s_{}_{}", sid, a_seq);
                    a_seq += 1;
                    outer_stmts.push(HirStmt::Let { name: sn.clone(), mutable: false, ty: Ty::I64, value: HirExpr { kind: HirExprKind::Binary { op: BinOp::Add, lhs: Box::new(start_expr), rhs: Box::new(pos_sk) }, ty: Ty::I64, span }, span });
                    start_expr = HirExpr { kind: HirExprKind::Var(sn), ty: Ty::I64, span };
                }
                StreamAdapter::Take(kexpr) if leading_open => {
                    let hk = self.lower_expr(kexpr, env, subst);
                    let tk_name = format!("__sf_tk_{}_{}", sid, a_seq);
                    a_seq += 1;
                    outer_stmts.push(HirStmt::Let { name: tk_name.clone(), mutable: false, ty: Ty::I64, value: hk, span });
                    let tkv = HirExpr { kind: HirExprKind::Var(tk_name), ty: Ty::I64, span };
                    let pos_tk = HirExpr {
                        kind: HirExprKind::IfExpr {
                            cond: Box::new(HirExpr { kind: HirExprKind::Binary { op: BinOp::Gt, lhs: Box::new(tkv.clone()), rhs: Box::new(HirExpr { kind: HirExprKind::IntLit(0), ty: Ty::I64, span }) }, ty: Ty::Bool, span }),
                            then_block: HirBlock { stmts: Vec::new(), tail_expr: Some(Box::new(tkv)), ty: Ty::I64, span },
                            else_block: HirBlock { stmts: Vec::new(), tail_expr: Some(Box::new(HirExpr { kind: HirExprKind::IntLit(0), ty: Ty::I64, span })), ty: Ty::I64, span },
                        },
                        ty: Ty::I64,
                        span,
                    };
                    let lim_name = format!("__sf_lim_{}_{}", sid, a_seq);
                    a_seq += 1;
                    let excl_end = if loop_inclusive {
                        HirExpr { kind: HirExprKind::Binary { op: BinOp::Add, lhs: Box::new(end_expr), rhs: Box::new(HirExpr { kind: HirExprKind::IntLit(1), ty: Ty::I64, span }) }, ty: Ty::I64, span }
                    } else {
                        end_expr
                    };
                    loop_inclusive = false;
                    let sum_end = HirExpr { kind: HirExprKind::Binary { op: BinOp::Add, lhs: Box::new(start_expr.clone()), rhs: Box::new(pos_tk) }, ty: Ty::I64, span };
                    outer_stmts.push(HirStmt::Let {
                        name: lim_name.clone(),
                        mutable: false,
                        ty: Ty::I64,
                        value: HirExpr {
                            kind: HirExprKind::IfExpr {
                                cond: Box::new(HirExpr { kind: HirExprKind::Binary { op: BinOp::Lt, lhs: Box::new(sum_end.clone()), rhs: Box::new(excl_end.clone()) }, ty: Ty::Bool, span }),
                                then_block: HirBlock { stmts: Vec::new(), tail_expr: Some(Box::new(sum_end)), ty: Ty::I64, span },
                                else_block: HirBlock { stmts: Vec::new(), tail_expr: Some(Box::new(excl_end)), ty: Ty::I64, span },
                            },
                            ty: Ty::I64,
                            span,
                        },
                        span,
                    });
                    end_expr = HirExpr { kind: HirExprKind::Var(lim_name), ty: Ty::I64, span };
                }
                StreamAdapter::Skip(kexpr) => {
                    let hk = self.lower_expr(kexpr, env, subst);
                    let rem_name = format!("__sf_skr_{}_{}", sid, a_seq);
                    a_seq += 1;
                    outer_stmts.push(HirStmt::Let { name: rem_name.clone(), mutable: true, ty: Ty::I64, value: hk, span });
                    loop_stmts.push(HirStmt::If {
                        cond: HirExpr { kind: HirExprKind::Binary { op: BinOp::Gt, lhs: Box::new(HirExpr { kind: HirExprKind::Var(rem_name.clone()), ty: Ty::I64, span }), rhs: Box::new(HirExpr { kind: HirExprKind::IntLit(0), ty: Ty::I64, span }) }, ty: Ty::Bool, span },
                        then_block: HirBlock {
                            stmts: vec![
                                HirStmt::Assign { target: HirLValue::Var { name: rem_name, ty: Ty::I64, span }, op: AssignOp::SubAssign, value: HirExpr { kind: HirExprKind::IntLit(1), ty: Ty::I64, span }, span },
                                HirStmt::Continue(span),
                            ],
                            tail_expr: None,
                            ty: Ty::Void,
                            span,
                        },
                        else_block: None,
                        span,
                    });
                }
                StreamAdapter::Take(kexpr) => {
                    let hk = self.lower_expr(kexpr, env, subst);
                    let rem_name = format!("__sf_tkr_{}_{}", sid, a_seq);
                    a_seq += 1;
                    outer_stmts.push(HirStmt::Let { name: rem_name.clone(), mutable: true, ty: Ty::I64, value: hk, span });
                    loop_stmts.push(HirStmt::If {
                        cond: HirExpr { kind: HirExprKind::Binary { op: BinOp::Le, lhs: Box::new(HirExpr { kind: HirExprKind::Var(rem_name.clone()), ty: Ty::I64, span }), rhs: Box::new(HirExpr { kind: HirExprKind::IntLit(0), ty: Ty::I64, span }) }, ty: Ty::Bool, span },
                        then_block: HirBlock { stmts: vec![HirStmt::Break(span)], tail_expr: None, ty: Ty::Void, span },
                        else_block: None,
                        span,
                    });
                    loop_stmts.push(HirStmt::Assign { target: HirLValue::Var { name: rem_name, ty: Ty::I64, span }, op: AssignOp::SubAssign, value: HirExpr { kind: HirExprKind::IntLit(1), ty: Ty::I64, span }, span });
                }
                StreamAdapter::Enumerate => {
                    leading_open = false;
                    let ev = format!("__sf_en_{}_{}", sid, a_seq);
                    let cur_ev = format!("__sf_enc_{}_{}", sid, a_seq);
                    a_seq += 1;
                    outer_stmts.push(HirStmt::Let { name: ev.clone(), mutable: true, ty: Ty::I64, value: HirExpr { kind: HirExprKind::IntLit(0), ty: Ty::I64, span }, span });
                    loop_stmts.push(HirStmt::Let { name: cur_ev.clone(), mutable: false, ty: Ty::I64, value: HirExpr { kind: HirExprKind::Var(ev.clone()), ty: Ty::I64, span }, span });
                    loop_stmts.push(HirStmt::Assign { target: HirLValue::Var { name: ev, ty: Ty::I64, span }, op: AssignOp::AddAssign, value: HirExpr { kind: HirExprKind::IntLit(1), ty: Ty::I64, span }, span });
                    enumerated = true;
                    enum_var_name = cur_ev;
                }
                StreamAdapter::Map(c) => {
                    leading_open = false;
                    let binds = if enumerated {
                        vec![("i".into(), HirExpr { kind: HirExprKind::Var(enum_var_name.clone()), ty: Ty::I64, span }), ("x".into(), cur_elem.clone())]
                    } else {
                        vec![("x".into(), cur_elem.clone())]
                    };
                    let (pre, val) = self.lower_stream_closure_inline(c, binds, env, subst)?;
                    let mn = format!("__sf_m_{}_{}", sid, a_seq);
                    a_seq += 1;
                    let mty = val.ty.clone();
                    loop_stmts.extend(pre);
                    loop_stmts.push(HirStmt::Let { name: mn.clone(), mutable: false, ty: mty.clone(), value: val, span });
                    cur_elem = HirExpr { kind: HirExprKind::Var(mn), ty: mty, span };
                }
                StreamAdapter::Filter(c) => {
                    leading_open = false;
                    let binds = if enumerated {
                        vec![("i".into(), HirExpr { kind: HirExprKind::Var(enum_var_name.clone()), ty: Ty::I64, span }), ("x".into(), cur_elem.clone())]
                    } else {
                        vec![("x".into(), cur_elem.clone())]
                    };
                    let (pre, pred) = self.lower_stream_closure_inline(c, binds, env, subst)?;
                    loop_stmts.extend(pre);
                    loop_stmts.push(HirStmt::If {
                        cond: HirExpr { kind: HirExprKind::Unary { op: UnaryOp::Not, operand: Box::new(pred) }, ty: Ty::Bool, span },
                        then_block: HirBlock { stmts: vec![HirStmt::Continue(span)], tail_expr: None, ty: Ty::Void, span },
                        else_block: None,
                        span,
                    });
                }
                StreamAdapter::Inspect(c) => {
                    leading_open = false;
                    let binds = if enumerated {
                        vec![("i".into(), HirExpr { kind: HirExprKind::Var(enum_var_name.clone()), ty: Ty::I64, span }), ("x".into(), cur_elem.clone())]
                    } else {
                        vec![("x".into(), cur_elem.clone())]
                    };
                    let (pre, _val) = self.lower_stream_closure_inline(c, binds, env, subst)?;
                    loop_stmts.extend(pre);
                }
            }
        }

        let acc_name = format!("__sf_acc_{}", sid);
        let (res_ty, fallback_expr) = match term_method {
            "sum" => {
                let rty = cur_elem.ty.clone();
                let z = if rty.is_float() {
                    HirExpr { kind: HirExprKind::FloatLit(0.0), ty: rty.clone(), span }
                } else {
                    HirExpr { kind: HirExprKind::IntLit(0), ty: rty.clone(), span }
                };
                outer_stmts.push(HirStmt::Let { name: acc_name.clone(), mutable: true, ty: rty.clone(), value: z.clone(), span });
                loop_stmts.push(HirStmt::Assign { target: HirLValue::Var { name: acc_name.clone(), ty: rty.clone(), span }, op: AssignOp::AddAssign, value: cur_elem, span });
                (rty, z)
            }
            "count" => {
                let z = HirExpr { kind: HirExprKind::IntLit(0), ty: Ty::I64, span };
                outer_stmts.push(HirStmt::Let { name: acc_name.clone(), mutable: true, ty: Ty::I64, value: z.clone(), span });
                loop_stmts.push(HirStmt::Assign { target: HirLValue::Var { name: acc_name.clone(), ty: Ty::I64, span }, op: AssignOp::AddAssign, value: HirExpr { kind: HirExprKind::IntLit(1), ty: Ty::I64, span }, span });
                (Ty::I64, z)
            }
            "min_or" | "max_or" => {
                let def_e = term_args
                    .first()
                    .map(|a| self.lower_expr(&a.expr, env, subst))
                    .unwrap_or(HirExpr { kind: HirExprKind::IntLit(0), ty: cur_elem.ty.clone(), span });
                let rty = cur_elem.ty.clone();
                let seen_name = format!("__sf_seen_{}", sid);
                outer_stmts.push(HirStmt::Let { name: seen_name.clone(), mutable: true, ty: Ty::Bool, value: HirExpr { kind: HirExprKind::BoolLit(false), ty: Ty::Bool, span }, span });
                outer_stmts.push(HirStmt::Let { name: acc_name.clone(), mutable: true, ty: rty.clone(), value: def_e.clone(), span });
                let cmp_op = if term_method == "min_or" { BinOp::Lt } else { BinOp::Gt };
                let cond = HirExpr {
                    kind: HirExprKind::Binary {
                        op: BinOp::Or,
                        lhs: Box::new(HirExpr { kind: HirExprKind::Unary { op: UnaryOp::Not, operand: Box::new(HirExpr { kind: HirExprKind::Var(seen_name.clone()), ty: Ty::Bool, span }) }, ty: Ty::Bool, span }),
                        rhs: Box::new(HirExpr { kind: HirExprKind::Binary { op: cmp_op, lhs: Box::new(cur_elem.clone()), rhs: Box::new(HirExpr { kind: HirExprKind::Var(acc_name.clone()), ty: rty.clone(), span }) }, ty: Ty::Bool, span }),
                    },
                    ty: Ty::Bool,
                    span,
                };
                loop_stmts.push(HirStmt::If {
                    cond,
                    then_block: HirBlock {
                        stmts: vec![
                            HirStmt::Assign { target: HirLValue::Var { name: acc_name.clone(), ty: rty.clone(), span }, op: AssignOp::Assign, value: cur_elem, span },
                            HirStmt::Assign { target: HirLValue::Var { name: seen_name, ty: Ty::Bool, span }, op: AssignOp::Assign, value: HirExpr { kind: HirExprKind::BoolLit(true), ty: Ty::Bool, span }, span },
                        ],
                        tail_expr: None,
                        ty: Ty::Void,
                        span,
                    },
                    else_block: None,
                    span,
                });
                (rty, def_e)
            }
            "fold" if term_args.len() == 2 => {
                let init_e = self.lower_expr(&term_args[0].expr, env, subst);
                let rty = init_e.ty.clone();
                outer_stmts.push(HirStmt::Let { name: acc_name.clone(), mutable: true, ty: rty.clone(), value: init_e.clone(), span });
                let binds = if enumerated {
                    vec![("acc".into(), HirExpr { kind: HirExprKind::Var(acc_name.clone()), ty: rty.clone(), span }), ("i".into(), HirExpr { kind: HirExprKind::Var(enum_var_name.clone()), ty: Ty::I64, span }), ("x".into(), cur_elem)]
                } else {
                    vec![("acc".into(), HirExpr { kind: HirExprKind::Var(acc_name.clone()), ty: rty.clone(), span }), ("x".into(), cur_elem)]
                };
                let (pre, mut next_acc) = self.lower_stream_closure_inline(&term_args[1].expr, binds, env, subst)?;
                coerce_expr_to_expected(&mut next_acc, &rty);
                loop_stmts.extend(pre);
                loop_stmts.push(HirStmt::Assign { target: HirLValue::Var { name: acc_name.clone(), ty: rty.clone(), span }, op: AssignOp::Assign, value: next_acc, span });
                (rty, init_e)
            }
            "any" if term_args.len() == 1 => {
                let z = HirExpr { kind: HirExprKind::BoolLit(false), ty: Ty::Bool, span };
                outer_stmts.push(HirStmt::Let { name: acc_name.clone(), mutable: true, ty: Ty::Bool, value: z.clone(), span });
                let binds = if enumerated {
                    vec![("i".into(), HirExpr { kind: HirExprKind::Var(enum_var_name.clone()), ty: Ty::I64, span }), ("x".into(), cur_elem)]
                } else {
                    vec![("x".into(), cur_elem)]
                };
                let (pre, pred) = self.lower_stream_closure_inline(&term_args[0].expr, binds, env, subst)?;
                loop_stmts.extend(pre);
                loop_stmts.push(HirStmt::If {
                    cond: pred,
                    then_block: HirBlock {
                        stmts: vec![
                            HirStmt::Assign { target: HirLValue::Var { name: acc_name.clone(), ty: Ty::Bool, span }, op: AssignOp::Assign, value: HirExpr { kind: HirExprKind::BoolLit(true), ty: Ty::Bool, span }, span },
                            HirStmt::Break(span),
                        ],
                        tail_expr: None,
                        ty: Ty::Void,
                        span,
                    },
                    else_block: None,
                    span,
                });
                (Ty::Bool, z)
            }
            "all" if term_args.len() == 1 => {
                let t = HirExpr { kind: HirExprKind::BoolLit(true), ty: Ty::Bool, span };
                outer_stmts.push(HirStmt::Let { name: acc_name.clone(), mutable: true, ty: Ty::Bool, value: t.clone(), span });
                let binds = if enumerated {
                    vec![("i".into(), HirExpr { kind: HirExprKind::Var(enum_var_name.clone()), ty: Ty::I64, span }), ("x".into(), cur_elem)]
                } else {
                    vec![("x".into(), cur_elem)]
                };
                let (pre, pred) = self.lower_stream_closure_inline(&term_args[0].expr, binds, env, subst)?;
                loop_stmts.extend(pre);
                loop_stmts.push(HirStmt::If {
                    cond: HirExpr { kind: HirExprKind::Unary { op: UnaryOp::Not, operand: Box::new(pred) }, ty: Ty::Bool, span },
                    then_block: HirBlock {
                        stmts: vec![
                            HirStmt::Assign { target: HirLValue::Var { name: acc_name.clone(), ty: Ty::Bool, span }, op: AssignOp::Assign, value: HirExpr { kind: HirExprKind::BoolLit(false), ty: Ty::Bool, span }, span },
                            HirStmt::Break(span),
                        ],
                        tail_expr: None,
                        ty: Ty::Void,
                        span,
                    },
                    else_block: None,
                    span,
                });
                (Ty::Bool, t)
            }
            "for_each" if term_args.len() == 1 => {
                let binds = if enumerated {
                    vec![("i".into(), HirExpr { kind: HirExprKind::Var(enum_var_name.clone()), ty: Ty::I64, span }), ("x".into(), cur_elem)]
                } else {
                    vec![("x".into(), cur_elem)]
                };
                let (pre, val) = self.lower_stream_closure_inline(&term_args[0].expr, binds, env, subst)?;
                loop_stmts.extend(pre);
                if !matches!(val.kind, HirExprKind::IntLit(0)) || val.ty != Ty::Void {
                    loop_stmts.push(HirStmt::Expr(val));
                }
                (Ty::Void, HirExpr { kind: HirExprKind::IntLit(0), ty: Ty::Void, span })
            }
            "collect" if term_args.is_empty() => {
                let ety = cur_elem.ty.clone();
                let vty = Ty::Vec(Box::new(ety.clone()));
                outer_stmts.push(HirStmt::Let {
                    name: acc_name.clone(),
                    mutable: true,
                    ty: vty.clone(),
                    value: HirExpr { kind: HirExprKind::VecNew { elem_ty: ety, capacity: None, zeroed: false }, ty: vty.clone(), span },
                    span,
                });
                loop_stmts.push(HirStmt::Expr(HirExpr {
                    kind: HirExprKind::VecPush { vec: Box::new(HirExpr { kind: HirExprKind::Var(acc_name.clone()), ty: vty.clone(), span }), value: Box::new(cur_elem) },
                    ty: Ty::Void,
                    span,
                }));
                (vty, HirExpr { kind: HirExprKind::VecNew { elem_ty: Ty::I64, capacity: None, zeroed: false }, ty: Ty::Vec(Box::new(Ty::I64)), span })
            }
            _ => return None,
        };

        outer_stmts.push(HirStmt::ForRange {
            var: iv_name,
            start: start_expr,
            end: end_expr,
            inclusive: loop_inclusive,
            exec: ExecSpace::Seq,
            body: HirBlock { stmts: loop_stmts, tail_expr: None, ty: Ty::Void, span },
            span,
        });
        let tail_expr = if res_ty == Ty::Void {
            None
        } else {
            Some(Box::new(HirExpr { kind: HirExprKind::Var(acc_name), ty: res_ty.clone(), span }))
        };
        let else_tail = if res_ty == Ty::Void {
            None
        } else {
            Some(Box::new(fallback_expr))
        };
        Some(HirExpr {
            kind: HirExprKind::IfExpr {
                cond: Box::new(HirExpr { kind: HirExprKind::BoolLit(true), ty: Ty::Bool, span }),
                then_block: HirBlock { stmts: outer_stmts, tail_expr, ty: res_ty.clone(), span },
                else_block: HirBlock { stmts: Vec::new(), tail_expr: else_tail, ty: res_ty.clone(), span },
            },
            ty: res_ty,
            span,
        })
    }

    fn lower_handle(
        &mut self,
        body: &Block,
        effect_name: &str,
        clauses: &[EffectHandlerClause],
        env: &mut TypeEnv,
        subst: &HashMap<String, Ty>,
        span: Span,
    ) -> HirExpr {
        let Some(eff_decl) = self.effect_decls.get(effect_name).copied() else {
            self.errors.push(Diagnostic::error(
                "E0235",
                format!("unknown effect `{}` in `handle ... with {}`", effect_name, effect_name),
                span,
            ));
            return HirExpr { kind: HirExprKind::IntLit(0), ty: Ty::I64, span };
        };
        let mut clause_map: HashMap<String, EffectHandlerClause> = HashMap::new();
        for cl in clauses {
            let mut normalized = cl.clone();
            self.normalize_tail_resume(&mut normalized.body, eff_decl, &cl.op_name, cl.span);
            let Some(op_decl) = eff_decl.ops.iter().find(|o| o.name == cl.op_name) else {
                self.errors.push(Diagnostic::error(
                    "E0235",
                    format!("effect `{}` has no operation `{}`", effect_name, cl.op_name),
                    cl.span,
                ));
                continue;
            };
            if cl.params.len() != op_decl.params.len() {
                self.errors.push(Diagnostic::error(
                    "E0235",
                    format!(
                        "handler clause `{}::{}` expects {} parameter(s), got {}",
                        effect_name,
                        cl.op_name,
                        op_decl.params.len(),
                        cl.params.len()
                    ),
                    cl.span,
                ));
            }
            clause_map.insert(cl.op_name.clone(), normalized);
        }
        for op in &eff_decl.ops {
            if !clause_map.contains_key(&op.name) {
                self.errors.push(Diagnostic::error(
                    "E0235",
                    format!("missing handler clause for operation `{}::{}`", effect_name, op.name),
                    span,
                ));
            }
        }

        // Collect free variables captured from enclosing scope across all handler clauses
        let mut free_order = Vec::new();
        let mut free_seen = HashSet::new();
        let mut mutated_free = HashSet::new();
        for cl in clause_map.values() {
            let mut bound: HashSet<String> = cl.params.iter().cloned().collect();
            collect_free_vars_block(&cl.body, &mut bound, &mut free_order, &mut free_seen, &mut mutated_free);
        }
        let mut captures = Vec::new();
        for name in free_order {
            if self.const_types.contains_key(&name) || self.module_aliases.contains_key(&name) {
                continue;
            }
            if let Some(ty) = env.lookup(&name) {
                let is_mut = mutated_free.contains(&name);
                if is_mut && !env.is_mutable(&name) {
                    self.errors.push(Diagnostic::error(
                        "E0232",
                        format!(
                            "handler clause cannot mutate immutable `let` binding `{}`; declare it with `var`",
                            name
                        ),
                        span,
                    ));
                }
                captures.push((name, ty, is_mut));
            }
        }

        let hid = self.handler_seq;
        self.handler_seq += 1;
        self.active_handlers.push(ActiveHandler {
            id: hid,
            effect_name: effect_name.to_string(),
            clauses: clause_map,
            captures,
        });
        let hbody = self.lower_block(body, env, subst);
        self.active_handlers.pop();
        let rty = hbody.ty.clone();
        let else_tail = if rty == Ty::Void {
            None
        } else {
            Some(Box::new(if rty.is_float() {
                HirExpr { kind: HirExprKind::FloatLit(0.0), ty: rty.clone(), span }
            } else {
                HirExpr { kind: HirExprKind::IntLit(0), ty: rty.clone(), span }
            }))
        };
        HirExpr {
            kind: HirExprKind::IfExpr {
                cond: Box::new(HirExpr { kind: HirExprKind::BoolLit(true), ty: Ty::Bool, span }),
                then_block: hbody,
                else_block: HirBlock { stmts: Vec::new(), tail_expr: else_tail, ty: rty.clone(), span },
            },
            ty: rty,
            span,
        }
    }

    fn normalize_tail_resume(&mut self, blk: &mut Block, eff_decl: &EffectDecl, op_name: &str, span: Span) {
        let expects_void = eff_decl
            .ops
            .iter()
            .find(|o| o.name == op_name)
            .is_some_and(|o| o.ret_ty == TypeExpr::Void);
        if let Some(tail) = blk.tail_expr.take() {
            if let ExprKind::Call { ref callee, ref args, .. } = tail.kind {
                if callee == "resume" {
                    if let Some(a0) = args.first() {
                        blk.tail_expr = Some(Box::new(a0.expr.clone()));
                    } else if expects_void {
                        blk.tail_expr = None;
                    } else {
                        self.errors.push(Diagnostic::error(
                            "E0236",
                            format!("`resume(...)` in `{}::{}` requires a value", eff_decl.name, op_name),
                            span,
                        ));
                    }
                } else {
                    blk.tail_expr = Some(tail);
                }
            } else {
                blk.tail_expr = Some(tail);
            }
        }
        if let Some(last) = blk.stmts.last_mut() {
            if let Stmt::Expr(e) = last {
                if let ExprKind::Call { ref callee, ref args, .. } = e.kind {
                    if callee == "resume" {
                        if let Some(a0) = args.first() {
                            let val = a0.expr.clone();
                            *last = Stmt::Expr(val);
                        } else if expects_void {
                            blk.stmts.pop();
                        }
                    }
                }
            } else if let Stmt::Return { value: Some(e), span: rsp } = last {
                if let ExprKind::Call { ref callee, ref args, .. } = e.kind {
                    if callee == "resume" {
                        let rsp = *rsp;
                        if let Some(a0) = args.first() {
                            *last = Stmt::Return { value: Some(a0.expr.clone()), span: rsp };
                        } else if expects_void {
                            *last = Stmt::Return { value: None, span: rsp };
                        }
                    }
                }
            }
        }
        // Reject any remaining non-tail `resume(...)` calls
        if block_has_call_to(blk, "resume") {
            self.errors.push(Diagnostic::error(
                "E0236",
                "non-tail multi-shot `resume` is not supported in zero-cost stackless handlers; place `resume(...)` in tail position",
                span,
            ));
        }
    }

    fn lower_perform(
        &mut self,
        effect_name: &str,
        op_name: &str,
        args: &[CallArg],
        env: &mut TypeEnv,
        subst: &HashMap<String, Ty>,
        span: Span,
    ) -> HirExpr {
        let Some(eff_decl) = self.effect_decls.get(effect_name).copied() else {
            self.errors.push(Diagnostic::error(
                "E0235",
                format!("unknown effect `{}` in `perform {}::{}`", effect_name, effect_name, op_name),
                span,
            ));
            return HirExpr { kind: HirExprKind::IntLit(0), ty: Ty::I64, span };
        };
        let Some(op_decl) = eff_decl.ops.iter().find(|o| o.name == op_name) else {
            self.errors.push(Diagnostic::error(
                "E0235",
                format!("effect `{}` has no operation `{}`", effect_name, op_name),
                span,
            ));
            return HirExpr { kind: HirExprKind::IntLit(0), ty: Ty::I64, span };
        };
        if args.len() != op_decl.params.len() {
            self.errors.push(Diagnostic::error(
                "E0235",
                format!(
                    "`perform {}::{}` expects {} argument(s), got {}",
                    effect_name,
                    op_name,
                    op_decl.params.len(),
                    args.len()
                ),
                span,
            ));
        }
        let mut hargs: Vec<(ParamMode, HirExpr)> = Vec::with_capacity(args.len());
        for (idx, a) in args.iter().enumerate() {
            let mut ha = self.lower_expr(&a.expr, env, subst);
            if let Some(p) = op_decl.params.get(idx) {
                let pty = self.resolve_type(&p.ty, subst, p.span);
                coerce_expr_to_expected(&mut ha, &pty);
            }
            hargs.push((a.mode, ha));
        }
        let ret_ty = self.resolve_type(&op_decl.ret_ty, subst, span);

        if let Some(h_idx) = self.active_handlers.iter().rposition(|h| h.effect_name == effect_name) {
            let clause = self.active_handlers[h_idx].clauses.get(op_name).cloned();
            if let Some(cl) = clause {
                let saved_handlers = self.active_handlers.split_off(h_idx);
                env.push_scope();
                let mut stmts = Vec::with_capacity(cl.params.len());
                for (pname, (_, val)) in cl.params.iter().zip(hargs.into_iter()) {
                    let vty = val.ty.clone();
                    stmts.push(HirStmt::Let {
                        name: pname.clone(),
                        mutable: false,
                        ty: vty.clone(),
                        value: val,
                        span: cl.span,
                    });
                    env.define(pname.clone(), vty);
                }
                let mut cbody = self.lower_block(&cl.body, env, subst);
                env.pop_scope();
                self.active_handlers.extend(saved_handlers);
                if let Some(ref mut t) = cbody.tail_expr {
                    coerce_expr_to_expected(t, &ret_ty);
                    cbody.ty = ret_ty.clone();
                } else {
                    cbody.ty = ret_ty.clone();
                }
                stmts.extend(cbody.stmts);
                let tail_expr = if ret_ty == Ty::Void { None } else { cbody.tail_expr.take() };
                let else_tail = if ret_ty == Ty::Void {
                    None
                } else {
                    Some(Box::new(if ret_ty.is_float() {
                        HirExpr { kind: HirExprKind::FloatLit(0.0), ty: ret_ty.clone(), span }
                    } else {
                        HirExpr { kind: HirExprKind::IntLit(0), ty: ret_ty.clone(), span }
                    }))
                };
                return HirExpr {
                    kind: HirExprKind::IfExpr {
                        cond: Box::new(HirExpr { kind: HirExprKind::BoolLit(true), ty: Ty::Bool, span }),
                        then_block: HirBlock { stmts, tail_expr, ty: ret_ty.clone(), span },
                        else_block: HirBlock { stmts: Vec::new(), tail_expr: else_tail, ty: ret_ty.clone(), span },
                    },
                    ty: ret_ty,
                    span,
                };
            }
        }

        // Unhandled perform: verified by `zelo-verify/src/effects.rs` (E0401 if not declared in `with Effect`)
        HirExpr {
            kind: HirExprKind::Call {
                callee: format!("__eff_perform__{}__{}", effect_name, op_name),
                args: hargs,
            },
            ty: ret_ty,
            span,
        }
    }

    fn try_specialize_effectful_call(
        &mut self,
        callee: &str,
        concrete_targs: &[Ty],
        base_mangled: &str,
        mut hargs: Vec<(ParamMode, HirExpr)>,
        span: Span,
    ) -> Option<HirExpr> {
        if self.active_handlers.is_empty() {
            return None;
        }
        let decl = *self.fn_templates.get(callee)?;
        // Find innermost active handler for each user effect declared by `decl`
        let mut chosen: Vec<ActiveHandler> = Vec::new();
        let mut handled_names: HashSet<String> = HashSet::new();
        for eff in &decl.effects {
            if !self.effect_decls.contains_key(eff) {
                continue;
            }
            if let Some(h) = self.active_handlers.iter().rev().find(|ah| ah.effect_name == *eff) {
                chosen.push(h.clone());
                handled_names.insert(eff.clone());
            }
        }
        if chosen.is_empty() {
            return None;
        }
        // Build deterministic specialized symbol name and deduplicated capture list
        let ids: Vec<String> = chosen.iter().map(|h| h.id.to_string()).collect();
        let spec_name = format!("{}__eh_{}", base_mangled, ids.join("_"));
        let mut caps: Vec<(String, Ty, bool)> = Vec::new();
        let mut cap_seen: HashSet<String> = HashSet::new();
        for h in &chosen {
            for (cn, cty, is_mut) in &h.captures {
                if cap_seen.insert(cn.clone()) {
                    caps.push((cn.clone(), cty.clone(), *is_mut));
                } else if *is_mut {
                    if let Some(existing) = caps.iter_mut().find(|(n, _, _)| n == cn) {
                        existing.2 = true;
                    }
                }
            }
        }

        let mut fsubst = HashMap::new();
        for (tp, ct) in decl.type_params.iter().zip(concrete_targs.iter()) {
            fsubst.insert(tp.clone(), ct.clone());
        }
        for (p, (_, ha)) in decl.params.iter().zip(hargs.iter_mut()) {
            let exp_t = self.resolve_type(&p.ty, &fsubst, ha.span);
            coerce_expr_to_expected(ha, &exp_t);
        }
        let ret_ty = self.resolve_type(&decl.ret_ty, &fsubst, span);

        if !self.instantiated_fns.contains(&spec_name) {
            self.instantiated_fns.insert(spec_name.clone());
            let mut params = Vec::new();
            let mut param_tys = Vec::new();
            let mut cenv = TypeEnv::new(&self.const_types);
            for p in &decl.params {
                let pty = self.resolve_type(&p.ty, &fsubst, p.span);
                param_tys.push(pty.clone());
                if p.mode == ParamMode::Mut {
                    cenv.define_mut(p.name.clone(), pty.clone());
                } else {
                    cenv.define(p.name.clone(), pty.clone());
                }
                params.push(HirParam {
                    name: p.name.clone(),
                    mode: p.mode,
                    ty: pty,
                    split_fields: p.split_fields.clone(),
                    span: p.span,
                });
            }
            for (cn, cty, is_mut) in &caps {
                let mode = if *is_mut { ParamMode::Mut } else { ParamMode::Read };
                param_tys.push(cty.clone());
                if *is_mut {
                    cenv.define_mut(cn.clone(), cty.clone());
                } else {
                    cenv.define(cn.clone(), cty.clone());
                }
                params.push(HirParam {
                    name: cn.clone(),
                    mode,
                    ty: cty.clone(),
                    split_fields: Vec::new(),
                    span,
                });
            }
            self.fn_sigs.insert(spec_name.clone(), (param_tys, ret_ty.clone()));

            let saved_ret = std::mem::replace(&mut self.current_ret_ty, ret_ty.clone());
            let mut spec_effects: Vec<String> = decl
                .effects
                .iter()
                .filter(|e| !handled_names.contains(*e))
                .cloned()
                .collect();
            for outer_e in &self.current_fn_effects {
                if !spec_effects.contains(outer_e) {
                    spec_effects.push(outer_e.clone());
                }
            }
            let saved_effects = std::mem::replace(&mut self.current_fn_effects, spec_effects.clone());

            let hbody = self.lower_block(&decl.body, &mut cenv, &fsubst);

            self.current_fn_effects = saved_effects;
            self.current_ret_ty = saved_ret;

            self.hir_fns.push(HirFn {
                name: spec_name.clone(),
                is_pub: false,
                params,
                ret_ty: ret_ty.clone(),
                provenance_of: decl.provenance_of.clone(),
                effects: spec_effects,
                requires: Vec::new(),
                ensures: Vec::new(),
                specialize: decl.specialize,
                is_test: false,
                is_bench: false,
                package_origin: decl.package_origin.clone(),
                allowed_caps: decl.allowed_caps.clone(),
                effect_insert_pos: decl.effect_insert_pos,
                body: hbody,
                span: decl.span,
            });
        }

        for (cn, cty, is_mut) in caps {
            let mode = if is_mut { ParamMode::Mut } else { ParamMode::Read };
            hargs.push((mode, HirExpr { kind: HirExprKind::Var(cn), ty: cty, span }));
        }
        Some(HirExpr {
            kind: HirExprKind::Call { callee: spec_name, args: hargs },
            ty: ret_ty,
            span,
        })
    }

    fn lower_closure(
        &mut self,
        params: &[ClosureParam],
        ret_ty_opt: &Option<TypeExpr>,
        body: &Block,
        sig_hint: Option<(Vec<Ty>, Option<Ty>)>,
        env: &mut TypeEnv,
        subst: &HashMap<String, Ty>,
        span: Span,
    ) -> HirExpr {
        let mut param_tys: Vec<Ty> = Vec::with_capacity(params.len());
        for (idx, p) in params.iter().enumerate() {
            let ty = if let Some(ref te) = p.ty {
                self.resolve_type(te, subst, p.span)
            } else if let Some((ref hpts, _)) = sig_hint {
                if let Some(ht) = hpts.get(idx) {
                    ht.clone()
                } else {
                    self.errors.push(Diagnostic::error(
                        "E0231",
                        format!("cannot infer type for closure parameter `{}`", p.name),
                        p.span,
                    ));
                    Ty::I64
                }
            } else {
                self.errors.push(Diagnostic::error(
                    "E0231",
                    format!(
                        "cannot infer type for closure parameter `{}`; add an annotation like `|{}: i64| ...`",
                        p.name, p.name
                    ),
                    p.span,
                ));
                Ty::I64
            };
            param_tys.push(ty);
        }

        // Discover free variables referenced inside closure body (excluding params, locals, consts, fns)
        let mut bound_names: HashSet<String> = params.iter().map(|p| p.name.clone()).collect();
        let mut free_order: Vec<String> = Vec::new();
        let mut free_seen: HashSet<String> = HashSet::new();
        let mut mutated_free: HashSet<String> = HashSet::new();
        collect_free_vars_block(
            body,
            &mut bound_names,
            &mut free_order,
            &mut free_seen,
            &mut mutated_free,
        );

        let mut captures: Vec<(String, Ty)> = Vec::new();
        for name in free_order {
            if self.const_types.contains_key(&name) || self.module_aliases.contains_key(&name) {
                continue;
            }
            if let Some(cty) = env.lookup(&name) {
                if mutated_free.contains(&name) {
                    self.errors.push(Diagnostic::error(
                        "E0232",
                        format!("closure cannot mutate captured variable `{}` (closures capture by immutable value)", name),
                        span,
                    ));
                }
                if matches!(cty, Ty::Vec(_) | Ty::Table(_) | Ty::Map(_, _)) {
                    self.errors.push(Diagnostic::error(
                        "E0306",
                        format!(
                            "closure cannot capture owned `{:?}` `{}` by value; take a zero-copy slice `{}[0..{}.len()]` instead",
                            cty, name, name, name
                        ),
                        span,
                    ));
                }
                captures.push((name, cty));
            }
        }

        let cid = self.closure_seq;
        self.closure_seq += 1;
        let struct_name = format!("__Closure_{}", cid);
        let call_name = format!("{}__call", struct_name);

        let struct_fields: Vec<(String, Ty)> = if captures.is_empty() {
            vec![("__dummy".to_string(), Ty::I64)]
        } else {
            captures.clone()
        };
        let hs = HirStruct {
            name: struct_name.clone(),
            fields: struct_fields.clone(),
        };
        self.monomorphized_structs.insert(struct_name.clone(), hs.clone());
        self.hir_structs.push(hs);

        let mut cenv = TypeEnv::new(&self.const_types);
        for (cname, cty) in &captures {
            cenv.define(cname.clone(), cty.clone());
        }
        for (p, pty) in params.iter().zip(param_tys.iter()) {
            cenv.define(p.name.clone(), pty.clone());
        }

        let expected_ret = ret_ty_opt
            .as_ref()
            .map(|t| self.resolve_type(t, subst, span))
            .or_else(|| sig_hint.and_then(|(_, r)| r));
        let prev_ret_ty = std::mem::replace(
            &mut self.current_ret_ty,
            expected_ret.clone().unwrap_or(Ty::Void),
        );
        let mut hbody = self.lower_block(body, &mut cenv, subst);
        self.current_ret_ty = prev_ret_ty;

        let actual_ret = if let Some(ref t) = hbody.tail_expr {
            t.ty.clone()
        } else {
            find_return_ty_in_block(&hbody).unwrap_or(Ty::Void)
        };
        let inferred_ret = if let Some(exp) = expected_ret {
            if actual_ret != exp && !hir_block_diverges(&hbody) {
                let float_lit_coerce = exp == Ty::F32
                    && hbody
                        .tail_expr
                        .as_ref()
                        .is_some_and(|t| matches!(t.kind, HirExprKind::FloatLit(_)));
                let int_lit_coerce = exp.is_int()
                    && hbody
                        .tail_expr
                        .as_ref()
                        .is_some_and(|t| matches!(t.kind, HirExprKind::IntLit(_)));
                if float_lit_coerce || int_lit_coerce {
                    if let Some(ref mut t) = hbody.tail_expr {
                        t.ty = exp.clone();
                    }
                    hbody.ty = exp.clone();
                } else {
                    self.errors.push(Diagnostic::error(
                        "E0205",
                        format!("closure body returns `{:?}`, expected `{:?}`", actual_ret, exp),
                        span,
                    ));
                }
            }
            exp
        } else {
            actual_ret
        };

        // Unpack captured environment fields into immutable locals at top of `__Closure_N__call`
        // so indexing captured `Slice<T>`, Octagon DBM proofs, Direct ARM64, and LLVM 22 work seamlessly!
        if !captures.is_empty() {
            let mut prefix_stmts = Vec::with_capacity(captures.len() + hbody.stmts.len());
            for (fidx, (cname, cty)) in captures.iter().enumerate() {
                prefix_stmts.push(HirStmt::Let {
                    name: cname.clone(),
                    mutable: false,
                    ty: cty.clone(),
                    value: HirExpr {
                        kind: HirExprKind::Field {
                            base: Box::new(HirExpr {
                                kind: HirExprKind::Var("__env".to_string()),
                                ty: Ty::Struct(struct_name.clone()),
                                span,
                            }),
                            field: cname.clone(),
                            field_idx: fidx,
                        },
                        ty: cty.clone(),
                        span,
                    },
                    span,
                });
            }
            prefix_stmts.extend(hbody.stmts);
            hbody.stmts = prefix_stmts;
        }

        let mut hir_params = Vec::with_capacity(params.len() + 1);
        hir_params.push(HirParam {
            name: "__env".to_string(),
            mode: ParamMode::Read,
            ty: Ty::Struct(struct_name.clone()),
            split_fields: Vec::new(),
            span,
        });
        for (p, pty) in params.iter().zip(param_tys.iter()) {
            hir_params.push(HirParam {
                name: p.name.clone(),
                mode: ParamMode::Read,
                ty: pty.clone(),
                split_fields: Vec::new(),
                span: p.span,
            });
        }

        self.closure_call_sigs
            .insert(struct_name.clone(), (param_tys.clone(), inferred_ret.clone()));
        let mut full_ptys = vec![Ty::Struct(struct_name.clone())];
        full_ptys.extend(param_tys);
        self.fn_sigs.insert(call_name.clone(), (full_ptys, inferred_ret.clone()));
        // Infer minimal leaf capabilities actually used by the closure body (intersected with expanded enclosing effects):
        // - Pure closures inside `with io` functions stay pure (`effects = []`) so pure HOFs accept them!
        // - Effectful closures inside unprivileged functions keep `effects = []` so `check_effects` reports `E0401`!
        // - Handles mangled generic/HOF callees (`mangled_to_template`), effect aliases (`io.Stdout`, `time.Clock`),
        //   and coarse parent capabilities (`with fs` -> minimal `fs.Read`).
        let mut closure_effects: Vec<String> = Vec::new();
        if !self.current_fn_effects.is_empty() {
            let mut allowed_leaves: HashSet<String> = HashSet::new();
            for eff in &self.current_fn_effects {
                expand_effect_names(eff, &mut allowed_leaves);
            }
            let mut called_fns: HashSet<String> = HashSet::new();
            collect_hir_callees_block(&hbody, &mut called_fns);
            let mut needed_leaves: HashSet<String> = HashSet::new();
            for cname in &called_fns {
                if let Some(beff) = hir_builtin_effect(cname) {
                    expand_effect_names(beff, &mut needed_leaves);
                } else if let Some(fdecl) = self.fn_templates.get(cname) {
                    for e in &fdecl.effects {
                        expand_effect_names(e, &mut needed_leaves);
                    }
                } else if let Some(tpl) = self.mangled_to_template.get(cname) {
                    if let Some(fdecl) = self.fn_templates.get(tpl) {
                        for e in &fdecl.effects {
                            expand_effect_names(e, &mut needed_leaves);
                        }
                    }
                } else if let Some(hfn) = self.hir_fns.iter().find(|f| &f.name == cname) {
                    for e in &hfn.effects {
                        expand_effect_names(e, &mut needed_leaves);
                    }
                } else if self.extern_decls.contains_key(cname) {
                    needed_leaves.insert("ffi".to_string());
                }
            }
            let mut granted: Vec<String> = needed_leaves
                .into_iter()
                .filter(|leaf| allowed_leaves.contains(leaf))
                .collect();
            granted.sort();
            closure_effects = granted;
        }

        self.hir_fns.push(HirFn {
            name: call_name,
            is_pub: false,
            params: hir_params,
            ret_ty: inferred_ret,
            provenance_of: Vec::new(),
            effects: closure_effects,
            requires: Vec::new(),
            ensures: Vec::new(),
            specialize: false,
            is_test: false,
            is_bench: false,
            package_origin: self.current_fn_origin.clone(),
            allowed_caps: self.current_fn_allowed_caps.clone(),
            effect_insert_pos: None,
            body: hbody,
            span,
        });

        let lit_fields: Vec<(String, HirExpr)> = if captures.is_empty() {
            vec![(
                "__dummy".to_string(),
                HirExpr {
                    kind: HirExprKind::IntLit(0),
                    ty: Ty::I64,
                    span,
                },
            )]
        } else {
            captures
                .into_iter()
                .map(|(cname, cty)| {
                    (
                        cname.clone(),
                        HirExpr {
                            kind: HirExprKind::Var(cname),
                            ty: cty,
                            span,
                        },
                    )
                })
                .collect()
        };

        HirExpr {
            kind: HirExprKind::StructLit {
                name: struct_name.clone(),
                fields: lit_fields,
            },
            ty: Ty::Struct(struct_name),
            span,
        }
    }
}

fn impl_self_type_expr(target_name: &str, target_type_args: &[TypeExpr]) -> TypeExpr {
    match (target_name, target_type_args) {
        ("Vec", [inner]) => TypeExpr::Vec(Box::new(inner.clone())),
        ("Slice", [inner]) => TypeExpr::Slice(Box::new(inner.clone())),
        ("Map", [k, v]) => TypeExpr::Map(Box::new(k.clone()), Box::new(v.clone())),
        ("i64", []) => TypeExpr::I64,
        ("i32", []) => TypeExpr::I32,
        ("u64", []) => TypeExpr::U64,
        ("u32", []) => TypeExpr::U32,
        ("u8", []) => TypeExpr::U8,
        ("f64", []) => TypeExpr::F64,
        ("f32", []) => TypeExpr::F32,
        ("f16", []) => TypeExpr::F16,
        ("bool", []) => TypeExpr::Bool,
        ("str", []) => TypeExpr::Str,
        ("void", []) => TypeExpr::Void,
        _ => TypeExpr::Named {
            name: target_name.to_string(),
            type_args: target_type_args.to_vec(),
        },
    }
}

fn mangle_type_expr(te: &TypeExpr) -> String {
    match te {
        TypeExpr::I64 => "i64".into(),
        TypeExpr::I32 => "i32".into(),
        TypeExpr::U64 => "u64".into(),
        TypeExpr::U32 => "u32".into(),
        TypeExpr::U8 => "u8".into(),
        TypeExpr::F64 => "f64".into(),
        TypeExpr::F32 => "f32".into(),
        TypeExpr::F16 => "f16".into(),
        TypeExpr::Bool => "bool".into(),
        TypeExpr::Str => "str".into(),
        TypeExpr::Void => "void".into(),
        TypeExpr::Vec(inner) => format!("Vec_{}", mangle_type_expr(inner)),
        TypeExpr::Slice(inner) => format!("Slice_{}", mangle_type_expr(inner)),
        TypeExpr::Map(k, v) => format!("Map_{}_{}", mangle_type_expr(k), mangle_type_expr(v)),
        TypeExpr::Ref { inner, is_mut } => {
            if *is_mut {
                format!("RefMut_{}", mangle_type_expr(inner))
            } else {
                format!("Ref_{}", mangle_type_expr(inner))
            }
        }
        TypeExpr::Named { name, type_args } => {
            if type_args.is_empty() {
                name.clone()
            } else {
                let s: Vec<String> = type_args.iter().map(mangle_type_expr).collect();
                format!("{}__{}", name, s.join("_"))
            }
        }
        TypeExpr::Fn { .. } => "Fn".into(),
    }
}

fn mangle_type_expr_prefix(target_name: &str, target_type_args: &[TypeExpr]) -> String {
    if target_type_args.is_empty() {
        target_name.to_string()
    } else {
        let s: Vec<String> = target_type_args.iter().map(mangle_type_expr).collect();
        format!("{}__{}", target_name, s.join("_"))
    }
}

fn subst_self_block(
    blk: &mut Block,
    self_ty: &TypeExpr,
    target_name: &str,
    target_type_args: &[TypeExpr],
) {
    for stmt in &mut blk.stmts {
        subst_self_stmt(stmt, self_ty, target_name, target_type_args);
    }
    if let Some(ref mut t) = blk.tail_expr {
        subst_self_expr(t, self_ty, target_name, target_type_args);
    }
}

fn subst_self_stmt(
    stmt: &mut Stmt,
    self_ty: &TypeExpr,
    target_name: &str,
    target_type_args: &[TypeExpr],
) {
    match stmt {
        Stmt::Let { ty, value, .. } => {
            if let Some(t) = ty {
                *t = subst_self_type(t, self_ty);
            }
            subst_self_expr(value, self_ty, target_name, target_type_args);
        }
        Stmt::Assign { target, value, .. } => {
            subst_self_lvalue(target, self_ty, target_name, target_type_args);
            subst_self_expr(value, self_ty, target_name, target_type_args);
        }
        Stmt::If { cond, then_block, else_block, .. } => {
            subst_self_expr(cond, self_ty, target_name, target_type_args);
            subst_self_block(then_block, self_ty, target_name, target_type_args);
            if let Some(eb) = else_block {
                subst_self_block(eb, self_ty, target_name, target_type_args);
            }
        }
        Stmt::While { cond, body, .. } => {
            subst_self_expr(cond, self_ty, target_name, target_type_args);
            subst_self_block(body, self_ty, target_name, target_type_args);
        }
        Stmt::ForRange { start, end, body, .. } => {
            subst_self_expr(start, self_ty, target_name, target_type_args);
            subst_self_expr(end, self_ty, target_name, target_type_args);
            subst_self_block(body, self_ty, target_name, target_type_args);
        }
        Stmt::ForEach { iter, body, .. } | Stmt::ForEachKV { iter, body, .. } => {
            subst_self_expr(iter, self_ty, target_name, target_type_args);
            subst_self_block(body, self_ty, target_name, target_type_args);
        }
        Stmt::GpuFor2D { r_start, r_end, c_start, c_end, body, .. } => {
            subst_self_expr(r_start, self_ty, target_name, target_type_args);
            subst_self_expr(r_end, self_ty, target_name, target_type_args);
            subst_self_expr(c_start, self_ty, target_name, target_type_args);
            subst_self_expr(c_end, self_ty, target_name, target_type_args);
            subst_self_block(body, self_ty, target_name, target_type_args);
        }
        Stmt::SharedTile { elem_ty, .. } => {
            *elem_ty = subst_self_type(elem_ty, self_ty);
        }
        Stmt::Return { value: Some(v), .. } | Stmt::Assert { cond: v, .. } | Stmt::Expr(v) => {
            subst_self_expr(v, self_ty, target_name, target_type_args);
        }
        Stmt::Become { type_args, args, .. } => {
            for ta in type_args {
                *ta = subst_self_type(ta, self_ty);
            }
            for a in args {
                subst_self_expr(&mut a.expr, self_ty, target_name, target_type_args);
            }
        }
        _ => {}
    }
}

fn subst_self_lvalue(
    lv: &mut LValue,
    self_ty: &TypeExpr,
    target_name: &str,
    target_type_args: &[TypeExpr],
) {
    match lv {
        LValue::Field { base, .. } => subst_self_lvalue(base, self_ty, target_name, target_type_args),
        LValue::Index { base, index, .. } => {
            subst_self_lvalue(base, self_ty, target_name, target_type_args);
            subst_self_expr(index, self_ty, target_name, target_type_args);
        }
        LValue::Index2D { base, row, col, .. } => {
            subst_self_lvalue(base, self_ty, target_name, target_type_args);
            subst_self_expr(row, self_ty, target_name, target_type_args);
            subst_self_expr(col, self_ty, target_name, target_type_args);
        }
        LValue::Var(_, _) => {}
    }
}

fn subst_self_expr(
    expr: &mut Expr,
    self_ty: &TypeExpr,
    target_name: &str,
    target_type_args: &[TypeExpr],
) {
    match &mut expr.kind {
        ExprKind::Binary { lhs, rhs, .. } => {
            subst_self_expr(lhs, self_ty, target_name, target_type_args);
            subst_self_expr(rhs, self_ty, target_name, target_type_args);
        }
        ExprKind::Unary { operand, .. } | ExprKind::Try(operand) | ExprKind::Field { base: operand, .. } => {
            subst_self_expr(operand, self_ty, target_name, target_type_args);
        }
        ExprKind::Cast { expr: inner, ty } => {
            subst_self_expr(inner, self_ty, target_name, target_type_args);
            *ty = subst_self_type(ty, self_ty);
        }
        ExprKind::Call { type_args, args, .. } => {
            for ta in type_args {
                *ta = subst_self_type(ta, self_ty);
            }
            for a in args {
                subst_self_expr(&mut a.expr, self_ty, target_name, target_type_args);
            }
        }
        ExprKind::StaticCall { type_name, type_args, args, .. } => {
            if type_name == "Self" {
                *type_name = target_name.to_string();
                *type_args = target_type_args.to_vec();
            } else {
                for ta in type_args {
                    *ta = subst_self_type(ta, self_ty);
                }
            }
            for a in args {
                subst_self_expr(&mut a.expr, self_ty, target_name, target_type_args);
            }
        }
        ExprKind::MethodCall { receiver, args, .. } => {
            subst_self_expr(receiver, self_ty, target_name, target_type_args);
            for a in args {
                subst_self_expr(&mut a.expr, self_ty, target_name, target_type_args);
            }
        }
        ExprKind::Index { base, index } => {
            subst_self_expr(base, self_ty, target_name, target_type_args);
            subst_self_expr(index, self_ty, target_name, target_type_args);
        }
        ExprKind::Index2D { base, row, col } => {
            subst_self_expr(base, self_ty, target_name, target_type_args);
            subst_self_expr(row, self_ty, target_name, target_type_args);
            subst_self_expr(col, self_ty, target_name, target_type_args);
        }
        ExprKind::Slice { base, start, end } => {
            subst_self_expr(base, self_ty, target_name, target_type_args);
            subst_self_expr(start, self_ty, target_name, target_type_args);
            subst_self_expr(end, self_ty, target_name, target_type_args);
        }
        ExprKind::StrInterp { parts } => {
            for p in parts {
                if let InterpPart::Expr(e) = p {
                    subst_self_expr(e, self_ty, target_name, target_type_args);
                }
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            subst_self_expr(scrutinee, self_ty, target_name, target_type_args);
            for a in arms {
                subst_self_block(&mut a.body, self_ty, target_name, target_type_args);
            }
        }
        ExprKind::StructLit { name, type_args, fields } => {
            if name == "Self" {
                *name = target_name.to_string();
                *type_args = target_type_args.to_vec();
            } else {
                for ta in type_args {
                    *ta = subst_self_type(ta, self_ty);
                }
            }
            for (_, fe) in fields {
                subst_self_expr(fe, self_ty, target_name, target_type_args);
            }
        }
        ExprKind::IfExpr { cond, then_block, else_block } => {
            subst_self_expr(cond, self_ty, target_name, target_type_args);
            subst_self_block(then_block, self_ty, target_name, target_type_args);
            subst_self_block(else_block, self_ty, target_name, target_type_args);
        }
        ExprKind::ParReduce { init, start, end, body, .. } => {
            subst_self_expr(init, self_ty, target_name, target_type_args);
            subst_self_expr(start, self_ty, target_name, target_type_args);
            subst_self_expr(end, self_ty, target_name, target_type_args);
            subst_self_block(body, self_ty, target_name, target_type_args);
        }
        ExprKind::Range { start, end, .. } => {
            subst_self_expr(start, self_ty, target_name, target_type_args);
            subst_self_expr(end, self_ty, target_name, target_type_args);
        }
        ExprKind::Perform { args, .. } => {
            for a in args {
                subst_self_expr(&mut a.expr, self_ty, target_name, target_type_args);
            }
        }
        ExprKind::Handle { body, clauses, .. } => {
            subst_self_block(body, self_ty, target_name, target_type_args);
            for cl in clauses {
                subst_self_block(&mut cl.body, self_ty, target_name, target_type_args);
            }
        }
        ExprKind::Closure { params, ret_ty, body } => {
            for p in params {
                if let Some(ref mut t) = p.ty {
                    *t = subst_self_type(t, self_ty);
                }
            }
            if let Some(rt) = ret_ty {
                *rt = subst_self_type(rt, self_ty);
            }
            subst_self_block(body, self_ty, target_name, target_type_args);
        }
        _ => {}
    }
}

fn expand_effect_names(e: &str, out: &mut HashSet<String>) {
    match e {
        "io.Stdout" | "io.Write" | "io" => {
            out.insert("io".to_string());
        }
        "time.Clock" | "clock" => {
            out.insert("clock".to_string());
        }
        "sys.Env" | "sys.Args" | "env" => {
            out.insert("env".to_string());
        }
        "fs" => {
            out.insert("fs.Read".to_string());
            out.insert("fs.Write".to_string());
        }
        "fs.Read" => {
            out.insert("fs.Read".to_string());
        }
        "fs.Write" => {
            out.insert("fs.Write".to_string());
        }
        "net" => {
            out.insert("net.Listen".to_string());
            out.insert("net.Connect".to_string());
        }
        "net.Listen" => {
            out.insert("net.Listen".to_string());
        }
        "net.Connect" => {
            out.insert("net.Connect".to_string());
        }
        other => {
            out.insert(other.to_string());
        }
    }
}

fn subst_self_type(te: &TypeExpr, self_ty: &TypeExpr) -> TypeExpr {
    match te {
        TypeExpr::Named { name, type_args } if name == "Self" && type_args.is_empty() => {
            self_ty.clone()
        }
        TypeExpr::Vec(inner) => TypeExpr::Vec(Box::new(subst_self_type(inner, self_ty))),
        TypeExpr::Slice(inner) => TypeExpr::Slice(Box::new(subst_self_type(inner, self_ty))),
        TypeExpr::Map(k, v) => TypeExpr::Map(
            Box::new(subst_self_type(k, self_ty)),
            Box::new(subst_self_type(v, self_ty)),
        ),
        TypeExpr::Ref { inner, is_mut } => TypeExpr::Ref {
            inner: Box::new(subst_self_type(inner, self_ty)),
            is_mut: *is_mut,
        },
        TypeExpr::Fn { params, ret } => TypeExpr::Fn {
            params: params.iter().map(|p| subst_self_type(p, self_ty)).collect(),
            ret: Box::new(subst_self_type(ret, self_ty)),
        },
        TypeExpr::Named { name, type_args } => TypeExpr::Named {
            name: name.clone(),
            type_args: type_args.iter().map(|a| subst_self_type(a, self_ty)).collect(),
        },
        other => other.clone(),
    }
}

fn infer_type_param_bindings(
    param_ty: &TypeExpr,
    arg_ty: &Ty,
    type_params: &[String],
    out: &mut HashMap<String, Ty>,
) {
    match (param_ty, arg_ty) {
        (TypeExpr::Named { name, type_args }, concrete)
            if type_args.is_empty() && type_params.contains(name) =>
        {
            out.entry(name.clone()).or_insert_with(|| concrete.clone());
        }
        (TypeExpr::Vec(pi), Ty::Vec(ai)) | (TypeExpr::Slice(pi), Ty::Slice(ai)) => {
            infer_type_param_bindings(pi, ai, type_params, out);
        }
        (TypeExpr::Named { name, type_args }, Ty::Ptr { inner: ai, is_mut })
            if type_args.len() == 1
                && ((name == "Ptr" && !*is_mut) || (name == "MutPtr" && *is_mut) || name == "Ptr") =>
        {
            infer_type_param_bindings(&type_args[0], ai, type_params, out);
        }
        (TypeExpr::Named { name, type_args }, Ty::Struct(sname) | Ty::Enum(sname))
            if !type_args.is_empty() && sname.starts_with(&format!("{}__", name)) =>
        {
            // Handled via explicit or non-nested struct inference
        }
        (TypeExpr::Map(pk, pv), Ty::Map(ak, av)) => {
            infer_type_param_bindings(pk, ak, type_params, out);
            infer_type_param_bindings(pv, av, type_params, out);
        }
        _ => {}
    }
}

fn hir_builtin_effect(name: &str) -> Option<&'static str> {
    match name {
        "print" | "println" | "print_i64" | "println_i64" | "print_f64" | "println_f64"
        | "print_str" | "println_str" => Some("io"),
        "clock_ns" => Some("clock"),
        "arg_count" | "arg_i64" | "arg_str" => Some("env"),
        "fs_exists" | "fs_file_size" | "fs_read_str" | "fs_read_str_range" | "fs_read_u64_le"
        | "fs_read_bytes" | "fs_read_u8_slice" | "fs_read_u8_into" | "fs_read_f16_slice"
        | "fs_read_f32_slice" | "fs_read_f16_into" | "fs_read_f32_into"
        | "gguf_open" => Some("fs.Read"),
        "fs_write_str" | "fs_write_bytes" | "fs_write_f16_vec" | "fs_write_f32_vec" => Some("fs.Write"),
        "http_listen" | "http_local_port" | "http_accept" | "http_req_method" | "http_req_path"
        | "http_req_body" | "http_respond" | "http_sse_begin" | "http_sse_send"
        | "http_sse_end" | "http_close" => Some("net.Listen"),
        "http_post_local" => Some("net.Connect"),
        _ => None,
    }
}

fn collect_hir_callees_block(blk: &HirBlock, out: &mut HashSet<String>) {
    for stmt in &blk.stmts {
        match stmt {
            HirStmt::Let { value, .. }
            | HirStmt::Assign { value, .. }
            | HirStmt::Assert { cond: value, .. }
            | HirStmt::Expr(value) => collect_hir_callees_expr(value, out),
            HirStmt::If { cond, then_block, else_block, .. } => {
                collect_hir_callees_expr(cond, out);
                collect_hir_callees_block(then_block, out);
                if let Some(eb) = else_block {
                    collect_hir_callees_block(eb, out);
                }
            }
            HirStmt::While { cond, body, .. } => {
                collect_hir_callees_expr(cond, out);
                collect_hir_callees_block(body, out);
            }
            HirStmt::ForRange { start, end, body, .. } => {
                collect_hir_callees_expr(start, out);
                collect_hir_callees_expr(end, out);
                collect_hir_callees_block(body, out);
            }
            HirStmt::GpuFor2D { r_start, r_end, c_start, c_end, body, .. } => {
                collect_hir_callees_expr(r_start, out);
                collect_hir_callees_expr(r_end, out);
                collect_hir_callees_expr(c_start, out);
                collect_hir_callees_expr(c_end, out);
                collect_hir_callees_block(body, out);
            }
            HirStmt::Return { value: Some(v), .. } => collect_hir_callees_expr(v, out),
            HirStmt::Become { callee, args, .. } => {
                out.insert(callee.clone());
                for (_, a) in args {
                    collect_hir_callees_expr(a, out);
                }
            }
            _ => {}
        }
    }
    if let Some(t) = &blk.tail_expr {
        collect_hir_callees_expr(t, out);
    }
}

fn collect_hir_callees_expr(expr: &HirExpr, out: &mut HashSet<String>) {
    match &expr.kind {
        HirExprKind::Call { callee, args } => {
            out.insert(callee.clone());
            for (_, a) in args {
                collect_hir_callees_expr(a, out);
            }
        }
        HirExprKind::Binary { lhs, rhs, .. } => {
            collect_hir_callees_expr(lhs, out);
            collect_hir_callees_expr(rhs, out);
        }
        HirExprKind::Unary { operand, .. }
        | HirExprKind::Cast { expr: operand, .. }
        | HirExprKind::Field { base: operand, .. }
        | HirExprKind::VecLen { vec: operand }
        | HirExprKind::TableLen { table: operand, .. }
        | HirExprKind::StrLen { str_expr: operand } => collect_hir_callees_expr(operand, out),
        HirExprKind::StructLit { fields, .. } => {
            for (_, v) in fields {
                collect_hir_callees_expr(v, out);
            }
        }
        HirExprKind::EnumLit { payload, .. } => {
            for p in payload {
                collect_hir_callees_expr(p, out);
            }
        }
        HirExprKind::VecNew { capacity: Some(c), .. } => collect_hir_callees_expr(c, out),
        HirExprKind::TableNew { capacity, .. } => collect_hir_callees_expr(capacity, out),
        HirExprKind::VecPush { vec, value } | HirExprKind::VecIndex { vec, index: value } => {
            collect_hir_callees_expr(vec, out);
            collect_hir_callees_expr(value, out);
        }
        HirExprKind::TablePush { table, values, .. } => {
            collect_hir_callees_expr(table, out);
            for v in values {
                collect_hir_callees_expr(v, out);
            }
        }
        HirExprKind::TableColIndex { table, index, .. } => {
            collect_hir_callees_expr(table, out);
            collect_hir_callees_expr(index, out);
        }
        HirExprKind::StrSlice { base, start, end } | HirExprKind::VecSlice { base, start, end } => {
            collect_hir_callees_expr(base, out);
            collect_hir_callees_expr(start, out);
            collect_hir_callees_expr(end, out);
        }
        HirExprKind::StrInterp { parts } => {
            for p in parts {
                if let HirInterpPart::Expr(e) = p {
                    collect_hir_callees_expr(e, out);
                }
            }
        }
        HirExprKind::IfExpr { cond, then_block, else_block } => {
            collect_hir_callees_expr(cond, out);
            collect_hir_callees_block(then_block, out);
            collect_hir_callees_block(else_block, out);
        }
        HirExprKind::Match { scrutinee, arms } => {
            collect_hir_callees_expr(scrutinee, out);
            for a in arms {
                collect_hir_callees_block(&a.body, out);
            }
        }
        HirExprKind::ParReduce { init, start, end, body, .. } => {
            collect_hir_callees_expr(init, out);
            collect_hir_callees_expr(start, out);
            collect_hir_callees_expr(end, out);
            collect_hir_callees_block(body, out);
        }
        _ => {}
    }
}

fn find_return_ty_in_block(blk: &HirBlock) -> Option<Ty> {
    for stmt in &blk.stmts {
        match stmt {
            HirStmt::Return { value: Some(v), .. } => return Some(v.ty.clone()),
            HirStmt::If { then_block, else_block, .. } => {
                if let Some(t) = find_return_ty_in_block(then_block) {
                    return Some(t);
                }
                if let Some(eb) = else_block {
                    if let Some(t) = find_return_ty_in_block(eb) {
                        return Some(t);
                    }
                }
            }
            HirStmt::While { body, .. } | HirStmt::ForRange { body, .. } => {
                if let Some(t) = find_return_ty_in_block(body) {
                    return Some(t);
                }
            }
            _ => {}
        }
    }
    None
}

fn collect_free_vars_block(
    blk: &Block,
    bound: &mut HashSet<String>,
    free_order: &mut Vec<String>,
    free_seen: &mut HashSet<String>,
    mutated_free: &mut HashSet<String>,
) {
    let mut local_added: Vec<String> = Vec::new();
    for stmt in &blk.stmts {
        match stmt {
            Stmt::Let { name, value, .. } => {
                collect_free_vars_expr(value, bound, free_order, free_seen, mutated_free);
                if bound.insert(name.clone()) {
                    local_added.push(name.clone());
                }
            }
            Stmt::Assign { target, value, .. } => {
                collect_free_vars_lvalue(target, bound, free_order, free_seen, mutated_free, true);
                collect_free_vars_expr(value, bound, free_order, free_seen, mutated_free);
            }
            Stmt::If { cond, then_block, else_block, .. } => {
                collect_free_vars_expr(cond, bound, free_order, free_seen, mutated_free);
                collect_free_vars_block(then_block, bound, free_order, free_seen, mutated_free);
                if let Some(eb) = else_block {
                    collect_free_vars_block(eb, bound, free_order, free_seen, mutated_free);
                }
            }
            Stmt::While { cond, body, .. } => {
                collect_free_vars_expr(cond, bound, free_order, free_seen, mutated_free);
                collect_free_vars_block(body, bound, free_order, free_seen, mutated_free);
            }
            Stmt::ForRange { var, start, end, body, .. } => {
                collect_free_vars_expr(start, bound, free_order, free_seen, mutated_free);
                collect_free_vars_expr(end, bound, free_order, free_seen, mutated_free);
                let inserted = bound.insert(var.clone());
                collect_free_vars_block(body, bound, free_order, free_seen, mutated_free);
                if inserted {
                    bound.remove(var);
                }
            }
            Stmt::ForEach { var, iter, body, .. } => {
                collect_free_vars_expr(iter, bound, free_order, free_seen, mutated_free);
                let inserted = bound.insert(var.clone());
                collect_free_vars_block(body, bound, free_order, free_seen, mutated_free);
                if inserted {
                    bound.remove(var);
                }
            }
            Stmt::ForEachKV { key_var, val_var, iter, body, .. } => {
                collect_free_vars_expr(iter, bound, free_order, free_seen, mutated_free);
                let ins_k = bound.insert(key_var.clone());
                let ins_v = bound.insert(val_var.clone());
                collect_free_vars_block(body, bound, free_order, free_seen, mutated_free);
                if ins_k {
                    bound.remove(key_var);
                }
                if ins_v {
                    bound.remove(val_var);
                }
            }
            Stmt::Return { value: Some(v), .. } | Stmt::Assert { cond: v, .. } | Stmt::Expr(v) => {
                collect_free_vars_expr(v, bound, free_order, free_seen, mutated_free);
            }
            Stmt::Become { args, .. } => {
                for a in args {
                    collect_free_vars_expr(&a.expr, bound, free_order, free_seen, mutated_free);
                }
            }
            _ => {}
        }
    }
    if let Some(t) = &blk.tail_expr {
        collect_free_vars_expr(t, bound, free_order, free_seen, mutated_free);
    }
    for n in local_added {
        bound.remove(&n);
    }
}

fn collect_free_vars_lvalue(
    lv: &LValue,
    bound: &mut HashSet<String>,
    free_order: &mut Vec<String>,
    free_seen: &mut HashSet<String>,
    mutated_free: &mut HashSet<String>,
    is_root_write: bool,
) {
    match lv {
        LValue::Var(n, _) => {
            if !bound.contains(n) {
                if free_seen.insert(n.clone()) {
                    free_order.push(n.clone());
                }
                if is_root_write {
                    mutated_free.insert(n.clone());
                }
            }
        }
        LValue::Field { base, .. } => {
            collect_free_vars_lvalue(base, bound, free_order, free_seen, mutated_free, is_root_write);
        }
        LValue::Index { base, index, .. } => {
            collect_free_vars_lvalue(base, bound, free_order, free_seen, mutated_free, false);
            collect_free_vars_expr(index, bound, free_order, free_seen, mutated_free);
        }
        LValue::Index2D { base, row, col, .. } => {
            collect_free_vars_lvalue(base, bound, free_order, free_seen, mutated_free, false);
            collect_free_vars_expr(row, bound, free_order, free_seen, mutated_free);
            collect_free_vars_expr(col, bound, free_order, free_seen, mutated_free);
        }
    }
}

fn collect_free_vars_expr(
    expr: &Expr,
    bound: &mut HashSet<String>,
    free_order: &mut Vec<String>,
    free_seen: &mut HashSet<String>,
    mutated_free: &mut HashSet<String>,
) {
    match &expr.kind {
        ExprKind::Var(n) => {
            if !bound.contains(n) && free_seen.insert(n.clone()) {
                free_order.push(n.clone());
            }
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            collect_free_vars_expr(lhs, bound, free_order, free_seen, mutated_free);
            collect_free_vars_expr(rhs, bound, free_order, free_seen, mutated_free);
        }
        ExprKind::Unary { operand, .. } | ExprKind::Cast { expr: operand, .. } | ExprKind::Try(operand) => {
            collect_free_vars_expr(operand, bound, free_order, free_seen, mutated_free);
        }
        ExprKind::Call { callee, args, .. } => {
            if !bound.contains(callee) && free_seen.insert(callee.clone()) {
                free_order.push(callee.clone());
            }
            for a in args {
                collect_free_vars_expr(&a.expr, bound, free_order, free_seen, mutated_free);
            }
        }
        ExprKind::StaticCall { args, .. } => {
            for a in args {
                collect_free_vars_expr(&a.expr, bound, free_order, free_seen, mutated_free);
            }
        }
        ExprKind::MethodCall { receiver, args, .. } => {
            collect_free_vars_expr(receiver, bound, free_order, free_seen, mutated_free);
            for a in args {
                collect_free_vars_expr(&a.expr, bound, free_order, free_seen, mutated_free);
            }
        }
        ExprKind::Field { base, .. } => {
            collect_free_vars_expr(base, bound, free_order, free_seen, mutated_free);
        }
        ExprKind::Index { base, index } => {
            collect_free_vars_expr(base, bound, free_order, free_seen, mutated_free);
            collect_free_vars_expr(index, bound, free_order, free_seen, mutated_free);
        }
        ExprKind::Index2D { base, row, col } => {
            collect_free_vars_expr(base, bound, free_order, free_seen, mutated_free);
            collect_free_vars_expr(row, bound, free_order, free_seen, mutated_free);
            collect_free_vars_expr(col, bound, free_order, free_seen, mutated_free);
        }
        ExprKind::Slice { base, start, end } => {
            collect_free_vars_expr(base, bound, free_order, free_seen, mutated_free);
            collect_free_vars_expr(start, bound, free_order, free_seen, mutated_free);
            collect_free_vars_expr(end, bound, free_order, free_seen, mutated_free);
        }
        ExprKind::StrInterp { parts } => {
            for p in parts {
                if let InterpPart::Expr(e) = p {
                    collect_free_vars_expr(e, bound, free_order, free_seen, mutated_free);
                }
            }
        }
        ExprKind::StructLit { fields, .. } => {
            for (_, e) in fields {
                collect_free_vars_expr(e, bound, free_order, free_seen, mutated_free);
            }
        }
        ExprKind::IfExpr { cond, then_block, else_block } => {
            collect_free_vars_expr(cond, bound, free_order, free_seen, mutated_free);
            collect_free_vars_block(then_block, bound, free_order, free_seen, mutated_free);
            collect_free_vars_block(else_block, bound, free_order, free_seen, mutated_free);
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_free_vars_expr(scrutinee, bound, free_order, free_seen, mutated_free);
            for arm in arms {
                let mut added = Vec::new();
                if let Pattern::Variant { bindings, .. } = &arm.pattern {
                    for b in bindings {
                        if bound.insert(b.clone()) {
                            added.push(b.clone());
                        }
                    }
                }
                collect_free_vars_block(&arm.body, bound, free_order, free_seen, mutated_free);
                for b in added {
                    bound.remove(&b);
                }
            }
        }
        ExprKind::ParReduce { init, var, start, end, body, .. } => {
            collect_free_vars_expr(init, bound, free_order, free_seen, mutated_free);
            collect_free_vars_expr(start, bound, free_order, free_seen, mutated_free);
            collect_free_vars_expr(end, bound, free_order, free_seen, mutated_free);
            let inserted = bound.insert(var.clone());
            collect_free_vars_block(body, bound, free_order, free_seen, mutated_free);
            if inserted {
                bound.remove(var);
            }
        }
        ExprKind::Range { start, end, .. } => {
            collect_free_vars_expr(start, bound, free_order, free_seen, mutated_free);
            collect_free_vars_expr(end, bound, free_order, free_seen, mutated_free);
        }
        ExprKind::Perform { args, .. } => {
            for a in args {
                collect_free_vars_expr(&a.expr, bound, free_order, free_seen, mutated_free);
            }
        }
        ExprKind::Handle { body, clauses, .. } => {
            collect_free_vars_block(body, bound, free_order, free_seen, mutated_free);
            for cl in clauses {
                let mut added = Vec::new();
                for p in &cl.params {
                    if bound.insert(p.clone()) {
                        added.push(p.clone());
                    }
                }
                collect_free_vars_block(&cl.body, bound, free_order, free_seen, mutated_free);
                for p in added {
                    bound.remove(&p);
                }
            }
        }
        ExprKind::Closure { params, body, .. } => {
            let mut added = Vec::new();
            for p in params {
                if bound.insert(p.name.clone()) {
                    added.push(p.name.clone());
                }
            }
            collect_free_vars_block(body, bound, free_order, free_seen, mutated_free);
            for p in added {
                bound.remove(&p);
            }
        }
        _ => {}
    }
}

fn lvalue_ty(lv: &HirLValue) -> Ty {
    match lv {
        HirLValue::Var { ty, .. } | HirLValue::Field { ty, .. } => ty.clone(),
        HirLValue::TableColIndex { elem_ty, .. }
        | HirLValue::VecIndex { elem_ty, .. }
        | HirLValue::SharedIndex { elem_ty, .. } => elem_ty.clone(),
    }
}

fn mangle_type_name(name: &str, args: &[Ty]) -> String {
    if args.is_empty() {
        name.to_string()
    } else {
        let s: Vec<String> = args.iter().map(|t| t.mangle()).collect();
        format!("{}__{}", name, s.join("_"))
    }
}

pub fn is_fast_scalar_map(k: &Ty, v: &Ty) -> bool {
    let k_ok = k.is_int() || *k == Ty::Bool || *k == Ty::Str;
    let v_ok = v.is_int() || v.is_float() || *v == Ty::Bool || matches!(v, Ty::Ptr { .. });
    k_ok && v_ok
}

fn mangle_fn_name(name: &str, args: &[Ty]) -> String {
    if args.is_empty() {
        name.to_string()
    } else {
        let s: Vec<String> = args.iter().map(|t| t.mangle()).collect();
        format!("{}__{}", name, s.join("_"))
    }
}

fn builtin_return_type(name: &str, _args: &[(ParamMode, HirExpr)]) -> Option<Ty> {
    Some(match name {
        "print" | "println" | "print_i64" | "println_i64" | "print_f64" | "println_f64"
        | "print_str" | "println_str" | "gpu_matmul_f32" | "gpu_matmul_f16"
        | "gpu_matmul_f16_off" | "gpu_matmul_q8_off" | "gpu_matmul_q4_off"
        | "gpu_matmul_gguf_off"
        | "gpu_matmul_gguf_qkv_off"
        | "gpu_matmul_gguf_gu_off"
        | "gpu_rms_norm_f16"
        | "gpu_residual_rms_norm_f16"
        | "gpu_qkv_rope_cache_f16"
        | "gpu_swiglu_f16"
        | "gpu_embed_one_f16"
        | "gpu_argmax_f32"
        | "gpu_flash_attn_f16kv" | "gpu_flash_attn_f32kv" | "gpu_sync"
        | "gpu_barrier" | "__rt_sort_i64_slice" | "__rt_sort_u32_slice"
        | "__rt_par_sort_i64_slice" | "__rt_par_sort_u32_slice" | "__rt_prefetch_vec" => Ty::Void,
        "clock_ns" | "arg_count" | "arg_i64" | "abs_i64" | "min_i64" | "max_i64" | "splitmix64"
        | "crc32c_bench" | "sha256_bench" | "base64_bench" | "sort_bench" | "map_bench" | "heap_bench"
        | "json_bench" | "churn_bench" | "str_len" | "str_byte_at" | "str_byte_unchecked" | "str_find" | "str_to_i64"
        | "str_hash" | "json_count_keys" | "json_get_i64" | "fs_file_size" | "fs_write_str"
        | "fs_write_bytes" | "fs_read_u64_le" | "fs_read_u8_into" | "fs_read_f16_into"
        | "fs_read_f32_into" | "fs_write_f16_vec" | "fs_write_f32_vec"
        | "http_listen" | "http_local_port" | "http_accept" | "http_respond"
        | "http_sse_begin" | "http_sse_send" | "http_sse_end" | "http_close"
        | "gpu_local_r" | "gpu_local_c" | "gpu_group_r" | "gpu_group_c"
        | "__rt_sha256_into"
        | "gguf_open" | "gguf_meta_i64" | "gguf_tensor_dim" | "gguf_tensor_type"
        | "gguf_tensor_bytes" | "gguf_copy_raw_into" | "gguf_quant_mode"
        | "gguf_load_bpe_into" | "gguf_init_raw_arena_u8"
        | "gguf_load_1d_f32_into" | "gguf_load_embed_f16_into"
        | "gguf_load_mat_f16_into" | "gguf_load_mat_q8_into" | "gguf_load_mat_q4_into" => Ty::I64,
        "gguf_close" => Ty::Void,
        "gguf_meta_f64" => Ty::F64,
        "gguf_meta_str" | "gguf_export_bpe_text" => Ty::Str,
        "gguf_has_tensor" => Ty::Bool,
        "__rt_crc32c_slice" => Ty::U32,
        "arg_str" | "str_from_byte" | "fs_read_str" | "fs_read_str_range"
        | "json_get_str" | "json_escape" | "http_req_method" | "http_req_path"
        | "http_req_body" | "http_post_local" | "__rt_sha256_hex" => Ty::Str,
        "fs_read_bytes" | "__rt_json_parse_tape" => Ty::Vec(Box::new(Ty::I64)),
        "fs_read_u8_slice" | "__rt_base64_encode_slice" | "__rt_base64_decode_slice"
        | "__rt_str_to_u8_vec" => Ty::Vec(Box::new(Ty::U8)),
        "__rt_empty_u8_slice" => Ty::Slice(Box::new(Ty::U8)),
        "__rt_json_tape_unescape" | "__rt_json_tape_stringify" | "__rt_json_query_path_str" => Ty::Str,
        "__rt_json_tape_key_eq" | "__rt_regex_is_match_slice" => Ty::Bool,
        "__rt_json_tape_i64" | "__rt_json_lazy_obj_get_i64" | "__rt_affine_pow_u64" | "__rt_arith_sum_i64"
        | "__rt_affine_mod_sum" | "__rt_regex_compile" | "__rt_regex_find_span_slice"
        | "__rt_regex_count_matches_slice" | "__rt_regex_count_lines_slice"
        | "__rt_regex_par_count_lines_slice" | "__rt_regex_grep_file_count"
        | "__rt_json_query_path_i64" | "__rt_json_stream_sum_i64"
        | "__rt_json_stream_count_eq_str" | "__rt_json_stream_filter_sum_i64"
        | "__rt_json_par_ndjson_filter_sum_i64" => Ty::I64,
        "__rt_regex_free" => Ty::Void,
        "__rt_can_affine_mod_sum" => Ty::Bool,
        "__rt_json_tape_f64" | "__rt_json_stream_sum_f64" => Ty::F64,
        "fs_read_f16_slice" => Ty::Vec(Box::new(Ty::F16)),
        "fs_read_f32_slice" => Ty::Vec(Box::new(Ty::F32)),
        "str_eq" | "json_validate" | "fs_exists" => Ty::Bool,
        "sqrt" | "abs_f64" | "min_f64" | "max_f64" | "fma" | "sin" | "cos" | "exp" => Ty::F64,
        "sqrt_f32" | "fma_f32" | "exp_f32" | "ln_f32" => Ty::F32,
        _ => return None,
    })
}

fn block_has_call_to(blk: &Block, target: &str) -> bool {
    for s in &blk.stmts {
        let hit = match s {
            Stmt::Let { value, .. } | Stmt::Expr(value) | Stmt::Assign { value, .. } | Stmt::Assert { cond: value, .. } => {
                expr_has_call_to(value, target)
            }
            Stmt::Return { value: Some(v), .. } => expr_has_call_to(v, target),
            Stmt::If { cond, then_block, else_block, .. } => {
                expr_has_call_to(cond, target)
                    || block_has_call_to(then_block, target)
                    || else_block.as_ref().is_some_and(|eb| block_has_call_to(eb, target))
            }
            Stmt::While { cond, body, .. } => expr_has_call_to(cond, target) || block_has_call_to(body, target),
            Stmt::ForRange { start, end, body, .. } => {
                expr_has_call_to(start, target) || expr_has_call_to(end, target) || block_has_call_to(body, target)
            }
            Stmt::ForEach { iter, body, .. } | Stmt::ForEachKV { iter, body, .. } => {
                expr_has_call_to(iter, target) || block_has_call_to(body, target)
            }
            _ => false,
        };
        if hit {
            return true;
        }
    }
    blk.tail_expr.as_deref().is_some_and(|e| expr_has_call_to(e, target))
}

fn expr_has_call_to(e: &Expr, target: &str) -> bool {
    match &e.kind {
        ExprKind::Call { callee, args, .. } => {
            callee == target || args.iter().any(|a| expr_has_call_to(&a.expr, target))
        }
        ExprKind::Binary { lhs, rhs, .. } => expr_has_call_to(lhs, target) || expr_has_call_to(rhs, target),
        ExprKind::Unary { operand, .. } | ExprKind::Cast { expr: operand, .. } | ExprKind::Try(operand) => {
            expr_has_call_to(operand, target)
        }
        ExprKind::MethodCall { receiver, args, .. } => {
            expr_has_call_to(receiver, target) || args.iter().any(|a| expr_has_call_to(&a.expr, target))
        }
        ExprKind::StaticCall { args, .. } | ExprKind::Perform { args, .. } => {
            args.iter().any(|a| expr_has_call_to(&a.expr, target))
        }
        ExprKind::IfExpr { cond, then_block, else_block } => {
            expr_has_call_to(cond, target) || block_has_call_to(then_block, target) || block_has_call_to(else_block, target)
        }
        ExprKind::Match { scrutinee, arms } => {
            expr_has_call_to(scrutinee, target) || arms.iter().any(|a| block_has_call_to(&a.body, target))
        }
        ExprKind::Handle { body, clauses, .. } => {
            block_has_call_to(body, target) || clauses.iter().any(|c| block_has_call_to(&c.body, target))
        }
        ExprKind::Range { start, end, .. } => expr_has_call_to(start, target) || expr_has_call_to(end, target),
        ExprKind::Closure { body, .. } => block_has_call_to(body, target),
        _ => false,
    }
}

struct TypeEnv {
    scopes: Vec<HashMap<String, Ty>>,
    mut_vars: Vec<HashSet<String>>,
}

impl TypeEnv {
    fn new(consts: &HashMap<String, Ty>) -> Self {
        Self {
            scopes: vec![consts.clone()],
            mut_vars: vec![HashSet::new()],
        }
    }

    fn push_scope(&mut self) {
        self.scopes.push(HashMap::new());
        self.mut_vars.push(HashSet::new());
    }

    fn pop_scope(&mut self) {
        if self.scopes.len() > 1 {
            self.scopes.pop();
            self.mut_vars.pop();
        }
    }

    fn define(&mut self, name: String, ty: Ty) {
        if let Some(top) = self.scopes.last_mut() {
            top.insert(name, ty);
        }
    }

    fn define_mut(&mut self, name: String, ty: Ty) {
        if let Some(top) = self.scopes.last_mut() {
            top.insert(name.clone(), ty);
        }
        if let Some(mtop) = self.mut_vars.last_mut() {
            mtop.insert(name);
        }
    }

    fn is_mutable(&self, name: &str) -> bool {
        for (scope, mscope) in self.scopes.iter().zip(self.mut_vars.iter()).rev() {
            if scope.contains_key(name) {
                return mscope.contains(name);
            }
        }
        false
    }

    fn lookup(&self, name: &str) -> Option<Ty> {
        for scope in self.scopes.iter().rev() {
            if let Some(t) = scope.get(name) {
                return Some(t.clone());
            }
        }
        None
    }
}

impl<'a> Lowerer<'a> {
    fn validate_extern_c_ty(&mut self, ty: &Ty, is_ret: bool, mode: ParamMode, span: Span) {
        if matches!(mode, ParamMode::Take) {
            self.errors.push(Diagnostic::error(
                "E0233",
                "`extern \"C\"` parameters cannot use `take` ownership mode; pass `Ptr<T>`, `MutPtr<T>`, `ref`, or `mut`",
                span,
            ));
            return;
        }
        if matches!(mode, ParamMode::Mut | ParamMode::Ref) {
            // Passed as raw C pointer (`ptr`) to caller's slot; check pointee is C-layout-safe
            if !self.is_c_compatible_value_ty(ty, &mut HashSet::new()) {
                self.errors.push(Diagnostic::error(
                    "E0233",
                    format!(
                        "`extern \"C\"` `ref`/`mut` parameter type `{}` is not C-ABI-compatible (use `.as_ptr()` / `.as_mut_ptr()` for containers)",
                        ty.mangle()
                    ),
                    span,
                ));
            }
            return;
        }
        if is_ret && *ty == Ty::Void {
            return;
        }
        if *ty == Ty::Void || *ty == Ty::F16 || !self.is_c_compatible_value_ty(ty, &mut HashSet::new()) {
            self.errors.push(Diagnostic::error(
                "E0233",
                format!(
                    "type `{}` cannot cross `extern \"C\"` FFI by value; use `Ptr<T>` / `MutPtr<T>` (via `.as_ptr()` / `.as_mut_ptr()`), `str`, C scalars, or a C-compatible `struct`",
                    ty.mangle()
                ),
                span,
            ));
        }
    }

    fn is_c_compatible_value_ty(&self, ty: &Ty, visiting: &mut HashSet<String>) -> bool {
        match ty {
            Ty::I64
            | Ty::I32
            | Ty::U64
            | Ty::U32
            | Ty::U8
            | Ty::F64
            | Ty::F32
            | Ty::Bool
            | Ty::Str
            | Ty::Ptr { .. } => true,
            Ty::Struct(sname) if !sname.starts_with("__") => {
                if !visiting.insert(sname.clone()) {
                    return false;
                }
                let ok = if let Some(hs) = self.monomorphized_structs.get(sname) {
                    !hs.fields.is_empty()
                        && hs
                            .fields
                            .iter()
                            .all(|(_, fty)| *fty != Ty::F16 && self.is_c_compatible_value_ty(fty, visiting))
                } else {
                    false
                };
                visiting.remove(sname);
                ok
            }
            _ => false,
        }
    }

    fn validate_and_coerce_extern_call_args(
        &mut self,
        extern_name: &str,
        hargs: &mut [(ParamMode, HirExpr)],
        call_span: Span,
    ) -> Ty {
        let Some((exp_params, ret_ty)) = self
            .hir_extern_fns
            .iter()
            .find(|ef| ef.name == extern_name)
            .map(|ef| (ef.params.clone(), ef.ret_ty.clone()))
        else {
            return Ty::I64;
        };
        if hargs.len() != exp_params.len() {
            self.errors.push(Diagnostic::error(
                "E0204",
                format!(
                    "`extern \"C\" fn {}` expects {} argument(s), got {}",
                    extern_name,
                    exp_params.len(),
                    hargs.len()
                ),
                call_span,
            ));
            return ret_ty;
        }
        for ((arg_mode, arg_expr), exp_p) in hargs.iter_mut().zip(exp_params.iter()) {
            if matches!(exp_p.mode, ParamMode::Mut) {
                *arg_mode = ParamMode::Mut;
            } else if matches!(exp_p.mode, ParamMode::Ref) && *arg_mode == ParamMode::Read {
                *arg_mode = ParamMode::Ref;
            }
            coerce_expr_to_expected(arg_expr, &exp_p.ty);
            let compatible = if arg_expr.ty == exp_p.ty {
                true
            } else {
                match (&arg_expr.ty, &exp_p.ty) {
                    // Allow passing `str` (`const char*`) to `Ptr<u8>`
                    (Ty::Str, Ty::Ptr { inner, is_mut: false }) if **inner == Ty::U8 => true,
                    // Allow passing any `Ptr<T>` / `MutPtr<T>` to `Ptr<void>` (`const void*`) or `MutPtr<T>` to `MutPtr<void>` (`void*`)
                    (Ty::Ptr { .. }, Ty::Ptr { inner, is_mut: false }) if **inner == Ty::Void => true,
                    (Ty::Ptr { is_mut: true, .. }, Ty::Ptr { inner, is_mut: true }) if **inner == Ty::Void => true,
                    _ => false,
                }
            };
            if !compatible {
                self.errors.push(Diagnostic::error(
                    "E0205",
                    format!(
                        "`extern \"C\" fn {}` parameter `{}` expects `{}`, got `{}`",
                        extern_name,
                        exp_p.name,
                        exp_p.ty.mangle(),
                        arg_expr.ty.mangle()
                    ),
                    arg_expr.span,
                ));
            }
        }
        ret_ty
    }

    fn lower_named_extern_fn_ref(&mut self, name: &str, efdecl: &'a ExternFnDecl, span: Span) -> HirExpr {
        if efdecl.params.iter().any(|p| !matches!(p.mode, ParamMode::Read)) {
            self.errors.push(Diagnostic::error(
                "E0232",
                format!(
                    "cannot use `extern \"C\"` function `{}` with `mut`/`take`/`ref` parameters as a read-only `fn(...)` value",
                    name
                ),
                span,
            ));
            return HirExpr {
                kind: HirExprKind::IntLit(0),
                ty: Ty::I64,
                span,
            };
        }
        let struct_name = format!("__FnRef_{}", name);
        let call_name = format!("{}__call", struct_name);
        if !self.monomorphized_structs.contains_key(&struct_name) {
            let empty_subst = HashMap::new();
            let param_tys: Vec<Ty> = efdecl
                .params
                .iter()
                .map(|p| self.resolve_type(&p.ty, &empty_subst, p.span))
                .collect();
            let ret_ty = self.resolve_type(&efdecl.ret_ty, &empty_subst, efdecl.span);
            let hs = HirStruct {
                name: struct_name.clone(),
                fields: vec![("__dummy".to_string(), Ty::I64)],
            };
            self.monomorphized_structs.insert(struct_name.clone(), hs.clone());
            self.hir_structs.push(hs);
            self.closure_call_sigs
                .insert(struct_name.clone(), (param_tys.clone(), ret_ty.clone()));

            let mut hir_params = Vec::with_capacity(param_tys.len() + 1);
            hir_params.push(HirParam {
                name: "__env".to_string(),
                mode: ParamMode::Read,
                ty: Ty::Struct(struct_name.clone()),
                split_fields: Vec::new(),
                span,
            });
            let mut fwd_args = Vec::with_capacity(param_tys.len());
            for (idx, (p, pty)) in efdecl.params.iter().zip(param_tys.iter()).enumerate() {
                let pname = format!("__a{}", idx);
                hir_params.push(HirParam {
                    name: pname.clone(),
                    mode: p.mode,
                    ty: pty.clone(),
                    split_fields: Vec::new(),
                    span: p.span,
                });
                fwd_args.push((
                    p.mode,
                    HirExpr {
                        kind: HirExprKind::Var(pname),
                        ty: pty.clone(),
                        span,
                    },
                ));
            }
            let call_expr = HirExpr {
                kind: HirExprKind::Call {
                    callee: name.to_string(),
                    args: fwd_args,
                },
                ty: ret_ty.clone(),
                span,
            };
            let body = if ret_ty == Ty::Void {
                HirBlock {
                    stmts: vec![HirStmt::Expr(call_expr)],
                    tail_expr: None,
                    ty: Ty::Void,
                    span,
                }
            } else {
                HirBlock {
                    stmts: Vec::new(),
                    tail_expr: Some(Box::new(call_expr)),
                    ty: ret_ty.clone(),
                    span,
                }
            };
            let mut full_ptys = vec![Ty::Struct(struct_name.clone())];
            full_ptys.extend(param_tys);
            self.fn_sigs.insert(call_name.clone(), (full_ptys, ret_ty.clone()));
            self.hir_fns.push(HirFn {
                name: call_name,
                is_pub: false,
                params: hir_params,
                ret_ty,
                provenance_of: Vec::new(),
                effects: vec!["ffi".to_string()],
                requires: Vec::new(),
                ensures: Vec::new(),
                specialize: false,
                is_test: false,
                is_bench: false,
                package_origin: efdecl.package_origin.clone(),
                allowed_caps: efdecl.allowed_caps.clone(),
                effect_insert_pos: None,
                body,
                span,
            });
        }
        HirExpr {
            kind: HirExprKind::StructLit {
                name: struct_name.clone(),
                fields: vec![(
                    "__dummy".to_string(),
                    HirExpr {
                        kind: HirExprKind::IntLit(0),
                        ty: Ty::I64,
                        span,
                    },
                )],
            },
            ty: Ty::Struct(struct_name),
            span,
        }
    }
}

fn coerce_expr_to_expected(expr: &mut HirExpr, expected: &Ty) {
    if &expr.ty == expected {
        return;
    }
    match expected {
        Ty::F32 => match &mut expr.kind {
            HirExprKind::FloatLit(_) => expr.ty = Ty::F32,
            HirExprKind::Unary {
                op: UnaryOp::Neg,
                operand,
            } if matches!(operand.kind, HirExprKind::FloatLit(_)) => {
                operand.ty = Ty::F32;
                expr.ty = Ty::F32;
            }
            _ => {}
        },
        Ty::I32 | Ty::U32 | Ty::U64 | Ty::U8 => match &mut expr.kind {
            HirExprKind::IntLit(_) => expr.ty = expected.clone(),
            HirExprKind::Unary {
                op: UnaryOp::Neg,
                operand,
            } if matches!(operand.kind, HirExprKind::IntLit(_)) => {
                operand.ty = expected.clone();
                expr.ty = expected.clone();
            }
            _ => {}
        },
        Ty::Ptr {
            inner: exp_in,
            is_mut: false,
        } => {
            if let Ty::Ptr {
                inner: act_in,
                is_mut: true,
            } = &expr.ty
            {
                if act_in == exp_in || **exp_in == Ty::Void {
                    expr.ty = expected.clone();
                }
            }
        }
        _ => {}
    }
}

fn hir_block_diverges(blk: &HirBlock) -> bool {
    for stmt in &blk.stmts {
        match stmt {
            HirStmt::Return { .. }
            | HirStmt::Become { .. }
            | HirStmt::Break(_)
            | HirStmt::Continue(_) => return true,
            HirStmt::If { then_block, else_block: Some(eb), .. } => {
                if hir_block_diverges(then_block) && hir_block_diverges(eb) {
                    return true;
                }
            }
            HirStmt::Expr(e) if hir_expr_diverges(e) => return true,
            _ => {}
        }
    }
    blk.tail_expr.as_deref().is_some_and(hir_expr_diverges)
}

fn hir_expr_diverges(expr: &HirExpr) -> bool {
    match &expr.kind {
        HirExprKind::IfExpr { then_block, else_block, .. } => {
            hir_block_diverges(then_block) && hir_block_diverges(else_block)
        }
        HirExprKind::Match { arms, .. } => {
            !arms.is_empty() && arms.iter().all(|a| hir_block_diverges(&a.body))
        }
        _ => false,
    }
}

fn extern_c_param_abi_key(mode: ParamMode, ty: &Ty) -> String {
    if matches!(mode, ParamMode::Mut | ParamMode::Ref) {
        return "ptr".to_string();
    }
    extern_c_ret_abi_key(ty)
}

fn extern_c_ret_abi_key(ty: &Ty) -> String {
    match ty {
        Ty::Void => "void".to_string(),
        Ty::Bool => "i1".to_string(),
        Ty::U8 => "i8".to_string(),
        Ty::I32 | Ty::U32 => "i32".to_string(),
        Ty::I64 | Ty::U64 => "i64".to_string(),
        Ty::F32 => "float".to_string(),
        Ty::F64 => "double".to_string(),
        Ty::Str | Ty::Ptr { .. } | Ty::Ref { .. } => "ptr".to_string(),
        Ty::Struct(sname) => format!("struct:{}", sname),
        other => format!("other:{}", other.mangle()),
    }
}

fn is_var_or_field_base(e: &HirExpr) -> bool {
    match &e.kind {
        HirExprKind::Var(_) => true,
        HirExprKind::Field { base, .. } => is_var_or_field_base(base),
        _ => false,
    }
}

fn is_requires_mul_term(e: &HirExpr) -> bool {
    if e.ty != Ty::I64 {
        return false;
    }
    match &e.kind {
        HirExprKind::IntLit(_) | HirExprKind::Var(_) => true,
        HirExprKind::Field { base, .. } => is_var_or_field_base(base),
        HirExprKind::Binary {
            op: BinOp::Mul,
            lhs,
            rhs,
        } => is_requires_mul_term(lhs) && is_requires_mul_term(rhs),
        _ => false,
    }
}

fn hir_int_lit(v: i64, span: Span) -> HirExpr {
    HirExpr {
        kind: HirExprKind::IntLit(v),
        ty: Ty::I64,
        span,
    }
}

fn hir_bin(op: BinOp, lhs: HirExpr, rhs: HirExpr, ty: Ty, span: Span) -> HirExpr {
    HirExpr {
        kind: HirExprKind::Binary {
            op,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
        },
        ty,
        span,
    }
}

/// Builds an exact 64-bit two's-complement signed-multiplication non-overflow guard:
/// `a == 0 || ((a != -1 || b != i64::MIN) && ((a * b) / a) == b)`.
fn build_no_i64_mul_overflow_guard(a: &HirExpr, b: &HirExpr, span: Span) -> Option<HirExpr> {
    if let (HirExprKind::IntLit(va), HirExprKind::IntLit(vb)) = (&a.kind, &b.kind) {
        if va.checked_mul(*vb).is_some() {
            return None;
        }
        return Some(HirExpr {
            kind: HirExprKind::BoolLit(false),
            ty: Ty::Bool,
            span,
        });
    }
    let a_eq_0 = hir_bin(BinOp::Eq, a.clone(), hir_int_lit(0, span), Ty::Bool, span);
    let not_min_div = hir_bin(
        BinOp::Or,
        hir_bin(BinOp::Ne, a.clone(), hir_int_lit(-1, span), Ty::Bool, span),
        hir_bin(
            BinOp::Ne,
            b.clone(),
            hir_int_lit(i64::MIN, span),
            Ty::Bool,
            span,
        ),
        Ty::Bool,
        span,
    );
    let prod = hir_bin(BinOp::Mul, a.clone(), b.clone(), Ty::I64, span);
    let quot = hir_bin(BinOp::Div, prod, a.clone(), Ty::I64, span);
    let roundtrip_ok = hir_bin(BinOp::Eq, quot, b.clone(), Ty::Bool, span);
    Some(hir_bin(
        BinOp::Or,
        a_eq_0,
        hir_bin(BinOp::And, not_min_div, roundtrip_ok, Ty::Bool, span),
        Ty::Bool,
        span,
    ))
}

fn collect_i64_mul_guards(expr: &HirExpr, out: &mut Vec<HirExpr>) {
    match &expr.kind {
        HirExprKind::Binary { op, lhs, rhs } => {
            collect_i64_mul_guards(lhs, out);
            collect_i64_mul_guards(rhs, out);
            if *op == BinOp::Mul && is_requires_mul_term(lhs) && is_requires_mul_term(rhs) {
                if let Some(g) = build_no_i64_mul_overflow_guard(lhs, rhs, expr.span) {
                    out.push(g);
                }
            }
        }
        HirExprKind::Unary { operand, .. } | HirExprKind::Cast { expr: operand, .. } => {
            collect_i64_mul_guards(operand, out);
        }
        HirExprKind::Field { base, .. } | HirExprKind::VecLen { vec: base } => {
            collect_i64_mul_guards(base, out);
        }
        _ => {}
    }
}

/// Ensures `requires` preconditions containing `i64` multiplications (such as `data.len() >= rows * cols`
/// or `data.len() >= d0 * d1 * d2`) trap cleanly via `zelo_contract_trap` on 64-bit signed overflow
/// instead of silently wrapping modulo `2^64`.
fn guard_requires_mul_overflow(req: HirExpr) -> HirExpr {
    let span = req.span;
    match req.kind {
        HirExprKind::Binary {
            op: op @ (BinOp::And | BinOp::Or),
            lhs,
            rhs,
        } => HirExpr {
            kind: HirExprKind::Binary {
                op,
                lhs: Box::new(guard_requires_mul_overflow(*lhs)),
                rhs: Box::new(guard_requires_mul_overflow(*rhs)),
            },
            ty: req.ty,
            span,
        },
        HirExprKind::Binary {
            op: BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne,
            ..
        }
        | HirExprKind::Unary {
            op: UnaryOp::Not, ..
        } => {
            let mut guards = Vec::new();
            collect_i64_mul_guards(&req, &mut guards);
            if guards.is_empty() {
                return req;
            }
            let mut iter = guards.into_iter();
            let mut combined = iter.next().unwrap();
            for g in iter {
                combined = hir_bin(BinOp::And, combined, g, Ty::Bool, span);
            }
            hir_bin(BinOp::And, combined, req, Ty::Bool, span)
        }
        _ => req,
    }
}
