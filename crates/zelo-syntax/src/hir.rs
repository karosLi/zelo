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
            Ty::I64 | Ty::U64 | Ty::F64 | Ty::Str | Ty::Ref { .. } | Ty::Map(_, _) => 8,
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
    pub body: HirBlock,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct HirProgram {
    pub consts: Vec<HirConst>,
    pub structs: Vec<HirStruct>,
    pub enums: Vec<HirEnum>,
    pub tables: Vec<HirTable>,
    pub functions: Vec<HirFn>,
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
                    if let Ok(std_prog) = crate::parser::parse_program(spec.source) {
                        merged.functions.extend(std_prog.functions);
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

    // Desugar `impl<T> TypeName<T> { fn method(...) }` into mangled functions `TypeName__method`
    let impls = std::mem::take(&mut merged.impls);
    for im in impls {
        for mut m in im.methods {
            let mut combined_tps = im.type_params.clone();
            for tp in &m.type_params {
                if !combined_tps.contains(tp) {
                    combined_tps.push(tp.clone());
                }
            }
            m.type_params = combined_tps;
            m.name = format!("{}__{}", im.target_name, m.name);
            merged.functions.push(m);
        }
    }

    let mut lowerer = Lowerer::new(&merged, module_aliases);
    lowerer.run()?;
    Ok(HirProgram {
        consts: lowerer.hir_consts,
        structs: lowerer.hir_structs,
        enums: lowerer.hir_enums,
        tables: lowerer.hir_tables,
        functions: lowerer.hir_fns,
    })
}

struct Lowerer<'a> {
    prog: &'a Program,
    module_aliases: HashMap<String, String>,
    struct_templates: HashMap<String, &'a StructDecl>,
    enum_templates: HashMap<String, &'a EnumDecl>,
    table_decls: HashMap<String, &'a TableDecl>,
    fn_templates: HashMap<String, &'a FnDecl>,
    const_types: HashMap<String, Ty>,

    monomorphized_structs: HashMap<String, HirStruct>,
    monomorphized_enums: HashMap<String, HirEnum>,
    type_origins: HashMap<String, (String, Vec<Ty>)>,
    current_ret_ty: Ty,
    hir_structs: Vec<HirStruct>,
    hir_enums: Vec<HirEnum>,
    hir_tables: Vec<HirTable>,
    hir_consts: Vec<HirConst>,
    hir_fns: Vec<HirFn>,

    instantiated_fns: HashSet<String>,
    pending_fn_insts: Vec<(String, Vec<Ty>, Span)>,
    fn_sigs: HashMap<String, (Vec<Ty>, Ty)>,
    errors: Vec<Diagnostic>,
}

impl<'a> Lowerer<'a> {
    fn new(prog: &'a Program, module_aliases: HashMap<String, String>) -> Self {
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
        let mut fn_templates = HashMap::new();
        for f in &prog.functions {
            fn_templates.insert(f.name.clone(), f);
        }
        Self {
            prog,
            module_aliases,
            struct_templates,
            enum_templates,
            table_decls,
            fn_templates,
            const_types: HashMap::new(),
            monomorphized_structs: HashMap::new(),
            monomorphized_enums: HashMap::new(),
            type_origins: HashMap::new(),
            current_ret_ty: Ty::Void,
            hir_structs: Vec::new(),
            hir_enums: Vec::new(),
            hir_tables: Vec::new(),
            hir_consts: Vec::new(),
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

        // 4. Pre-register non-generic function signatures
        for f in &self.prog.functions {
            if f.type_params.is_empty() {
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

            let mut params = Vec::new();
            let mut param_tys = Vec::new();
            let mut env = TypeEnv::new(&self.const_types);
            for p in &decl.params {
                let ty = self.resolve_type(&p.ty, &subst, p.span);
                param_tys.push(ty.clone());
                env.define(p.name.clone(), ty.clone());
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

            let requires: Vec<HirExpr> = decl
                .requires
                .iter()
                .map(|r| self.lower_expr(r, &mut env, &subst))
                .collect();
            env.push_scope();
            env.define("result".to_string(), ret_ty.clone());
            let ensures: Vec<HirExpr> = decl
                .ensures
                .iter()
                .map(|e| self.lower_expr(e, &mut env, &subst))
                .collect();
            env.pop_scope();
            let body = self.lower_block(&decl.body, &mut env, &subst);
            self.current_ret_ty = prev_ret_ty;

            self.hir_fns.push(HirFn {
                name: mangled,
                params,
                ret_ty,
                provenance_of: decl.provenance_of.clone(),
                effects: decl.effects.clone(),
                requires,
                ensures,
                specialize: decl.specialize,
                is_test: decl.is_test,
                is_bench: decl.is_bench,
                package_origin: decl.package_origin.clone(),
                allowed_caps: decl.allowed_caps.clone(),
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
            TypeExpr::Ref { inner, is_mut } => Ty::Ref {
                inner: Box::new(self.resolve_type(inner, subst, span)),
                is_mut: *is_mut,
            },
            TypeExpr::Named { name, type_args } => {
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
                if resolved_ty == Ty::F32 && matches!(hval.kind, HirExprKind::FloatLit(_)) {
                    hval.ty = Ty::F32;
                }
                env.define(name.clone(), resolved_ty.clone());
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
                if lvalue_ty(&htarget) == Ty::F32 && matches!(hval.kind, HirExprKind::FloatLit(_)) {
                    hval.ty = Ty::F32;
                }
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
                let hval = value.as_ref().map(|e| self.lower_expr(e, env, subst));
                HirStmt::Return { value: hval, span: *span }
            }
            Stmt::Become { callee, type_args, args, span } => {
                let concrete_targs: Vec<Ty> = type_args
                    .iter()
                    .map(|t| self.resolve_type(t, subst, *span))
                    .collect();
                let mangled = mangle_fn_name(callee, &concrete_targs);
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
                let ty = env.lookup(name).unwrap_or_else(|| {
                    self.errors.push(Diagnostic::error(
                        "E0205",
                        format!("undefined variable `{}`", name),
                        span,
                    ));
                    Ty::I64
                });
                HirExpr {
                    kind: HirExprKind::Var(name.clone()),
                    ty,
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
                let hargs: Vec<(ParamMode, HirExpr)> = args
                    .iter()
                    .map(|a| (a.mode, self.lower_expr(&a.expr, env, subst)))
                    .collect();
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
                // Simple type-argument inference when omitted on generic functions
                if concrete_targs.is_empty() {
                    if let Some(&decl) = self.fn_templates.get(callee) {
                        if !decl.type_params.is_empty() {
                            let mut inferred: HashMap<String, Ty> = HashMap::new();
                            for (p, (_, arg_expr)) in decl.params.iter().zip(hargs.iter()) {
                                if let TypeExpr::Named { name: ptn, type_args: pta } = &p.ty {
                                    if pta.is_empty() && decl.type_params.contains(ptn) {
                                        inferred.entry(ptn.clone()).or_insert_with(|| arg_expr.ty.clone());
                                    }
                                }
                            }
                            for tp in &decl.type_params {
                                if let Some(t) = inferred.get(tp) {
                                    concrete_targs.push(t.clone());
                                }
                            }
                        }
                    }
                }
                let mangled = mangle_fn_name(callee, &concrete_targs);
                let ret_ty = if let Some((_, r)) = self.fn_sigs.get(&mangled) {
                    r.clone()
                } else if let Some(&decl) = self.fn_templates.get(callee) {
                    let mut fsubst = HashMap::new();
                    for (tp, ct) in decl.type_params.iter().zip(concrete_targs.iter()) {
                        fsubst.insert(tp.clone(), ct.clone());
                    }
                    let r = self.resolve_type(&decl.ret_ty, &fsubst, span);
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
                let hargs: Vec<HirExpr> = args
                    .iter()
                    .map(|a| self.lower_expr(&a.expr, env, subst))
                    .collect();
                if type_name == "Vec" {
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
                    return HirExpr {
                        kind: HirExprKind::Call {
                            callee: "__map_new".to_string(),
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
                // Check `impl TypeName { fn associated_method(...) }`
                let assoc_template = format!("{}__{}", type_name, method);
                if let Some(&decl) = self.fn_templates.get(&assoc_template) {
                    let concrete_args: Vec<Ty> = type_args
                        .iter()
                        .map(|t| self.resolve_type(t, subst, span))
                        .collect();
                    let mangled = mangle_fn_name(&assoc_template, &concrete_args);
                    let mut fn_subst = HashMap::new();
                    for (tp, concrete) in decl.type_params.iter().zip(concrete_args.iter()) {
                        fn_subst.insert(tp.clone(), concrete.clone());
                    }
                    let ret_ty = self.resolve_type(&decl.ret_ty, &fn_subst, span);
                    let call_args: Vec<(ParamMode, HirExpr)> = args
                        .iter()
                        .zip(hargs.into_iter())
                        .map(|(a, ha)| (a.mode, ha))
                        .collect();
                    if !self.instantiated_fns.contains(&mangled) {
                        self.pending_fn_insts.push((assoc_template, concrete_args, span));
                    }
                    return HirExpr {
                        kind: HirExprKind::Call {
                            callee: mangled,
                            args: call_args,
                        },
                        ty: ret_ty,
                        span,
                    };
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
                // Check for imported module namespace call: `math.gcd(a, b)`, `bits.popcnt(x)`, `sort.binary_search(v, t)`
                if let ExprKind::Var(mod_alias) = &receiver.kind {
                    if let Some(prefix) = self.module_aliases.get(mod_alias).cloned() {
                        let mangled = format!("{}__{}", prefix, method);
                        let hargs: Vec<(ParamMode, HirExpr)> = args
                            .iter()
                            .map(|a| (a.mode, self.lower_expr(&a.expr, env, subst)))
                            .collect();
                        let ret_ty = if let Some((_, r)) = self.fn_sigs.get(&mangled) {
                            r.clone()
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
                    (Ty::Map(kt, _vt), "insert" | "set") => {
                        let key_is_str = if **kt == Ty::Str { 1 } else { 0 };
                        let mut it = hargs.into_iter();
                        let k_expr = it.next().unwrap_or(HirExpr {
                            kind: HirExprKind::IntLit(0),
                            ty: (**kt).clone(),
                            span,
                        });
                        let v_expr = it.next().unwrap_or(HirExpr {
                            kind: HirExprKind::IntLit(0),
                            ty: Ty::I64,
                            span,
                        });
                        HirExpr {
                            kind: HirExprKind::Call {
                                callee: "__map_insert".to_string(),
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
                        HirExpr {
                            kind: HirExprKind::Call {
                                callee: "__map_get_or".to_string(),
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
                    (Ty::Map(kt, _vt), "contains") => {
                        let key_is_str = if **kt == Ty::Str { 1 } else { 0 };
                        let k_expr = hargs.into_iter().next().unwrap_or(HirExpr {
                            kind: HirExprKind::IntLit(0),
                            ty: (**kt).clone(),
                            span,
                        });
                        HirExpr {
                            kind: HirExprKind::Call {
                                callee: "__map_contains".to_string(),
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
                    (Ty::Map(kt, _vt), "remove") => {
                        let key_is_str = if **kt == Ty::Str { 1 } else { 0 };
                        let k_expr = hargs.into_iter().next().unwrap_or(HirExpr {
                            kind: HirExprKind::IntLit(0),
                            ty: (**kt).clone(),
                            span,
                        });
                        HirExpr {
                            kind: HirExprKind::Call {
                                callee: "__map_remove".to_string(),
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
                    (Ty::Struct(tname) | Ty::Enum(tname) | Ty::Table(tname), _) => {
                        let (base_name, concrete_args) = self
                            .type_origins
                            .get(tname)
                            .cloned()
                            .unwrap_or_else(|| (tname.clone(), Vec::new()));
                        let impl_template = format!("{}__{}", base_name, method);
                        if let Some(&decl) = self.fn_templates.get(&impl_template) {
                            let mangled = mangle_fn_name(&impl_template, &concrete_args);
                            let mut fn_subst = HashMap::new();
                            for (tp, concrete) in decl.type_params.iter().zip(concrete_args.iter()) {
                                fn_subst.insert(tp.clone(), concrete.clone());
                            }
                            let ret_ty = self.resolve_type(&decl.ret_ty, &fn_subst, span);
                            let self_mode = decl.params.first().map(|p| p.mode).unwrap_or(ParamMode::Read);
                            let mut all_args = Vec::with_capacity(hargs.len() + 1);
                            all_args.push((self_mode, hrec));
                            for (idx, ha) in hargs.into_iter().enumerate() {
                                let pmode = decl
                                    .params
                                    .get(idx + 1)
                                    .map(|p| p.mode)
                                    .unwrap_or(ParamMode::Read);
                                all_args.push((pmode, ha));
                            }
                            if !self.instantiated_fns.contains(&mangled) {
                                self.pending_fn_insts.push((impl_template, concrete_args, span));
                            }
                            HirExpr {
                                kind: HirExprKind::Call {
                                    callee: mangled,
                                    args: all_args,
                                },
                                ty: ret_ty,
                                span,
                            }
                        } else {
                            self.errors.push(Diagnostic::error(
                                "E0210",
                                format!("type `{}` has no method `{}`", base_name, method),
                                span,
                            ));
                            HirExpr {
                                kind: HirExprKind::IntLit(0),
                                ty: Ty::I64,
                                span,
                            }
                        }
                    }
                    _ => {
                        self.errors.push(Diagnostic::error(
                            "E0210",
                            format!("unsupported method `{}` on type `{:?}`", method, hrec.ty),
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
                HirExpr {
                    kind: HirExprKind::StrSlice {
                        base: Box::new(hbase),
                        start: Box::new(hstart),
                        end: Box::new(hend),
                    },
                    ty: Ty::Str,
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
                let mut hfields = Vec::new();
                for (fname, fexpr) in fields {
                    hfields.push((fname.clone(), self.lower_expr(fexpr, env, subst)));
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
        | "gpu_matmul_f16_off" | "gpu_matmul_q8_off" | "gpu_sync" | "gpu_barrier" => Ty::Void,
        "clock_ns" | "arg_count" | "arg_i64" | "abs_i64" | "min_i64" | "max_i64" | "splitmix64"
        | "crc32c_bench" | "sha256_bench" | "base64_bench" | "sort_bench" | "map_bench" | "heap_bench"
        | "json_bench" | "churn_bench" | "str_len" | "str_byte_at" | "str_find" | "str_to_i64"
        | "str_hash" | "json_count_keys" | "json_get_i64" | "fs_file_size" | "fs_write_str"
        | "fs_write_bytes" | "fs_read_u64_le" | "fs_read_u8_into" | "fs_read_f16_into"
        | "fs_read_f32_into" | "fs_write_f16_vec" | "fs_write_f32_vec"
        | "http_listen" | "http_local_port" | "http_accept" | "http_respond" | "http_close"
        | "gpu_local_r" | "gpu_local_c" | "gpu_group_r" | "gpu_group_c" => Ty::I64,
        "arg_str" | "str_from_byte" | "fs_read_str" | "fs_read_str_range"
        | "json_get_str" | "json_escape" | "http_req_method" | "http_req_path"
        | "http_req_body" | "http_post_local" => Ty::Str,
        "fs_read_bytes" => Ty::Vec(Box::new(Ty::I64)),
        "fs_read_u8_slice" => Ty::Vec(Box::new(Ty::U8)),
        "fs_read_f16_slice" => Ty::Vec(Box::new(Ty::F16)),
        "fs_read_f32_slice" => Ty::Vec(Box::new(Ty::F32)),
        "str_eq" | "json_validate" | "fs_exists" => Ty::Bool,
        "sqrt" | "abs_f64" | "min_f64" | "max_f64" | "fma" | "sin" | "cos" | "exp" => Ty::F64,
        "sqrt_f32" | "fma_f32" | "exp_f32" | "ln_f32" => Ty::F32,
        _ => return None,
    })
}

struct TypeEnv {
    scopes: Vec<HashMap<String, Ty>>,
}

impl TypeEnv {
    fn new(consts: &HashMap<String, Ty>) -> Self {
        Self {
            scopes: vec![consts.clone()],
        }
    }

    fn push_scope(&mut self) {
        self.scopes.push(HashMap::new());
    }

    fn pop_scope(&mut self) {
        if self.scopes.len() > 1 {
            self.scopes.pop();
        }
    }

    fn define(&mut self, name: String, ty: Ty) {
        if let Some(top) = self.scopes.last_mut() {
            top.insert(name, ty);
        }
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
