use crate::diag::Span;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum TypeExpr {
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
    Vec(Box<TypeExpr>),
    Map(Box<TypeExpr>, Box<TypeExpr>),
    Slice(Box<TypeExpr>),
    Fn { params: Vec<TypeExpr>, ret: Box<TypeExpr> },
    Ref { inner: Box<TypeExpr>, is_mut: bool },
    Named { name: String, type_args: Vec<TypeExpr> },
}

impl TypeExpr {
    pub fn is_int(&self) -> bool {
        matches!(
            self,
            TypeExpr::I64 | TypeExpr::I32 | TypeExpr::U64 | TypeExpr::U32 | TypeExpr::U8
        )
    }

    pub fn is_float(&self) -> bool {
        matches!(self, TypeExpr::F64 | TypeExpr::F32 | TypeExpr::F16)
    }

    pub fn is_numeric(&self) -> bool {
        self.is_int() || self.is_float()
    }

    pub fn mangle(&self) -> String {
        match self {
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
            TypeExpr::Vec(inner) => format!("Vec_{}", inner.mangle()),
            TypeExpr::Map(k, v) => format!("Map_{}_{}", k.mangle(), v.mangle()),
            TypeExpr::Slice(inner) => format!("Slice_{}", inner.mangle()),
            TypeExpr::Fn { params, ret } => {
                let ps: Vec<String> = params.iter().map(|p| p.mangle()).collect();
                format!("Fn_{}__{}", ps.join("_"), ret.mangle())
            }
            TypeExpr::Ref { inner, is_mut } => {
                if *is_mut {
                    format!("RefMut_{}", inner.mangle())
                } else {
                    format!("Ref_{}", inner.mangle())
                }
            }
            TypeExpr::Named { name, type_args } => {
                if type_args.is_empty() {
                    name.clone()
                } else {
                    let args: Vec<String> = type_args.iter().map(|t| t.mangle()).collect();
                    format!("{}__{}", name, args.join("_"))
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ParamMode {
    Read,
    Mut,
    Take,
    Ref,
}

#[derive(Debug, Clone)]
pub struct Param {
    pub name: String,
    pub mode: ParamMode,
    pub ty: TypeExpr,
    pub split_fields: Vec<String>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct FieldDecl {
    pub name: String,
    pub ty: TypeExpr,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct StructDecl {
    pub name: String,
    pub type_params: Vec<String>,
    pub fields: Vec<FieldDecl>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct EnumVariantDecl {
    pub name: String,
    pub fields: Vec<TypeExpr>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct EnumDecl {
    pub name: String,
    pub type_params: Vec<String>,
    pub variants: Vec<EnumVariantDecl>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct TableDecl {
    pub name: String,
    pub columns: Vec<FieldDecl>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct ConstDecl {
    pub name: String,
    pub ty: TypeExpr,
    pub value: Expr,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct FnDecl {
    pub name: String,
    pub is_pub: bool,
    pub type_params: Vec<String>,
    pub type_param_bounds: Vec<(String, Vec<String>)>,
    pub params: Vec<Param>,
    pub ret_ty: TypeExpr,
    pub provenance_of: Vec<String>,
    pub effects: Vec<String>,
    pub requires: Vec<Expr>,
    pub ensures: Vec<Expr>,
    pub specialize: bool,
    pub is_test: bool,
    pub is_bench: bool,
    pub package_origin: Option<String>,
    pub allowed_caps: Option<Vec<String>>,
    pub effect_insert_pos: Option<usize>,
    pub body: Block,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct TraitMethodSig {
    pub name: String,
    pub type_params: Vec<String>,
    pub type_param_bounds: Vec<(String, Vec<String>)>,
    pub params: Vec<Param>,
    pub ret_ty: TypeExpr,
    pub effects: Vec<String>,
    pub default_body: Option<Block>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct TraitDecl {
    pub name: String,
    pub type_params: Vec<String>,
    pub methods: Vec<TraitMethodSig>,
    pub package_origin: Option<String>,
    pub allowed_caps: Option<Vec<String>>,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExecSpace {
    Seq,
    Par,
    Gpu,
}

#[derive(Debug, Clone)]
pub struct ImportDecl {
    pub path: Vec<String>,
    pub local_path: Option<String>,
    pub alias: Option<String>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct ImplDecl {
    pub trait_name: Option<String>,
    pub target_name: String,
    pub target_type_args: Vec<TypeExpr>,
    pub type_params: Vec<String>,
    pub type_param_bounds: Vec<(String, Vec<String>)>,
    pub methods: Vec<FnDecl>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct ExternFnDecl {
    pub name: String,
    pub is_pub: bool,
    pub abi: String,
    pub link_name: Option<String>,
    pub link_libs: Vec<String>,
    pub link_frameworks: Vec<String>,
    pub params: Vec<Param>,
    pub ret_ty: TypeExpr,
    pub effects: Vec<String>,
    pub package_origin: Option<String>,
    pub allowed_caps: Option<Vec<String>>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct EffectOpDecl {
    pub name: String,
    pub params: Vec<Param>,
    pub ret_ty: TypeExpr,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct EffectDecl {
    pub name: String,
    pub is_pub: bool,
    pub ops: Vec<EffectOpDecl>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct EffectHandlerClause {
    pub op_name: String,
    pub params: Vec<String>,
    pub body: Block,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct Program {
    pub imports: Vec<ImportDecl>,
    pub resolved_modules: Vec<(String, String)>,
    pub consts: Vec<ConstDecl>,
    pub structs: Vec<StructDecl>,
    pub enums: Vec<EnumDecl>,
    pub traits: Vec<TraitDecl>,
    pub effects: Vec<EffectDecl>,
    pub tables: Vec<TableDecl>,
    pub impls: Vec<ImplDecl>,
    pub extern_fns: Vec<ExternFnDecl>,
    pub functions: Vec<FnDecl>,
}

#[derive(Debug, Clone)]
pub struct Block {
    pub stmts: Vec<Stmt>,
    pub tail_expr: Option<Box<Expr>>,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AssignOp {
    Assign,
    AddAssign,
    SubAssign,
    MulAssign,
    DivAssign,
}

#[derive(Debug, Clone)]
pub enum LValue {
    Var(String, Span),
    Field { base: Box<LValue>, field: String, span: Span },
    Index { base: Box<LValue>, index: Expr, span: Span },
    Index2D { base: Box<LValue>, row: Expr, col: Expr, span: Span },
}

#[derive(Debug, Clone)]
pub enum Pattern {
    Variant {
        enum_name: Option<String>,
        variant: String,
        bindings: Vec<String>,
        span: Span,
    },
    IntLit(i64, Span),
    BoolLit(bool, Span),
    Wildcard(Span),
}

#[derive(Debug, Clone)]
pub struct MatchArm {
    pub pattern: Pattern,
    pub body: Block,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub enum InterpPart {
    Lit(String),
    Expr(Expr),
}

#[derive(Debug, Clone)]
pub enum Stmt {
    Let {
        name: String,
        mutable: bool,
        ty: Option<TypeExpr>,
        value: Expr,
        span: Span,
    },
    Assign {
        target: LValue,
        op: AssignOp,
        value: Expr,
        span: Span,
    },
    If {
        cond: Expr,
        then_block: Block,
        else_block: Option<Block>,
        span: Span,
    },
    While {
        cond: Expr,
        body: Block,
        span: Span,
    },
    ForRange {
        var: String,
        start: Expr,
        end: Expr,
        inclusive: bool,
        exec: ExecSpace,
        body: Block,
        span: Span,
    },
    ForEach {
        var: String,
        iter: Expr,
        exec: ExecSpace,
        body: Block,
        span: Span,
    },
    ForEachKV {
        key_var: String,
        val_var: String,
        iter: Expr,
        body: Block,
        span: Span,
    },
    GpuFor2D {
        row_var: String,
        col_var: String,
        r_start: Expr,
        r_end: Expr,
        c_start: Expr,
        c_end: Expr,
        body: Block,
        span: Span,
    },
    SharedTile {
        name: String,
        elem_ty: TypeExpr,
        rows: usize,
        cols: Option<usize>,
        span: Span,
    },
    Return {
        value: Option<Expr>,
        span: Span,
    },
    Become {
        callee: String,
        type_args: Vec<TypeExpr>,
        args: Vec<CallArg>,
        span: Span,
    },
    Assert {
        cond: Expr,
        span: Span,
    },
    Break(Span),
    Continue(Span),
    Expr(Expr),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    Neg,
    Not,
    BitNot,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReduceOp {
    Add,
    Mul,
    Min,
    Max,
    BitXor,
}

#[derive(Debug, Clone)]
pub struct CallArg {
    pub mode: ParamMode,
    pub expr: Expr,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct ClosureParam {
    pub name: String,
    pub ty: Option<TypeExpr>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub enum ExprKind {
    IntLit(i64),
    FloatLit(f64),
    BoolLit(bool),
    StrLit(String),
    Var(String),
    Binary {
        op: BinOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Unary {
        op: UnaryOp,
        operand: Box<Expr>,
    },
    Cast {
        expr: Box<Expr>,
        ty: TypeExpr,
    },
    Call {
        callee: String,
        type_args: Vec<TypeExpr>,
        args: Vec<CallArg>,
    },
    StaticCall {
        type_name: String,
        type_args: Vec<TypeExpr>,
        method: String,
        args: Vec<CallArg>,
    },
    MethodCall {
        receiver: Box<Expr>,
        method: String,
        args: Vec<CallArg>,
    },
    Field {
        base: Box<Expr>,
        field: String,
    },
    Index {
        base: Box<Expr>,
        index: Box<Expr>,
    },
    Index2D {
        base: Box<Expr>,
        row: Box<Expr>,
        col: Box<Expr>,
    },
    Slice {
        base: Box<Expr>,
        start: Box<Expr>,
        end: Box<Expr>,
    },
    Try(Box<Expr>),
    StrInterp {
        parts: Vec<InterpPart>,
    },
    Match {
        scrutinee: Box<Expr>,
        arms: Vec<MatchArm>,
    },
    StructLit {
        name: String,
        type_args: Vec<TypeExpr>,
        fields: Vec<(String, Expr)>,
    },
    IfExpr {
        cond: Box<Expr>,
        then_block: Block,
        else_block: Block,
    },
    ParReduce {
        op: ReduceOp,
        init: Box<Expr>,
        var: String,
        start: Box<Expr>,
        end: Box<Expr>,
        exec: ExecSpace,
        body: Block,
    },
    Closure {
        params: Vec<ClosureParam>,
        ret_ty: Option<TypeExpr>,
        body: Block,
    },
    Range {
        start: Box<Expr>,
        end: Box<Expr>,
        inclusive: bool,
    },
    Perform {
        effect_name: String,
        op_name: String,
        args: Vec<CallArg>,
    },
    Handle {
        body: Block,
        effect_name: String,
        clauses: Vec<EffectHandlerClause>,
    },
}
