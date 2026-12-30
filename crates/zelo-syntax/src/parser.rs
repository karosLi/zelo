use crate::ast::*;
use crate::diag::{Diagnostic, Span};
use crate::lexer::{tokenize, Token, TokenKind};

pub fn parse_program(src: &str) -> Result<Program, Vec<Diagnostic>> {
    let tokens = tokenize(src)?;
    let mut parser = Parser {
        tokens,
        pos: 0,
        errors: Vec::new(),
    };
    let prog = parser.parse_program_inner();
    if parser.errors.is_empty() {
        Ok(prog)
    } else {
        Err(parser.errors)
    }
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    errors: Vec<Diagnostic>,
}

impl Parser {
    fn peek(&self) -> &Token {
        self.tokens.get(self.pos).unwrap_or_else(|| self.tokens.last().unwrap())
    }

    fn peek_at(&self, offset: usize) -> &Token {
        self.tokens
            .get(self.pos + offset)
            .unwrap_or_else(|| self.tokens.last().unwrap())
    }

    fn bump(&mut self) -> Token {
        let tok = self.peek().clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn prev_line(&self) -> u32 {
        if self.pos == 0 {
            1
        } else {
            self.tokens[self.pos - 1].span.line
        }
    }

    fn same_line(&self) -> bool {
        self.peek().span.line == self.prev_line()
    }

    fn at(&self, kind: &TokenKind) -> bool {
        &self.peek().kind == kind
    }

    fn eat(&mut self, kind: &TokenKind) -> bool {
        if self.at(kind) {
            self.bump();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, kind: &TokenKind, what: &str) -> Result<Token, ()> {
        if self.at(kind) {
            Ok(self.bump())
        } else {
            let tok = self.peek().clone();
            self.errors.push(Diagnostic::error(
                "E0100",
                format!("expected {}, found `{:?}`", what, tok.kind),
                tok.span,
            ));
            Err(())
        }
    }

    fn expect_ident(&mut self, what: &str) -> Result<(String, Span), ()> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Ident(s) => {
                self.bump();
                Ok((s, tok.span))
            }
            _ => {
                self.errors.push(Diagnostic::error(
                    "E0101",
                    format!("expected {} identifier, found `{:?}`", what, tok.kind),
                    tok.span,
                ));
                Err(())
            }
        }
    }

    fn parse_program_inner(&mut self) -> Program {
        let mut imports = Vec::new();
        let mut consts = Vec::new();
        let mut structs = Vec::new();
        let mut enums = Vec::new();
        let mut traits = Vec::new();
        let mut effects = Vec::new();
        let mut tables = Vec::new();
        let mut impls = Vec::new();
        let mut extern_fns = Vec::new();
        let mut functions = Vec::new();

        while !self.at(&TokenKind::Eof) {
            let mut specialize = false;
            let mut is_test = false;
            let mut is_bench = false;
            let mut link_libs = Vec::new();
            let mut link_frameworks = Vec::new();
            let mut link_name = None;
            while self.eat(&TokenKind::At) {
                self.parse_top_attr(
                    &mut specialize,
                    &mut is_test,
                    &mut is_bench,
                    &mut link_libs,
                    &mut link_frameworks,
                    &mut link_name,
                );
            }
            let is_pub = self.eat(&TokenKind::Pub);
            while self.eat(&TokenKind::At) {
                self.parse_top_attr(
                    &mut specialize,
                    &mut is_test,
                    &mut is_bench,
                    &mut link_libs,
                    &mut link_frameworks,
                    &mut link_name,
                );
            }

            if matches!(&self.peek().kind, TokenKind::Ident(s) if s == "extern") {
                if let Ok(mut ef) = self.parse_extern_fn(link_libs, link_frameworks, link_name) {
                    ef.is_pub = is_pub;
                    extern_fns.push(ef);
                } else {
                    self.sync_top();
                }
                continue;
            }

            match &self.peek().kind {
                TokenKind::Use => {
                    if let Ok(imp) = self.parse_use() {
                        imports.push(imp);
                    } else {
                        self.sync_top();
                    }
                }
                TokenKind::Const => {
                    if let Ok(c) = self.parse_const() {
                        consts.push(c);
                    } else {
                        self.sync_top();
                    }
                }
                TokenKind::Struct => {
                    if let Ok(s) = self.parse_struct() {
                        structs.push(s);
                    } else {
                        self.sync_top();
                    }
                }
                TokenKind::Enum => {
                    if let Ok(e) = self.parse_enum() {
                        enums.push(e);
                    } else {
                        self.sync_top();
                    }
                }
                TokenKind::Trait => {
                    if let Ok(tr) = self.parse_trait() {
                        traits.push(tr);
                    } else {
                        self.sync_top();
                    }
                }
                TokenKind::Effect => {
                    if let Ok(mut eff) = self.parse_effect_decl() {
                        eff.is_pub = is_pub;
                        effects.push(eff);
                    } else {
                        self.sync_top();
                    }
                }
                TokenKind::Table => {
                    if let Ok(t) = self.parse_table() {
                        tables.push(t);
                    } else {
                        self.sync_top();
                    }
                }
                TokenKind::Impl => {
                    if let Ok(im) = self.parse_impl() {
                        impls.push(im);
                    } else {
                        self.sync_top();
                    }
                }
                TokenKind::Fn => {
                    if let Ok(mut f) = self.parse_fn(specialize, is_test, is_bench, None) {
                        f.is_pub = is_pub;
                        functions.push(f);
                    } else {
                        self.sync_top();
                    }
                }
                _ => {
                    let tok = self.bump();
                    self.errors.push(Diagnostic::error(
                        "E0102",
                        format!("unexpected top-level token `{:?}`", tok.kind),
                        tok.span,
                    ));
                }
            }
        }

        Program {
            imports,
            resolved_modules: Vec::new(),
            consts,
            structs,
            enums,
            traits,
            effects,
            tables,
            impls,
            extern_fns,
            functions,
        }
    }

    fn parse_top_attr(
        &mut self,
        specialize: &mut bool,
        is_test: &mut bool,
        is_bench: &mut bool,
        link_libs: &mut Vec<String>,
        link_frameworks: &mut Vec<String>,
        link_name: &mut Option<String>,
    ) {
        if let Ok((attr, sp)) = self.expect_ident("attribute") {
            match attr.as_str() {
                "specialize" => *specialize = true,
                "test" => *is_test = true,
                "bench" => *is_bench = true,
                "link" | "link_framework" | "link_name" => {
                    if self.expect(&TokenKind::LParen, "`(` after attribute").is_ok() {
                        let tok = self.peek().clone();
                        if let TokenKind::Str(val) = tok.kind {
                            self.bump();
                            let _ = self.expect(&TokenKind::RParen, "`)` after attribute argument");
                            if val.is_empty() {
                                self.errors.push(Diagnostic::error(
                                    "E0111",
                                    format!("`@{}` argument cannot be empty", attr),
                                    tok.span,
                                ));
                            } else if attr == "link"
                                && (val.starts_with('-')
                                    || val.contains('\\')
                                    || val.contains('\0')
                                    || val.chars().any(|c| c.is_whitespace())
                                    || (val.contains('/')
                                        && !(val.ends_with(".dylib")
                                            || val.ends_with(".so")
                                            || val.ends_with(".a"))))
                            {
                                self.errors.push(Diagnostic::error(
                                    "E0111",
                                    format!(
                                        "invalid `@link(\"{}\")`: library name must not start with `-` or contain whitespace; paths must end with `.dylib`, `.so`, or `.a`",
                                        val
                                    ),
                                    tok.span,
                                ));
                            } else if attr == "link_framework"
                                && (val.starts_with('-')
                                    || val.contains('/')
                                    || val.contains('\\')
                                    || val.contains('\0')
                                    || val.chars().any(|c| c.is_whitespace()))
                            {
                                self.errors.push(Diagnostic::error(
                                    "E0111",
                                    format!(
                                        "invalid `@link_framework(\"{}\")`: framework name must not start with `-` or contain path separators or whitespace",
                                        val
                                    ),
                                    tok.span,
                                ));
                            } else if attr == "link_name" && (val.contains('\0') || val.chars().any(|c| c.is_control())) {
                                self.errors.push(Diagnostic::error(
                                    "E0111",
                                    "invalid `@link_name`: symbol cannot contain NUL or control characters",
                                    tok.span,
                                ));
                            } else {
                                match attr.as_str() {
                                    "link" => link_libs.push(val),
                                    "link_framework" => link_frameworks.push(val),
                                    "link_name" => *link_name = Some(val),
                                    _ => {}
                                }
                            }
                        } else {
                            self.errors.push(Diagnostic::error(
                                "E0111",
                                format!("expected string literal argument in `@{}(\"...\")`", attr),
                                tok.span,
                            ));
                        }
                    }
                }
                _ => {
                    let _ = sp;
                }
            }
        }
    }

    fn parse_extern_fn(
        &mut self,
        link_libs: Vec<String>,
        link_frameworks: Vec<String>,
        link_name: Option<String>,
    ) -> Result<ExternFnDecl, ()> {
        let start = self.bump().span; // consume `extern`
        let abi = if let TokenKind::Str(s) = self.peek().kind.clone() {
            let sp = self.bump().span;
            if s != "C" {
                self.errors.push(Diagnostic::error(
                    "E0111",
                    format!("unsupported extern ABI `\"{}\"`; only `extern \"C\"` is supported", s),
                    sp,
                ));
            }
            s
        } else {
            "C".to_string()
        };
        self.expect(&TokenKind::Fn, "`fn` after `extern`")?;
        let (name, _) = self.expect_ident("extern function name")?;
        if self.at(&TokenKind::Lt) {
            let sp = self.peek().span;
            let _ = self.parse_type_params();
            self.errors.push(Diagnostic::error(
                "E0112",
                "`extern \"C\"` functions cannot declare generic type parameters",
                sp,
            ));
        }
        self.expect(&TokenKind::LParen, "`(`")?;
        let mut params = Vec::new();
        while !self.at(&TokenKind::RParen) && !self.at(&TokenKind::Eof) {
            let pspan = self.peek().span;
            let mode = if self.eat(&TokenKind::Mut) {
                ParamMode::Mut
            } else if self.eat(&TokenKind::Take) {
                ParamMode::Take
            } else if self.eat(&TokenKind::Ref) {
                ParamMode::Ref
            } else {
                ParamMode::Read
            };
            let (pname, _) = self.expect_ident("parameter name")?;
            self.expect(&TokenKind::Colon, "`:`")?;
            let ty = self.parse_type()?;
            params.push(Param {
                name: pname,
                mode,
                ty,
                split_fields: Vec::new(),
                span: pspan,
            });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        let mut end_span = self.expect(&TokenKind::RParen, "`)`")?.span;
        let ret_ty = if self.eat(&TokenKind::Arrow) {
            let t = self.parse_type()?;
            end_span = self.tokens[self.pos.saturating_sub(1)].span;
            t
        } else {
            TypeExpr::Void
        };
        let mut effects = vec!["ffi".to_string()];
        if self.eat(&TokenKind::With) {
            loop {
                let (eff, esp) = self.expect_ident("capability/effect")?;
                let mut full = eff;
                end_span = esp;
                while self.eat(&TokenKind::Dot) {
                    let (sub, ssp) = self.expect_ident("effect member")?;
                    full.push('.');
                    full.push_str(&sub);
                    end_span = ssp;
                }
                if !effects.contains(&full) {
                    effects.push(full);
                }
                if !self.eat(&TokenKind::Comma) && !self.eat(&TokenKind::Plus) {
                    break;
                }
            }
        }
        if self.at(&TokenKind::LBrace) {
            let sp = self.peek().span;
            let _ = self.parse_block();
            self.errors.push(Diagnostic::error(
                "E0113",
                "`extern \"C\" fn` declarations cannot have a body block",
                sp,
            ));
        }
        if self.eat(&TokenKind::Semi) {
            end_span = self.tokens[self.pos.saturating_sub(1)].span;
        }
        Ok(ExternFnDecl {
            name,
            is_pub: false,
            abi,
            link_name,
            link_libs,
            link_frameworks,
            params,
            ret_ty,
            effects,
            package_origin: None,
            allowed_caps: None,
            span: start.merge(end_span),
        })
    }

    fn parse_use(&mut self) -> Result<ImportDecl, ()> {
        let start = self.bump().span;
        // Support relative module paths: `use ./utils`, `use ./sub/math as m`, `use "../lib/ops" as o`
        if let TokenKind::Str(s) = self.peek().kind.clone() {
            let sp = self.bump().span;
            let mut end = sp;
            let alias = if self.eat(&TokenKind::As) {
                let (a, asp) = self.expect_ident("import alias")?;
                end = asp;
                Some(a)
            } else {
                None
            };
            self.eat(&TokenKind::Semi);
            return Ok(ImportDecl {
                path: Vec::new(),
                local_path: Some(s),
                alias,
                span: start.merge(end),
            });
        }
        if self.at(&TokenKind::Dot) || self.at(&TokenKind::DotDot) {
            let mut rel = String::new();
            loop {
                if self.eat(&TokenKind::DotDot) {
                    rel.push_str("..");
                } else if self.eat(&TokenKind::Dot) {
                    rel.push('.');
                } else {
                    break;
                }
                if self.eat(&TokenKind::Slash) {
                    rel.push('/');
                } else {
                    break;
                }
            }
            let (first, fsp) = self.expect_ident("module path segment")?;
            rel.push_str(&first);
            let mut end = fsp;
            while self.eat(&TokenKind::Slash) {
                rel.push('/');
                let (seg, ssp) = self.expect_ident("module path segment")?;
                rel.push_str(&seg);
                end = ssp;
            }
            let alias = if self.eat(&TokenKind::As) {
                let (a, asp) = self.expect_ident("import alias")?;
                end = asp;
                Some(a)
            } else {
                None
            };
            self.eat(&TokenKind::Semi);
            return Ok(ImportDecl {
                path: Vec::new(),
                local_path: Some(rel),
                alias,
                span: start.merge(end),
            });
        }

        let (first, mut end) = self.expect_ident("module path")?;
        let mut path = vec![first];
        while self.eat(&TokenKind::Dot) || self.eat(&TokenKind::ColonColon) {
            let (seg, sp) = self.expect_ident("module segment")?;
            path.push(seg);
            end = sp;
        }
        let alias = if self.eat(&TokenKind::As) {
            let (a, sp) = self.expect_ident("import alias")?;
            end = sp;
            Some(a)
        } else {
            None
        };
        self.eat(&TokenKind::Semi);
        Ok(ImportDecl {
            path,
            local_path: None,
            alias,
            span: start.merge(end),
        })
    }

    fn sync_top(&mut self) {
        while !self.at(&TokenKind::Eof)
            && !matches!(
                self.peek().kind,
                TokenKind::Use | TokenKind::Fn | TokenKind::Struct | TokenKind::Enum | TokenKind::Trait | TokenKind::Effect | TokenKind::Impl | TokenKind::Table | TokenKind::Const | TokenKind::At | TokenKind::Pub
            )
            && !matches!(&self.peek().kind, TokenKind::Ident(s) if s == "extern")
        {
            self.bump();
        }
    }

    fn parse_const(&mut self) -> Result<ConstDecl, ()> {
        let start = self.bump().span;
        let (name, _) = self.expect_ident("const name")?;
        self.expect(&TokenKind::Colon, "`:`")?;
        let ty = self.parse_type()?;
        self.expect(&TokenKind::Eq, "`=`")?;
        let value = self.parse_expr()?;
        self.eat(&TokenKind::Semi);
        let span = start.merge(value.span);
        Ok(ConstDecl { name, ty, value, span })
    }

    fn parse_type_params(&mut self) -> Result<Vec<String>, ()> {
        let (params, _) = self.parse_type_params_with_bounds()?;
        Ok(params)
    }

    fn parse_type_params_with_bounds(&mut self) -> Result<(Vec<String>, Vec<(String, Vec<String>)>), ()> {
        let mut params = Vec::new();
        let mut bounds = Vec::new();
        if self.eat(&TokenKind::Lt) {
            while !self.at(&TokenKind::Gt) && !self.at(&TokenKind::Eof) {
                let (name, _) = self.expect_ident("type parameter")?;
                let mut tp_bounds = Vec::new();
                if self.eat(&TokenKind::Colon) {
                    loop {
                        let (bname, _) = self.expect_ident("trait bound")?;
                        tp_bounds.push(bname);
                        if !self.eat(&TokenKind::Plus) {
                            break;
                        }
                    }
                }
                if !tp_bounds.is_empty() {
                    bounds.push((name.clone(), tp_bounds));
                }
                params.push(name);
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&TokenKind::Gt, "`>`")?;
        }
        Ok((params, bounds))
    }

    fn parse_struct(&mut self) -> Result<StructDecl, ()> {
        let start = self.bump().span;
        let (name, _) = self.expect_ident("struct name")?;
        let type_params = self.parse_type_params()?;
        self.expect(&TokenKind::LBrace, "`{`")?;
        let mut fields = Vec::new();
        while !self.at(&TokenKind::RBrace) && !self.at(&TokenKind::Eof) {
            self.eat(&TokenKind::Pub);
            let (fname, fspan) = self.expect_ident("field name")?;
            self.expect(&TokenKind::Colon, "`:`")?;
            let ty = self.parse_type()?;
            fields.push(FieldDecl { name: fname, ty, span: fspan });
            if !self.eat(&TokenKind::Comma) {
                self.eat(&TokenKind::Semi);
            }
        }
        let end = self.expect(&TokenKind::RBrace, "`}`")?.span;
        Ok(StructDecl {
            name,
            type_params,
            fields,
            span: start.merge(end),
        })
    }

    fn parse_enum(&mut self) -> Result<EnumDecl, ()> {
        let start = self.bump().span;
        let (name, _) = self.expect_ident("enum name")?;
        let type_params = self.parse_type_params()?;
        self.expect(&TokenKind::LBrace, "`{`")?;
        let mut variants = Vec::new();
        while !self.at(&TokenKind::RBrace) && !self.at(&TokenKind::Eof) {
            let (vname, vspan) = self.expect_ident("enum variant name")?;
            let mut fields = Vec::new();
            let mut end_sp = vspan;
            if self.eat(&TokenKind::LParen) {
                while !self.at(&TokenKind::RParen) && !self.at(&TokenKind::Eof) {
                    fields.push(self.parse_type()?);
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                end_sp = self.expect(&TokenKind::RParen, "`)`")?.span;
            }
            variants.push(EnumVariantDecl {
                name: vname,
                fields,
                span: vspan.merge(end_sp),
            });
            if !self.eat(&TokenKind::Comma) {
                self.eat(&TokenKind::Semi);
            }
        }
        let end = self.expect(&TokenKind::RBrace, "`}`")?.span;
        Ok(EnumDecl {
            name,
            type_params,
            variants,
            span: start.merge(end),
        })
    }

    fn parse_table(&mut self) -> Result<TableDecl, ()> {
        let start = self.bump().span;
        let (name, _) = self.expect_ident("table name")?;
        self.expect(&TokenKind::LBrace, "`{`")?;
        let mut columns = Vec::new();
        while !self.at(&TokenKind::RBrace) && !self.at(&TokenKind::Eof) {
            self.eat(&TokenKind::Pub);
            let (cname, cspan) = self.expect_ident("column name")?;
            self.expect(&TokenKind::Colon, "`:`")?;
            let ty = self.parse_type()?;
            columns.push(FieldDecl { name: cname, ty, span: cspan });
            if !self.eat(&TokenKind::Comma) {
                self.eat(&TokenKind::Semi);
            }
        }
        let end = self.expect(&TokenKind::RBrace, "`}`")?.span;
        Ok(TableDecl {
            name,
            columns,
            span: start.merge(end),
        })
    }

    fn parse_trait(&mut self) -> Result<TraitDecl, ()> {
        let start = self.bump().span;
        let (name, _) = self.expect_ident("trait name")?;
        let type_params = self.parse_type_params()?;
        let self_ty = TypeExpr::Named {
            name: "Self".to_string(),
            type_args: Vec::new(),
        };
        self.expect(&TokenKind::LBrace, "`{`")?;
        let mut methods = Vec::new();
        while !self.at(&TokenKind::RBrace) && !self.at(&TokenKind::Eof) {
            let _ = self.eat(&TokenKind::Pub);
            if !self.at(&TokenKind::Fn) {
                let tok = self.bump();
                self.errors.push(Diagnostic::error(
                    "E0102",
                    format!("expected `fn` inside `trait {}`, found `{:?}`", name, tok.kind),
                    tok.span,
                ));
                continue;
            }
            let mstart = self.bump().span;
            let (mname, _) = self.expect_ident("trait method name")?;
            let (m_tps, m_bounds) = self.parse_type_params_with_bounds()?;
            self.expect(&TokenKind::LParen, "`(`")?;
            let mut params = Vec::new();
            while !self.at(&TokenKind::RParen) && !self.at(&TokenKind::Eof) {
                let pspan = self.peek().span;
                let mode = if self.eat(&TokenKind::Mut) {
                    ParamMode::Mut
                } else if self.eat(&TokenKind::Take) {
                    ParamMode::Take
                } else if self.eat(&TokenKind::Ref) {
                    ParamMode::Ref
                } else {
                    ParamMode::Read
                };
                let (pname, _) = self.expect_ident("parameter name")?;
                let ty = if pname == "self" && !self.at(&TokenKind::Colon) {
                    self_ty.clone()
                } else {
                    self.expect(&TokenKind::Colon, "`:`")?;
                    self.parse_type()?
                };
                params.push(Param {
                    name: pname,
                    mode,
                    ty,
                    split_fields: Vec::new(),
                    span: pspan,
                });
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            let rparen_span = self.expect(&TokenKind::RParen, "`)`")?.span;
            let ret_ty = if self.eat(&TokenKind::Arrow) {
                self.parse_type()?
            } else {
                TypeExpr::Void
            };
            let mut effects = Vec::new();
            if self.eat(&TokenKind::With) {
                loop {
                    let (eff, _) = self.expect_ident("capability/effect")?;
                    let mut full = eff;
                    while self.eat(&TokenKind::Dot) {
                        let (sub, _) = self.expect_ident("effect member")?;
                        full.push('.');
                        full.push_str(&sub);
                    }
                    effects.push(full);
                    if !self.eat(&TokenKind::Comma) && !self.eat(&TokenKind::Plus) {
                        break;
                    }
                }
            }
            let (default_body, end_sp) = if self.at(&TokenKind::LBrace) {
                let b = self.parse_block()?;
                let sp = b.span;
                (Some(b), sp)
            } else {
                self.eat(&TokenKind::Semi);
                (None, rparen_span)
            };
            methods.push(TraitMethodSig {
                name: mname,
                type_params: m_tps,
                type_param_bounds: m_bounds,
                params,
                ret_ty,
                effects,
                default_body,
                span: mstart.merge(end_sp),
            });
        }
        let end = self.expect(&TokenKind::RBrace, "`}`")?.span;
        Ok(TraitDecl {
            name,
            type_params,
            methods,
            package_origin: None,
            allowed_caps: None,
            span: start.merge(end),
        })
    }

    fn parse_impl(&mut self) -> Result<ImplDecl, ()> {
        let start = self.bump().span;
        let (type_params, type_param_bounds) = self.parse_type_params_with_bounds()?;
        let (first_name, _) = self.expect_ident("impl target or trait name")?;
        let (trait_name, target_name) = if self.eat(&TokenKind::For) {
            let (tgt, _) = self.expect_ident("impl target type")?;
            (Some(first_name), tgt)
        } else {
            (None, first_name)
        };
        // Optional `<Type, ...>` after target name: `impl<T> Box<T>`, `impl Score for Box<i64>`, `impl<T> Measurable for Vec<T>`
        let mut target_type_args = Vec::new();
        if self.eat(&TokenKind::Lt) {
            while !self.at(&TokenKind::Gt) && !self.at(&TokenKind::Eof) {
                target_type_args.push(self.parse_type()?);
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&TokenKind::Gt, "`>`")?;
        }
        let self_ty = match (target_name.as_str(), target_type_args.as_slice()) {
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
                name: target_name.clone(),
                type_args: target_type_args.clone(),
            },
        };
        self.expect(&TokenKind::LBrace, "`{`")?;
        let mut methods = Vec::new();
        while !self.at(&TokenKind::RBrace) && !self.at(&TokenKind::Eof) {
            let mut specialize = false;
            let mut is_test = false;
            let mut is_bench = false;
            while self.eat(&TokenKind::At) {
                if let Ok((attr, _)) = self.expect_ident("attribute") {
                    if attr == "specialize" {
                        specialize = true;
                    } else if attr == "test" {
                        is_test = true;
                    } else if attr == "bench" {
                        is_bench = true;
                    }
                }
            }
            let is_pub = self.eat(&TokenKind::Pub);
            if self.at(&TokenKind::Fn) {
                let mut m = self.parse_fn(specialize, is_test, is_bench, Some(&self_ty))?;
                m.is_pub = is_pub;
                methods.push(m);
            } else {
                let tok = self.bump();
                self.errors.push(Diagnostic::error(
                    "E0102",
                    format!("expected `fn` inside `impl {}`, found `{:?}`", target_name, tok.kind),
                    tok.span,
                ));
            }
        }
        let end = self.expect(&TokenKind::RBrace, "`}`")?.span;
        Ok(ImplDecl {
            trait_name,
            target_name,
            target_type_args,
            type_params,
            type_param_bounds,
            methods,
            span: start.merge(end),
        })
    }

    fn parse_fn(&mut self, specialize: bool, is_test: bool, is_bench: bool, self_ty: Option<&TypeExpr>) -> Result<FnDecl, ()> {
        let start = self.bump().span;
        let (name, _) = self.expect_ident("function name")?;
        let (type_params, type_param_bounds) = self.parse_type_params_with_bounds()?;
        self.expect(&TokenKind::LParen, "`(`")?;
        let mut params = Vec::new();
        while !self.at(&TokenKind::RParen) && !self.at(&TokenKind::Eof) {
            let pspan = self.peek().span;
            let mode = if self.eat(&TokenKind::Mut) {
                ParamMode::Mut
            } else if self.eat(&TokenKind::Take) {
                ParamMode::Take
            } else if self.eat(&TokenKind::Ref) {
                ParamMode::Ref
            } else {
                ParamMode::Read
            };
            let (pname, _) = self.expect_ident("parameter name")?;
            let mut split_fields = Vec::new();
            // Optional split-borrow projection `p.{x, y}`
            if self.at(&TokenKind::Dot) && matches!(self.peek_at(1).kind, TokenKind::LBrace) {
                self.bump();
                self.bump();
                while !self.at(&TokenKind::RBrace) && !self.at(&TokenKind::Eof) {
                    let (sf, _) = self.expect_ident("split field")?;
                    split_fields.push(sf);
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                self.expect(&TokenKind::RBrace, "`}`")?;
            }
            let ty = if pname == "self" && !self.at(&TokenKind::Colon) {
                if let Some(st) = self_ty {
                    st.clone()
                } else {
                    self.expect(&TokenKind::Colon, "`:`")?;
                    self.parse_type()?
                }
            } else {
                self.expect(&TokenKind::Colon, "`:`")?;
                self.parse_type()?
            };
            params.push(Param {
                name: pname,
                mode,
                ty,
                split_fields,
                span: pspan,
            });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RParen, "`)`")?;

        let ret_ty = if self.eat(&TokenKind::Arrow) {
            self.parse_type()?
        } else {
            TypeExpr::Void
        };

        let mut provenance_of = Vec::new();
        if self.eat(&TokenKind::Of) {
            self.expect(&TokenKind::LParen, "`(`")?;
            while !self.at(&TokenKind::RParen) && !self.at(&TokenKind::Eof) {
                let (origin, _) = self.expect_ident("provenance origin")?;
                provenance_of.push(origin);
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&TokenKind::RParen, "`)`")?;
        }

        let pre_with_end = self.tokens[self.pos.saturating_sub(1)].span.end;
        let mut effects = Vec::new();
        let effect_insert_pos = if self.eat(&TokenKind::With) {
            loop {
                let (eff, _) = self.expect_ident("capability/effect")?;
                let mut full = eff;
                while self.eat(&TokenKind::Dot) {
                    let (sub, _) = self.expect_ident("effect member")?;
                    full.push('.');
                    full.push_str(&sub);
                }
                effects.push(full);
                if !self.eat(&TokenKind::Comma) && !self.eat(&TokenKind::Plus) {
                    break;
                }
            }
            Some(self.tokens[self.pos.saturating_sub(1)].span.end)
        } else {
            Some(pre_with_end)
        };

        let mut requires = Vec::new();
        let mut ensures = Vec::new();
        loop {
            if self.eat(&TokenKind::Requires) {
                requires.push(self.parse_expr_no_struct()?);
            } else if self.eat(&TokenKind::Ensures) {
                ensures.push(self.parse_expr_no_struct()?);
            } else {
                break;
            }
        }

        let body = self.parse_block()?;
        let span = start.merge(body.span);
        Ok(FnDecl {
            name,
            is_pub: false,
            type_params,
            type_param_bounds,
            params,
            ret_ty,
            provenance_of,
            effects,
            requires,
            ensures,
            specialize,
            is_test,
            is_bench,
            package_origin: None,
            allowed_caps: None,
            effect_insert_pos,
            body,
            span,
        })
    }

    fn parse_type(&mut self) -> Result<TypeExpr, ()> {
        if self.eat(&TokenKind::Ref) {
            let is_mut = self.eat(&TokenKind::Mut);
            let inner = self.parse_type()?;
            return Ok(TypeExpr::Ref {
                inner: Box::new(inner),
                is_mut,
            });
        }
        if self.eat(&TokenKind::LBracket) {
            let inner = self.parse_type()?;
            self.expect(&TokenKind::RBracket, "`]`")?;
            return Ok(TypeExpr::Slice(Box::new(inner)));
        }
        if self.eat(&TokenKind::Fn) {
            self.expect(&TokenKind::LParen, "`(`")?;
            let mut params = Vec::new();
            while !self.at(&TokenKind::RParen) && !self.at(&TokenKind::Eof) {
                params.push(self.parse_type()?);
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&TokenKind::RParen, "`)`")?;
            let ret = if self.eat(&TokenKind::Arrow) {
                self.parse_type()?
            } else {
                TypeExpr::Void
            };
            return Ok(TypeExpr::Fn {
                params,
                ret: Box::new(ret),
            });
        }
        let (mut name, _) = self.expect_ident("type")?;
        if self.eat(&TokenKind::Dot) {
            let (sub, _) = self.expect_ident("qualified type name")?;
            name = sub;
        }
        match name.as_str() {
            "i64" => Ok(TypeExpr::I64),
            "i32" => Ok(TypeExpr::I32),
            "u64" => Ok(TypeExpr::U64),
            "u32" => Ok(TypeExpr::U32),
            "u8" => Ok(TypeExpr::U8),
            "f64" => Ok(TypeExpr::F64),
            "f32" => Ok(TypeExpr::F32),
            "f16" => Ok(TypeExpr::F16),
            "bool" => Ok(TypeExpr::Bool),
            "str" => Ok(TypeExpr::Str),
            "void" => Ok(TypeExpr::Void),
            "Vec" => {
                if self.eat(&TokenKind::Lt) {
                    let inner = self.parse_type()?;
                    self.expect(&TokenKind::Gt, "`>`")?;
                    Ok(TypeExpr::Vec(Box::new(inner)))
                } else {
                    Ok(TypeExpr::Vec(Box::new(TypeExpr::I64)))
                }
            }
            "Slice" => {
                if self.eat(&TokenKind::Lt) {
                    let inner = self.parse_type()?;
                    self.expect(&TokenKind::Gt, "`>`")?;
                    Ok(TypeExpr::Slice(Box::new(inner)))
                } else {
                    Ok(TypeExpr::Slice(Box::new(TypeExpr::I64)))
                }
            }
            "Map" => {
                if self.eat(&TokenKind::Lt) {
                    let kt = self.parse_type()?;
                    self.expect(&TokenKind::Comma, "`,`")?;
                    let vt = self.parse_type()?;
                    self.expect(&TokenKind::Gt, "`>`")?;
                    Ok(TypeExpr::Map(Box::new(kt), Box::new(vt)))
                } else {
                    Ok(TypeExpr::Map(Box::new(TypeExpr::I64), Box::new(TypeExpr::I64)))
                }
            }
            _ => {
                let mut type_args = Vec::new();
                if self.eat(&TokenKind::Lt) {
                    while !self.at(&TokenKind::Gt) && !self.at(&TokenKind::Eof) {
                        type_args.push(self.parse_type()?);
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                    self.expect(&TokenKind::Gt, "`>`")?;
                }
                Ok(TypeExpr::Named { name, type_args })
            }
        }
    }

    fn parse_block(&mut self) -> Result<Block, ()> {
        let start = self.expect(&TokenKind::LBrace, "`{`")?.span;
        let mut stmts = Vec::new();
        let mut tail_expr = None;

        while !self.at(&TokenKind::RBrace) && !self.at(&TokenKind::Eof) {
            match &self.peek().kind {
                TokenKind::Let | TokenKind::Var => {
                    stmts.push(self.parse_let()?);
                }
                TokenKind::Shared => {
                    stmts.push(self.parse_shared_tile()?);
                }
                TokenKind::While => {
                    stmts.push(self.parse_while()?);
                }
                TokenKind::For => {
                    stmts.push(self.parse_for(ExecSpace::Seq)?);
                }
                TokenKind::Par => {
                    if matches!(self.peek_at(1).kind, TokenKind::For) {
                        self.bump();
                        stmts.push(self.parse_for(ExecSpace::Par)?);
                    } else {
                        let expr = self.parse_expr()?;
                        let had_semi = self.eat(&TokenKind::Semi);
                        if !had_semi && self.at(&TokenKind::RBrace) {
                            tail_expr = Some(Box::new(expr));
                            break;
                        }
                        stmts.push(Stmt::Expr(expr));
                    }
                }
                TokenKind::Gpu => {
                    if matches!(self.peek_at(1).kind, TokenKind::For) {
                        self.bump();
                        stmts.push(self.parse_for(ExecSpace::Gpu)?);
                    } else {
                        let expr = self.parse_expr()?;
                        let had_semi = self.eat(&TokenKind::Semi);
                        if !had_semi && self.at(&TokenKind::RBrace) {
                            tail_expr = Some(Box::new(expr));
                            break;
                        }
                        stmts.push(Stmt::Expr(expr));
                    }
                }
                TokenKind::Return => {
                    let rspan = self.bump().span;
                    let value = if self.at(&TokenKind::RBrace) || self.at(&TokenKind::Semi) {
                        None
                    } else {
                        Some(self.parse_expr()?)
                    };
                    self.eat(&TokenKind::Semi);
                    stmts.push(Stmt::Return { value, span: rspan });
                }
                TokenKind::Become => {
                    let bspan = self.bump().span;
                    let (callee, _) = self.expect_ident("tail-call callee")?;
                    let type_args = self.try_parse_call_type_args()?;
                    let args = self.parse_call_args()?;
                    self.eat(&TokenKind::Semi);
                    stmts.push(Stmt::Become {
                        callee,
                        type_args,
                        args,
                        span: bspan,
                    });
                }
                TokenKind::Assert => {
                    let aspan = self.bump().span;
                    let cond = self.parse_expr()?;
                    self.eat(&TokenKind::Semi);
                    stmts.push(Stmt::Assert { cond, span: aspan });
                }
                TokenKind::Break => {
                    let sp = self.bump().span;
                    self.eat(&TokenKind::Semi);
                    stmts.push(Stmt::Break(sp));
                }
                TokenKind::Continue => {
                    let sp = self.bump().span;
                    self.eat(&TokenKind::Semi);
                    stmts.push(Stmt::Continue(sp));
                }
                TokenKind::If => {
                    let stmt_or_expr = self.parse_if_stmt_or_tail()?;
                    match stmt_or_expr {
                        IfParsed::Stmt(s) => stmts.push(s),
                        IfParsed::TailExpr(e) => {
                            tail_expr = Some(Box::new(e));
                            break;
                        }
                    }
                }
                _ => {
                    let expr = self.parse_expr()?;
                    if let Some(op) = self.try_eat_assign_op() {
                        let val = self.parse_expr()?;
                        let sp = expr.span.merge(val.span);
                        self.eat(&TokenKind::Semi);
                        match expr_to_lvalue(expr) {
                            Ok(target) => stmts.push(Stmt::Assign {
                                target,
                                op,
                                value: val,
                                span: sp,
                            }),
                            Err(span) => {
                                self.errors.push(Diagnostic::error(
                                    "E0105",
                                    "invalid assignment target",
                                    span,
                                ));
                            }
                        }
                    } else {
                        let had_semi = self.eat(&TokenKind::Semi);
                        if !had_semi && self.at(&TokenKind::RBrace) {
                            tail_expr = Some(Box::new(expr));
                            break;
                        }
                        stmts.push(Stmt::Expr(expr));
                    }
                }
            }
        }

        let end = self.expect(&TokenKind::RBrace, "`}`")?.span;
        Ok(Block {
            stmts,
            tail_expr,
            span: start.merge(end),
        })
    }

    fn try_eat_assign_op(&mut self) -> Option<AssignOp> {
        let op = match self.peek().kind {
            TokenKind::Eq => AssignOp::Assign,
            TokenKind::PlusEq => AssignOp::AddAssign,
            TokenKind::MinusEq => AssignOp::SubAssign,
            TokenKind::StarEq => AssignOp::MulAssign,
            TokenKind::SlashEq => AssignOp::DivAssign,
            _ => return None,
        };
        self.bump();
        Some(op)
    }

    fn parse_let(&mut self) -> Result<Stmt, ()> {
        let tok = self.bump();
        let mutable = tok.kind == TokenKind::Var;
        let (name, _) = self.expect_ident("variable name")?;
        let ty = if self.eat(&TokenKind::Colon) {
            Some(self.parse_type()?)
        } else {
            None
        };
        self.expect(&TokenKind::Eq, "`=`")?;
        let value = self.parse_expr()?;
        let span = tok.span.merge(value.span);
        self.eat(&TokenKind::Semi);
        Ok(Stmt::Let {
            name,
            mutable,
            ty,
            value,
            span,
        })
    }

    fn parse_shared_tile(&mut self) -> Result<Stmt, ()> {
        let start = self.bump().span;
        let (name, _) = self.expect_ident("shared tile name")?;
        self.expect(&TokenKind::Colon, "`:`")?;
        self.expect(&TokenKind::LBracket, "`[`")?;
        let elem_ty = self.parse_type()?;
        self.expect(&TokenKind::Semi, "`;`")?;
        let rows_tok = self.bump();
        let rows = match rows_tok.kind {
            TokenKind::Int(v) if v > 0 => v as usize,
            _ => {
                self.errors.push(Diagnostic::error(
                    "E0108",
                    "expected positive integer dimension for shared tile",
                    rows_tok.span,
                ));
                return Err(());
            }
        };
        let cols = if self.eat(&TokenKind::Comma) {
            let ct = self.bump();
            match ct.kind {
                TokenKind::Int(v) if v > 0 => Some(v as usize),
                _ => {
                    self.errors.push(Diagnostic::error(
                        "E0108",
                        "expected positive integer second dimension for shared tile",
                        ct.span,
                    ));
                    return Err(());
                }
            }
        } else {
            None
        };
        let end = self.expect(&TokenKind::RBracket, "`]`")?.span;
        self.eat(&TokenKind::Semi);
        Ok(Stmt::SharedTile {
            name,
            elem_ty,
            rows,
            cols,
            span: start.merge(end),
        })
    }

    fn parse_while(&mut self) -> Result<Stmt, ()> {
        let start = self.bump().span;
        let cond = self.parse_expr_no_struct()?;
        let body = self.parse_block()?;
        self.eat(&TokenKind::Semi);
        let span = start.merge(body.span);
        Ok(Stmt::While { cond, body, span })
    }

    fn parse_for(&mut self, exec: ExecSpace) -> Result<Stmt, ()> {
        let start_span = self.bump().span;
        // Tuple loop header: either 2D GPU grid `gpu for (r, c) in r0..r1, c0..c1 { ... }`
        // or key-value iteration `for (k, v) in map { ... }`.
        if self.eat(&TokenKind::LParen) {
            let (first_var, _) = self.expect_ident("loop variable")?;
            self.expect(&TokenKind::Comma, "`,`")?;
            let (second_var, _) = self.expect_ident("second loop variable")?;
            self.expect(&TokenKind::RParen, "`)`")?;
            self.expect(&TokenKind::In, "`in`")?;
            let first_expr = self.parse_expr_no_struct()?;
            if matches!(exec, ExecSpace::Gpu) || self.at(&TokenKind::DotDot) || matches!(first_expr.kind, ExprKind::Range { .. }) {
                let (r_start, r_end) = match first_expr.kind {
                    ExprKind::Range { start: s, end: e, .. } => (*s, *e),
                    _ => {
                        self.expect(&TokenKind::DotDot, "`..`")?;
                        let r_end = self.parse_expr_no_struct()?;
                        (first_expr, r_end)
                    }
                };
                self.expect(&TokenKind::Comma, "`,`")?;
                let c_expr = self.parse_expr_no_struct()?;
                let (c_start, c_end) = match c_expr.kind {
                    ExprKind::Range { start: s, end: e, .. } => (*s, *e),
                    _ => {
                        self.expect(&TokenKind::DotDot, "`..`")?;
                        let c_end = self.parse_expr_no_struct()?;
                        (c_expr, c_end)
                    }
                };
                let body = self.parse_block()?;
                self.eat(&TokenKind::Semi);
                let span = start_span.merge(body.span);
                return Ok(Stmt::GpuFor2D {
                    row_var: first_var,
                    col_var: second_var,
                    r_start,
                    r_end,
                    c_start,
                    c_end,
                    body,
                    span,
                });
            }
            if !matches!(exec, ExecSpace::Seq) {
                self.errors.push(Diagnostic::error(
                    "E0102",
                    "`par`/`gpu` modifiers are not supported on `for (k, v) in map` loops",
                    start_span,
                ));
            }
            let body = self.parse_block()?;
            self.eat(&TokenKind::Semi);
            let span = start_span.merge(body.span);
            return Ok(Stmt::ForEachKV {
                key_var: first_var,
                val_var: second_var,
                iter: first_expr,
                body,
                span,
            });
        }
        let (var, _) = self.expect_ident("loop variable")?;
        self.expect(&TokenKind::In, "`in`")?;
        let start_expr = self.parse_expr_no_struct()?;
        let (start, end, inclusive) = match start_expr.kind {
            ExprKind::Range { start: s, end: e, inclusive } => (*s, *e, inclusive),
            _ => {
                let inclusive = if self.eat(&TokenKind::DotDotEq) {
                    true
                } else if self.eat(&TokenKind::DotDot) {
                    false
                } else {
                    let body = self.parse_block()?;
                    self.eat(&TokenKind::Semi);
                    let span = start_span.merge(body.span);
                    return Ok(Stmt::ForEach {
                        var,
                        iter: start_expr,
                        exec,
                        body,
                        span,
                    });
                };
                let end = self.parse_expr_no_struct()?;
                (start_expr, end, inclusive)
            }
        };
        let body = self.parse_block()?;
        self.eat(&TokenKind::Semi);
        let span = start_span.merge(body.span);
        Ok(Stmt::ForRange {
            var,
            start,
            end,
            inclusive,
            exec,
            body,
            span,
        })
    }

    fn parse_if_stmt_or_tail(&mut self) -> Result<IfParsed, ()> {
        let start = self.bump().span;
        let cond = self.parse_expr_no_struct()?;
        let then_block = self.parse_block()?;
        let else_block = if self.eat(&TokenKind::Else) {
            if self.at(&TokenKind::If) {
                match self.parse_if_stmt_or_tail()? {
                    IfParsed::Stmt(s) => {
                        let sp = match &s {
                            Stmt::If { span, .. } => *span,
                            _ => start,
                        };
                        Some(Block {
                            stmts: vec![s],
                            tail_expr: None,
                            span: sp,
                        })
                    }
                    IfParsed::TailExpr(e) => {
                        let sp = e.span;
                        Some(Block {
                            stmts: Vec::new(),
                            tail_expr: Some(Box::new(e)),
                            span: sp,
                        })
                    }
                }
            } else {
                Some(self.parse_block()?)
            }
        } else {
            None
        };

        let had_semi = self.eat(&TokenKind::Semi);
        let end_span = else_block.as_ref().map(|b| b.span).unwrap_or(then_block.span);
        let span = start.merge(end_span);

        if !had_semi
            && self.at(&TokenKind::RBrace)
            && then_block.tail_expr.is_some()
            && else_block.as_ref().is_some_and(|b| b.tail_expr.is_some())
        {
            Ok(IfParsed::TailExpr(Expr {
                kind: ExprKind::IfExpr {
                    cond: Box::new(cond),
                    then_block,
                    else_block: else_block.unwrap(),
                },
                span,
            }))
        } else {
            Ok(IfParsed::Stmt(Stmt::If {
                cond,
                then_block,
                else_block,
                span,
            }))
        }
    }

    fn parse_expr(&mut self) -> Result<Expr, ()> {
        self.parse_prec(0, true)
    }

    fn parse_expr_no_struct(&mut self) -> Result<Expr, ()> {
        self.parse_prec(0, false)
    }

    fn parse_prec(&mut self, min_prec: u8, allow_struct: bool) -> Result<Expr, ()> {
        let mut lhs = self.parse_unary(allow_struct)?;

        loop {
            if self.eat(&TokenKind::As) {
                let ty = self.parse_type()?;
                let sp = lhs.span.merge(self.peek().span);
                lhs = Expr {
                    kind: ExprKind::Cast {
                        expr: Box::new(lhs),
                        ty,
                    },
                    span: sp,
                };
                continue;
            }

            let Some((op, prec)) = token_binop(&self.peek().kind) else {
                break;
            };
            if prec < min_prec {
                break;
            }
            self.bump();
            let rhs = self.parse_prec(prec + 1, allow_struct)?;
            let span = lhs.span.merge(rhs.span);
            lhs = Expr {
                kind: ExprKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            };
        }

        if min_prec == 0 && (self.at(&TokenKind::DotDot) || self.at(&TokenKind::DotDotEq)) {
            let inclusive = matches!(self.peek().kind, TokenKind::DotDotEq);
            self.bump();
            let rhs = self.parse_prec(1, allow_struct)?;
            let span = lhs.span.merge(rhs.span);
            lhs = Expr {
                kind: ExprKind::Range {
                    start: Box::new(lhs),
                    end: Box::new(rhs),
                    inclusive,
                },
                span,
            };
        }

        Ok(lhs)
    }

    fn parse_unary(&mut self, allow_struct: bool) -> Result<Expr, ()> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Minus => {
                self.bump();
                let operand = self.parse_unary(allow_struct)?;
                let span = tok.span.merge(operand.span);
                Ok(Expr {
                    kind: ExprKind::Unary {
                        op: UnaryOp::Neg,
                        operand: Box::new(operand),
                    },
                    span,
                })
            }
            TokenKind::Bang => {
                self.bump();
                let operand = self.parse_unary(allow_struct)?;
                let span = tok.span.merge(operand.span);
                Ok(Expr {
                    kind: ExprKind::Unary {
                        op: UnaryOp::Not,
                        operand: Box::new(operand),
                    },
                    span,
                })
            }
            TokenKind::Tilde => {
                self.bump();
                let operand = self.parse_unary(allow_struct)?;
                let span = tok.span.merge(operand.span);
                Ok(Expr {
                    kind: ExprKind::Unary {
                        op: UnaryOp::BitNot,
                        operand: Box::new(operand),
                    },
                    span,
                })
            }
            _ => self.parse_postfix(allow_struct),
        }
    }

    fn parse_postfix(&mut self, allow_struct: bool) -> Result<Expr, ()> {
        let mut expr = self.parse_primary(allow_struct)?;
        loop {
            if self.eat(&TokenKind::Dot) {
                let (name, nspan) = if self.at(&TokenKind::Take) {
                    let sp = self.bump().span;
                    ("take".to_string(), sp)
                } else {
                    self.expect_ident("field or method name")?
                };
                let had_turbo = self.at(&TokenKind::ColonColon) && matches!(self.peek_at(1).kind, TokenKind::Lt);
                if had_turbo {
                    self.bump();
                }
                let m_targs = self.try_parse_call_type_args()?;
                if self.at(&TokenKind::LParen) {
                    let args = self.parse_call_args()?;
                    let span = expr.span.merge(nspan);
                    // Handle `Type.static_method(...)` or `mod.generic_fn<T>(...)`
                    if let ExprKind::Var(ref tname) = expr.kind {
                        if !m_targs.is_empty() || tname.chars().next().is_some_and(|c| c.is_ascii_uppercase()) {
                            expr = Expr {
                                kind: ExprKind::StaticCall {
                                    type_name: tname.clone(),
                                    type_args: m_targs,
                                    method: name,
                                    args,
                                },
                                span,
                            };
                            continue;
                        }
                    }
                    expr = Expr {
                        kind: ExprKind::MethodCall {
                            receiver: Box::new(expr),
                            method: name,
                            args,
                        },
                        span,
                    };
                } else {
                    let span = expr.span.merge(nspan);
                    expr = Expr {
                        kind: ExprKind::Field {
                            base: Box::new(expr),
                            field: name,
                        },
                        span,
                    };
                }
            } else if self.same_line() && self.eat(&TokenKind::LBracket) {
                let first = self.parse_expr()?;
                if let ExprKind::Range { start: s, end: e, inclusive } = first.kind {
                    let end = self.expect(&TokenKind::RBracket, "`]`")?.span;
                    let span = expr.span.merge(end);
                    let slice_end = if inclusive {
                        Box::new(Expr {
                            kind: ExprKind::Binary {
                                op: BinOp::Add,
                                lhs: e,
                                rhs: Box::new(Expr {
                                    kind: ExprKind::IntLit(1),
                                    span,
                                }),
                            },
                            span,
                        })
                    } else {
                        e
                    };
                    expr = Expr {
                        kind: ExprKind::Slice {
                            base: Box::new(expr),
                            start: s,
                            end: slice_end,
                        },
                        span,
                    };
                } else if self.eat(&TokenKind::DotDot) {
                    let slice_end = self.parse_expr()?;
                    let end = self.expect(&TokenKind::RBracket, "`]`")?.span;
                    let span = expr.span.merge(end);
                    expr = Expr {
                        kind: ExprKind::Slice {
                            base: Box::new(expr),
                            start: Box::new(first),
                            end: Box::new(slice_end),
                        },
                        span,
                    };
                } else if self.eat(&TokenKind::Comma) {
                    let col = self.parse_expr()?;
                    let end = self.expect(&TokenKind::RBracket, "`]`")?.span;
                    let span = expr.span.merge(end);
                    expr = Expr {
                        kind: ExprKind::Index2D {
                            base: Box::new(expr),
                            row: Box::new(first),
                            col: Box::new(col),
                        },
                        span,
                    };
                } else {
                    let end = self.expect(&TokenKind::RBracket, "`]`")?.span;
                    let span = expr.span.merge(end);
                    expr = Expr {
                        kind: ExprKind::Index {
                            base: Box::new(expr),
                            index: Box::new(first),
                        },
                        span,
                    };
                }
            } else if self.at(&TokenKind::Question) {
                let qsp = self.bump().span;
                let span = expr.span.merge(qsp);
                expr = Expr {
                    kind: ExprKind::Try(Box::new(expr)),
                    span,
                };
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn parse_primary(&mut self, allow_struct: bool) -> Result<Expr, ()> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Int(v) => {
                self.bump();
                Ok(Expr { kind: ExprKind::IntLit(v), span: tok.span })
            }
            TokenKind::Float(v) => {
                self.bump();
                Ok(Expr { kind: ExprKind::FloatLit(v), span: tok.span })
            }
            TokenKind::True => {
                self.bump();
                Ok(Expr { kind: ExprKind::BoolLit(true), span: tok.span })
            }
            TokenKind::False => {
                self.bump();
                Ok(Expr { kind: ExprKind::BoolLit(false), span: tok.span })
            }
            TokenKind::Str(s) => {
                self.bump();
                Ok(Expr { kind: ExprKind::StrLit(s), span: tok.span })
            }
            TokenKind::FStr(raw) => {
                self.bump();
                let parts = self.parse_fstr_parts(&raw, tok.span)?;
                Ok(Expr { kind: ExprKind::StrInterp { parts }, span: tok.span })
            }
            TokenKind::Match => self.parse_match(),
            TokenKind::Perform => self.parse_perform_expr(),
            TokenKind::Handle => self.parse_handle_expr(),
            TokenKind::Pipe | TokenKind::PipePipe => self.parse_closure(),
            TokenKind::LParen => {
                self.bump();
                let inner = self.parse_expr()?;
                self.expect(&TokenKind::RParen, "`)`")?;
                Ok(inner)
            }
            TokenKind::If => {
                let start = self.bump().span;
                let cond = self.parse_expr_no_struct()?;
                let then_block = self.parse_block()?;
                self.expect(&TokenKind::Else, "`else`")?;
                let else_block = if self.at(&TokenKind::If) {
                    let e = self.parse_primary(allow_struct)?;
                    let sp = e.span;
                    Block {
                        stmts: Vec::new(),
                        tail_expr: Some(Box::new(e)),
                        span: sp,
                    }
                } else {
                    self.parse_block()?
                };
                let span = start.merge(else_block.span);
                Ok(Expr {
                    kind: ExprKind::IfExpr {
                        cond: Box::new(cond),
                        then_block,
                        else_block,
                    },
                    span,
                })
            }
            TokenKind::Par | TokenKind::Gpu => {
                let exec = if tok.kind == TokenKind::Gpu {
                    ExecSpace::Gpu
                } else {
                    ExecSpace::Par
                };
                let start = self.bump().span;
                self.expect(&TokenKind::Reduce, "`reduce`")?;
                self.expect(&TokenKind::LParen, "`(`")?;
                let op = match self.peek().kind.clone() {
                    TokenKind::Plus => {
                        self.bump();
                        ReduceOp::Add
                    }
                    TokenKind::Star => {
                        self.bump();
                        ReduceOp::Mul
                    }
                    TokenKind::Caret => {
                        self.bump();
                        ReduceOp::BitXor
                    }
                    TokenKind::Ident(s) if s == "min" => {
                        self.bump();
                        ReduceOp::Min
                    }
                    TokenKind::Ident(s) if s == "max" => {
                        self.bump();
                        ReduceOp::Max
                    }
                    _ => {
                        self.errors.push(Diagnostic::error(
                            "E0106",
                            "expected reduction operator (`+`, `*`, `^`, `min`, `max`)",
                            self.peek().span,
                        ));
                        return Err(());
                    }
                };
                self.expect(&TokenKind::Comma, "`,`")?;
                let init = self.parse_expr()?;
                self.expect(&TokenKind::RParen, "`)`")?;
                let (var, _) = self.expect_ident("reduce variable")?;
                self.expect(&TokenKind::In, "`in`")?;
                let r_expr = self.parse_expr_no_struct()?;
                let (rstart, rend) = match r_expr.kind {
                    ExprKind::Range { start: s, end: e, inclusive: false } => (*s, *e),
                    ExprKind::Range { start: s, end: e, inclusive: true } => {
                        let sp = r_expr.span;
                        (
                            *s,
                            Expr {
                                kind: ExprKind::Binary {
                                    op: BinOp::Add,
                                    lhs: e,
                                    rhs: Box::new(Expr {
                                        kind: ExprKind::IntLit(1),
                                        span: sp,
                                    }),
                                },
                                span: sp,
                            },
                        )
                    }
                    _ => {
                        self.expect(&TokenKind::DotDot, "`..`")?;
                        let rend = self.parse_expr_no_struct()?;
                        (r_expr, rend)
                    }
                };
                let body = self.parse_block()?;
                let span = start.merge(body.span);
                Ok(Expr {
                    kind: ExprKind::ParReduce {
                        op,
                        init: Box::new(init),
                        var,
                        start: Box::new(rstart),
                        end: Box::new(rend),
                        exec,
                        body,
                    },
                    span,
                })
            }
            TokenKind::Ident(name) => {
                self.bump();
                if self.at(&TokenKind::ColonColon) && matches!(self.peek_at(1).kind, TokenKind::Lt) {
                    self.bump();
                }
                let type_args = self.try_parse_call_type_args()?;

                // Static call or Enum variant constructor:
                // `Vec<i64>::with_capacity(n)`, `Shape::Circle(2.0)`, `Shape::Point`, `Option<i64>::None`
                if self.eat(&TokenKind::ColonColon) {
                    let (method, mspan) = self.expect_ident("static method or variant")?;
                    let args = if self.same_line() && self.at(&TokenKind::LParen) {
                        self.parse_call_args()?
                    } else {
                        Vec::new()
                    };
                    return Ok(Expr {
                        kind: ExprKind::StaticCall {
                            type_name: name,
                            type_args,
                            method,
                            args,
                        },
                        span: tok.span.merge(mspan),
                    });
                }

                // Generic static dot call: `Vec<f64>.with_capacity(n)`
                if !type_args.is_empty() && self.eat(&TokenKind::Dot) {
                    let (method, mspan) = self.expect_ident("static method")?;
                    let args = self.parse_call_args()?;
                    return Ok(Expr {
                        kind: ExprKind::StaticCall {
                            type_name: name,
                            type_args,
                            method,
                            args,
                        },
                        span: tok.span.merge(mspan),
                    });
                }

                // Struct literal: `Pair<i64, f64> { first: 1, second: 2.0 }`
                if allow_struct
                    && self.at(&TokenKind::LBrace)
                    && name.chars().next().is_some_and(|c| c.is_ascii_uppercase())
                {
                    self.bump();
                    let mut fields = Vec::new();
                    while !self.at(&TokenKind::RBrace) && !self.at(&TokenKind::Eof) {
                        let (fname, _) = self.expect_ident("struct literal field")?;
                        self.expect(&TokenKind::Colon, "`:`")?;
                        let fval = self.parse_expr()?;
                        fields.push((fname, fval));
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                    let end = self.expect(&TokenKind::RBrace, "`}`")?.span;
                    return Ok(Expr {
                        kind: ExprKind::StructLit {
                            name,
                            type_args,
                            fields,
                        },
                        span: tok.span.merge(end),
                    });
                }

                // Function call (only when `(` is on the same line, preventing semicolon-free next-line `(expr)` misparse!)
                if self.same_line() && self.at(&TokenKind::LParen) {
                    let args = self.parse_call_args()?;
                    let end = self.tokens[self.pos.saturating_sub(1)].span;
                    return Ok(Expr {
                        kind: ExprKind::Call {
                            callee: name,
                            type_args,
                            args,
                        },
                        span: tok.span.merge(end),
                    });
                }

                Ok(Expr {
                    kind: ExprKind::Var(name),
                    span: tok.span,
                })
            }
            _ => {
                self.errors.push(Diagnostic::error(
                    "E0107",
                    format!("expected expression, found `{:?}`", tok.kind),
                    tok.span,
                ));
                self.bump();
                Err(())
            }
        }
    }

    /// Speculatively parse `<Type, ...>` when followed by `(`, `{`, `::`, or `.`.
    fn try_parse_call_type_args(&mut self) -> Result<Vec<TypeExpr>, ()> {
        if !self.at(&TokenKind::Lt) {
            return Ok(Vec::new());
        }
        let saved_pos = self.pos;
        let saved_err_len = self.errors.len();
        self.bump(); // consume `<`
        let mut args = Vec::new();
        let mut ok = true;
        while !self.at(&TokenKind::Gt) && !self.at(&TokenKind::Eof) {
            match self.parse_type() {
                Ok(t) => args.push(t),
                Err(()) => {
                    ok = false;
                    break;
                }
            }
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        if ok && self.eat(&TokenKind::Gt) {
            if matches!(
                self.peek().kind,
                TokenKind::LParen | TokenKind::LBrace | TokenKind::ColonColon | TokenKind::Dot
            ) {
                return Ok(args);
            }
        }
        // Backtrack: `<` was a comparison operator!
        self.pos = saved_pos;
        self.errors.truncate(saved_err_len);
        Ok(Vec::new())
    }

    fn parse_call_args(&mut self) -> Result<Vec<CallArg>, ()> {
        self.expect(&TokenKind::LParen, "`(`")?;
        let mut args = Vec::new();
        while !self.at(&TokenKind::RParen) && !self.at(&TokenKind::Eof) {
            let start = self.peek().span;
            let mode = if self.eat(&TokenKind::Mut) {
                ParamMode::Mut
            } else if self.eat(&TokenKind::Take) {
                ParamMode::Take
            } else if self.eat(&TokenKind::Ref) {
                ParamMode::Ref
            } else {
                ParamMode::Read
            };
            let expr = self.parse_expr()?;
            let span = start.merge(expr.span);
            args.push(CallArg { mode, expr, span });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RParen, "`)`")?;
        Ok(args)
    }

    fn parse_fstr_parts(&mut self, raw: &str, span: Span) -> Result<Vec<InterpPart>, ()> {
        let mut parts = Vec::new();
        let mut lit = String::new();
        let bytes = raw.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i] == b'{' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'{' {
                    lit.push('{');
                    i += 2;
                    continue;
                }
                if !lit.is_empty() {
                    parts.push(InterpPart::Lit(std::mem::take(&mut lit)));
                }
                i += 1;
                let expr_start = i;
                let mut depth = 1usize;
                while i < bytes.len() && depth > 0 {
                    if bytes[i] == b'{' {
                        depth += 1;
                    } else if bytes[i] == b'}' {
                        depth -= 1;
                    }
                    if depth > 0 {
                        i += 1;
                    }
                }
                if depth != 0 {
                    self.errors.push(Diagnostic::error(
                        "E0109",
                        "unclosed `{` in interpolated string",
                        span,
                    ));
                    return Err(());
                }
                let expr_src = &raw[expr_start..i];
                i += 1; // skip '}'
                match tokenize(expr_src) {
                    Ok(sub_tokens) => {
                        let mut sub_parser = Parser {
                            tokens: sub_tokens,
                            pos: 0,
                            errors: Vec::new(),
                        };
                        match sub_parser.parse_expr() {
                            Ok(e) if sub_parser.errors.is_empty() => {
                                parts.push(InterpPart::Expr(e));
                            }
                            _ => {
                                self.errors.push(Diagnostic::error(
                                    "E0110",
                                    format!("invalid expression `{}` inside interpolated string", expr_src),
                                    span,
                                ));
                                return Err(());
                            }
                        }
                    }
                    Err(_) => {
                        self.errors.push(Diagnostic::error(
                            "E0110",
                            format!("failed to lex expression `{}` inside interpolated string", expr_src),
                            span,
                        ));
                        return Err(());
                    }
                }
            } else if bytes[i] == b'}' && i + 1 < bytes.len() && bytes[i + 1] == b'}' {
                lit.push('}');
                i += 2;
            } else {
                let ch = raw[i..].chars().next().unwrap();
                lit.push(ch);
                i += ch.len_utf8();
            }
        }
        if !lit.is_empty() || parts.is_empty() {
            parts.push(InterpPart::Lit(lit));
        }
        Ok(parts)
    }

    fn parse_closure(&mut self) -> Result<Expr, ()> {
        let start = self.peek().span;
        let mut params = Vec::new();
        if self.eat(&TokenKind::PipePipe) {
            // Zero-argument closure `|| expr`
        } else {
            self.expect(&TokenKind::Pipe, "`|`")?;
            while !self.at(&TokenKind::Pipe) && !self.at(&TokenKind::Eof) {
                let (pname, pspan) = self.expect_ident("closure parameter")?;
                let ty = if self.eat(&TokenKind::Colon) {
                    Some(self.parse_type()?)
                } else {
                    None
                };
                params.push(ClosureParam {
                    name: pname,
                    ty,
                    span: pspan,
                });
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&TokenKind::Pipe, "`|`")?;
        }
        let ret_ty = if self.eat(&TokenKind::Arrow) {
            Some(self.parse_type()?)
        } else {
            None
        };
        let body = if self.at(&TokenKind::LBrace) {
            self.parse_block()?
        } else {
            let e = self.parse_expr()?;
            let sp = e.span;
            Block {
                stmts: Vec::new(),
                tail_expr: Some(Box::new(e)),
                span: sp,
            }
        };
        let span = start.merge(body.span);
        Ok(Expr {
            kind: ExprKind::Closure {
                params,
                ret_ty,
                body,
            },
            span,
        })
    }

    fn parse_effect_decl(&mut self) -> Result<EffectDecl, ()> {
        let start = self.bump().span;
        let (name, _) = self.expect_ident("effect name")?;
        self.expect(&TokenKind::LBrace, "`{`")?;
        let mut ops = Vec::new();
        while !self.at(&TokenKind::RBrace) && !self.at(&TokenKind::Eof) {
            self.eat(&TokenKind::Pub);
            let op_start = self.expect(&TokenKind::Fn, "`fn` in effect declaration")?.span;
            let (op_name, op_span) = self.expect_ident("effect operation name")?;
            self.expect(&TokenKind::LParen, "`(`")?;
            let mut params = Vec::new();
            while !self.at(&TokenKind::RParen) && !self.at(&TokenKind::Eof) {
                let pspan = self.peek().span;
                let mode = if self.eat(&TokenKind::Mut) {
                    ParamMode::Mut
                } else if self.eat(&TokenKind::Take) {
                    ParamMode::Take
                } else if self.eat(&TokenKind::Ref) {
                    ParamMode::Ref
                } else {
                    ParamMode::Read
                };
                let (pname, _) = self.expect_ident("effect parameter name")?;
                self.expect(&TokenKind::Colon, "`:`")?;
                let ty = self.parse_type()?;
                params.push(Param {
                    name: pname,
                    mode,
                    ty,
                    split_fields: Vec::new(),
                    span: pspan,
                });
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&TokenKind::RParen, "`)`")?;
            let ret_ty = if self.eat(&TokenKind::Arrow) {
                self.parse_type()?
            } else {
                TypeExpr::Void
            };
            self.eat(&TokenKind::Semi);
            self.eat(&TokenKind::Comma);
            ops.push(EffectOpDecl {
                name: op_name,
                params,
                ret_ty,
                span: op_start.merge(op_span),
            });
        }
        let end = self.expect(&TokenKind::RBrace, "`}`")?.span;
        Ok(EffectDecl {
            name,
            is_pub: false,
            ops,
            span: start.merge(end),
        })
    }

    fn parse_perform_expr(&mut self) -> Result<Expr, ()> {
        let start = self.bump().span;
        let (effect_name, _) = self.expect_ident("effect name after `perform`")?;
        if !self.eat(&TokenKind::ColonColon) && !self.eat(&TokenKind::Dot) {
            self.errors.push(Diagnostic::error(
                "E0102",
                "expected `::` or `.` after effect name in `perform Effect::op(...)`",
                self.peek().span,
            ));
            return Err(());
        }
        let (op_name, _) = self.expect_ident("effect operation name")?;
        let args = self.parse_call_args()?;
        let end = self.tokens[self.pos.saturating_sub(1)].span;
        Ok(Expr {
            kind: ExprKind::Perform {
                effect_name,
                op_name,
                args,
            },
            span: start.merge(end),
        })
    }

    fn parse_handle_expr(&mut self) -> Result<Expr, ()> {
        let start = self.bump().span;
        let body = self.parse_block()?;
        if !self.eat(&TokenKind::With) {
            self.errors.push(Diagnostic::error(
                "E0102",
                "expected `with EffectName { ... }` after `handle { ... }`",
                self.peek().span,
            ));
            return Err(());
        }
        let mut handlers: Vec<(String, Vec<EffectHandlerClause>, Span)> = Vec::new();
        loop {
            let (effect_name, _) = self.expect_ident("effect name after `with`")?;
            self.expect(&TokenKind::LBrace, "`{`")?;
            let mut clauses = Vec::new();
            while !self.at(&TokenKind::RBrace) && !self.at(&TokenKind::Eof) {
                let (op_name, cstart) = self.expect_ident("handler operation name")?;
                self.expect(&TokenKind::LParen, "`(`")?;
                let mut params = Vec::new();
                while !self.at(&TokenKind::RParen) && !self.at(&TokenKind::Eof) {
                    let (pn, _) = self.expect_ident("handler parameter name")?;
                    params.push(pn);
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                self.expect(&TokenKind::RParen, "`)`")?;
                self.expect(&TokenKind::FatArrow, "`=>`")?;
                let cbody = if self.at(&TokenKind::LBrace) {
                    self.parse_block()?
                } else {
                    let e = self.parse_expr()?;
                    let sp = e.span;
                    Block {
                        stmts: Vec::new(),
                        tail_expr: Some(Box::new(e)),
                        span: sp,
                    }
                };
                let cend = cbody.span;
                clauses.push(EffectHandlerClause {
                    op_name,
                    params,
                    body: cbody,
                    span: cstart.merge(cend),
                });
                self.eat(&TokenKind::Comma);
                self.eat(&TokenKind::Semi);
            }
            let hend = self.expect(&TokenKind::RBrace, "`}`")?.span;
            handlers.push((effect_name, clauses, hend));
            if !self.eat(&TokenKind::With) {
                break;
            }
        }
        // Nest chained `with Eff1 { ... } with Eff2 { ... }` from inner to outer
        let mut cur_body = body;
        let mut last_expr = None;
        for (effect_name, clauses, hend) in handlers {
            let span = start.merge(hend);
            let h_expr = Expr {
                kind: ExprKind::Handle {
                    body: cur_body,
                    effect_name,
                    clauses,
                },
                span,
            };
            cur_body = Block {
                stmts: Vec::new(),
                tail_expr: Some(Box::new(h_expr.clone())),
                span,
            };
            last_expr = Some(h_expr);
        }
        Ok(last_expr.unwrap())
    }

    fn parse_match(&mut self) -> Result<Expr, ()> {
        let start = self.bump().span;
        let scrutinee = self.parse_expr_no_struct()?;
        self.expect(&TokenKind::LBrace, "`{`")?;
        let mut arms = Vec::new();
        while !self.at(&TokenKind::RBrace) && !self.at(&TokenKind::Eof) {
            let pat = self.parse_pattern()?;
            let pat_span = match &pat {
                Pattern::Variant { span, .. }
                | Pattern::IntLit(_, span)
                | Pattern::BoolLit(_, span)
                | Pattern::Wildcard(span) => *span,
            };
            self.expect(&TokenKind::FatArrow, "`=>`")?;
            let body = if self.at(&TokenKind::LBrace) {
                self.parse_block()?
            } else {
                let e = self.parse_expr()?;
                let sp = e.span;
                Block {
                    stmts: Vec::new(),
                    tail_expr: Some(Box::new(e)),
                    span: sp,
                }
            };
            let arm_span = pat_span.merge(body.span);
            arms.push(MatchArm {
                pattern: pat,
                body,
                span: arm_span,
            });
            self.eat(&TokenKind::Comma);
        }
        let end = self.expect(&TokenKind::RBrace, "`}`")?.span;
        Ok(Expr {
            kind: ExprKind::Match {
                scrutinee: Box::new(scrutinee),
                arms,
            },
            span: start.merge(end),
        })
    }

    fn parse_pattern(&mut self) -> Result<Pattern, ()> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Minus => {
                self.bump();
                let nt = self.bump();
                if let TokenKind::Int(v) = nt.kind {
                    Ok(Pattern::IntLit(-v, tok.span.merge(nt.span)))
                } else {
                    self.errors.push(Diagnostic::error("E0111", "expected integer in match pattern", nt.span));
                    Err(())
                }
            }
            TokenKind::Int(v) => {
                self.bump();
                Ok(Pattern::IntLit(v, tok.span))
            }
            TokenKind::True => {
                self.bump();
                Ok(Pattern::BoolLit(true, tok.span))
            }
            TokenKind::False => {
                self.bump();
                Ok(Pattern::BoolLit(false, tok.span))
            }
            TokenKind::Ident(name) if name == "_" => {
                self.bump();
                Ok(Pattern::Wildcard(tok.span))
            }
            TokenKind::Ident(first) => {
                self.bump();
                let mut end = tok.span;
                // Allow optional generic args like `Option<i64>::Some(x)` in patterns too
                let _ = self.try_parse_call_type_args()?;
                let (enum_name, variant) = if self.eat(&TokenKind::ColonColon) {
                    let (v, vs) = self.expect_ident("enum variant name")?;
                    end = vs;
                    (Some(first), v)
                } else {
                    (None, first)
                };
                let mut bindings = Vec::new();
                if self.eat(&TokenKind::LParen) {
                    while !self.at(&TokenKind::RParen) && !self.at(&TokenKind::Eof) {
                        let (bname, _) = self.expect_ident("pattern binding")?;
                        bindings.push(bname);
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                    end = self.expect(&TokenKind::RParen, "`)`")?.span;
                }
                Ok(Pattern::Variant {
                    enum_name,
                    variant,
                    bindings,
                    span: tok.span.merge(end),
                })
            }
            _ => {
                self.errors.push(Diagnostic::error(
                    "E0111",
                    format!("expected match pattern, found `{:?}`", tok.kind),
                    tok.span,
                ));
                Err(())
            }
        }
    }
}

enum IfParsed {
    Stmt(Stmt),
    TailExpr(Expr),
}

fn expr_to_lvalue(expr: Expr) -> Result<LValue, Span> {
    match expr.kind {
        ExprKind::Var(name) => Ok(LValue::Var(name, expr.span)),
        ExprKind::Field { base, field } => Ok(LValue::Field {
            base: Box::new(expr_to_lvalue(*base)?),
            field,
            span: expr.span,
        }),
        ExprKind::Index { base, index } => Ok(LValue::Index {
            base: Box::new(expr_to_lvalue(*base)?),
            index: *index,
            span: expr.span,
        }),
        ExprKind::Index2D { base, row, col } => Ok(LValue::Index2D {
            base: Box::new(expr_to_lvalue(*base)?),
            row: *row,
            col: *col,
            span: expr.span,
        }),
        _ => Err(expr.span),
    }
}

fn token_binop(kind: &TokenKind) -> Option<(BinOp, u8)> {
    Some(match kind {
        TokenKind::PipePipe => (BinOp::Or, 1),
        TokenKind::AmpAmp => (BinOp::And, 2),
        TokenKind::Pipe => (BinOp::BitOr, 3),
        TokenKind::Caret => (BinOp::BitXor, 4),
        TokenKind::Amp => (BinOp::BitAnd, 5),
        TokenKind::EqEq => (BinOp::Eq, 6),
        TokenKind::BangEq => (BinOp::Ne, 6),
        TokenKind::Lt => (BinOp::Lt, 7),
        TokenKind::Le => (BinOp::Le, 7),
        TokenKind::Gt => (BinOp::Gt, 7),
        TokenKind::Ge => (BinOp::Ge, 7),
        TokenKind::Shl => (BinOp::Shl, 8),
        TokenKind::Shr => (BinOp::Shr, 8),
        TokenKind::Plus => (BinOp::Add, 9),
        TokenKind::Minus => (BinOp::Sub, 9),
        TokenKind::Star => (BinOp::Mul, 10),
        TokenKind::Slash => (BinOp::Div, 10),
        TokenKind::Percent => (BinOp::Rem, 10),
        _ => return None,
    })
}
