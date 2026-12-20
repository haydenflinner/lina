//! Gleam #4 parser extensions:
//! - Block-tail callback / continuation flattening (`with pat <- call();`,
//!   `with pat ← call();`, 0-arg `with <- guard(bad, err);`)
//! - Flat block-tail effect scoping (`with Fs = MemFs::new();`,
//!   `with rng = 7;`), unifying with `with Name = spec { ... }`
//!
//! All forms desugar directly into ordinary `Call` / `Closure` / `Block`
//! AST nodes with zero collision with `use` imports, `with Name = spec { ... }`,
//! or infix `s with { ... }` record updates.
//!
//! r[impl lina.gleam4.with-continuation]

use super::*;

impl<'s> Parser<'s> {
    /// Non-fuel-consuming token peek at `self.next + offset`.
    fn peek_raw(&self, offset: usize) -> TokKind<'s> {
        self.tokens
            .get(self.next + offset)
            .map_or(TokKind::Eof, |t| t.kind())
    }

    /// True when the token at `self.next + offset` is `←` or glued `<-`.
    /// Returns the number of tokens occupied by the arrow (`1` or `2`).
    fn left_arrow_len_at(&self, offset: usize) -> usize {
        if self.peek_raw(offset) == TokKind::LeftArrow {
            return 1;
        }
        if self.peek_raw(offset) == TokKind::Less
            && self.peek_raw(offset + 1) == TokKind::Minus
            && self.meta_at(offset + 1).glued
            && !self.meta_at(offset + 1).newline
        {
            return 2;
        }
        0
    }

    /// True when the cursor starts a `with [pat[, pat]*] <-|← expr;`
    /// continuation-flattening statement inside a block.
    // r[impl lina.gleam4.with-continuation]
    pub(crate) fn is_with_continuation_stmt(&self) -> bool {
        if self.peek_raw(0) != TokKind::Ident("with") || self.meta_at(1).newline {
            return false;
        }
        if self.left_arrow_len_at(1) > 0 {
            return true;
        }
        let mut depth: i32 = 0;
        let max_offset = 64usize;
        let mut i = 1usize;
        while i < max_offset {
            let tok = self.peek_raw(i);
            if matches!(tok, TokKind::Eof) {
                return false;
            }
            if depth == 0 {
                if self.meta_at(i).newline {
                    return false;
                }
                if self.left_arrow_len_at(i) > 0 {
                    return true;
                }
                if matches!(
                    tok,
                    TokKind::SemiColon | TokKind::LeftBrace | TokKind::RightBrace | TokKind::Equal
                ) {
                    return false;
                }
            }
            match tok {
                TokKind::LeftParenthesis | TokKind::LeftSquare => depth += 1,
                TokKind::RightParenthesis | TokKind::RightSquare => {
                    depth -= 1;
                    if depth < 0 {
                        return false;
                    }
                }
                _ => {}
            }
            i += 1;
        }
        false
    }

    /// True when the cursor starts a flat block-tail effect scope
    /// (`with Name = spec [, Name = spec]*;`) with no trailing `{` block.
    /// Scoped block form (`with Name = spec { ... }`) returns `false` so
    /// existing `with_expr` continues to handle it unchanged.
    // r[impl lina.gleam4.with-continuation]
    pub(crate) fn is_with_flat_scope_stmt(&self) -> bool {
        if self.peek_raw(0) != TokKind::Ident("with")
            || self.meta_at(1).newline
            || !self.peek_raw(1).is_ident()
            || self.meta_at(2).newline
            || self.peek_raw(2) != TokKind::Equal
        {
            return false;
        }
        let mut depth: i32 = 0;
        let mut i = 3usize;
        let max_offset = 128usize;
        while i < max_offset {
            let tok = self.peek_raw(i);
            match tok {
                TokKind::Eof => return false,
                TokKind::LeftParenthesis | TokKind::LeftSquare => depth += 1,
                TokKind::RightParenthesis | TokKind::RightSquare => {
                    depth -= 1;
                    if depth < 0 {
                        return false;
                    }
                }
                TokKind::SemiColon if depth == 0 => return true,
                TokKind::LeftBrace | TokKind::RightBrace if depth == 0 => return false,
                _ => {}
            }
            i += 1;
        }
        false
    }

    /// Parses the remainder of the current `{ ... }` block and consumes its
    /// closing `}`. Nested `with` continuation or flat scope statements wrap
    /// progressively deeper tails right-to-left.
    pub(crate) fn parse_block_tail(&mut self, tail_start: usize) -> Expr {
        let mut body: Vec<Stmt> = vec![];
        let yielded_expr = loop {
            if self.eat(TokKind::RightBrace) {
                break None;
            }
            if self.at(TokKind::Eof) {
                self.expect(TokKind::RightBrace);
                break None;
            }
            if let Some(err) = self.line_start_plusminus() {
                self.reject_stmt(err);
                continue;
            }
            if !self.peek().starts_stmt() {
                self.reject_stmt(self.stray_stmt_token());
                continue;
            }
            let node_start = self.next_start();
            if self.is_with_continuation_stmt() {
                break Some(self.parse_with_continuation_tail(node_start));
            }
            if self.is_with_flat_scope_stmt() {
                break Some(self.parse_with_flat_scope_tail(node_start));
            }
            match self.node() {
                BlockElement::Stmt(stmt) => body.push(stmt),
                BlockElement::MaybeYield(expr) if self.eat(TokKind::RightBrace) => {
                    break Some(expr);
                }
                BlockElement::MaybeYield(expr) => body.push(self.expr_stmt(expr, node_start)),
            }
        };
        self.new_expr(Block { body, yielded_expr }, tail_start)
    }

    /// Consumes `<-` or `←`.
    fn eat_left_arrow(&mut self) -> bool {
        if self.eat(TokKind::LeftArrow) {
            return true;
        }
        if self.peek_raw(0) == TokKind::Less
            && self.peek_raw(1) == TokKind::Minus
            && self.meta_at(1).glued
            && !self.meta_at(1).newline
        {
            self.advance();
            self.advance();
            return true;
        }
        false
    }

    /// Desugars `with [pat[, pat]*] <-|← call_expr; <tail>` into
    /// `call_expr(..., |pat...| { <tail> })`.
    // r[impl lina.gleam4.with-continuation]
    pub(crate) fn parse_with_continuation_tail(&mut self, start: usize) -> Expr {
        self.advance(); // `with`
        let mut raw_params: Vec<(Pat, Option<Annotation>)> = Vec::new();
        if !self.eat_left_arrow() {
            loop {
                let pat = if self.at(TokKind::LeftParenthesis) {
                    self.match_pat_atom()
                } else {
                    let id = self.require_ident();
                    Pat::new(PatKind::Ident(id.clone()), id.location)
                };
                let annotation = self.eat(TokKind::Colon).then(|| {
                    self.no_union = true;
                    let ann = self.annotation();
                    self.no_union = false;
                    ann
                });
                raw_params.push((pat, annotation));
                if !self.eat(TokKind::Comma) {
                    break;
                }
            }
            if !self.eat_left_arrow() {
                self.expected("`<-` or `←` after `with` binding");
                return self.poison_expr(start);
            }
        }

        let call_expr = self.with_juxta(Juxta::Off, |p| p.struct_literals(true, Self::expr));
        self.end_stmt(call_expr.location());

        let tail_start = self.next_start();
        let mut tail_body = self.parse_block_tail(tail_start);

        let mut parameters = Vec::with_capacity(raw_params.len());
        let mut prologue = Vec::new();
        for (pat, annotation) in raw_params {
            if pat.as_ident().is_some() {
                parameters.push(Binding {
                    left: pat,
                    right: None,
                    annotation,
                    optional: false,
                    rest: false,
                    wheres: vec![],
                });
            } else {
                self.with_id += 1;
                let temp = self.ident_at(format!("__with_p_{}", self.with_id), start);
                let temp_ref = self.new_expr(temp.clone(), start);
                prologue.push(Stmt::new(
                    Let {
                        left: pat,
                        annotation: None,
                        right: temp_ref,
                        else_branch: None,
                    }
                    .into(),
                    NodeId::new(),
                    self.location(start),
                ));
                parameters.push(Binding {
                    left: Pat::new(PatKind::Ident(temp.clone()), temp.location),
                    right: None,
                    annotation,
                    optional: false,
                    rest: false,
                    wheres: vec![],
                });
            }
        }

        if !prologue.is_empty() {
            tail_body = match tail_body.into_kind() {
                ExprKind::Block(mut blk) => {
                    prologue.append(&mut blk.body);
                    blk.body = prologue;
                    self.new_expr(blk, tail_start)
                }
                other => {
                    let tail_expr = self.new_expr(other, tail_start);
                    self.new_expr(
                        Block {
                            body: prologue,
                            yielded_expr: Some(tail_expr),
                        },
                        tail_start,
                    )
                }
            };
        }

        let callback = self.new_expr(
            Closure {
                parameters,
                body: tail_body,
                return_type: None,
            },
            start,
        );
        let arg = Argument {
            name: None,
            value: callback,
        };
        match call_expr.into_kind() {
            ExprKind::Call(mut call) => {
                call.arguments.push(arg);
                self.new_expr(call, start)
            }
            other => {
                let callee = self.new_expr(other, start);
                self.new_expr(Call::new(callee, vec![arg]), start)
            }
        }
    }

    /// Desugars flat block-tail `with Name = spec [, Name = spec]*; <tail>`
    /// through the same handler path as `with Name = spec { <tail> }`.
    // r[impl lina.gleam4.with-continuation]
    pub(crate) fn parse_with_flat_scope_tail(&mut self, start: usize) -> Expr {
        self.advance(); // `with`
        let mut binds: Vec<(Ident, Expr)> = vec![];
        loop {
            let name = self.require_ident();
            self.expect(TokKind::Equal);
            let spec = self.with_juxta(Juxta::Off, |p| p.struct_literals(false, Self::expr));
            binds.push((name, spec));
            if !self.eat(TokKind::Comma) {
                break;
            }
        }
        self.expect(TokKind::SemiColon);

        let pacts: Vec<String> = binds
            .iter()
            .filter(|(n, _)| pact_fx::is_pact_name(&n.lexeme))
            .map(|(n, _)| n.lexeme.clone())
            .collect();
        self.pact_fx_enter_with(pacts);
        let tail_start = self.next_start();
        let body = self.parse_block_tail(tail_start);
        self.pact_fx_leave();

        let mut restores = false;
        for (name, _) in &binds {
            match shared::Fx::named(&name.lexeme) {
                Some(fx) if fx == shared::Fx::RNG || fx == shared::Fx::INFERENCE => restores = true,
                Some(_) => self.error(Misdirection {
                    src: self.src(),
                    at: name.location.into(),
                    msg: format!(
                        "`with` can't install `{}` yet — only `rng`, `inference` and pacts have scoped state",
                        name.lexeme
                    ),
                    label: "`with rng = …`, `with inference = …` or `with Fs = …` are the working spellings".into(),
                }),
                None if pact_fx::is_pact_name(&name.lexeme) => {}
                None => self.error(Misdirection {
                    src: self.src(),
                    at: name.location.into(),
                    msg: format!(
                        "`{}` isn't an effect — `with` installs `rng`, `inference`, or a pact handler (`Fs`)",
                        name.lexeme
                    ),
                    label: "the effect the `with` installs".into(),
                }),
            }
        }
        if restores && let Some((at, exit)) = with_region_escape(&body) {
            self.error(Misdirection {
                src: self.src(),
                at: at.into(),
                msg: format!(
                    "`{exit}` can't leave a `with` region — the handler's restore would be skipped"
                ),
                label: "handle it inside, or restructure so the exit sits outside".into(),
            });
        }
        let mut out = body;
        for (name, spec) in binds.into_iter().rev() {
            out = if pact_fx::is_pact_name(&name.lexeme) {
                self.with_pact_desugar(&name, spec, out, start)
            } else {
                self.with_desugar(&name.lexeme, spec, out, start)
            };
        }
        out
    }

    /// True when the cursor is at a glued `|>` pipeline operator (works on
    /// the same line or leading the next line; never collides with `|x|`
    /// closures or `||` logical OR).
    // r[impl lina.gleam4.pipeline-echo]
    pub(crate) fn is_pipeline_op(&self) -> bool {
        self.peek_raw(0) == TokKind::Pipe
            && self.peek_raw(1) == TokKind::Greater
            && self.meta_at(1).glued
            && !self.meta_at(1).newline
    }

    /// Chains left-associative `lhs |> rhs` pipelines, supporting both
    /// transparent `echo` trace taps and ordinary function/call stages.
    ///
    /// - `x |> echo` lowers with zero new opcodes to:
    ///   `{ let __echo_N = x; echo(__echo_N); print(f"{file}:{line}: {expr} = {__echo_N}"); __echo_N }`
    /// - `x |> f(a, b)` lowers to `f(x, a, b)`.
    /// - `x |> f` lowers to `f(x)`.
    // r[impl lina.gleam4.pipeline-echo]
    pub(crate) fn parse_pipeline(&mut self, mut lhs: Expr) -> Expr {
        while self.is_pipeline_op() {
            let lhs_start = lhs.span().start();
            let lhs_end = lhs.span().end();
            self.advance(); // `|`
            self.advance(); // `>`

            if self.peek_raw(0) == TokKind::Ident("echo")
                && self.peek_raw(1) != TokKind::LeftParenthesis
            {
                let echo_start = self.next_start();
                self.advance(); // `echo`
                let raw_src = self.src.inner();
                let (line, col) = crate::gleam4::line_col_of(raw_src, echo_start);
                let expr_text = raw_src
                    .get(lhs_start..lhs_end)
                    .map(|s| s.split_whitespace().collect::<Vec<_>>().join(" "))
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| lhs.to_string());
                let file = self.file_name.clone();

                self.with_id += 1;
                let temp = self.ident_at(format!("__echo_{}", self.with_id), echo_start);
                let bind = self.synthetic_let(temp.clone(), lhs, echo_start);

                let echo_callee = self.new_expr(self.ident_at("echo", echo_start), echo_start);
                let echo_val = self.new_expr(temp.clone(), echo_start);
                let echo_call = self.new_expr(
                    Call::new(
                        echo_callee,
                        vec![Argument {
                            name: None,
                            value: echo_val,
                        }],
                    ),
                    echo_start,
                );
                let echo_stmt = self.new_stmt(StmtKind::Expr(echo_call), echo_start);

                let header = format!("{file}:{line}: {expr_text} = ");
                let print_val = self.new_expr(temp.clone(), echo_start);
                let formatted = self.new_expr(
                    FString::new(vec![
                        FStringPart::Literal(header),
                        FStringPart::Expr(print_val),
                    ]),
                    echo_start,
                );
                let print_callee = self.new_expr(self.ident_at("print", echo_start), echo_start);
                let print_call = self.new_expr(
                    Call::new(
                        print_callee,
                        vec![Argument {
                            name: None,
                            value: formatted,
                        }],
                    ),
                    echo_start,
                );
                let print_stmt = self.new_stmt(StmtKind::Expr(print_call), echo_start);

                let yielded = self.new_expr(temp, echo_start);
                let block_expr = self.new_expr(
                    Block {
                        body: vec![bind, echo_stmt, print_stmt],
                        yielded_expr: Some(yielded),
                    },
                    lhs_start,
                );
                self.echo_meta.record(crate::gleam4::EchoSite {
                    id: block_expr.id(),
                    file,
                    line,
                    col,
                    expr_text,
                });
                lhs = block_expr;
                continue;
            }

            let rhs = self.block_body();
            let rhs = self.chain_after_block(rhs);
            let piped_arg = Argument {
                name: None,
                value: lhs,
            };
            lhs = match rhs.into_kind() {
                ExprKind::Call(mut call) => {
                    call.arguments.insert(0, piped_arg);
                    self.new_expr(call, lhs_start)
                }
                other => {
                    let callee = self.new_expr(other, lhs_start);
                    self.new_expr(Call::new(callee, vec![piped_arg]), lhs_start)
                }
            };
        }
        lhs
    }
}
