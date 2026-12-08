//! `html { … }` — declarative, auto-escaped HTML/UI markup lowered to plain Mimas.
//!
//! ```text
//! html {
//!     <div class="guestbar" role="status" data-testid="guest-bar">
//!         <span class="t">"Guest on " {name}</span>
//!         if stay {
//!             <span class="b">"you stay on this page"</span>
//!         }
//!         match state {
//!             State::Ready => <button class:off={!ok} on:click={go}>"Go"</button>,
//!             State::Busy(msg) => <span>{msg}</span>,
//!         }
//!         for item in items by item.id {
//!             <li>{item.label}</li>
//!         }
//!     </div>
//! }
//! ```
//!
//! Lowering (no new VM opcodes): every element lowers to canonical `__html_*`
//! calls (`__html_el`, `__html_attr`, `__html_bool_attr`, `__html_class_toggle`,
//! `__html_on`, `__html_text`, `__html_child`, `__html_frag`, `__html_empty`,
//! `__html_keyed`) backed by the bundled `Html` runtime in `literate-eval` and
//! read directly by `tsgen --svelte` to emit reactive Svelte 5 templates.

use super::*;

impl<'s> Parser<'s> {
    /// Parses `html { <nodes...> }` where `html` is the current token.
    pub(super) fn html_literal(&mut self) -> Expr {
        let start = self.next_start();
        self.advance(); // `html`
        self.expect(TokKind::LeftBrace);
        let expr = self.with_juxta(Juxta::Off, |p| p.html_nodes_until(TokKind::RightBrace, start));
        self.expect(TokKind::RightBrace);
        expr
    }

    /// Parses a sequence of HTML nodes until `stop` (or `</` when `stop == TokKind::Less`
    /// is checked by the caller via `html_children`).
    fn html_nodes_until(&mut self, stop: TokKind<'s>, start: usize) -> Expr {
        let mut stmts: Vec<Stmt> = Vec::new();
        let mut nodes: Vec<Expr> = Vec::new();
        while !self.at(TokKind::Eof) && !self.at(stop) {
            if stop == TokKind::Less && self.at(TokKind::Less) && self.nth(1) == TokKind::Slash {
                break;
            }
            if self.at(TokKind::Let) {
                let let_stmt = self.with_juxta(Juxta::Apply, |p| p.let_stmt());
                stmts.push(let_stmt);
                continue;
            }
            if let Some(node) = self.html_node() {
                nodes.push(node);
            } else {
                // Recover past one unexpected token to avoid infinite loops.
                self.error(self.unexpected_token());
                self.advance();
            }
        }
        let body = self.html_pack(nodes, start);
        if stmts.is_empty() {
            body
        } else {
            self.new_expr(Block { body: stmts, yielded_expr: Some(body) }, start)
        }
    }

    fn html_children(&mut self, start: usize) -> Vec<Expr> {
        let mut nodes: Vec<Expr> = Vec::new();
        let mut stmts: Vec<Stmt> = Vec::new();
        while !self.at(TokKind::Eof) {
            if self.at(TokKind::Less) && self.nth(1) == TokKind::Slash {
                break;
            }
            if self.at(TokKind::Let) {
                let let_stmt = self.with_juxta(Juxta::Apply, |p| p.let_stmt());
                stmts.push(let_stmt);
                continue;
            }
            if let Some(node) = self.html_node() {
                nodes.push(node);
            } else {
                self.error(self.unexpected_token());
                self.advance();
            }
        }
        if stmts.is_empty() {
            nodes
        } else {
            let tail = self.html_pack(nodes, start);
            vec![self.new_expr(Block { body: stmts, yielded_expr: Some(tail) }, start)]
        }
    }

    fn html_pack(&self, mut nodes: Vec<Expr>, start: usize) -> Expr {
        match nodes.len() {
            0 => self.html_call("__html_empty", vec![], start),
            1 => nodes.pop().unwrap(),
            _ => {
                let arr = self.new_expr(Literal::Array(nodes), start);
                self.html_call("__html_frag", vec![arr], start)
            }
        }
    }

    fn html_node(&mut self) -> Option<Expr> {
        let start = self.next_start();
        match self.peek() {
            TokKind::Less => Some(self.html_element()),
            TokKind::String(_) | TokKind::FString(_) => {
                let lit = self.fstring();
                Some(self.html_call("__html_text", vec![lit], start))
            }
            TokKind::LeftBrace => {
                self.advance();
                if self.eat(TokKind::At) {
                    if self.eat(TokKind::Ident("html")) {
                        let inner =
                            self.with_juxta(Juxta::Apply, |p| p.struct_literals(true, Self::expr));
                        self.expect(TokKind::RightBrace);
                        return Some(self.html_call("__html_raw", vec![inner], start));
                    }
                    if self.eat(TokKind::Ident("render")) {
                        let inner =
                            self.with_juxta(Juxta::Apply, |p| p.struct_literals(true, Self::expr));
                        self.expect(TokKind::RightBrace);
                        return Some(self.html_call("__html_render", vec![inner], start));
                    }
                }
                let inner = self.with_juxta(Juxta::Apply, |p| p.struct_literals(true, Self::expr));
                self.expect(TokKind::RightBrace);
                Some(self.html_call("__html_child", vec![inner], start))
            }
            TokKind::If => Some(self.html_if()),
            TokKind::Match => Some(self.html_match()),
            TokKind::For => Some(self.html_for()),
            _ => None,
        }
    }

    fn html_element(&mut self) -> Expr {
        let start = self.next_start();
        self.bump(TokKind::Less);
        let Some(tag) = self.eat_html_name() else {
            self.error(self.unexpected_token());
            return self.poison_expr(start);
        };
        let mut attrs: Vec<Expr> = Vec::new();
        loop {
            if self.at(TokKind::Eof)
                || self.at(TokKind::Greater)
                || (self.at(TokKind::Slash) && self.nth(1) == TokKind::Greater)
            {
                break;
            }
            if let Some(attr) = self.html_attr() {
                attrs.push(attr);
            } else {
                self.error(self.unexpected_token());
                self.advance();
            }
        }
        let self_closing = if self.at(TokKind::Slash) && self.nth(1) == TokKind::Greater {
            self.advance();
            self.advance();
            true
        } else {
            self.expect(TokKind::Greater);
            false
        };
        let children = if self_closing {
            vec![]
        } else {
            let kids = self.html_children(start);
            if self.at(TokKind::Less) && self.nth(1) == TokKind::Slash {
                self.advance();
                self.advance();
                if let Some(close) = self.eat_html_name() {
                    if close != tag {
                        self.error(self.unexpected_token());
                    }
                } else {
                    self.error(self.unexpected_token());
                }
                self.expect(TokKind::Greater);
            } else {
                self.error(self.unexpected_token());
            }
            kids
        };
        let tag_lit = self.new_expr(Literal::String(tag), start);
        let attrs_lit = self.new_expr(Literal::Array(attrs), start);
        let kids_lit = self.new_expr(Literal::Array(children), start);
        self.html_call("__html_el", vec![tag_lit, attrs_lit, kids_lit], start)
    }

    fn html_attr(&mut self) -> Option<Expr> {
        let start = self.next_start();
        // Spread attributes: `{...props}`
        if self.at(TokKind::LeftBrace) && self.nth(1) == TokKind::TripleDot {
            self.advance();
            self.advance();
            let val = self.with_juxta(Juxta::Apply, |p| p.struct_literals(true, Self::expr));
            self.expect(TokKind::RightBrace);
            return Some(self.html_call("__html_spread", vec![val], start));
        }
        let prefix = self.eat_html_name()?;
        // Directive attributes: `class:name={cond}`, `on:event={handler}`,
        // `bind:prop={expr}` (or shorthand `bind:prop`), `use:action` / `use:action={arg}`,
        // `style:prop={expr}`
        if self.eat(TokKind::Colon) {
            let sub = self.eat_html_name().unwrap_or_default();
            let sub_lit = self.new_expr(Literal::String(sub.clone()), start);
            if prefix == "bind" && !self.at(TokKind::Equal) {
                let ident = self.new_expr(Ident::new(sub.clone(), self.location(start)), start);
                return Some(self.html_call("__html_bind", vec![sub_lit, ident], start));
            }
            if prefix == "use" && !self.at(TokKind::Equal) {
                let null_lit = self.new_expr(Literal::Null, start);
                return Some(self.html_call("__html_use", vec![sub_lit, null_lit], start));
            }
            self.expect(TokKind::Equal);
            let val = self.html_attr_value(start);
            return Some(match prefix.as_str() {
                "class" => self.html_call("__html_class_toggle", vec![sub_lit, val], start),
                "on" => self.html_call("__html_on", vec![sub_lit, val], start),
                "bind" => self.html_call("__html_bind", vec![sub_lit, val], start),
                "use" => self.html_call("__html_use", vec![sub_lit, val], start),
                "style" => self.html_call("__html_style_prop", vec![sub_lit, val], start),
                _ => {
                    let full = self.new_expr(Literal::String(format!("{prefix}:{sub}")), start);
                    self.html_call("__html_attr", vec![full, val], start)
                }
            });
        }
        let name_lit = self.new_expr(Literal::String(prefix), start);
        if self.eat(TokKind::Equal) {
            let val = self.html_attr_value(start);
            Some(self.html_call("__html_attr", vec![name_lit, val], start))
        } else {
            let t = self.new_expr(Literal::True, start);
            Some(self.html_call("__html_bool_attr", vec![name_lit, t], start))
        }
    }

    fn html_attr_value(&mut self, start: usize) -> Expr {
        if self.eat(TokKind::LeftBrace) {
            let v = self.with_juxta(Juxta::Apply, |p| p.struct_literals(true, Self::expr));
            self.expect(TokKind::RightBrace);
            v
        } else if matches!(self.peek(), TokKind::String(_) | TokKind::FString(_)) {
            self.fstring()
        } else {
            self.error(self.unexpected_token());
            self.poison_expr(start)
        }
    }

    fn html_if(&mut self) -> Expr {
        let start = self.next_start();
        self.bump(TokKind::If);
        let binding = if self.eat(TokKind::Let) {
            let pat = self.pattern();
            self.expect(TokKind::Equal);
            Some(pat)
        } else {
            None
        };
        let condition = self.with_juxta(Juxta::Apply, |p| p.struct_literals(false, Self::expr));
        let main_start = self.next_start();
        self.expect(TokKind::LeftBrace);
        let main_body = self.html_nodes_until(TokKind::RightBrace, main_start);
        self.expect(TokKind::RightBrace);
        let else_expr = if self.eat(TokKind::Else) {
            if self.at(TokKind::If) {
                Some(self.html_if())
            } else {
                let e_start = self.next_start();
                self.expect(TokKind::LeftBrace);
                let body = self.html_nodes_until(TokKind::RightBrace, e_start);
                self.expect(TokKind::RightBrace);
                Some(body)
            }
        } else {
            Some(self.html_call("__html_empty", vec![], start))
        };
        self.new_expr(
            If {
                condition,
                main_body,
                else_expr,
                binding,
            },
            start,
        )
    }

    fn html_match(&mut self) -> Expr {
        let start = self.next_start();
        self.bump(TokKind::Match);
        let expr = self.with_juxta(Juxta::Apply, |p| p.struct_literals(false, Self::expr));
        self.expect(TokKind::LeftBrace);
        let mut cases: Vec<MatchCase> = Vec::new();
        while !self.at(TokKind::Eof) && !self.at(TokKind::RightBrace) {
            let pat = self.pattern();
            let guard = self.eat(TokKind::If).then(|| self.with_juxta(Juxta::Apply, Self::expr));
            self.expect(TokKind::FatArrow);
            let body_start = self.next_start();
            let body_is_block = self.at(TokKind::LeftBrace);
            let body = if body_is_block {
                self.advance();
                let b = self.html_nodes_until(TokKind::RightBrace, body_start);
                self.expect(TokKind::RightBrace);
                b
            } else if let Some(n) = self.html_node() {
                n
            } else {
                self.error(self.unexpected_token());
                self.poison_expr(body_start)
            };
            if !self.eat(TokKind::Comma) && !body_is_block && !self.at(TokKind::RightBrace) {
                self.expect(TokKind::Comma);
            }
            cases.push(MatchCase::new(pat, guard, body));
        }
        self.expect(TokKind::RightBrace);
        self.new_expr(Match::new(expr, cases, false), start)
    }

    fn html_for(&mut self) -> Expr {
        let start = self.next_start();
        self.bump(TokKind::For);
        let binding = self.pattern();
        self.expect(TokKind::In);
        let iterator = self.with_juxta(Juxta::Apply, |p| p.iter_target());
        let key_expr = if self.peek() == TokKind::Ident("by") {
            self.advance();
            Some(self.with_juxta(Juxta::Apply, |p| p.struct_literals(false, Self::expr)))
        } else {
            None
        };
        let body_start = self.next_start();
        self.expect(TokKind::LeftBrace);
        let item_node = self.html_nodes_until(TokKind::RightBrace, body_start);
        self.expect(TokKind::RightBrace);
        let collected = match key_expr {
            Some(k) => self.html_call("__html_keyed", vec![k, item_node], body_start),
            None => item_node,
        };
        let collect_expr = self.new_expr(Collect::new(collected), body_start);
        let collect_stmt = self.new_stmt(StmtKind::Expr(collect_expr), body_start);
        let loop_body = self.new_expr(Block { body: vec![collect_stmt], yielded_expr: None }, body_start);
        let for_expr = self.new_expr(For::new(binding, iterator, loop_body), start);
        self.html_call("__html_frag", vec![for_expr], start)
    }

    /// Reads an HTML tag or attribute name, allowing hyphen-joined segments
    /// (`data-testid`, `aria-hidden`, `stroke-width`) and keywords that double
    /// as HTML names (`for`, `in`, `is`, `use`, `loop`, `match`).
    fn eat_html_name(&mut self) -> Option<String> {
        let mut out = self.eat_html_word()?;
        while self.at(TokKind::Minus) && self.html_word_at(1).is_some() {
            // Only join across `-` when there is no whitespace before `-`?
            // Inside `<tag ...>`, `-` is never a binary operator, so joining
            // adjacent `word-word` is always unambiguous.
            self.advance();
            out.push('-');
            out.push_str(&self.eat_html_word().unwrap());
        }
        Some(out)
    }

    fn html_word_at(&self, offset: usize) -> Option<&'s str> {
        match self.nth(offset) {
            TokKind::Ident(s) => Some(s),
            TokKind::For => Some("for"),
            TokKind::In => Some("in"),
            TokKind::Use => Some("use"),
            TokKind::Loop => Some("loop"),
            TokKind::Match => Some("match"),
            TokKind::If => Some("if"),
            TokKind::Else => Some("else"),
            TokKind::Let => Some("let"),
            TokKind::Const => Some("const"),
            TokKind::Pub => Some("pub"),
            TokKind::Module => Some("module"),
            TokKind::Struct => Some("struct"),
            TokKind::Enum => Some("enum"),
            TokKind::Impl => Some("impl"),
            TokKind::Pact => Some("pact"),
            TokKind::Fn => Some("fn"),
            TokKind::While => Some("while"),
            TokKind::Return => Some("return"),
            TokKind::Break => Some("break"),
            TokKind::Continue => Some("continue"),
            TokKind::True => Some("true"),
            TokKind::False => Some("false"),
            TokKind::Null => Some("null"),
            TokKind::NotWord => Some("not"),
            _ => None,
        }
    }

    fn eat_html_word(&mut self) -> Option<String> {
        let w = self.html_word_at(0)?.to_string();
        self.advance();
        Some(w)
    }

    fn html_call(&self, name: &str, args: Vec<Expr>, start: usize) -> Expr {
        let callee = self.new_expr(Ident::new(name, self.location(start)), start);
        let arguments = args
            .into_iter()
            .map(|value| Argument { name: None, value })
            .collect();
        self.new_expr(Call::new(callee, arguments), start)
    }
}
