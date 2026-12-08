//! `style { … }` — native structured CSS syntax in Mimas/Nina.
//!
//! ```text
//! style {
//!     .outboxpill {
//!         position: fixed;
//!         left: 12px;
//!         padding: 4px 12px;
//!         border: 1px solid var(--border);
//!         color: #701c27;
//!
//!         &.offline { border-color: var(--dim); }
//!         &:focus-visible { outline: 2px solid var(--focus); }
//!     }
//!     @media (max-width: 640px) {
//!         .outboxpill { left: 8px; }
//!     }
//! }
//! ```
//!
//! Lowering (no new VM opcodes): lowers to canonical `__css_*` calls
//! (`__css_sheet`, `__css_rule`, `__css_at`, `__css_decl`) backed by the
//! bundled `Css` runtime in `literate-eval` and read directly by
//! `tsgen --svelte` to emit clean scoped `<style>...</style>` CSS with
//! automatic nesting flattening (`&` substitution & nested `@media`).

use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
enum StyleItemKind {
    AtBlock,
    RuleBlock,
    AtStmt,
    Decl,
}

impl<'s> Parser<'s> {
    /// Parses `style { <items...> }` where `style` is the current token.
    pub(super) fn style_literal(&mut self) -> Expr {
        let start = self.next_start();
        self.advance(); // `style`
        self.expect(TokKind::LeftBrace);
        let items = self.style_items();
        self.expect(TokKind::RightBrace);
        let arr = self.new_expr(Literal::Array(items), start);
        self.style_call("__css_sheet", vec![arr], start)
    }

    /// Parses zero or more CSS rules, at-rules, and declarations until `}` or EOF.
    fn style_items(&mut self) -> Vec<Expr> {
        let mut out = Vec::new();
        while !self.at(TokKind::RightBrace) && !self.at(TokKind::Eof) {
            if self.eat(TokKind::SemiColon) {
                continue;
            }
            let before = self.next;
            let start = self.next_start();
            match self.classify_style_item() {
                StyleItemKind::AtBlock => {
                    if let Some(expr) = self.style_at_block(start) {
                        out.push(expr);
                    }
                }
                StyleItemKind::RuleBlock => {
                    if let Some(expr) = self.style_rule_block(start) {
                        out.push(expr);
                    }
                }
                StyleItemKind::AtStmt => {
                    if let Some(expr) = self.style_at_stmt(start) {
                        out.push(expr);
                    }
                }
                StyleItemKind::Decl => {
                    if let Some(expr) = self.style_decl(start) {
                        out.push(expr);
                    }
                }
            }
            if self.next == before {
                self.error(self.unexpected_token());
                self.advance();
            }
        }
        out
    }

    /// Look ahead at paren/bracket depth 0 to classify the upcoming style item:
    /// hitting `{` before `;`/`}` means a rule or `@`-rule block; hitting `;`/`}`
    /// first means a declaration or statement `@`-rule.
    fn classify_style_item(&self) -> StyleItemKind {
        let starts_at = self.at(TokKind::At);
        let mut depth = 0i32;
        let mut i = self.next;
        while i < self.tokens.len() {
            match self.tokens[i].kind() {
                TokKind::LeftParenthesis | TokKind::LeftSquare => depth += 1,
                TokKind::RightParenthesis | TokKind::RightSquare => depth = (depth - 1).max(0),
                TokKind::LeftBrace if depth == 0 => {
                    return if starts_at {
                        StyleItemKind::AtBlock
                    } else {
                        StyleItemKind::RuleBlock
                    };
                }
                TokKind::SemiColon | TokKind::RightBrace | TokKind::Eof if depth == 0 => {
                    return if starts_at {
                        StyleItemKind::AtStmt
                    } else {
                        StyleItemKind::Decl
                    };
                }
                _ => {}
            }
            i += 1;
        }
        if starts_at {
            StyleItemKind::AtStmt
        } else {
            StyleItemKind::Decl
        }
    }

    fn style_at_block(&mut self, start: usize) -> Option<Expr> {
        let header_end = self.consume_until_style_brace();
        let header = self.source_slice(start, header_end).trim().to_string();
        if header.is_empty() || header == "@" {
            self.error(self.unexpected_token());
        }
        self.expect(TokKind::LeftBrace);
        let children = self.style_items();
        self.expect(TokKind::RightBrace);
        let h_lit = self.new_expr(Literal::String(header), start);
        let kids = self.new_expr(Literal::Array(children), start);
        Some(self.style_call("__css_at", vec![h_lit, kids], start))
    }

    fn style_rule_block(&mut self, start: usize) -> Option<Expr> {
        let sel_end = self.consume_until_style_brace();
        let selector = self.source_slice(start, sel_end).trim().to_string();
        if selector.is_empty() {
            self.error(self.unexpected_token());
        }
        self.expect(TokKind::LeftBrace);
        let children = self.style_items();
        self.expect(TokKind::RightBrace);
        let s_lit = self.new_expr(Literal::String(selector), start);
        let kids = self.new_expr(Literal::Array(children), start);
        Some(self.style_call("__css_rule", vec![s_lit, kids], start))
    }

    fn style_at_stmt(&mut self, start: usize) -> Option<Expr> {
        let mut end = start;
        let mut depth = 0i32;
        while !self.at(TokKind::Eof) {
            if depth == 0 && (self.at(TokKind::SemiColon) || self.at(TokKind::RightBrace)) {
                break;
            }
            match self.peek() {
                TokKind::LeftParenthesis | TokKind::LeftSquare => depth += 1,
                TokKind::RightParenthesis | TokKind::RightSquare => depth = (depth - 1).max(0),
                _ => {}
            }
            end = self.tokens[self.next].location.span().end();
            self.advance();
        }
        self.eat(TokKind::SemiColon);
        let text = self.source_slice(start, end).trim().to_string();
        let h_lit = self.new_expr(Literal::String(text), start);
        let empty = self.new_expr(Literal::Array(vec![]), start);
        Some(self.style_call("__css_at", vec![h_lit, empty], start))
    }

    fn style_decl(&mut self, start: usize) -> Option<Expr> {
        // Consume property name tokens up to `:`
        let mut prop_end = start;
        while !self.at(TokKind::Colon)
            && !self.at(TokKind::SemiColon)
            && !self.at(TokKind::RightBrace)
            && !self.at(TokKind::Eof)
        {
            prop_end = self.tokens[self.next].location.span().end();
            self.advance();
        }
        let prop = self.source_slice(start, prop_end).trim().to_string();
        if !self.eat(TokKind::Colon) {
            self.error(ExpectedToken {
                src: self.src(),
                at: self.location(start).into(),
                expected: ":".into(),
            });
            // recover to `;` or `}`
            while !self.at(TokKind::SemiColon)
                && !self.at(TokKind::RightBrace)
                && !self.at(TokKind::Eof)
            {
                self.advance();
            }
            self.eat(TokKind::SemiColon);
            return None;
        }
        if prop.is_empty()
            || !prop
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        {
            self.error(Misdirection {
                src: self.src(),
                at: self.location(start).into(),
                msg: format!("invalid CSS property name `{prop}`"),
                label: "property names use letters, digits, `-` and `_` (e.g. `border-radius`, `--accent`)".into(),
            });
        }
        let val_start = self.next_start();
        let value_expr = self.style_value(val_start);
        self.eat(TokKind::SemiColon);
        let p_lit = self.new_expr(Literal::String(prop), start);
        Some(self.style_call("__css_decl", vec![p_lit, value_expr], start))
    }

    /// Parses a CSS declaration value up to `;` or `}` at paren/bracket depth 0,
    /// supporting `$ident` and `$(expr)` Nina interpolation inside CSS values.
    fn style_value(&mut self, start: usize) -> Expr {
        let mut parts: Vec<Expr> = Vec::new();
        let mut seg_start = start;
        let mut seg_end = start;
        let mut depth = 0i32;
        let mut has_interp = false;

        let flush_lit = |p: &Self, parts: &mut Vec<Expr>, s: usize, e: usize, trim_start: bool| {
            if e > s {
                let raw = p.source_slice(s, e);
                let text = if trim_start { raw.trim_start() } else { raw };
                if !text.is_empty() {
                    parts.push(p.new_expr(Literal::String(text.to_string()), s));
                }
            }
        };

        while !self.at(TokKind::Eof) {
            if depth == 0 && (self.at(TokKind::SemiColon) || self.at(TokKind::RightBrace)) {
                break;
            }
            if self.at(TokKind::Dollar)
                && matches!(
                    self.nth(1),
                    TokKind::Ident(_) | TokKind::LeftParenthesis
                )
            {
                has_interp = true;
                let is_first = parts.is_empty();
                flush_lit(self, &mut parts, seg_start, seg_end, is_first);
                let interp_start = self.next_start();
                self.advance(); // `$`
                let expr = if self.eat(TokKind::LeftParenthesis) {
                    let inner = self.with_juxta(Juxta::Apply, |p| p.struct_literals(true, Self::expr));
                    self.expect(TokKind::RightParenthesis);
                    inner
                } else {
                    let id = self.require_ident();
                    self.new_expr(id, interp_start)
                };
                // Convert interpolated expression to string via `f"{expr}"`
                let fstr = self.new_expr(
                    FString::new(vec![FStringPart::Expr(expr)]),
                    interp_start,
                );
                parts.push(fstr);
                seg_start = self.next_start();
                seg_end = seg_start;
                continue;
            }
            match self.peek() {
                TokKind::LeftParenthesis | TokKind::LeftSquare => depth += 1,
                TokKind::RightParenthesis | TokKind::RightSquare => depth = (depth - 1).max(0),
                _ => {}
            }
            if seg_end == seg_start && parts.is_empty() {
                seg_start = self.next_start();
            }
            seg_end = self.tokens[self.next].location.span().end();
            self.advance();
        }

        if !has_interp {
            let text = self.source_slice(seg_start, seg_end).trim().to_string();
            if text.is_empty() {
                self.error(Misdirection {
                    src: self.src(),
                    at: self.location(start).into(),
                    msg: "empty CSS declaration value".into(),
                    label: "provide a value after `:`".into(),
                });
            }
            return self.new_expr(Literal::String(text), start);
        }

        if seg_end > seg_start {
            let tail = self.source_slice(seg_start, seg_end).trim_end();
            if !tail.is_empty() {
                parts.push(self.new_expr(Literal::String(tail.to_string()), seg_start));
            }
        }
        let mut iter = parts.into_iter();
        let Some(mut acc) = iter.next() else {
            return self.new_expr(Literal::String(String::new()), start);
        };
        for next in iter {
            acc = self.new_expr(Evaluation::new(acc, EvaluationOp::Plus, next), start);
        }
        acc
    }

    fn consume_until_style_brace(&mut self) -> usize {
        let mut end = self.next_start();
        let mut depth = 0i32;
        while !self.at(TokKind::Eof) {
            if depth == 0 && self.at(TokKind::LeftBrace) {
                break;
            }
            match self.peek() {
                TokKind::LeftParenthesis | TokKind::LeftSquare => depth += 1,
                TokKind::RightParenthesis | TokKind::RightSquare => depth = (depth - 1).max(0),
                _ => {}
            }
            end = self.tokens[self.next].location.span().end();
            self.advance();
        }
        end
    }

    fn source_slice(&self, start: usize, end: usize) -> &str {
        let src: &str = self.src.inner();
        let s = start.min(src.len());
        let e = end.min(src.len());
        if e <= s { "" } else { &src[s..e] }
    }

    fn style_call(&self, name: &str, args: Vec<Expr>, start: usize) -> Expr {
        let at = self.location(start);
        let callee = self.new_expr(Ident::new(name, at), start);
        let arguments = args
            .into_iter()
            .map(|value| Argument { name: None, value })
            .collect();
        self.new_expr(Call::new(callee, arguments), start)
    }
}
