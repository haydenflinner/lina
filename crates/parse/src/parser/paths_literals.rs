//! Leading `.a.b` field-path selector lambdas and deep functional record updates.
//!
//! Both forms desugar entirely during parsing into ordinary AST nodes so
//! downstream solver, IR, and backend codegen require zero new expression kinds:
//! - `.user.name` -> `|__fp_N| __fp_N.user.name`
//! - `s with { a.b.c = v }` -> nested `let` bindings + `__cinch_with_fields(...)`
//!
//! r[impl lina.cinch5.field-paths]
//! r[impl lina.cinch5.deep-update]

use super::*;

enum UpdateEntry {
    Leaf(Expr),
    Nested(Vec<(Ident, UpdateEntry)>),
}

impl<'s> Parser<'s> {
    /// True at a leading `.ident` glued to its field name (never `..`, `...`, or `. 5`).
    // r[impl lina.cinch5.field-paths]
    pub(crate) fn starts_field_path(&self) -> bool {
        self.at(TokKind::Dot)
            && self.next + 1 < self.tokens.len()
            && self.meta_at(1).glued
            && !self.meta_at(1).newline
            && self.nth(1).is_ident()
    }

    /// Parses `.a.b` (or optional `.a?.b`) into `|__fp_N| __fp_N.a.b`.
    // r[impl lina.cinch5.field-paths]
    pub(crate) fn parse_field_path(&mut self) -> Expr {
        let start = self.next_start();
        self.with_id += 1;
        let param = self.ident_at(format!("__fp_{}", self.with_id), start);
        let mut body = self.new_expr(param.clone(), start);

        while matches!(self.peek(), TokKind::Dot | TokKind::HookDot) {
            if !self.nth(1).is_ident()
                || self.next + 1 >= self.tokens.len()
                || !self.meta_at(1).glued
                || self.meta_at(1).newline
            {
                break;
            }
            let dot_kind = if self.eat(TokKind::HookDot) {
                AccessKind::Option
            } else {
                self.bump(TokKind::Dot);
                AccessKind::Direct
            };
            let field_start = self.next_start();
            let field = self.require_ident();
            let right = self.new_expr(field, field_start);
            body = self.new_expr(
                Access::Dot {
                    left: body,
                    right,
                    kind: dot_kind,
                },
                start,
            );
        }

        self.new_expr(
            Closure {
                parameters: vec![Binding::new(param)],
                body,
                return_type: None,
            },
            start,
        )
    }

    /// True after a value expression when `with {` starts a deep record update.
    /// Guarded by `self.struct_literals` so `if with { ... }` keeps its block header.
    // r[impl lina.cinch5.deep-update]
    pub(crate) fn is_deep_update_start(&self) -> bool {
        self.struct_literals
            && !self.at_line_start()
            && self.peek() == TokKind::Ident("with")
            && self.nth(1) == TokKind::LeftBrace
            && !self.meta_at(1).newline
    }

    /// Parses `base with { a.b.c = v, a.d = w }` into immutable nested updates.
    // r[impl lina.cinch5.deep-update]
    pub(crate) fn parse_deep_update(&mut self, base: Expr) -> Expr {
        let start = base.span().start();
        self.advance(); // `with`
        self.bump(TokKind::LeftBrace);

        let mut tree: Vec<(Ident, UpdateEntry)> = Vec::new();
        self.in_group(|p| {
            p.with_juxta(Juxta::Comma, |p| {
                loop {
                    if p.eat(TokKind::RightBrace) {
                        break;
                    }
                    if p.at(TokKind::Eof) {
                        p.expected("`}` to close `with { ... }` update");
                        break;
                    }
                    if !p.peek().is_ident() {
                        p.expected("a field path inside `with { ... }`");
                        p.advance();
                        continue;
                    }

                    let mut path = vec![p.require_ident()];
                    while p.eat(TokKind::Dot) {
                        if !p.peek().is_ident() {
                            p.expected("a field name after `.` in `with { ... }`");
                            break;
                        }
                        path.push(p.require_ident());
                    }

                    if !p.eat(TokKind::Colon) {
                        p.expect(TokKind::Equal);
                    }
                    let val = p.struct_literals(true, Self::expr);

                    if let Err(msg) = insert_update_path(&mut tree, path, val) {
                        p.expected(msg);
                    }

                    if !p.eat(TokKind::Comma) {
                        p.eat(TokKind::SemiColon);
                        if p.eat(TokKind::RightBrace) {
                            break;
                        }
                        if !p.at_line_start() && !p.at(TokKind::Eof) {
                            p.expected("`,` or `}` in `with { ... }` update");
                            break;
                        }
                    }
                }
            });
        });

        self.lower_update_tree(base, tree, start)
    }

    fn lower_update_tree(
        &mut self,
        base: Expr,
        entries: Vec<(Ident, UpdateEntry)>,
        start: usize,
    ) -> Expr {
        if entries.is_empty() {
            return base;
        }
        self.with_id += 1;
        let root_name = self.ident_at(format!("__cu_{}", self.with_id), start);
        let stmts = vec![self.synthetic_let(root_name.clone(), base, start)];
        let mut args = vec![Argument {
            name: None,
            value: self.new_expr(root_name.clone(), start),
        }];

        for (field, entry) in entries {
            let field_start = field.location.span().start();
            let field_key = self.new_expr(Literal::String(field.lexeme.clone()), field_start);
            let value = match entry {
                UpdateEntry::Leaf(expr) => expr,
                UpdateEntry::Nested(children) => {
                    let child_base = self.new_expr(
                        Access::Dot {
                            left: self.new_expr(root_name.clone(), start),
                            right: self.new_expr(field, field_start),
                            kind: AccessKind::Direct,
                        },
                        field_start,
                    );
                    self.lower_update_tree(child_base, children, field_start)
                }
            };
            args.push(Argument {
                name: None,
                value: field_key,
            });
            args.push(Argument { name: None, value });
        }

        let callee = self.new_expr(self.ident_at("__cinch_with_fields", start), start);
        let call = self.new_expr(Call::new(callee, args), start);
        self.new_expr(
            Block {
                body: stmts,
                yielded_expr: Some(call),
            },
            start,
        )
    }
}

fn insert_update_path(
    entries: &mut Vec<(Ident, UpdateEntry)>,
    path: Vec<Ident>,
    value: Expr,
) -> std::result::Result<(), &'static str> {
    let mut iter = path.into_iter();
    let Some(head) = iter.next() else {
        return Err("a non-empty field path");
    };
    let rest: Vec<Ident> = iter.collect();

    if let Some((_, existing)) = entries.iter_mut().find(|(k, _)| k.lexeme == head.lexeme) {
        return match (existing, rest.is_empty()) {
            (UpdateEntry::Nested(children), false) => insert_update_path(children, rest, value),
            (UpdateEntry::Leaf(_), true) => Err("a unique field path (duplicate field in `with`)"),
            _ => Err("a non-overlapping field path in `with`"),
        };
    }

    let entry = if rest.is_empty() {
        UpdateEntry::Leaf(value)
    } else {
        let mut children = Vec::new();
        insert_update_path(&mut children, rest, value)?;
        UpdateEntry::Nested(children)
    };
    entries.push((head, entry));
    Ok(())
}
