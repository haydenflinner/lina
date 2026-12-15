// r[impl lina.reflect.field-attributes]
use super::*;

impl<'s> Parser<'s> {
    pub(super) fn starts_field_attr(&self) -> bool {
        self.at(TokKind::Hash)
            && matches!(
                self.nth(2),
                TokKind::Ident(
                    "pk" | "unique"
                        | "index"
                        | "len"
                        | "default"
                        | "check"
                        | "references"
                        | "rename_from"
                        | "on_delete"
                )
            )
    }

    fn field_literal(&mut self) -> FieldLiteral {
        let neg = self.eat(TokKind::Minus);
        let value = match self.peek() {
            TokKind::Int(i) => FieldLiteral::Int(if neg { -i } else { i }),
            TokKind::Float(x) => FieldLiteral::Float(if neg { -x } else { x }),
            TokKind::True | TokKind::False if !neg => FieldLiteral::Bool(self.at(TokKind::True)),
            TokKind::String(s) if !neg => FieldLiteral::Text(crate::lex::unescape_str(s, &['"'])),
            _ => {
                self.error(self.unexpected_token());
                return FieldLiteral::Int(0);
            }
        };
        self.advance();
        value
    }

    pub(super) fn field_attrs(&mut self) -> (FieldAttrs, Option<String>) {
        let mut a = FieldAttrs::default();
        let mut checked = None;
        let mut seen = std::collections::HashSet::new();
        while self.starts_field_attr() {
            self.bump(TokKind::Hash);
            self.expect(TokKind::LeftSquare);
            let key = self.require_ident();
            if !seen.insert(key.lexeme.clone()) {
                self.error(Misdirection {
                    src: self.src(),
                    at: key.location.into(),
                    msg: "repeated field attribute".into(),
                    label: "remove this copy".into(),
                });
            }
            let kind = key.lexeme.as_str();
            let args = !matches!(kind, "pk" | "unique" | "index");
            if args {
                self.expect(TokKind::LeftParenthesis);
            }
            match kind {
                "pk" => a.pk = true,
                "unique" => a.unique = true,
                "index" => a.index = true,
                "len" => match self.peek() {
                    TokKind::Int(n) if n > 0 => {
                        self.advance();
                        a.len = n;
                    }
                    _ => self.error(self.unexpected_token()),
                },
                "references" => {
                    let table = self.require_ident().lexeme;
                    self.expect(TokKind::Dot);
                    a.references = Some((table, self.require_field_name().lexeme));
                }
                "rename_from" => a.rename_from = self.require_field_name().lexeme,
                "on_delete" => a.on_delete = self.require_ident().lexeme,
                "default" => a.default = Some(self.field_literal()),
                "check" => {
                    checked = Some(self.require_field_name().lexeme);
                    let op = self.peek();
                    if matches!(
                        op,
                        TokKind::Greater
                            | TokKind::GreaterEqual
                            | TokKind::Less
                            | TokKind::LessEqual
                    ) {
                        self.advance();
                        a.check = Some((op.to_string(), self.field_literal()));
                    } else {
                        self.error(self.unexpected_token());
                    }
                }
                _ => unreachable!(),
            }
            if args {
                self.expect(TokKind::RightParenthesis);
            }
            self.expect(TokKind::RightSquare);
        }
        (a, checked)
    }

    pub(super) fn validate_field_attrs(
        &mut self,
        a: &FieldAttrs,
        checked: Option<&str>,
        field: &Ident,
        ty: &Annotation,
    ) {
        if *a == FieldAttrs::default() {
            return;
        }
        let spelling = ty.to_string();
        let base = spelling.trim_end_matches('?');
        let valid = |lit: &FieldLiteral| {
            matches!(
                (base, lit),
                ("int" | "float", FieldLiteral::Int(_))
                    | ("float", FieldLiteral::Float(_))
                    | ("str", FieldLiteral::Text(_))
                    | ("bool", FieldLiteral::Bool(_))
            )
        };
        let reason = if a.len > 0 && base != "str" {
            "len requires a string"
        } else if a.pk && spelling.ends_with('?') {
            "a primary key must be required"
        } else if a.default.as_ref().is_some_and(|v| !valid(v)) {
            "the default must match the field type"
        } else if checked.is_some_and(|n| n != field.lexeme)
            || a.check
                .as_ref()
                .is_some_and(|(_, v)| !matches!(base, "int" | "float") || !valid(v))
        {
            "compare this numeric field to a value of its type"
        } else if !a.on_delete.is_empty()
            && (a.references.is_none()
                || !matches!(a.on_delete.as_str(), "cascade" | "restrict" | "set_null")
                || (a.on_delete == "set_null" && !spelling.ends_with('?')))
        {
            "use cascade, restrict or set_null on a reference, and set_null only on optional fields"
        } else {
            return;
        };
        self.error(Misdirection {
            src: self.src(),
            at: field.location.into(),
            msg: "invalid field attribute".into(),
            label: reason.into(),
        });
    }
}
