// r[impl lina.reflect.field-attributes]
use super::*;

impl<'s> Parser<'s> {
    pub(super) fn starts_field_attr(&self) -> bool {
        self.at(TokKind::At)
            && matches!(
                self.nth(1),
                TokKind::Ident(
                    "tag" | "finite" | "precision" | "pk" | "auto" | "secret" | "pii" | "no_index" | "unique"
                        | "help" | "short" | "name" | "env" | "positional" | "flatten" | "hidden"
                        | "index"
                        | "len"
                        | "bytes"
                        | "endian"
                        | "bits"
                        | "skip"
                        | "when"
                        | "magic"
                        | "check"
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
            if matches!(self.nth(1), TokKind::Ident("pii" | "secret")) {
                let attr = self.attribute();
                if !seen.insert(attr.name.lexeme.clone()) || attr.args.is_empty() {
                    self.error(Misdirection { src: self.src(), at: attr.name.location.into(),
                        msg: "invalid privacy tag".into(), label: "give each privacy tag once with its categories".into() });
                }
                if attr.name.lexeme == "secret" { a.secret = attr.args; } else { a.pii = attr.args; }
                continue;
            }
            self.bump(TokKind::At);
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
            let args = !matches!(kind, "tag" | "finite" | "pk" | "auto" | "no_index" | "unique" | "index" | "positional" | "flatten" | "hidden");
            if args {
                self.expect(TokKind::LeftParenthesis);
            }
            match kind {
                "positional" | "flatten" | "hidden" => a.keys.push((kind.into(), vec![])),
                "help" | "short" | "name" | "env" => {
                    if let TokKind::String(s) = self.peek() {
                        a.keys.push((kind.into(), vec![crate::lex::unescape_str(s, &['"'])]));
                        self.advance();
                    } else {
                        self.expected("a quoted string");
                    }
                }
                "finite" => a.finite = true,
                "precision" => {
                    if let FieldLiteral::Int(n) = self.field_literal() { a.precision = n; }
                    self.expect(TokKind::Comma);
                    if let FieldLiteral::Int(n) = self.field_literal() { a.scale = n; } else { a.scale = -1; }
                    if !(1..=65).contains(&a.precision) || !(0..=a.precision.min(30)).contains(&a.scale) {
                        self.error(Misdirection { src: self.src(), at: key.location.into(),
                            msg: "invalid precision".into(), label: "use 1 to 65 digits and a scale from 0 to the smaller of 30 and the precision".into() });
                    }
                }
                "pk" => a.pk = true,
                "auto" => a.auto = true,
                "tag" => a.tag = true,
                "unique" => a.unique = true,
                "index" => a.index = true,
                "no_index" => a.no_index = true,
                "endian" => a.endian = self.require_ident().lexeme,
                "when" => a.when = self.require_field_name().lexeme,
                "magic" => a.magic = Some(self.field_literal()),
                "len" if matches!(self.peek(), TokKind::Ident(_)) => {
                    a.len_field = self.require_field_name().lexeme;
                }
                "len" | "bytes" | "bits" | "skip" => match self.peek() {
                    TokKind::Int(n) if n > 0 => {
                        self.advance();
                        match kind {
                            "bytes" => a.bytes = n,
                            "bits" => a.bits = n,
                            "skip" => a.skip = n,
                            _ => a.len = n,
                        }
                    }
                    _ => self.error(self.unexpected_token()),
                },
                "rename_from" => a.rename_from = self.require_field_name().lexeme,
                "on_delete" => a.on_delete = self.require_ident().lexeme,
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
        let reason = if a.auto && (!a.pk || base != "int" || a.default.is_some()) {
            "auto requires an integer primary key without a default"
        } else if a.no_index && (a.references.is_none() || a.index) {
            "use no_index only on a reference without an explicit index"
        } else if !a.endian.is_empty()
            && (!matches!(a.endian.as_str(), "le" | "be")
                || !matches!(base, "int" | "float")
                || a.bits > 0)
        {
            "endian requires be or le on a byte-aligned number"
        } else if a.bits > 0 && (base != "int" || a.bits > 63 || a.bytes > 0) {
            "bits requires an integer of 1 to 63 bits without bytes"
        } else if a.bytes > 0
            && !matches!(
                (base, a.bytes),
                ("int", 1 | 2 | 4 | 8) | ("float", 4 | 8) | ("Bytes", _)
            )
        {
            "use bytes on a fixed width number or a buffer"
        } else if !a.len_field.is_empty() && (base != "Bytes" || a.bytes > 0) {
            "use a length field for a variable size Bytes buffer"
        } else if a.magic.as_ref().is_some_and(|v| {
            !matches!(
                (base, v),
                ("int", FieldLiteral::Int(_)) | ("Bytes", FieldLiteral::Text(_))
            )
        }) {
            "magic requires an integer or a text literal for Bytes"
        } else if a.finite && base != "float" {
            "finite requires a float"
        } else if a.precision > 0 && !matches!(base, "Decimal" | "std::Decimal") {
            "precision requires a Decimal"
        } else if a.len > 0 && !matches!(base, "str" | "Bytes") {
            "len requires a string or Bytes"
        } else if a.pk && spelling.ends_with('?') {
            "a primary key must be required"
        } else if matches!(base, "int" | "float" | "str" | "bool") && a.default.as_ref().is_some_and(|v| !valid(v)) {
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
