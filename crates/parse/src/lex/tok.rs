use crate::{Literal, UnaryOp};
use chompy::lex::TokenKind;
use std::fmt::Display;

/// An individual tok of mimas.
#[derive(Debug, PartialEq, Clone, Copy)]
pub enum TokKind<'s> {
    Match,
    Break,
    Collect,
    Return,
    Raise,
    Absolve,
    Catch,
    Try,
    Struct,
    Impl,
    Pact,
    Const,
    Pub,
    Module,
    At,
    Hash,
    Colon,
    DoubleColon,
    Dot,
    DoubleDot,
    DoubleDotEqual,
    TripleDot,
    LeftSquare,
    RightSquare,
    Enum,
    LeftBrace,
    RightBrace,
    LeftParenthesis,
    RightParenthesis,
    Comma,
    Ampersand,
    DoubleAmpersand,
    DoublePipe,
    Caret,
    Equal,
    DoubleEqual,
    BangEqual,
    Fn,
    SelfKeyword,
    Percent,
    PercentEqual,
    TildeSlash,
    TildeSlashEqual,
    Slash,
    /// `÷` — integer division, the quotient half of `/`. Binds like `*`.
    Obelus,
    Star,
    True,
    False,
    Plus,
    Minus,
    /// `±` — the plus-minus interval literal, `x ± d` / `x ± d%`.
    PlusMinus,
    Bang,
    /// The word `not` — prefix only, the same operator as a prefix `!`
    /// (never a postfix unwrap). `and`/`or` lex straight to `&&`/`||`.
    NotWord,
    Hook,
    DoubleHook,
    DoubleHookEqual,
    HookDot,
    HookLeftSquare,
    Greater,
    GreaterEqual,
    Less,
    LessEqual,
    Pipe,
    SemiColon,
    If,
    Else,
    For,
    NotIn,
    In,
    Loop,
    While,
    Let,
    PlusEqual,
    MinusEqual,
    StarEqual,
    SlashEqual,
    PipeEqual,
    AmpersandEqual,
    CaretEqual,
    /// `⊕` (also `⊻`) — xor. `^` left the operator table for identifier
    /// continuation (`x^2` is a name); the parser's misdirection teaches it.
    CircledPlus,
    /// `⊕=` (also `⊻=`).
    CircledPlusEqual,
    /// `⍲` — nand, the APL glyph; the word `nand` spells the same op.
    Nand,
    /// `⍱` — nor; the word `nor` spells the same op.
    Nor,
    // r[impl lina.op.glyphs]
    // The named operators — Julia's idea: a fixed table of mathematical
    // symbols the lexer knows and the parser ranks, with no built-in meaning.
    // `a ∧ b` is `a.wedge(b)` (or `b.rwedge(a)`) and nothing else; on a
    // primitive it is an error that names the method to write. The
    // multiplicative tier (binds like `*`): `∧` `⋅` `×` `∘` `⊠` `⊡` `∩`. The
    // additive tier (like `+`): `∨` `∪` `⊖` `⊎`.
    /// `∧` — wedge (the exterior product).
    Wedge,
    /// `∨` — vee (the regressive product, or a lattice join).
    Vee,
    /// `⋅` (also `·`) — dot (the inner product).
    DotOp,
    /// `×` — cross.
    Cross,
    /// `∘` — compose.
    Compose,
    /// `⊠` — tensor product (squared times).
    Tensor,
    /// `⊞` — boxplus (squared plus).
    SqPlus,
    /// `⊟` — boxminus (squared minus).
    SqMinus,
    /// `⊡` — the hadamard product (squared dot, the boxed `⊙`).
    SqDot,
    /// `∩` — intersect.
    Intersect,
    /// `∪` — union.
    Union,
    /// `⊖` — ominus.
    Ominus,
    /// `⊎` — uplus (a disjoint or multiset union).
    Uplus,
    /// `≈` (also typed `~=`) — approximately equal. A named operator that
    /// binds like `==`: `a ≈ b` is `a.approx(b)` (r[impl lina.op.approx]).
    Approx,
    /// `∑` `∏` `⨅` `⨆` -- a reduction is the big form of its operator; prefix, desugars to
    /// `.sum()` `.product()` `.inf()` `.sup()` (`⨅`/`⨆` are meet and join: all/min, any/max).
    Sum,
    Prod,
    Inf,
    Sup,
    /// Direction and axis glyphs: `→ ← ↑ ↓` are directions, `↔ ↕` the axes they lie on.
    RightArrow,
    LeftArrow,
    UpArrow,
    DownArrow,
    LeftRightArrow,
    UpDownArrow,
    /// `⊙` `⊗` (out of the page, into it), `⏪` `⏩` (backward, forward
    /// in time): directions. `⊗` was the tensor spelling — tensor moved to
    /// `⊠` so the physics pair `⊙`/`⊗` could read as the z axis.
    CircledDot,
    CircledTimes,
    Rewind,
    FastForward,
    // r[impl lina.query.zset.stream-ops]
    /// A prefix stream operator, `∫ s`, `∇ s`, `Δ s` or `z⁻¹ s`: the glyph
    /// as written.
    /// [`STREAM_OPS`] names the stream method each glyph calls.
    StreamOp(&'static str),
    /// `^Δ`, glued after an operand: `q^Δ` is `incremental(q)`, the
    /// incremental version of a function on Z-sets.
    Incremental,
    /// `⁺`, glued after an operand: `z⁺` is `z.added()`.
    SupPlus,
    /// `⁻`, glued after an operand: `z⁻` is `z.removed()`.
    SupMinus,
    /// `ᵀ`, glued after an operand: `Aᵀ` is `A.t()` (matrix / vector transpose).
    SupT,
    /// `‖`, on both sides of an operand: `‖z‖` is `z.size()`.
    Norm,
    /// `⋈`, the natural join: `a ⋈ b` is `a.natural_join(b)`. Binds like `*`.
    Bowtie,
    Tilde,
    Dollar,
    DoubleLeftCaret,
    DoubleRightCaret,
    Continue,
    Null,
    Use,
    Arrow,
    FatArrow,
    TyKw(TyKw),
    Ident(&'s str),
    Int(i64),
    Float(f64),
    /// A number with a unit suffix, `25kW`: the value as written and the unit text.
    Quantity(f64, &'s str),
    String(&'s str),
    FString(&'s str),
    /// `t"a {x} b"` — PEP 750-style template literal keeping interleaved text and live values.
    TString(&'s str),
    /// `tag"body"` -- an identifier glued to a string: a tagged literal (`pat"bd sd"`).
    Tagged(&'s str, &'s str),
    /// `tag"a {x} b"` -- a tagged literal whose `notation tag(t: Template)` takes a `Template`.
    TaggedTemplate(&'s str, &'s str),
    Hex(&'s str),
    Invalid(&'s str),
    /// `//` and `/* … */` — an ordinary comment. Whether it typesets as
    /// prose or stays in mono is the editor's call, not the lexer's.
    Comment(&'s str),
    /// `///` and `/** … */` — an outer doc comment; it documents the
    /// item that follows. (`/**/` stays a plain Comment — the empty
    /// block — and `/***` a LiteralComment.)
    DocComment(&'s str),
    /// `//!` and `/*! … */` — an inner doc comment; it documents the
    /// enclosing scope.
    InnerDocComment(&'s str),
    /// `////` (four slashes up) and `/***` (three stars up) — a literal
    /// comment, "commented out harder": usually dead code, so the editor
    /// keeps it in mono rather than typesetting it.
    LiteralComment(&'s str),
    /// A ```` ``` ````-fenced prose island: whole lines held verbatim,
    /// fences included. Trivia like any comment — it never reaches the
    /// AST, and at module top it is the module docstring.
    ProseIsland(&'s str),
    /// Ends every token stream the parser reads. The lexer never produces one.
    Eof,
}

#[mutants::skip]
impl Display for TokKind<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            TokKind::Match => "match",
            TokKind::Break => "break",
            TokKind::Collect => "collect",
            TokKind::Return => "return",
            TokKind::Raise => "raise",
            TokKind::Absolve => "absolve",
            TokKind::Catch => "catch",
            TokKind::Try => "try",
            TokKind::Struct => "struct",
            TokKind::Pact => "pact",
            TokKind::Impl => "impl",
            TokKind::Const => "const",
            TokKind::Pub => "pub",
            TokKind::Module => "module",
            TokKind::At => "@",
            TokKind::Hash => "#",
            TokKind::Colon => ":",
            TokKind::DoubleColon => "::",
            TokKind::Dot => ".",
            TokKind::DoubleDot => "..",
            TokKind::DoubleDotEqual => "..=",
            TokKind::TripleDot => "...",
            TokKind::LeftSquare => "[",
            TokKind::RightSquare => "]",
            TokKind::Enum => "enum",
            TokKind::LeftBrace => "{",
            TokKind::RightBrace => "}",
            TokKind::LeftParenthesis => "(",
            TokKind::RightParenthesis => ")",
            TokKind::Comma => ",",
            TokKind::Ampersand => "&",
            TokKind::DoubleAmpersand => "&&",
            TokKind::DoublePipe => "||",
            TokKind::Caret => "^",
            TokKind::Equal => "=",
            TokKind::DoubleEqual => "==",
            TokKind::BangEqual => "!=",
            TokKind::Fn => "fn",
            TokKind::SelfKeyword => "self",
            TokKind::Percent => "%",
            TokKind::PercentEqual => "%=",
            TokKind::TildeSlash => "~/",
            TokKind::TildeSlashEqual => "~/=",
            TokKind::Slash => "/",
            TokKind::Star => "*",
            TokKind::True => "true",
            TokKind::False => "false",
            TokKind::Plus => "+",
            TokKind::Minus => "-",
            TokKind::PlusMinus => "±",
            TokKind::Bang => "!",
            TokKind::NotWord => "not",
            TokKind::Hook => "?",
            TokKind::DoubleHook => "??",
            TokKind::DoubleHookEqual => "??=",
            TokKind::HookDot => "?.",
            TokKind::HookLeftSquare => "?[",
            TokKind::Greater => ">",
            TokKind::GreaterEqual => ">=",
            TokKind::Less => "<",
            TokKind::LessEqual => "<=",
            TokKind::Pipe => "|",
            TokKind::SemiColon => ";",
            TokKind::If => "if",
            TokKind::Else => "else",
            TokKind::For => "for",
            TokKind::In => "in",
            TokKind::NotIn => "!in",
            TokKind::Loop => "loop",
            TokKind::While => "while",
            TokKind::Let => "let",
            TokKind::PlusEqual => "+=",
            TokKind::MinusEqual => "-=",
            TokKind::StarEqual => "*=",
            TokKind::SlashEqual => "/=",
            TokKind::PipeEqual => "|=",
            TokKind::AmpersandEqual => "&=",
            TokKind::CaretEqual => "^=",
            TokKind::CircledPlus => "⊕",
            TokKind::CircledPlusEqual => "⊕=",
            TokKind::Obelus => "÷",
            TokKind::Nand => "⍲",
            TokKind::Nor => "⍱",
            TokKind::Wedge => "∧",
            TokKind::Approx => "≈",
            TokKind::Vee => "∨",
            TokKind::DotOp => "⋅",
            TokKind::Cross => "×",
            TokKind::Compose => "∘",
            TokKind::Tensor => "⊠",
            TokKind::SqPlus => "⊞",
            TokKind::SqMinus => "⊟",
            TokKind::SqDot => "⊡",
            TokKind::Intersect => "∩",
            TokKind::Union => "∪",
            TokKind::Ominus => "⊖",
            TokKind::Uplus => "⊎",
            TokKind::Sum => "∑",
            TokKind::Prod => "∏",
            TokKind::Inf => "⨅",
            TokKind::Sup => "⨆",
            TokKind::RightArrow => "→",
            TokKind::LeftArrow => "←",
            TokKind::UpArrow => "↑",
            TokKind::DownArrow => "↓",
            TokKind::LeftRightArrow => "↔",
            TokKind::UpDownArrow => "↕",
            TokKind::CircledDot => "⊙",
            TokKind::CircledTimes => "⊗",
            TokKind::Rewind => "⏪",
            TokKind::FastForward => "⏩",
            TokKind::StreamOp(glyph) => glyph,
            TokKind::Incremental => "^Δ",
            TokKind::SupPlus => "⁺",
            TokKind::SupMinus => "⁻",
            TokKind::SupT => "ᵀ",
            TokKind::Norm => "‖",
            TokKind::Bowtie => "⋈",
            TokKind::Tilde => "~",
            TokKind::Dollar => "$",
            TokKind::DoubleLeftCaret => "<<",
            TokKind::DoubleRightCaret => ">>",
            TokKind::Continue => "continue",
            TokKind::Null => "null",
            TokKind::Use => "use",
            TokKind::Arrow => "->",
            TokKind::FatArrow => "=>",
            TokKind::TyKw(tym) => return f.pad(&tym.to_string()),
            TokKind::Ident(iden) => iden,
            TokKind::Int(r) => return f.pad(&r.to_string()),
            TokKind::Float(r) => return f.pad(&r.to_string()),
            TokKind::Quantity(r, unit) => return f.pad(&format!("{r}{unit}")),
            TokKind::String(s) => return f.pad(&format!("\"{s}\"")),
            TokKind::FString(s) => return f.pad(&format!("f\"{s}\"")),
            TokKind::TString(s) => return f.pad(&format!("t\"{s}\"")),
            TokKind::Tagged(t, s) => return f.pad(&format!("{t}\"{s}\"")),
            TokKind::TaggedTemplate(t, s) => return f.pad(&format!("{t}\"{s}\"")),
            TokKind::Hex(hex) => hex,
            TokKind::Invalid(_) => "INVALID_TOKEN",
            TokKind::Comment(s) => return f.pad(s.as_ref()),
            TokKind::DocComment(s) => return f.pad(s.as_ref()),
            TokKind::InnerDocComment(s) => return f.pad(s.as_ref()),
            TokKind::LiteralComment(s) => return f.pad(s.as_ref()),
            TokKind::ProseIsland(s) => return f.pad(s.as_ref()),
            TokKind::Eof => return f.pad("end of input"),
        };
        f.pad(s)
    }
}

impl TokenKind for TokKind<'_> {}

// r[impl lina.query.zset.stream-ops]
/// The prefix stream operators: each glyph and the stream method it calls.
/// The lexer reads each glyph as one [`TokKind::StreamOp`] token, and the
/// parser turns `glyph s` into `s.method()`. A glyph alone, with no operand
/// after it (`∫ ∘ q`, `(∇)`), is that method as a function value. This
/// table is the one place a glyph gets its meaning: binding a glyph is one
/// row here and one in the editor's completion table
/// (`host/web/src/texglyphs.ts`). A glyph whose first character could start
/// a name (`Δ`, `z⁻¹`) is the operator only when no name character follows
/// it, so `Δt` stays a name. A glyph that starts with another row's glyph
/// comes before that row.
///
/// The names follow the finite-difference calculus (Boole, Knuth's Concrete
/// Mathematics, Box–Jenkins): `Δ` is the forward difference and `∇` the
/// backward one, which DBSP writes D. `E` is the shift, `E⁻¹` (DBSP's
/// `z⁻¹`) the delay. `E` alone stays a name, since pages use it as one
/// (`let E = …`, `Result<T, E>`), so the shift is spelled `s.shift()`.
pub const STREAM_OPS: &[(&str, &str)] = &[
    ("Δ⁻¹", "sum_before"),
    ("Δ", "forward_difference"),
    ("∇⁻¹", "integrate"),
    ("∇", "differentiate"),
    ("∫", "integrate"),
    ("z⁻¹", "delay"),
    ("E⁻¹", "delay"),
];

/// The stream method a prefix stream glyph calls (see [`STREAM_OPS`]).
pub fn stream_op_method(glyph: &str) -> Option<&'static str> {
    STREAM_OPS.iter().find(|(g, _)| *g == glyph).map(|(_, m)| *m)
}

#[derive(Debug, Copy, PartialEq, Clone)]
pub enum TyKw {
    Int,
    Float,
    Str,
    Bool,
}

#[mutants::skip]
impl std::fmt::Display for TyKw {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TyKw::Int => f.pad("int"),
            TyKw::Float => f.pad("float"),
            TyKw::Str => f.pad("str"),
            TyKw::Bool => f.pad("bool"),
        }
    }
}

// Parsing logic
impl TokKind<'_> {
    /// Text of a word keyword (or primitive type keyword) when used in a
    /// contextual member/key position (after `.`, before `:` in a record or
    /// struct field, or as a method name).
    pub fn keyword_ident(self) -> Option<&'static str> {
        match self {
            TokKind::Match => Some("match"),
            TokKind::Break => Some("break"),
            TokKind::Collect => Some("collect"),
            TokKind::Return => Some("return"),
            TokKind::Raise => Some("raise"),
            TokKind::Absolve => Some("absolve"),
            TokKind::Catch => Some("catch"),
            TokKind::Try => Some("try"),
            TokKind::Struct => Some("struct"),
            TokKind::Impl => Some("impl"),
            TokKind::Pact => Some("pact"),
            TokKind::Const => Some("const"),
            TokKind::Pub => Some("pub"),
            TokKind::Module => Some("module"),
            TokKind::Enum => Some("enum"),
            TokKind::Fn => Some("fn"),
            TokKind::SelfKeyword => Some("self"),
            TokKind::True => Some("true"),
            TokKind::False => Some("false"),
            TokKind::NotWord => Some("not"),
            TokKind::If => Some("if"),
            TokKind::Else => Some("else"),
            TokKind::For => Some("for"),
            TokKind::In => Some("in"),
            TokKind::Loop => Some("loop"),
            TokKind::While => Some("while"),
            TokKind::Let => Some("let"),
            TokKind::Continue => Some("continue"),
            TokKind::Null => Some("null"),
            TokKind::Use => Some("use"),
            TokKind::TyKw(TyKw::Int) => Some("int"),
            TokKind::TyKw(TyKw::Float) => Some("float"),
            TokKind::TyKw(TyKw::Str) => Some("str"),
            TokKind::TyKw(TyKw::Bool) => Some("bool"),
            _ => None,
        }
    }

    /// Returns if this can start a statement.
    pub(crate) fn starts_stmt(self) -> bool {
        self.is_stmt_keyword() || self.starts_expr()
    }

    /// Returns if this can start an item.
    pub(crate) fn starts_item(self) -> bool {
        matches!(
            self,
            TokKind::Pub
                | TokKind::Fn
                | TokKind::Struct
                | TokKind::Pact
                | TokKind::Enum
                | TokKind::Impl
                | TokKind::Const
                | TokKind::Use
        )
    }

    /// Returns if this can start an expression.
    pub(crate) fn starts_expr(self) -> bool {
        Literal::try_from(self).is_ok()
            || UnaryOp::try_from(self).is_ok()
            || matches!(
                self,
                TokKind::Ident(_)
                    | TokKind::Ampersand
                    | TokKind::At
                    | TokKind::NotWord
                    | TokKind::Sum
                    | TokKind::Prod
                    | TokKind::Inf
                    | TokKind::Sup
                    | TokKind::StreamOp(_)
                    | TokKind::Norm
                    | TokKind::RightArrow
                    | TokKind::LeftArrow
                    | TokKind::UpArrow
                    | TokKind::DownArrow
                    | TokKind::CircledDot
                    | TokKind::CircledTimes
                    | TokKind::Rewind
                    | TokKind::FastForward
                    | TokKind::SelfKeyword
                    | TokKind::TyKw(_)
                    | TokKind::FString(_)
                    | TokKind::TString(_)
                    | TokKind::Tagged(..)
                    | TokKind::TaggedTemplate(..)
                    | TokKind::LeftParenthesis
                    | TokKind::LeftSquare
                    | TokKind::LeftBrace
                    // Leading `.a.b` field-path selector lambda (`.user.name`).
                    // r[impl lina.cinch5.field-paths]
                    | TokKind::Dot
                    | TokKind::DoubleLeftCaret
                    | TokKind::Dollar
                    // `#1.10`, an exact literal; the parser checks a number follows
                    | TokKind::Hash
                    | TokKind::Pipe
                    | TokKind::DoublePipe
                    | TokKind::Loop
                    | TokKind::While
                    | TokKind::For
                    | TokKind::If
                    | TokKind::Match
                    | TokKind::Return
                    | TokKind::Raise
                    | TokKind::Try
                    | TokKind::Break
                    | TokKind::Collect
                    | TokKind::Continue
            )
    }

    /// Whether this can open a juxtaposition argument — atoms only: a
    /// name, a literal, or a parenthesised expression. `{`, `[`, `|`,
    /// keyword-exprs and unary heads stay out, so `Foo {` keeps its
    /// struct-literal read, `x [i]` stays an index, `f - x` stays
    /// subtraction, and `x if` stays a stray token. Operator words
    /// ([is_operator_word]) are not atoms — `x mod 2` and `a xor b` stay
    /// infix, and `a and b` / `x as int` keep their teaching errors.
    pub(crate) fn starts_juxta_arg(self) -> bool {
        !matches!(self, TokKind::Ident(name) if is_operator_word(name))
            && (Literal::try_from(self).is_ok()
                || matches!(
                    self,
                    TokKind::Ident(_) | TokKind::SelfKeyword | TokKind::LeftParenthesis
                ))
    }

    /// Returns if this can start a pattern.
    pub(crate) fn starts_pattern(self) -> bool {
        Literal::try_from(self).is_ok()
            || matches!(
                self,
                // `#` opens an atom arm (`#EmptyList =>`)
                TokKind::Ident(_) | TokKind::LeftParenthesis | TokKind::Minus | TokKind::Hash
                    // `<<...>>` opens a bit-syntax match arm
                    | TokKind::DoubleLeftCaret
                    // `str =>`, a member arm on a union (r[impl lina.union.match])
                    | TokKind::TyKw(_)
            )
    }

    /// Returns if this can start a type annotation.
    pub(crate) fn starts_annotation(self) -> bool {
        // `{float}` is the dict type too (r[impl lina.dict.type])
        matches!(
            self,
            TokKind::Ident(_)
                | TokKind::TyKw(_)
                | TokKind::Null
                | TokKind::LeftParenthesis
                | TokKind::LeftSquare
                | TokKind::LeftBrace
                // `#In`, an atom type (r[impl lina.union.atoms])
                | TokKind::Hash
                // `r: ↓`, an index position (r[impl lina.index.arrow])
                | TokKind::UpArrow
                | TokKind::DownArrow
                | TokKind::LeftArrow
                | TokKind::RightArrow
                | TokKind::UpDownArrow
                | TokKind::LeftRightArrow
        )
    }

    /// Returns if this is an identifier.
    pub(crate) fn is_ident(self) -> bool {
        matches!(self, TokKind::Ident(_))
    }

    /// Returns if this is comment trivia — `//`, `/*`, the doc comments,
    /// the literal comments and the prose islands all stay out of the
    /// grammar the same way (r[impl lina.comment.trivia]).
    pub fn is_comment(self) -> bool {
        matches!(
            self,
            TokKind::Comment(_)
                | TokKind::DocComment(_)
                | TokKind::InnerDocComment(_)
                | TokKind::LiteralComment(_)
                | TokKind::ProseIsland(_)
        )
    }

    /// Returns if this is a keyword that starts a statement wherever it shows up. Recovery
    /// never skips these.
    pub(crate) fn is_stmt_keyword(self) -> bool {
        matches!(self, TokKind::Let | TokKind::Module) || self.starts_item()
    }

    /// Returns if this closes a group.
    pub(crate) fn is_closer(self) -> bool {
        matches!(
            self,
            TokKind::RightParenthesis | TokKind::RightSquare | TokKind::RightBrace
        )
    }

    /// Returns if this is a token recovery leaves where it is, for whatever's waiting on it.
    pub(crate) fn is_anchor(self) -> bool {
        self.ends_list() || self == TokKind::Comma
    }

    /// Returns if a list that finds this where an element should start is over. These can't
    /// be part of a list unless an element takes them, so something further out is waiting
    /// for each.
    pub(crate) fn ends_list(self) -> bool {
        self.is_boundary()
            || matches!(
                self,
                TokKind::Equal
                    | TokKind::Arrow
                    | TokKind::FatArrow
                    | TokKind::LeftBrace
                    | TokKind::In
                    | TokKind::Else
            )
    }

    /// Returns if no skip inside a list runs past this.
    pub(crate) fn is_boundary(self) -> bool {
        self.ends_stmt() || self.is_closer()
    }

    /// Returns if a broken statement never runs past this.
    pub(crate) fn ends_stmt(self) -> bool {
        matches!(
            self,
            TokKind::SemiColon | TokKind::RightBrace | TokKind::Eof
        ) || self.is_stmt_keyword()
    }

    /// Whether this can close an expression — a literal, a name, `self`,
    /// a closing bracket, a postfix `!`/`?`. Used to tell a line-start
    /// `+`/`-` that continues `a` from one that starts a fresh unary
    /// statement after `{` or `;`.
    pub(crate) fn ends_expr(self) -> bool {
        Literal::try_from(self).is_ok()
            || matches!(
                self,
                TokKind::Ident(_)
                    | TokKind::SelfKeyword
                    | TokKind::RightParenthesis
                    | TokKind::RightSquare
                    | TokKind::Bang
                    | TokKind::Hook
                    | TokKind::FString(_)
                    | TokKind::TString(_)
                    | TokKind::Tagged(..)
                    | TokKind::TaggedTemplate(..)
            )
    }

    /// Whether this can appear in a `unit` decl's spec — `= 3mi`, `= 1852 m/h`,
    /// `= 12`, `= 1 m/s^2`. Used to bound the same-line token collection;
    /// `unit_spec` decides whether the collected tokens are a valid quantity.
    pub(crate) fn is_unit_spec(self) -> bool {
        matches!(
            self,
            TokKind::Int(_)
                | TokKind::Float(_)
                | TokKind::Quantity(..)
                | TokKind::Ident(_)
                | TokKind::Star
                | TokKind::Slash
                | TokKind::Caret
                | TokKind::Minus
        )
    }
}

/// Words that read as operators but lex as names — mimas's own infix
/// words (`mod`, `xor`) and other languages' (`as`, `is`, `elif`, which get
/// a teaching error). They never join a juxtaposition, as head or
/// argument. (`and`/`or`/`not` aren't names at all: they lex as the
/// `&&`/`||`/prefix-`!` operators — see the lexer's keyword table.)
pub(crate) fn is_operator_word(name: &str) -> bool {
    matches!(name, "div" | "mod" | "rem" | "xor" | "nand" | "nor" | "as" | "is" | "elif")
}
