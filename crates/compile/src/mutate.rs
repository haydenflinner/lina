//! Mutants of Lina source, for mutation testing.
//!
//! A mutant is the source with one small bug put in: `+` for `-`, `<` for
//! `<=`, `10` for `11`, a condition negated, a branch forced, a return
//! value replaced by the default of its declared type. A test run puts
//! each mutant under the checks of the file. A mutant that fails a check
//! is killed. A mutant that passes them all survived: the checks do not
//! see that bug.
//!
//! [`mutants`] finds the sites with the parser, so a site is never inside
//! a comment, a string or a `check` line. Each mutant is one patch of the
//! text with its line and column. A patch that does not parse is dropped
//! here. The type checker judges the others: a mutant that does not check
//! is invalid, and the caller counts it apart.

// r[impl lina.test.mutate]
use parse::lex::Lexer;
use parse::{
    Access, AssignmentOp, EqualityOp, EvaluationOp, Expr, ExprKind, Item, ItemKind, Literal,
    LogicalOp, Parser, Stmt, StmtKind, UnaryOp, Visitor, walk_expr, walk_stmts,
};
use shared::{Located, Location};

/// The kind of bug a mutant puts in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Class {
    /// `+` and `-` swapped, `*` and `/` swapped (also `+=`, `-=`, `*=`, `/=`).
    Arith,
    /// A comparison moved by its boundary (`<` to `<=`) or negated (`<` to `>=`).
    Cmp,
    /// A number replaced by 0, by itself + 1, by itself - 1. `true` and
    /// `false` swapped.
    Const,
    /// A unary minus dropped, or a number negated.
    Sign,
    /// `min` and `max` swapped.
    MinMax,
    /// A range bound moved by one.
    Range,
    /// `&&` and `||` swapped, a `!` dropped.
    Logic,
    /// The condition of an `if` or a `while` negated.
    Cond,
    /// The condition of an `if` forced to `true` or `false`, and the
    /// condition of a `while` forced to `false`.
    Branch,
    /// The guard of a `match` case forced or negated.
    Guard,
    /// A returned value replaced by the default of the declared return
    /// type: `0`, `0.0`, `true`, `false` or `""`.
    Return,
}

impl Class {
    pub const ALL: [Class; 11] = [
        Class::Arith,
        Class::Cmp,
        Class::Const,
        Class::Sign,
        Class::MinMax,
        Class::Range,
        Class::Logic,
        Class::Cond,
        Class::Branch,
        Class::Guard,
        Class::Return,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Class::Arith => "arith",
            Class::Cmp => "cmp",
            Class::Const => "const",
            Class::Sign => "sign",
            Class::MinMax => "minmax",
            Class::Range => "range",
            Class::Logic => "logic",
            Class::Cond => "cond",
            Class::Branch => "branch",
            Class::Guard => "guard",
            Class::Return => "return",
        }
    }

    pub fn parse(s: &str) -> Option<Class> {
        Class::ALL.into_iter().find(|c| c.name() == s)
    }
}

/// One mutant: replace `src[start..end]` with `replacement`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mutant {
    /// Its number in the list for this source. The list is sorted by
    /// place, so the same source gives the same numbers.
    pub id: usize,
    pub class: Class,
    pub start: usize,
    pub end: usize,
    /// The text it replaces.
    pub original: String,
    pub replacement: String,
    /// 1-based line and column of `start`.
    pub line: usize,
    pub col: usize,
    /// 1-based line and column of `end`.
    pub end_line: usize,
    pub end_col: usize,
    /// The function the site is in ("" at the top level).
    pub function: String,
}

impl Mutant {
    /// The mutated source.
    pub fn apply(&self, src: &str) -> String {
        let mut out = String::with_capacity(src.len() + self.replacement.len());
        out.push_str(&src[..self.start]);
        out.push_str(&self.replacement);
        out.push_str(&src[self.end..]);
        out
    }

    /// `orig → repl`, for a report line.
    pub fn change(&self) -> String {
        let show = |s: &str| {
            if s.is_empty() {
                "(nothing)".to_string()
            } else {
                s.to_string()
            }
        };
        format!("{} → {}", show(&self.original), show(&self.replacement))
    }
}

/// What the site search left out, so a report can say what was not tried.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Skipped {
    /// An operator the parser reported whose text was not found between
    /// its operands (a comment in the gap, or a glyph spelling).
    pub unlocated: usize,
    /// Sites inside a `check` line. A mutant there changes the test, not
    /// the code under test.
    pub in_checks: usize,
    /// Patches whose result no longer parses.
    pub unparseable: usize,
    /// Patches that give the same text as an earlier one.
    pub duplicate: usize,
}

struct Raw {
    class: Class,
    start: usize,
    end: usize,
    replacement: String,
}

struct Finder<'s> {
    src: &'s str,
    raw: Vec<Raw>,
    /// Spans of `check` expressions.
    checks: Vec<(usize, usize)>,
    /// Spans of functions, with their names.
    fns: Vec<(usize, usize, String)>,
    /// Literal spans the constant class must not move by one: a range
    /// bound (the range class moves it) or a tuple index.
    no_step: Vec<(usize, usize)>,
    /// Literal spans that are not values at all (`p.0`).
    not_value: Vec<(usize, usize)>,
    unlocated: usize,
}

fn span_at(l: Location) -> Option<(usize, usize)> {
    if l.is_synthetic() || l.file_id() != 0 {
        return None;
    }
    let s = l.span();
    (s.start() <= s.end()).then_some((s.start(), s.end()))
}

fn span_of(e: &impl Located) -> Option<(usize, usize)> {
    span_at(e.location())
}

/// A number as written: digits with `,` or `_` groups, an optional
/// fraction, and what follows it (a unit, as in `3.0px`).
struct Number<'s> {
    int: Option<i64>,
    float: Option<f64>,
    hex: bool,
    unit: &'s str,
    /// The text itself, for an exponent form (`1e-12`): its negation is
    /// written from the text, so no digit is lost.
    exp: Option<&'s str>,
}

fn read_number(text: &str) -> Option<Number<'_>> {
    if let Some(h) = text.strip_prefix("0x") {
        let v = i64::from_str_radix(&h.replace('_', ""), 16).ok()?;
        return Some(Number {
            int: Some(v),
            float: None,
            hex: true,
            unit: "",
            exp: None,
        });
    }
    if text.contains(['e', 'E'])
        && text.starts_with(|c: char| c.is_ascii_digit())
        && text
            .chars()
            .all(|c| c.is_ascii_digit() || "eE.+-".contains(c))
    {
        return Some(Number {
            int: None,
            float: Some(text.parse().ok()?),
            hex: false,
            unit: "",
            exp: Some(text),
        });
    }
    let bytes = text.as_bytes();
    let mut i = 0;
    let mut dot = false;
    while i < bytes.len() {
        let c = bytes[i];
        let digit_next = bytes.get(i + 1).is_some_and(|d| d.is_ascii_digit());
        if c.is_ascii_digit() || ((c == b',' || c == b'_') && i > 0 && digit_next) {
            i += 1;
        } else if c == b'.' && !dot && i > 0 && digit_next {
            dot = true;
            i += 1;
        } else {
            break;
        }
    }
    if i == 0 {
        return None;
    }
    let digits: String = text[..i]
        .chars()
        .filter(|c| *c != ',' && *c != '_')
        .collect();
    let unit = &text[i..];
    // A unit is a name or a glyph, never more number.
    if unit.starts_with(|c: char| c.is_ascii_digit() || c == '.') {
        return None;
    }
    if dot {
        Some(Number {
            int: None,
            float: Some(digits.parse().ok()?),
            hex: false,
            unit,
            exp: None,
        })
    } else {
        Some(Number {
            int: Some(digits.parse().ok()?),
            float: None,
            hex: false,
            unit,
            exp: None,
        })
    }
}

fn float_text(f: f64) -> String {
    let s = format!("{f:?}");
    if s.contains('e') || s.contains("inf") || s.contains("NaN") {
        let fixed = format!("{f:.17}");
        let fixed = fixed.trim_end_matches('0');
        if fixed.ends_with('.') {
            format!("{fixed}0")
        } else {
            fixed.to_string()
        }
    } else {
        s
    }
}

fn number_text(n: &Number<'_>, int: Option<i64>, float: Option<f64>) -> String {
    let (body, negative) = match (int, float) {
        (Some(v), _) if n.hex && v >= 0 => (format!("0x{v:x}"), false),
        (Some(v), _) => (v.unsigned_abs().to_string(), v < 0),
        (_, Some(f)) => match n.exp {
            Some(text) if Some(-f) == n.float => (text.to_string(), true),
            _ => (float_text(f.abs()), f < 0.0),
        },
        (None, None) => (String::from("0"), false),
    };
    if negative {
        format!("(-{body}{})", n.unit)
    } else {
        format!("{body}{}", n.unit)
    }
}

/// The values of each `return` in a body.
#[derive(Default)]
struct Returns(Vec<(usize, usize)>);

impl Visitor for Returns {
    fn expr(&mut self, e: &Expr) {
        if let ExprKind::Return(r) = e.kind()
            && let Some(value) = &r.value
            && let Some(span) = span_of(value)
        {
            self.0.push(span);
        }
    }
}

impl<'s> Finder<'s> {
    /// A site the parser reported and the text did not confirm.
    fn miss(&mut self, near: &Expr) {
        // A `check` is parsed into its own negation (`!(..)`, `!=` for
        // `==`), so its operators are not in the text. No site there is
        // mutated anyway.
        if span_of(near).is_some_and(|(s, e)| {
            self.checks
                .iter()
                .any(|(start, end)| s >= *start && e <= *end)
        }) {
            return;
        }
        self.unlocated += 1;
    }

    fn push(&mut self, class: Class, start: usize, end: usize, replacement: impl Into<String>) {
        self.raw.push(Raw {
            class,
            start,
            end,
            replacement: replacement.into(),
        });
    }

    /// Where the operator spelled `op` stands between two operands. The
    /// gap may hold spaces and brackets beside it, and nothing else.
    fn between(&mut self, left: &Expr, right: &Expr, op: &str) -> Option<(usize, usize)> {
        let found = (|| {
            let (_, l_end) = span_of(left)?;
            let (r_start, _) = span_of(right)?;
            let gap = self.src.get(l_end..r_start)?;
            if gap.contains("//") || gap.contains("/*") {
                return None;
            }
            let at = gap.find(op)?;
            let rest = gap[..at].chars().chain(gap[at + op.len()..].chars());
            if rest
                .filter(|c| !c.is_whitespace() && *c != '(' && *c != ')')
                .count()
                != 0
            {
                return None;
            }
            Some((l_end + at, l_end + at + op.len()))
        })();
        if found.is_none() {
            self.miss(left);
        }
        found
    }

    fn swap(&mut self, class: Class, left: &Expr, right: &Expr, op: &str, to: &[&str]) {
        if let Some((s, e)) = self.between(left, right, op) {
            for t in to {
                self.push(class, s, e, *t);
            }
        }
    }

    /// The text of a number literal, checked against what the parser read.
    fn number_at(&self, e: &Expr) -> Option<(usize, usize, Number<'s>)> {
        let (s, end) = span_of(e)?;
        let src: &'s str = self.src;
        let n = read_number(src.get(s..end)?)?;
        Some((s, end, n))
    }

    fn literal(&mut self, e: &Expr, lit: &Literal) {
        match lit {
            Literal::True | Literal::False => {
                if let Some((s, end)) = span_of(e) {
                    let (was, to) = if matches!(lit, Literal::True) {
                        ("true", "false")
                    } else {
                        ("false", "true")
                    };
                    if self.src.get(s..end) == Some(was) {
                        self.push(Class::Const, s, end, to);
                    }
                }
            }
            Literal::Int(_) | Literal::Float(_) | Literal::Hex(_) => {
                let Some((s, end, n)) = self.number_at(e) else {
                    self.miss(e);
                    return;
                };
                if self.not_value.contains(&(s, end)) {
                    return;
                }
                let step = !self.no_step.contains(&(s, end));
                if let Some(v) = n.int {
                    if v != 0 {
                        self.push(Class::Const, s, end, number_text(&n, Some(0), None));
                        self.push(Class::Sign, s, end, number_text(&n, Some(-v), None));
                    }
                    if step {
                        self.push(Class::Const, s, end, number_text(&n, Some(v + 1), None));
                        self.push(Class::Const, s, end, number_text(&n, Some(v - 1), None));
                    }
                } else if let Some(f) = n.float {
                    if f != 0.0 {
                        self.push(Class::Const, s, end, number_text(&n, None, Some(0.0)));
                        self.push(Class::Sign, s, end, number_text(&n, None, Some(-f)));
                    }
                    if step {
                        self.push(Class::Const, s, end, number_text(&n, None, Some(f + 1.0)));
                        self.push(Class::Const, s, end, number_text(&n, None, Some(f - 1.0)));
                    }
                }
            }
            _ => {}
        }
    }

    /// A range bound moved by one: `(bound) + 1` or `(bound) - 1`, or
    /// the number itself when the bound is a plain number.
    fn bound(&mut self, e: &Expr, by: i64) {
        let Some((s, end)) = span_of(e) else { return };
        let src: &'s str = self.src;
        let Some(text) = src.get(s..end) else { return };
        let plain = read_number(text)
            .filter(|n| n.unit.is_empty() && matches!(e.kind(), ExprKind::Literal(_)));
        if let Some(n) = &plain
            && let Some(v) = n.int
        {
            let moved = number_text(n, Some(v + by), None);
            self.push(Class::Range, s, end, moved);
        } else {
            let op = if by > 0 { "+" } else { "-" };
            self.push(Class::Range, s, end, format!("(({text}) {op} 1)"));
        }
    }

    /// The condition of an `if` (`both`) or of a `while`. A forced `true`
    /// in a `while` is a loop with no end, so it is not tried.
    fn condition(&mut self, cond: &Expr, both: bool) {
        let Some((s, end)) = span_of(cond) else {
            return;
        };
        let src: &'s str = self.src;
        let Some(text) = src.get(s..end) else { return };
        // The constant class swaps a literal condition.
        if text == "true" || text == "false" {
            return;
        }
        // The logic class drops a leading `!`, which is the same change.
        let negated = matches!(cond.kind(), ExprKind::Unary(u) if matches!(u.op, UnaryOp::Not));
        if !negated {
            self.push(Class::Cond, s, end, format!("!({text})"));
        }
        self.push(Class::Branch, s, end, "false");
        if both {
            self.push(Class::Branch, s, end, "true");
        }
    }

    fn guard(&mut self, guard: &Expr) {
        let Some((s, end)) = span_of(guard) else {
            return;
        };
        let src: &'s str = self.src;
        let Some(text) = src.get(s..end) else { return };
        self.push(Class::Guard, s, end, "true");
        self.push(Class::Guard, s, end, "false");
        self.push(Class::Guard, s, end, format!("!({text})"));
    }

    /// Each returned value of a function with a declared scalar return
    /// type, replaced by the default of that type.
    fn returns(&mut self, f: &parse::Function) {
        let Some(ty) = f.return_type.as_ref().map(ToString::to_string) else {
            return;
        };
        let mut sites = Returns::default();
        walk_expr(&f.body, &mut sites);
        if let ExprKind::Block(block) = f.body.kind()
            && let Some(tail) = &block.yielded_expr
            && let Some(span) = span_of(tail)
        {
            sites.0.push(span);
        }
        let src: &'s str = self.src;
        for (s, end) in sites.0 {
            let Some(text) = src.get(s..end) else {
                continue;
            };
            let defaults: &[&str] = match ty.as_str() {
                "int" if text == "0" => &["1"],
                "int" => &["0"],
                "float" if text == "0.0" => &["1.0"],
                "float" => &["0.0"],
                "bool" => &["true", "false"],
                "str" => &["\"\""],
                _ => &[],
            };
            for value in defaults {
                if text != *value {
                    self.push(Class::Return, s, end, *value);
                }
            }
        }
    }
}

impl Visitor for Finder<'_> {
    fn item(&mut self, item: &Item) {
        match item.kind() {
            ItemKind::Tests(tests) => {
                for case in &tests.cases {
                    if let Some(span) = span_of(&case.expr) {
                        self.checks.push(span);
                    }
                }
            }
            ItemKind::Function(f) => {
                if let (Some((s, _)), Some((_, e))) = (span_at(f.name.location), span_of(&f.body)) {
                    self.fns.push((s, e, f.name.lexeme.clone()));
                }
                self.returns(f);
            }
            _ => {}
        }
    }

    fn stmt(&mut self, stmt: &Stmt) {
        let StmtKind::Assignment(a) = stmt.kind() else {
            return;
        };
        let (op, to) = match a.op {
            AssignmentOp::PlusEqual => ("+=", "-="),
            AssignmentOp::MinusEqual => ("-=", "+="),
            AssignmentOp::StarEqual => ("*=", "/="),
            AssignmentOp::SlashEqual => ("/=", "*="),
            _ => return,
        };
        self.swap(Class::Arith, &a.left, &a.right, op, &[to]);
    }

    fn expr(&mut self, e: &Expr) {
        match e.kind() {
            ExprKind::Evaluation(v) => {
                let (op, to): (&str, &[&str]) = match v.op {
                    EvaluationOp::Plus => ("+", &["-"]),
                    EvaluationOp::Minus => ("-", &["+"]),
                    // `/` on two ints gives a float, so an int product takes
                    // `~/`. The one that does not fit the types is invalid.
                    EvaluationOp::Multiply => ("*", &["/", "~/"]),
                    EvaluationOp::Divide => ("/", &["*"]),
                    EvaluationOp::Div => ("~/", &["*"]),
                    EvaluationOp::Modulo => ("mod", &["~/"]),
                    _ => return,
                };
                self.swap(Class::Arith, &v.left, &v.right, op, to);
            }
            ExprKind::Equality(q) => {
                // The first is the boundary (or the negation, for `==`),
                // the second the opposite.
                let (op, to): (&str, &[&str]) = match q.op {
                    EqualityOp::Equal => ("==", &["!="]),
                    EqualityOp::NotEqual => ("!=", &["=="]),
                    EqualityOp::Less => ("<", &["<=", ">="]),
                    EqualityOp::LessOrEqual => ("<=", &["<", ">"]),
                    EqualityOp::Greater => (">", &[">=", "<="]),
                    EqualityOp::GreaterOrEqual => (">=", &[">", "<"]),
                };
                self.swap(Class::Cmp, &q.left, &q.right, op, to);
            }
            ExprKind::Logical(l) => {
                let (op, to) = match l.op {
                    LogicalOp::And => ("&&", "||"),
                    LogicalOp::Or => ("||", "&&"),
                };
                self.swap(Class::Logic, &l.left, &l.right, op, &[to]);
            }
            ExprKind::Unary(u) => {
                let (op, class) = match u.op {
                    UnaryOp::Negative => ("-", Class::Sign),
                    UnaryOp::Not => ("!", Class::Logic),
                    _ => return,
                };
                let (Some((s, _)), Some((r, _))) = (span_of(e), span_of(&u.right)) else {
                    return;
                };
                if self.src.get(s..r).map(str::trim) == Some(op) {
                    self.push(class, s, r, "");
                } else {
                    self.miss(e);
                }
            }
            ExprKind::Range(r) => {
                for b in [&r.start, &r.end] {
                    if let (ExprKind::Literal(_), Some(span)) = (b.kind(), span_of(b)) {
                        self.no_step.push(span);
                    }
                }
                self.bound(&r.start, 1);
                self.bound(&r.end, -1);
                self.bound(&r.end, 1);
            }
            ExprKind::Access(Access::Dot { right, .. }) => {
                // `p.0`: a tuple index is a field name written as a number.
                if let (ExprKind::Literal(_), Some(span)) = (right.kind(), span_of(right)) {
                    self.not_value.push(span);
                }
            }
            ExprKind::Call(c) => {
                let name = match c.left.kind() {
                    ExprKind::Access(Access::Dot { right, .. }) => right,
                    _ => &c.left,
                };
                let Some(ident) = name.as_ident() else { return };
                let to = match ident.lexeme.as_str() {
                    "min" => "max",
                    "max" => "min",
                    _ => return,
                };
                if let Some((s, end)) = span_at(ident.location)
                    && self.src.get(s..end) == Some(ident.lexeme.as_str())
                {
                    self.push(Class::MinMax, s, end, to);
                }
            }
            ExprKind::If(i) if i.binding.is_none() => self.condition(&i.condition, true),
            ExprKind::While(w) if w.binding.is_none() => self.condition(&w.header, false),
            ExprKind::Match(m) => {
                for case in &m.cases {
                    if let Some(guard) = case.guard() {
                        self.guard(guard);
                    }
                }
            }
            ExprKind::Literal(lit) => self.literal(e, lit),
            _ => {}
        }
    }
}

/// Parses `src`. `Err` holds the first diagnostic.
fn parse_ok(src: &str) -> Result<parse::Ast, String> {
    let (ast, diags) = Parser::new(Lexer::new(src, 0, "mutant.lina".to_string())).into_ast();
    match diags.first() {
        Some(d) => Err(format!("{d}")),
        None => Ok(ast),
    }
}

/// Every mutant of `src`, in source order, and what was left out.
///
/// `classes` picks the operator classes. A site in a `check` line is
/// never mutated. A patch that no longer parses is dropped here. One
/// that parses and then fails the type checker is found by the runner,
/// which counts it as invalid.
pub fn mutants(src: &str, classes: &[Class]) -> Result<(Vec<Mutant>, Skipped), String> {
    let ast = parse_ok(src)?;
    let mut f = Finder {
        src,
        raw: Vec::new(),
        checks: Vec::new(),
        fns: Vec::new(),
        no_step: Vec::new(),
        not_value: Vec::new(),
        unlocated: 0,
    };
    // The visitor meets a parent before its children, so a range or a
    // `p.0` marks its literals before the literal itself is visited.
    walk_stmts(ast.own_stmts(), &mut f);
    let mut skipped = Skipped {
        unlocated: f.unlocated,
        ..Skipped::default()
    };
    let mut raw = std::mem::take(&mut f.raw);
    raw.retain(|r| classes.contains(&r.class));
    raw.sort_by(|a, b| {
        (a.start, a.end, a.class, &a.replacement).cmp(&(b.start, b.end, b.class, &b.replacement))
    });

    let line_starts: Vec<usize> = std::iter::once(0)
        .chain(src.match_indices('\n').map(|(i, _)| i + 1))
        .collect();
    let place = |offset: usize| {
        let line = line_starts.partition_point(|s| *s <= offset);
        let start = line_starts[line - 1];
        (
            line,
            src.get(start..offset).map_or(0, |t| t.chars().count()) + 1,
        )
    };
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for r in raw {
        if r.end > src.len() || !src.is_char_boundary(r.start) || !src.is_char_boundary(r.end) {
            skipped.unlocated += 1;
            continue;
        }
        let (line, col) = place(r.start);
        let (end_line, end_col) = place(r.end);
        let line_text = src[line_starts[line - 1]..].lines().next().unwrap_or("");
        if f.checks.iter().any(|(s, e)| r.start >= *s && r.end <= *e)
            || line_text.trim_start().starts_with("check ")
        {
            skipped.in_checks += 1;
            continue;
        }
        let original = src[r.start..r.end].to_string();
        if original == r.replacement {
            continue;
        }
        let mut m = Mutant {
            id: 0,
            class: r.class,
            start: r.start,
            end: r.end,
            original,
            replacement: r.replacement,
            line,
            col,
            end_line,
            end_col,
            function: f
                .fns
                .iter()
                .filter(|(s, e, _)| r.start >= *s && r.end <= *e)
                .min_by_key(|(s, e, _)| e - s)
                .map(|(_, _, n)| n.clone())
                .unwrap_or_default(),
        };
        let text = m.apply(src);
        if !seen.insert(text.clone()) {
            skipped.duplicate += 1;
            continue;
        }
        if parse_ok(&text).is_err() {
            skipped.unparseable += 1;
            continue;
        }
        m.id = out.len();
        out.push(m);
    }
    Ok((out, skipped))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn changes(src: &str, classes: &[Class]) -> Vec<(Class, usize, usize, String)> {
        let (list, _) = mutants(src, classes).expect("the source parses");
        list.into_iter()
            .map(|m| (m.class, m.line, m.col, m.change()))
            .collect()
    }

    // r[verify lina.test.mutate]
    #[test]
    fn arithmetic_and_comparison_flip_at_their_place() {
        let src = "fn add(a: int, b: int) -> int { a + b }\n\
                   fn less(a: int, b: int) -> bool {\n    a < b\n}\n";
        assert_eq!(
            changes(src, &[Class::Arith, Class::Cmp]),
            [
                (Class::Arith, 1, 35, "+ → -".to_string()),
                (Class::Cmp, 3, 7, "< → <=".to_string()),
                (Class::Cmp, 3, 7, "< → >=".to_string()),
            ]
        );
        let (list, skipped) = mutants(src, &[Class::Arith]).unwrap();
        assert_eq!(skipped, Skipped::default());
        assert_eq!(list[0].function, "add");
        assert_eq!((list[0].end_line, list[0].end_col), (1, 36));
        assert_eq!(
            list[0].apply(src).lines().next(),
            Some("fn add(a: int, b: int) -> int { a - b }")
        );
    }

    // r[verify lina.test.mutate]
    #[test]
    fn a_boundary_number_moves_by_one() {
        let src = "fn cap(n: int) -> int { if n > 10 { 10 } else { n } }\n";
        let moved: Vec<String> = changes(src, &[Class::Const])
            .into_iter()
            .filter(|(_, _, col, _)| *col == 32)
            .map(|(_, _, _, change)| change)
            .collect();
        assert_eq!(moved, ["10 → 0", "10 → 11", "10 → 9"]);
        let signs = changes(src, &[Class::Sign]);
        assert!(signs.contains(&(Class::Sign, 1, 32, "10 → (-10)".to_string())));
    }

    // r[verify lina.test.mutate]
    #[test]
    fn a_condition_is_negated_and_a_branch_is_forced() {
        let src = "fn sign(n: int) -> int {\n    if n < 0 { return 0 - 1 }\n    \
                   let i = 0\n    while i < n { i += 1 }\n    1\n}\n";
        assert_eq!(
            changes(src, &[Class::Cond, Class::Branch]),
            [
                (Class::Cond, 2, 8, "n < 0 → !(n < 0)".to_string()),
                (Class::Branch, 2, 8, "n < 0 → false".to_string()),
                (Class::Branch, 2, 8, "n < 0 → true".to_string()),
                (Class::Cond, 4, 11, "i < n → !(i < n)".to_string()),
                (Class::Branch, 4, 11, "i < n → false".to_string()),
            ]
        );
        // A `!` is dropped by the logic class, so the condition class
        // does not negate it again.
        let not = "fn f(a: bool) -> int { if !a { 1 } else { 2 } }\n";
        assert!(
            changes(not, &[Class::Cond]).is_empty(),
            "{:?}",
            changes(not, &[Class::Cond])
        );
        assert_eq!(
            changes(not, &[Class::Logic]),
            [(Class::Logic, 1, 27, "! → (nothing)".to_string())]
        );
    }

    // r[verify lina.test.mutate]
    #[test]
    fn a_return_takes_the_default_of_its_declared_type() {
        let src = "fn pick(a: int) -> int {\n    if a > 3 { return a }\n    a * 2\n}\n\
                   fn yes(a: int) -> bool { a > 0 }\n\
                   fn name(a: int) -> str { \"n\" }\n\
                   fn zero() -> int { 0 }\n\
                   fn loose(a: int) { a }\n";
        assert_eq!(
            changes(src, &[Class::Return]),
            [
                (Class::Return, 2, 23, "a → 0".to_string()),
                (Class::Return, 3, 5, "a * 2 → 0".to_string()),
                (Class::Return, 5, 26, "a > 0 → false".to_string()),
                (Class::Return, 5, 26, "a > 0 → true".to_string()),
                (Class::Return, 6, 26, "\"n\" → \"\"".to_string()),
                (Class::Return, 7, 20, "0 → 1".to_string()),
            ]
        );
    }

    // r[verify lina.test.mutate]
    #[test]
    fn a_match_guard_is_forced_and_negated() {
        let src = "fn kind(n: int) -> int {\n    match n {\n        x if x > 9 => 2,\n        \
                   _ => 1,\n    }\n}\n";
        assert_eq!(
            changes(src, &[Class::Guard]),
            [
                (Class::Guard, 3, 14, "x > 9 → !(x > 9)".to_string()),
                (Class::Guard, 3, 14, "x > 9 → false".to_string()),
                (Class::Guard, 3, 14, "x > 9 → true".to_string()),
            ]
        );
    }

    // r[verify lina.test.mutate]
    #[test]
    fn a_check_line_and_a_comment_have_no_mutant() {
        let src = "// a + b in a comment\nfn add(a: int, b: int) -> int { a + b }\n\
                   let label = \"a + b\"\ncheck add(1, 2) == 3\n";
        let (list, skipped) = mutants(src, &Class::ALL).unwrap();
        assert!(list.iter().all(|m| m.line == 2), "{list:?}");
        assert!(list.iter().all(|m| m.function == "add"));
        assert!(skipped.in_checks > 0, "{skipped:?}");
        // The numbers are the places in the list, in source order.
        let ids: Vec<usize> = list.iter().map(|m| m.id).collect();
        assert_eq!(ids, (0..list.len()).collect::<Vec<_>>());
        assert!(list.windows(2).all(|w| w[0].start <= w[1].start));
    }

    #[test]
    fn a_source_that_does_not_parse_is_an_error() {
        assert!(mutants("fn broken( {", &Class::ALL).is_err());
    }

    #[test]
    fn class_names_round_trip() {
        for class in Class::ALL {
            assert_eq!(Class::parse(class.name()), Some(class));
        }
        assert_eq!(Class::parse("nope"), None);
    }
}
