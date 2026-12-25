//! Typed pact effects, lowered by evidence passing at parse.
//!
//! A `fn` may name pacts in a trailing `needs { … }` clause beside the
//! built-in effect bits: `fn save_note(path: str) -> int needs { Fs, Clock }
//! { … }`. Each pact becomes one hidden, pact-bounded parameter, the
//! handler (the *evidence*):
//!
//! ```lina
//! fn save_note<__FxFs: Fs, __FxClock: Clock>(path: str, __fx_Fs: __FxFs, __fx_Clock: __FxClock) -> int { … }
//! ```
//!
//! Inside the body, `Fs::read(p)` is an effect call: it reads
//! `__fx_Fs.read(p)`. A call to a fn whose `needs` names pacts gets the
//! handlers in scope appended as arguments. `with Fs = MemFs::new() { … }`
//! binds `__fx_Fs` for its body, so it discharges `Fs` there. A pact with no
//! handler in scope is a parse error that names it (`Net` not in needs):
//! the check is lexical, so it needs no solve.
//!
//! The handler parameter is generic, so a `with` that installs a concrete
//! type hands each callee a value of that type. `compile::with_mono` then
//! specializes the callee per handler type: `__fx_Fs.read(p)` becomes a
//! direct call, with no pact dispatch.
//!
//! Callees are found by a token prescan, so a call may sit above the `fn`
//! it calls. The prescan sees one source: a kit spliced in with `use
//! "kit"` counts, a module parsed on its own does not.
//!
//! r[impl lina.fx.fn-needs] r[impl lina.fx.pact-effect] r[impl lina.fx.with-discharge]

use super::*;

/// The name a pact's handler parameter binds: `__fx_Fs` for `Fs` and for
/// `std::io::Fs`.
pub fn evidence(pact: &str) -> String {
    format!("__fx_{}", last_segment(pact))
}

/// The hidden type parameter a pact's handler parameter is typed by.
pub fn evidence_ty(pact: &str) -> String {
    format!("__Fx{}", last_segment(pact))
}

fn last_segment(path: &str) -> &str {
    path.rsplit("::").next().unwrap_or(path)
}

/// Whether a name in `needs { … }`, `granting { … }` or `with … = …` is a
/// pact effect rather than a built-in bit: not one of the bit names, and
/// capitalized in its last segment (`Fs`, `std::io::Fs`).
pub fn is_pact_name(name: &str) -> bool {
    shared::Fx::named(name).is_none()
        && last_segment(name)
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_uppercase())
}

/// One lexical scope that can hold handlers.
#[derive(Debug, Clone)]
struct Frame {
    /// The pacts with a handler bound by this frame.
    pacts: Vec<String>,
    /// A `fn` frame: a lookup stops here, because a nested `fn` does not
    /// capture the enclosing fn's handlers.
    barrier: bool,
    /// The frame wrote `needs` or `with`: `P::m(…)` on a declared pact is an
    /// effect call here, not a call through the pact's name.
    effectful: bool,
}

/// What the prescan found, and the handler scopes open at the cursor.
#[derive(Debug, Clone, Default)]
pub(super) struct PactFx {
    /// The `pact` names this source declares.
    pacts: std::collections::HashSet<String>,
    /// Free `fn` name -> the pacts its `needs` names, in written order.
    fns: HashMap<String, Vec<String>>,
    /// Method name (a `fn` inside an `impl`) -> the pacts its `needs` names.
    methods: HashMap<String, Vec<String>>,
    /// Open scopes, innermost last.
    frames: Vec<Frame>,
}

impl PactFx {
    /// Reads every `pact` name and every `fn … needs { … }` signature in the
    /// token list.
    pub(super) fn scan(tokens: &[Tok<TokKind<'_>>]) -> Self {
        let mut out = Self::default();
        // `<std::log>` (`log.lina`) is parsed separately from user files, so
        // pre-seed `log_fallback`'s `needs { Log }` contract when this source
        // mentions `log_fallback` (unless it defines its own without `needs`).
        let mut saw_log_fallback = false;
        let kind = |i: usize| tokens.get(i).map(|t| t.kind());
        let mut depth: i32 = 0;
        let mut impl_bodies: Vec<i32> = vec![];
        let mut impl_head = false;
        let mut defined_log_fallback = false;
        for i in 0..tokens.len() {
            match tokens[i].kind() {
                TokKind::Ident("log_fallback") => {
                    saw_log_fallback = true;
                }
                TokKind::Pact => {
                    if let Some(TokKind::Ident(name)) = kind(i + 1) {
                        out.pacts.insert(name.to_string());
                    }
                }
                TokKind::Impl => impl_head = true,
                TokKind::LeftBrace => {
                    depth += 1;
                    if impl_head {
                        impl_bodies.push(depth);
                        impl_head = false;
                    }
                }
                TokKind::RightBrace => {
                    if impl_bodies.last() == Some(&depth) {
                        impl_bodies.pop();
                    }
                    depth -= 1;
                }
                TokKind::Fn => {
                    if let Some(TokKind::Ident(name)) = kind(i + 1)
                        && let Some(pacts) = sig_needs(tokens, i + 2)
                    {
                        let in_impl = impl_bodies.last() == Some(&depth);
                        let table = if in_impl {
                            &mut out.methods
                        } else {
                            &mut out.fns
                        };
                        if pacts.is_empty() {
                            if !in_impl && name == "log_fallback" {
                                defined_log_fallback = true;
                                table.remove(name);
                            }
                        } else {
                            if !in_impl && name == "log_fallback" {
                                defined_log_fallback = true;
                            }
                            table.insert(name.to_string(), pacts);
                        }
                    }
                }
                _ => {}
            }
        }
        if saw_log_fallback && !defined_log_fallback {
            out.fns
                .insert("log_fallback".to_string(), vec!["Log".to_string()]);
        }
        out
    }

    /// No pact effect anywhere in the source: calls pass through untouched.
    fn idle(&self) -> bool {
        self.fns.is_empty() && self.methods.is_empty() && !self.frames.iter().any(|f| f.effectful)
    }

    pub(super) fn enter_fn(&mut self, pacts: Vec<String>, effectful: bool) {
        self.frames.push(Frame {
            pacts,
            barrier: true,
            effectful,
        });
    }

    pub(super) fn enter_with(&mut self, pacts: Vec<String>) {
        self.frames.push(Frame {
            pacts,
            barrier: false,
            effectful: true,
        });
    }

    pub(super) fn leave(&mut self) {
        self.frames.pop();
    }

    /// The frames the cursor can see: innermost first, up to and including
    /// the nearest `fn` frame.
    fn visible(&self) -> impl Iterator<Item = &Frame> {
        let mut done = false;
        self.frames.iter().rev().take_while(move |f| {
            let take = !done;
            done = done || f.barrier;
            take
        })
    }

    /// A handler for `pact` is in scope (by its last segment, the name the
    /// handler parameter binds).
    fn in_scope(&self, pact: &str) -> bool {
        let want = last_segment(pact);
        self.visible()
            .any(|f| f.pacts.iter().any(|p| last_segment(p) == want))
    }

    fn effectful(&self) -> bool {
        self.visible().any(|f| f.effectful)
    }
}

/// The pacts a `fn` signature's `needs { … }` names, reading from just past
/// the name. `Some(vec![])` for a signature without pacts, `None` when the
/// tokens are not a `fn` signature at all.
fn sig_needs(tokens: &[Tok<TokKind<'_>>], mut j: usize) -> Option<Vec<String>> {
    let kind = |i: usize| tokens.get(i).map(|t| t.kind());
    if kind(j) == Some(TokKind::Less) {
        let mut angle = 0i32;
        loop {
            match kind(j)? {
                TokKind::Less => angle += 1,
                TokKind::Greater => angle -= 1,
                TokKind::DoubleRightCaret => angle -= 2,
                TokKind::Eof => return None,
                _ => {}
            }
            j += 1;
            if angle <= 0 {
                break;
            }
        }
    }
    if kind(j) != Some(TokKind::LeftParenthesis) {
        return None;
    }
    let mut paren = 0i32;
    loop {
        match kind(j)? {
            TokKind::LeftParenthesis => paren += 1,
            TokKind::RightParenthesis => paren -= 1,
            TokKind::Eof => return None,
            _ => {}
        }
        j += 1;
        if paren == 0 {
            break;
        }
    }
    // the tail up to the body: a return type, `where`/`ensures`, `needs`
    let mut nest = 0i32;
    let mut prev: Option<TokKind<'_>> = None;
    loop {
        let t = kind(j)?;
        match t {
            TokKind::Ident("needs") if nest == 0 && kind(j + 1) == Some(TokKind::LeftBrace) => {
                return Some(needs_names(tokens, j + 2));
            }
            TokKind::LeftParenthesis | TokKind::LeftSquare => nest += 1,
            TokKind::RightParenthesis | TokKind::RightSquare => nest -= 1,
            // the body: the signature named no pacts
            TokKind::LeftBrace if nest == 0 && prev != Some(TokKind::Arrow) => {
                return Some(vec![]);
            }
            // a `{K: V}` map type in the return annotation
            TokKind::LeftBrace => {
                let mut brace = 0i32;
                loop {
                    match kind(j)? {
                        TokKind::LeftBrace => brace += 1,
                        TokKind::RightBrace => brace -= 1,
                        TokKind::Eof => return None,
                        _ => {}
                    }
                    if brace == 0 {
                        break;
                    }
                    j += 1;
                }
            }
            TokKind::SemiColon | TokKind::Eof => return None,
            _ => {}
        }
        prev = Some(t);
        j += 1;
    }
}

/// The pact names in a `needs { … }` list, from just past its `{`.
fn needs_names(tokens: &[Tok<TokKind<'_>>], mut j: usize) -> Vec<String> {
    let mut out = vec![];
    let mut cur = String::new();
    while let Some(t) = tokens.get(j).map(|t| t.kind()) {
        match t {
            TokKind::Ident(s) => cur.push_str(s),
            TokKind::DoubleColon => cur.push_str("::"),
            TokKind::Comma | TokKind::RightBrace => {
                let name = std::mem::take(&mut cur);
                if is_pact_name(&name) {
                    out.push(name);
                }
                if t == TokKind::RightBrace {
                    break;
                }
            }
            _ => break,
        }
        j += 1;
    }
    out
}

impl Parser<'_> {
    /// `a::b::C` as one name: a pact path or a built-in effect bit.
    pub(super) fn fx_path(&mut self) -> Ident {
        let mut name = self.require_ident();
        while self.at(TokKind::DoubleColon) {
            self.advance();
            let part = self.require_ident();
            name.lexeme.push_str("::");
            name.lexeme.push_str(&part.lexeme);
            name.location.span.end = part.location.span.end;
        }
        name
    }

    /// The `needs { … }` clause in a `fn` signature tail, if one is next.
    /// Each name is a built-in bit or a pact.
    // r[impl lina.fx.fn-needs]
    pub(super) fn fn_needs_clause(&mut self) -> Option<Vec<Ident>> {
        if !(self.at(TokKind::Ident("needs")) && self.nth(1) == TokKind::LeftBrace) {
            return None;
        }
        self.advance();
        self.bump(TokKind::LeftBrace);
        let names = self.list(TokKind::RightBrace, TokKind::is_ident, Self::fx_path);
        for name in &names {
            if shared::Fx::named(&name.lexeme).is_none() && !is_pact_name(&name.lexeme) {
                self.error(Expected {
                    src: self.src(),
                    at: name.location.into(),
                    what: "an effect name (`doc`, `net`, `rng`, `yield`, `io`, `time`, `inference`, `any`, `unaudited`) or a pact (`Fs`)",
                });
            }
        }
        Some(names)
    }

    /// Adds one hidden, pact-bounded handler parameter per pact in `needs`.
    /// Returns the pacts, for the body's handler scope. A fn with optional,
    /// defaulted or rest parameters is refused: handlers go in by position.
    // r[impl lina.fx.pact-effect]
    pub(super) fn add_evidence(
        &mut self,
        needs: &[Ident],
        type_params: &mut Vec<TypeParam>,
        parameters: &mut Vec<Binding>,
    ) -> Vec<String> {
        let pacts: Vec<&Ident> = needs.iter().filter(|n| is_pact_name(&n.lexeme)).collect();
        if pacts.is_empty() {
            return vec![];
        }
        if let Some(odd) = parameters
            .iter()
            .find(|p| p.optional || p.rest || p.right.is_some())
        {
            self.error(Misdirection {
                src: self.src(),
                at: odd.left.location().into(),
                msg: "a fn that `needs` a pact takes plain parameters only".into(),
                label:
                    "the pact handlers follow this list by position; drop the default, `?` or `...`"
                        .into(),
            });
        }
        let mut out = vec![];
        for pact in pacts {
            let at = pact.location;
            if out
                .iter()
                .any(|p: &String| last_segment(p) == last_segment(&pact.lexeme))
            {
                self.error(DuplicateAttribute {
                    src: self.src(),
                    at: at.into(),
                    name: format!("needs {}", pact.lexeme),
                });
                continue;
            }
            let ty = Ident::new(evidence_ty(&pact.lexeme), at);
            type_params.push(TypeParam::new(
                ty.clone(),
                vec![Bound::from(Ident::new(pact.lexeme.clone(), at))],
            ));
            let mut param = Binding::new(Pat::new(
                PatKind::Ident(Ident::new(evidence(&pact.lexeme), at)),
                at,
            ));
            param.annotation = Some(Annotation::Ty(ty));
            parameters.push(param);
            out.push(pact.lexeme.clone());
        }
        out
    }

    pub(super) fn pact_fx_enter_fn(&mut self, pacts: Vec<String>, effectful: bool) {
        self.pact_fx.enter_fn(pacts, effectful);
    }

    pub(super) fn pact_fx_enter_with(&mut self, pacts: Vec<String>) {
        self.pact_fx.enter_with(pacts);
    }

    pub(super) fn pact_fx_leave(&mut self) {
        self.pact_fx.leave();
    }

    /// The handler argument for `pact`, or an error naming the pact when no
    /// handler is in scope.
    fn evidence_arg(&mut self, pact: &str, at: Location, callee: &str) -> Argument {
        if !self.pact_fx.in_scope(pact) {
            self.error(Misdirection {
                src: self.src(),
                at: at.into(),
                msg: format!("`{pact}` not in needs: `{callee}` needs a `{pact}` handler"),
                label: format!(
                    "add `{pact}` to this fn's `needs {{ … }}`, or wrap the call in `with {pact} = … {{ … }}`"
                ),
            });
        }
        Argument {
            name: None,
            value: Expr::new(ExprKind::Ident(Ident::new(evidence(pact), at)), at),
        }
    }

    /// Rewrites one call for pact effects: a call to a fn or method whose
    /// `needs` names pacts gets their handlers appended, and `P::m(…)` on a
    /// pact `P` inside an effect scope calls the `P` handler.
    // r[impl lina.fx.with-discharge]
    pub(super) fn pact_fx_call(
        &mut self,
        left: Expr,
        mut args: Vec<Argument>,
    ) -> (Expr, Vec<Argument>) {
        if self.pact_fx.idle() {
            return (left, args);
        }
        let at = left.location();
        enum Shape {
            Free(String),
            Method(String),
            Effect(String, Ident),
            Other,
        }
        let shape = match left.kind() {
            ExprKind::Ident(id) => Shape::Free(id.lexeme.clone()),
            ExprKind::Access(Access::Dot { right, .. }) => match right.as_ident() {
                Some(m) => Shape::Method(m.lexeme.clone()),
                None => Shape::Other,
            },
            ExprKind::Access(Access::DoubleColon { left: head, right }) => match head.as_ident() {
                Some(p)
                    if (self.pact_fx.pacts.contains(&p.lexeme)
                        || self.pact_fx.in_scope(&p.lexeme))
                        && self.pact_fx.effectful() =>
                {
                    Shape::Effect(p.lexeme.clone(), right.clone())
                }
                _ => Shape::Other,
            },
            _ => Shape::Other,
        };
        match shape {
            Shape::Free(name) => {
                if let Some(needs) = self.pact_fx.fns.get(&name).cloned() {
                    for pact in needs {
                        let arg = self.evidence_arg(&pact, at, &name);
                        args.push(arg);
                    }
                }
                (left, args)
            }
            Shape::Method(name) => {
                if let Some(needs) = self.pact_fx.methods.get(&name).cloned() {
                    for pact in needs {
                        let arg = self.evidence_arg(&pact, at, &name);
                        args.push(arg);
                    }
                }
                (left, args)
            }
            Shape::Effect(pact, method) => {
                if !self.pact_fx.in_scope(&pact) {
                    self.error(Misdirection {
                        src: self.src(),
                        at: at.into(),
                        msg: format!("`{pact}` not in needs"),
                        label: format!(
                            "this fn may call `{pact}` only after naming it in `needs {{ … }}` or inside `with {pact} = … {{ … }}`"
                        ),
                    });
                    return (left, args);
                }
                let handler = Expr::new(ExprKind::Ident(Ident::new(evidence(&pact), at)), at);
                let right = Expr::new(ExprKind::Ident(method), at);
                let callee = Expr::new(
                    Access::Dot {
                        left: handler,
                        right,
                        kind: AccessKind::Direct,
                    }
                    .into(),
                    at,
                );
                (callee, args)
            }
            Shape::Other => (left, args),
        }
    }

    /// `{ let __fx_P = handler; body }`: a pact binding of a `with` region.
    /// The handler is an ordinary local, so every exit restores the outer
    /// one by scope, and the region needs no pop.
    pub(super) fn with_pact_desugar(
        &mut self,
        pact: &Ident,
        handler: Expr,
        body: Expr,
        start: usize,
    ) -> Expr {
        let name = self.ident_at(evidence(&pact.lexeme), start);
        let bind = self.synthetic_let(name, handler, start);
        self.new_expr(
            Block {
                body: vec![bind],
                yielded_expr: Some(body),
            },
            start,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pact_names_are_capitalized_non_bits() {
        assert!(is_pact_name("Fs"));
        assert!(is_pact_name("std::io::Fs"));
        assert!(!is_pact_name("net"));
        assert!(!is_pact_name("any"));
        assert!(!is_pact_name("fs"));
        assert_eq!(evidence("std::io::Fs"), "__fx_Fs");
        assert_eq!(evidence_ty("Clock"), "__FxClock");
    }
}
