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
//! `__fx_Fs.read(p)`. `with Fs = MemFs::new() { … }` binds `__fx_Fs` for its
//! body, so it discharges `Fs` there. An effect call on a pact with no
//! handler in scope is a parse error that names it (`Net` not in needs).
//!
//! A call to a fn or method whose `needs` names pacts is left as written.
//! The solver resolves the callee first and then appends the handlers in
//! scope (`solve::pact_fx::with_evidence`). Resolution, not a name table,
//! picks the callee, so the call may reach a fn of another file, and two
//! types may each have a method of one name with different `needs`.
//!
//! The handler parameter is generic, so a `with` that installs a concrete
//! type hands each callee a value of that type. `compile::with_mono` then
//! specializes the callee per handler type: `__fx_Fs.read(p)` becomes a
//! direct call, with no pact dispatch.
//!
//! r[impl lina.fx.fn-needs] r[impl lina.fx.pact-effect] r[impl lina.fx.with-discharge]

use super::*;

/// The name a pact's handler parameter binds: the written path with `::`
/// as `__`, so `Clock` is `__fx_Clock` and `a::Clock` is `__fx_a__Clock`.
/// Two pacts that share a last segment get two handlers. Which handler a
/// call takes is the solver's choice, by the pact each one resolves to
/// (`solve::pact_fx::with_evidence`).
pub fn evidence(pact: &str) -> String {
    format!("{EVIDENCE}{}", pact.replace("::", "__"))
}

/// The hidden type parameter a pact's handler parameter is typed by.
pub fn evidence_ty(pact: &str) -> String {
    format!("__Fx{}", pact.replace("::", "__"))
}

/// The prefix of every handler local.
pub const EVIDENCE: &str = "__fx_";

/// The pact path a handler local was named for: `__fx_a__Clock` is
/// `a::Clock`. `None` for any other name.
pub fn evidence_pact(local: &str) -> Option<String> {
    local
        .strip_prefix(EVIDENCE)
        .filter(|p| !p.is_empty())
        .map(|p| p.replace("__", "::"))
}

fn last_segment(path: &str) -> &str {
    path.rsplit("::").next().unwrap_or(path)
}

/// `a::b::C` as one string when `expr` is a plain name or a `::` path of
/// names.
fn path_name(expr: &Expr) -> Option<String> {
    match expr.kind() {
        ExprKind::Ident(id) => Some(id.lexeme.clone()),
        ExprKind::Access(Access::DoubleColon { left, right }) => {
            Some(format!("{}::{}", path_name(left)?, right.lexeme))
        }
        _ => None,
    }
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

/// The pacts this source declares, and the handler scopes open at the
/// cursor. Which calls take handler arguments is not decided here: the
/// solver adds them once it has resolved the callee (`solve::pact_fx`), so
/// a call reaches the fn or method it names, in this file or another.
#[derive(Debug, Clone, Default)]
pub(super) struct PactFx {
    /// The `pact` names this source declares.
    pacts: std::collections::HashSet<String>,
    /// Open scopes, innermost last.
    frames: Vec<Frame>,
}

impl PactFx {
    /// Reads every `pact` name in the token list.
    pub(super) fn scan(tokens: &[Tok<TokKind<'_>>]) -> Self {
        let mut out = Self::default();
        for (i, tok) in tokens.iter().enumerate() {
            if tok.kind() == TokKind::Pact
                && let Some(TokKind::Ident(name)) = tokens.get(i + 1).map(|t| t.kind())
            {
                out.pacts.insert(name.to_string());
            }
        }
        out
    }

    /// No effect scope is open: calls pass through untouched.
    fn idle(&self) -> bool {
        !self.frames.iter().any(|f| f.effectful)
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

    /// The pact path of the handler that `pact` names here: the innermost
    /// handler written with the same path, else, for a plain name that no
    /// `pact` of this source declares, the innermost handler with that last
    /// segment (`Clock` inside `needs { k::Clock }`). A qualified name is
    /// never matched by its last segment, so `b::Clock` cannot reach the
    /// handler of `a::Clock`.
    fn handler_for(&self, pact: &str) -> Option<String> {
        for frame in self.visible() {
            if let Some(p) = frame.pacts.iter().find(|p| p.as_str() == pact) {
                return Some(p.clone());
            }
        }
        if pact.contains("::") || self.pacts.contains(pact) {
            return None;
        }
        // the innermost frame with a match decides; two matches there
        // (`needs { a::Clock, b::Clock }`) make a plain `Clock` mean neither
        for frame in self.visible() {
            let mut hits = frame.pacts.iter().filter(|p| last_segment(p) == pact);
            if let Some(p) = hits.next() {
                return hits.next().is_none().then(|| p.clone());
            }
        }
        None
    }

    fn in_scope(&self, pact: &str) -> bool {
        self.handler_for(pact).is_some()
    }

    fn effectful(&self) -> bool {
        self.visible().any(|f| f.effectful)
    }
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
                .any(|p: &String| *p == pact.lexeme)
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

    /// Rewrites `P::m(…)` on a pact `P` inside an effect scope to a call on
    /// the `P` handler. `P` may be a path (`k::Clock::now()`, `std::io::Fs::read(p)`):
    /// the handler binds the last segment. Calls to fns and methods that
    /// `needs` pacts are left as written; the solver adds their handlers.
    // r[impl lina.fx.with-discharge]
    pub(super) fn pact_fx_call(&mut self, left: Expr, args: Vec<Argument>) -> (Expr, Vec<Argument>) {
        if self.pact_fx.idle() {
            return (left, args);
        }
        let at = left.location();
        let ExprKind::Access(Access::DoubleColon { left: head, right }) = left.kind() else {
            return (left, args);
        };
        let Some(pact) = path_name(head) else {
            return (left, args);
        };
        let declared = self.pact_fx.pacts.contains(&pact) || self.pact_fx.pacts.contains(last_segment(&pact));
        if !(is_pact_name(&pact) && (declared || self.pact_fx.in_scope(&pact)) && self.pact_fx.effectful()) {
            return (left, args);
        }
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
        let bound = self.pact_fx.handler_for(&pact).unwrap_or(pact);
        let handler = Expr::new(ExprKind::Ident(Ident::new(evidence(&bound), at)), at);
        let callee = Expr::new(
            Access::Dot {
                left: handler,
                right: Expr::new(ExprKind::Ident(right.clone()), at),
                kind: AccessKind::Direct,
            }
            .into(),
            at,
        );
        (callee, args)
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
        assert_eq!(evidence("std::io::Fs"), "__fx_std__io__Fs");
        assert_eq!(evidence_pact("__fx_std__io__Fs").as_deref(), Some("std::io::Fs"));
        assert_eq!(evidence_pact("__fx_").as_deref(), None);
        assert_eq!(evidence_ty("Clock"), "__FxClock");
    }
}
