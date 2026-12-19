// r[impl lina.machine.explore]
//! Bounded state-machine model declarations (`machine Name { ... }`).
//!
//! A `machine` block declares:
//! - `state: T` — the state type (struct, enum, tuple, or primitive)
//! - optional `max_states: N` and `max_depth: D` positive integer bounds
//! - one or more `init [name] { expr }` initial state constructors
//! - one or more `step name(s: T) [-> T] { expr }` transition actions
//! - zero or more `invariant name(s: T) [-> bool] { expr }` safety checks
//! - zero or more `eventually name(s: T) [-> bool] { expr }` liveness checks
//!
//! All keywords (`machine`, `state`, `max_states`, `max_depth`, `init`, `step`,
//! `invariant`, `eventually`) are contextual so existing identifiers keep working.

use crate::{
    Expr, Ident, IntoItem, ItemKind, NodeId, Parser,
    components::{Annotation, Binding},
    errors::Misdirection,
    lex::TokKind,
};
use shared::Location;

/// Default maximum distinct states explored before reporting a capped search.
pub const DEFAULT_MAX_STATES: u64 = 4096;

/// Default maximum transition depth explored before reporting a capped search.
pub const DEFAULT_MAX_DEPTH: u64 = 64;

/// A top-level `machine Name { ... }` declaration.
#[derive(Debug, PartialEq, Clone)]
pub struct Machine {
    pub name: Ident,
    pub state_ty: Annotation,
    pub max_states: Option<u64>,
    pub max_depth: Option<u64>,
    pub inits: Vec<MachineInit>,
    pub steps: Vec<MachineStep>,
    pub properties: Vec<MachineProperty>,
}

/// An initial-state constructor (`init [label] { expr }`).
#[derive(Debug, PartialEq, Clone)]
pub struct MachineInit {
    pub id: NodeId,
    pub name: Ident,
    pub body: Expr,
    pub location: Location,
}

/// A named state-transition action (`step name(s: State) [-> State] { expr }`).
#[derive(Debug, PartialEq, Clone)]
pub struct MachineStep {
    pub id: NodeId,
    pub name: Ident,
    pub param: Binding,
    pub return_type: Option<Annotation>,
    pub body: Expr,
    pub location: Location,
}

/// Whether a property checks safety across all reachable states or liveness
/// across every infinite path / cycle.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum MachinePropertyKind {
    Invariant,
    Eventually,
}

impl std::fmt::Display for MachinePropertyKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invariant => f.write_str("invariant"),
            Self::Eventually => f.write_str("eventually"),
        }
    }
}

/// A safety (`invariant`) or liveness (`eventually`) predicate on a state.
#[derive(Debug, PartialEq, Clone)]
pub struct MachineProperty {
    pub id: NodeId,
    pub kind: MachinePropertyKind,
    pub name: Ident,
    pub param: Binding,
    pub return_type: Option<Annotation>,
    pub body: Expr,
    pub location: Location,
}

impl Machine {
    /// Effective state-count bound used by the model checker.
    pub fn state_limit(&self) -> u64 {
        self.max_states.unwrap_or(DEFAULT_MAX_STATES)
    }

    /// Effective BFS depth bound used by the model checker.
    pub fn depth_limit(&self) -> u64 {
        self.max_depth.unwrap_or(DEFAULT_MAX_DEPTH)
    }
}

impl From<Machine> for ItemKind {
    fn from(machine: Machine) -> Self {
        Self::Machine(machine)
    }
}

impl IntoItem for Machine {}

#[mutants::skip]
impl std::fmt::Display for Machine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "machine {} {{ state: {}", self.name, self.state_ty)?;
        if let Some(n) = self.max_states {
            write!(f, " max_states: {n}")?;
        }
        if let Some(d) = self.max_depth {
            write!(f, " max_depth: {d}")?;
        }
        for init in &self.inits {
            write!(f, " init {} {}", init.name, init.body)?;
        }
        for step in &self.steps {
            write!(f, " step {}({})", step.name, step.param)?;
            if let Some(ret) = &step.return_type {
                write!(f, " -> {ret}")?;
            }
            write!(f, " {}", step.body)?;
        }
        for prop in &self.properties {
            write!(f, " {} {}({})", prop.kind, prop.name, prop.param)?;
            if let Some(ret) = &prop.return_type {
                write!(f, " -> {ret}")?;
            }
            write!(f, " {}", prop.body)?;
        }
        f.write_str(" }")
    }
}

impl<'s> Parser<'s> {
    /// Contextual lookahead for `machine Name { ... }`.
    pub(crate) fn machine_intro(&self) -> bool {
        self.at(TokKind::Ident("machine"))
            && matches!(self.nth(1), TokKind::Ident(_))
            && self.nth(2) == TokKind::LeftBrace
    }

    /// Parse a `machine Name { ... }` declaration.
    pub(crate) fn machine_decl(&mut self) -> Machine {
        let start = self.next_start();
        self.expect(TokKind::Ident("machine"));
        let name = self.require_ident();
        self.expect(TokKind::LeftBrace);

        let mut state_ty: Option<Annotation> = None;
        let mut max_states: Option<u64> = None;
        let mut max_depth: Option<u64> = None;
        let mut inits: Vec<MachineInit> = Vec::new();
        let mut steps: Vec<MachineStep> = Vec::new();
        let mut properties: Vec<MachineProperty> = Vec::new();

        while !self.at(TokKind::RightBrace) && !self.at(TokKind::Eof) {
            let clause_start = self.next_start();
            match self.peek() {
                TokKind::Ident("state") => {
                    self.advance();
                    self.expect(TokKind::Colon);
                    let ann = self.annotation();
                    if state_ty.is_some() {
                        self.error(Misdirection {
                            src: self.src(),
                            at: self.location(clause_start).into(),
                            msg: "duplicate `state:` clause in `machine`".into(),
                            label: "declare `state: T` once per machine".into(),
                        });
                    }
                    state_ty = Some(ann);
                }
                TokKind::Ident("max_states") => {
                    max_states = Some(self.parse_machine_limit("max_states", clause_start));
                }
                TokKind::Ident("max_depth") => {
                    max_depth = Some(self.parse_machine_limit("max_depth", clause_start));
                }
                TokKind::Ident("init") => {
                    self.advance();
                    let label = if matches!(self.peek(), TokKind::Ident(_)) {
                        self.require_ident()
                    } else {
                        let synth = if inits.is_empty() {
                            "init".to_string()
                        } else {
                            format!("init_{}", inits.len())
                        };
                        Ident::new(synth, self.location(clause_start))
                    };
                    let body = self.block();
                    inits.push(MachineInit {
                        id: NodeId::new(),
                        name: label,
                        body,
                        location: self.location(clause_start),
                    });
                }
                TokKind::Ident("step") => {
                    self.advance();
                    let step_name = self.require_ident();
                    let param = self.parse_machine_param(clause_start);
                    let return_type = self.eat(TokKind::Arrow).then(|| self.annotation());
                    let body = self.block();
                    steps.push(MachineStep {
                        id: NodeId::new(),
                        name: step_name,
                        param,
                        return_type,
                        body,
                        location: self.location(clause_start),
                    });
                }
                TokKind::Ident("invariant") | TokKind::Ident("eventually") => {
                    let kind = if self.at(TokKind::Ident("invariant")) {
                        MachinePropertyKind::Invariant
                    } else {
                        MachinePropertyKind::Eventually
                    };
                    self.advance();
                    let prop_name = self.require_ident();
                    let param = self.parse_machine_param(clause_start);
                    let return_type = self.eat(TokKind::Arrow).then(|| self.annotation());
                    let body = self.block();
                    properties.push(MachineProperty {
                        id: NodeId::new(),
                        kind,
                        name: prop_name,
                        param,
                        return_type,
                        body,
                        location: self.location(clause_start),
                    });
                }
                _ => {
                    self.error(Misdirection {
                        src: self.src(),
                        at: self.next_location().into(),
                        msg: "unexpected clause inside `machine`".into(),
                        label: "expected `state:`, `max_states:`, `max_depth:`, `init`, `step`, `invariant`, or `eventually`".into(),
                    });
                    self.advance();
                }
            }
            self.eat(TokKind::SemiColon);
        }

        self.expect(TokKind::RightBrace);

        let state_ty = match state_ty {
            Some(ty) => ty,
            None => {
                self.error(Misdirection {
                    src: self.src(),
                    at: self.location(start).into(),
                    msg: format!("machine `{}` is missing a `state: T` clause", name.lexeme),
                    label: "add `state: StateType` inside the machine body".into(),
                });
                Annotation::Ty(Ident::new("any", self.location(start)))
            }
        };

        if inits.is_empty() {
            self.error(Misdirection {
                src: self.src(),
                at: self.location(start).into(),
                msg: format!(
                    "machine `{}` requires at least one `init {{ ... }}` clause",
                    name.lexeme
                ),
                label: "add an initial state block".into(),
            });
        }

        Machine {
            name,
            state_ty,
            max_states,
            max_depth,
            inits,
            steps,
            properties,
        }
    }

    fn parse_machine_limit(&mut self, clause: &str, clause_start: usize) -> u64 {
        self.advance();
        self.expect(TokKind::Colon);
        match self.peek() {
            TokKind::Int(n) if n > 0 => {
                self.advance();
                n as u64
            }
            TokKind::Int(_) => {
                self.advance();
                self.error(Misdirection {
                    src: self.src(),
                    at: self.location(clause_start).into(),
                    msg: format!("`{clause}` must be a positive integer"),
                    label: "use a value >= 1".into(),
                });
                1
            }
            _ => {
                self.error(Misdirection {
                    src: self.src(),
                    at: self.next_location().into(),
                    msg: format!("`{clause}` expects a positive integer literal"),
                    label: format!("write `{clause}: 1024`"),
                });
                1
            }
        }
    }

    fn parse_machine_param(&mut self, clause_start: usize) -> Binding {
        self.expect(TokKind::LeftParenthesis);
        let param = self.binding();
        if self.eat(TokKind::Comma) {
            self.error(Misdirection {
                src: self.src(),
                at: self.location(clause_start).into(),
                msg: "machine `step` and property clauses take exactly one state parameter".into(),
                label: "remove extra parameters".into(),
            });
            while !self.at(TokKind::RightParenthesis) && !self.at(TokKind::Eof) {
                self.advance();
            }
        }
        self.expect(TokKind::RightParenthesis);
        param
    }
}
