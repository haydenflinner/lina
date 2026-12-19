// r[impl lina.machine.explore]
//! IR lowering metadata for `machine` model-checking declarations.
//!
//! Each `init`, `step`, `invariant`, and `eventually` clause compiles as an
//! ordinary IR body, so every backend (`vm`, `jit`, `plgen`, `wasmgen`,
//! `bcgen`, `rsgen`) lowers it with zero new opcodes.

use crate::{BodyId, Ir};
use parse::{Machine, MachinePropertyKind};

/// One compiled callable entry belonging to a [`MachineSpec`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineEntry {
    pub name: String,
    pub body: BodyId,
}

/// Compiled model-checking descriptor carried on [`crate::Program::machines`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineSpec {
    pub name: String,
    pub max_states: u64,
    pub max_depth: u64,
    pub inits: Vec<MachineEntry>,
    pub steps: Vec<MachineEntry>,
    pub invariants: Vec<MachineEntry>,
    pub eventually: Vec<MachineEntry>,
}

/// Reserve IR body slots for every clause of a `machine` declaration.
pub(crate) fn reserve_machine_bodies(ir: &mut Ir, machine: &Machine) {
    for init in &machine.inits {
        let dec = ir.node_dec(init.id);
        ir.item_body_for(dec);
    }
    for step in &machine.steps {
        let dec = ir.node_dec(step.id);
        ir.item_body_for(dec);
    }
    for prop in &machine.properties {
        let dec = ir.node_dec(prop.id);
        ir.item_body_for(dec);
    }
}

/// Lower every clause body of a `machine` declaration and record its
/// [`MachineSpec`] on `ir.machines`.
pub(crate) fn lower_machine(ir: &mut Ir, machine: &Machine) {
    let mut inits = Vec::with_capacity(machine.inits.len());
    for init in &machine.inits {
        let dec = ir.node_dec(init.id);
        let body = ir.item_body_for(dec);
        ir.in_body(body, |ir| ir.lower_fn_body(&[], &[], &init.body));
        inits.push(MachineEntry {
            name: init.name.lexeme.clone(),
            body,
        });
    }

    let mut steps = Vec::with_capacity(machine.steps.len());
    for step in &machine.steps {
        let dec = ir.node_dec(step.id);
        let body = ir.item_body_for(dec);
        ir.in_body(body, |ir| {
            ir.lower_fn_body(std::slice::from_ref(&step.param), &[], &step.body)
        });
        steps.push(MachineEntry {
            name: step.name.lexeme.clone(),
            body,
        });
    }

    let mut invariants = Vec::new();
    let mut eventually = Vec::new();
    for prop in &machine.properties {
        let dec = ir.node_dec(prop.id);
        let body = ir.item_body_for(dec);
        ir.in_body(body, |ir| {
            ir.lower_fn_body(std::slice::from_ref(&prop.param), &[], &prop.body)
        });
        let entry = MachineEntry {
            name: prop.name.lexeme.clone(),
            body,
        };
        match prop.kind {
            MachinePropertyKind::Invariant => invariants.push(entry),
            MachinePropertyKind::Eventually => eventually.push(entry),
        }
    }

    ir.machines.push(MachineSpec {
        name: machine.name.lexeme.clone(),
        max_states: machine.state_limit(),
        max_depth: machine.depth_limit(),
        inits,
        steps,
        invariants,
        eventually,
    });
}
