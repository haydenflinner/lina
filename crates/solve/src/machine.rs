// r[impl lina.machine.explore]
//! Static hoisting and typechecking for `machine` model-checking items.

use crate::{
    FnRun, Result, Solver,
    components::{FnHeader, FnParam, Ty, TyExt, Vis},
    traits::{HoistCtx, HoistTarget, Query},
};
use parse::{Ident, Machine, MachinePropertyKind, errors::Misdirection};
use shared::Located;

/// Synthetic declaration name for an initial-state body.
pub fn init_dec_name(machine: &str, init: &str) -> String {
    format!("__machine_{machine}_init_{init}")
}

/// Synthetic declaration name for a transition step body.
pub fn step_dec_name(machine: &str, step: &str) -> String {
    format!("__machine_{machine}_step_{step}")
}

/// Synthetic declaration name for a safety/liveness property body.
pub fn prop_dec_name(machine: &str, kind: MachinePropertyKind, prop: &str) -> String {
    let tag = match kind {
        MachinePropertyKind::Invariant => "inv",
        MachinePropertyKind::Eventually => "evt",
    };
    format!("__machine_{machine}_{tag}_{prop}")
}

/// Hoist synthetic callable declarations for every `init`, `step`, and
/// property body inside a `machine` declaration.
pub(crate) fn hoist_machine(solver: &mut Solver, machine: &Machine, vis: Vis) -> Result<()> {
    let mname = &machine.name.lexeme;
    for init in &machine.inits {
        let mut ctx = HoistCtx::new(
            solver,
            HoistTarget::Scope,
            Some(init.id),
            init.location,
            vis,
        );
        let synth = Ident::new(init_dec_name(mname, &init.name.lexeme), init.location);
        let vid = ctx.solver.node_vid(init.body.id());
        let ty = Ty::Fn(FnHeader::new(vec![], Ty::Vid(vid), false));
        ctx.write(&synth, ty, false)?;
    }
    for step in &machine.steps {
        let mut ctx = HoistCtx::new(
            solver,
            HoistTarget::Scope,
            Some(step.id),
            step.location,
            vis,
        );
        let synth = Ident::new(step_dec_name(mname, &step.name.lexeme), step.location);
        let p_vid = ctx.solver.node_vid(step.param.left.id());
        let r_vid = ctx.solver.node_vid(step.body.id());
        let ty = Ty::Fn(FnHeader::new(
            vec![FnParam::new(None, Ty::Vid(p_vid), false)],
            Ty::Vid(r_vid),
            false,
        ));
        ctx.write(&synth, ty, false)?;
    }
    for prop in &machine.properties {
        let mut ctx = HoistCtx::new(
            solver,
            HoistTarget::Scope,
            Some(prop.id),
            prop.location,
            vis,
        );
        let synth = Ident::new(
            prop_dec_name(mname, prop.kind, &prop.name.lexeme),
            prop.location,
        );
        let p_vid = ctx.solver.node_vid(prop.param.left.id());
        let ty = Ty::Fn(FnHeader::new(
            vec![FnParam::new(None, Ty::Vid(p_vid), false)],
            Ty::Bool,
            false,
        ));
        ctx.write(&synth, ty, false)?;
    }
    Ok(())
}

/// Typecheck a `machine` declaration: state annotation, positive limits,
/// `init` expressions, `step` transitions, and `invariant`/`eventually` bodies.
pub(crate) fn solve_machine(solver: &mut Solver, machine: &Machine) -> Result<()> {
    let state_ty = Ty::from_annotation(machine.state_ty.clone(), solver)?;

    if let Some(limit) = machine.max_states
        && limit == 0
    {
        return Err(Misdirection {
            src: solver.src(machine.name.location),
            at: machine.name.location.into(),
            msg: format!("machine `{}` has `max_states: 0`", machine.name.lexeme),
            label: "set `max_states` to a positive integer".into(),
        }
        .into());
    }
    if let Some(limit) = machine.max_depth
        && limit == 0
    {
        return Err(Misdirection {
            src: solver.src(machine.name.location),
            at: machine.name.location.into(),
            msg: format!("machine `{}` has `max_depth: 0`", machine.name.lexeme),
            label: "set `max_depth` to a positive integer".into(),
        }
        .into());
    }

    // Check every `init` body yields `state_ty`.
    for init in &machine.inits {
        if !solver.touch_node(init.id) {
            continue;
        }
        solver.ribs.push_function();
        solver.fn_stack.push(FnRun {
            expected_ty: state_ty.clone(),
        });
        solver.control_flow.enter();
        solver.hint_records(&init.body, &state_ty);
        init.body.fulfill_ty(state_ty.clone(), solver)?;
        solver.fn_stack.pop();
        solver.control_flow.exit();
        solver.ribs.pop();

        let ty = Ty::Fn(FnHeader::new(vec![], state_ty.clone(), false));
        let vid = solver.node_vid(init.id);
        solver
            .register_sub(vid, ty)
            .map_err(|e| e.into_type_mismatch(solver, init.location))?;
    }

    // Check every `step` takes `state_ty` and yields `state_ty`.
    for step in &machine.steps {
        if !solver.touch_node(step.id) {
            continue;
        }
        solver.ribs.push_function();
        let param = solver.bind_parameter(&step.param)?;
        let Some(param_ident) = step.param.left.as_ident() else {
            return Err(Misdirection {
                src: solver.src(step.location),
                at: step.param.location().into(),
                msg: "machine step parameter must be an identifier".into(),
                label: "write `step name(s: State) -> State { ... }`".into(),
            }
            .into());
        };
        let mut param_ty = param.ty.clone();
        let mut expected_state = state_ty.clone();
        param_ty
            .fulfill_ty(&mut expected_state, solver)
            .map_err(|e| e.into_type_mismatch(solver, step.param.location()))?;
        solver.declare(param_ident, step.param.left.id(), state_ty.clone())?;

        let ret_ty = match &step.return_type {
            Some(ann) => {
                let mut explicit = Ty::from_annotation(ann.clone(), solver)?;
                let mut expected_ret = state_ty.clone();
                explicit
                    .fulfill_ty(&mut expected_ret, solver)
                    .map_err(|e| e.into_type_mismatch(solver, step.location))?;
                explicit
            }
            None => state_ty.clone(),
        };

        solver.fn_stack.push(FnRun {
            expected_ty: ret_ty.clone(),
        });
        solver.control_flow.enter();
        solver.hint_records(&step.body, &ret_ty);
        step.body.fulfill_ty(ret_ty.clone(), solver)?;
        solver.fn_stack.pop();
        solver.control_flow.exit();
        solver.ribs.pop();

        let p_vid = solver.node_vid(step.param.left.id());
        solver
            .register_sub(p_vid, state_ty.clone())
            .map_err(|e| e.into_type_mismatch(solver, step.param.location()))?;
        let r_vid = solver.node_vid(step.body.id());
        solver
            .register_sub(r_vid, ret_ty)
            .map_err(|e| e.into_type_mismatch(solver, step.body.location()))?;
    }

    // Check every `invariant` / `eventually` takes `state_ty` and yields `bool`.
    for prop in &machine.properties {
        if !solver.touch_node(prop.id) {
            continue;
        }
        solver.ribs.push_function();
        let param = solver.bind_parameter(&prop.param)?;
        let Some(param_ident) = prop.param.left.as_ident() else {
            return Err(Misdirection {
                src: solver.src(prop.location),
                at: prop.param.location().into(),
                msg: "machine property parameter must be an identifier".into(),
                label: "write `invariant name(s: State) -> bool { ... }`".into(),
            }
            .into());
        };
        let mut param_ty = param.ty.clone();
        let mut expected_state = state_ty.clone();
        param_ty
            .fulfill_ty(&mut expected_state, solver)
            .map_err(|e| e.into_type_mismatch(solver, prop.param.location()))?;
        solver.declare(param_ident, prop.param.left.id(), state_ty.clone())?;

        if let Some(ann) = &prop.return_type {
            let mut explicit = Ty::from_annotation(ann.clone(), solver)?;
            let mut bool_ty = Ty::Bool;
            explicit
                .fulfill_ty(&mut bool_ty, solver)
                .map_err(|e| e.into_type_mismatch(solver, prop.location))?;
        }

        solver.fn_stack.push(FnRun {
            expected_ty: Ty::Bool,
        });
        solver.control_flow.enter();
        prop.body.fulfill_ty(Ty::Bool, solver)?;
        solver.fn_stack.pop();
        solver.control_flow.exit();
        solver.ribs.pop();

        let p_vid = solver.node_vid(prop.param.left.id());
        solver
            .register_sub(p_vid, state_ty.clone())
            .map_err(|e| e.into_type_mismatch(solver, prop.param.location()))?;
    }

    Ok(())
}
