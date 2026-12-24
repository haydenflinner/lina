// r[impl lina.machine.explore]
// r[impl lina.machine.counterexample]
//! CLI formatting and JSON emission for bounded `machine` model checking.

use serde_json::{Value, json};
use shared::AgentDiagnostic;
use vm::{MachineReport, MachineStatus, Vm};

/// Serialize one [`MachineReport`] into the structured JSON schema consumed by
/// both `--json` CLI pipelines and the Memex interactive trace visualizer.
pub fn report_to_json(report: &MachineReport) -> Value {
    let steps: Vec<Value> = report
        .steps
        .iter()
        .map(|s| {
            let diffs: Vec<Value> = s
                .diffs
                .iter()
                .map(|d| {
                    json!({
                        "field": d.field,
                        "before": d.before,
                        "after": d.after,
                    })
                })
                .collect();
            json!({
                "index": s.index,
                "action": s.action,
                "state": s.state,
                "state_fields": s.state_fields,
                "diffs": diffs,
            })
        })
        .collect();
    json!({
        "kind": "machine",
        "name": report.name,
        "status": report.status.as_str(),
        "ok": report.status.is_ok(),
        "states_explored": report.states_explored,
        "max_depth_reached": report.max_depth_reached,
        "max_states_cap": report.max_states_cap,
        "max_depth_cap": report.max_depth_cap,
        "capped": report.capped,
        "cap_reason": report.cap_reason,
        "property": report.property,
        "property_kind": report.property_kind,
        "cycle_start": report.cycle_start,
        "steps": steps,
        "error": report.error,
    })
}

/// Run all loaded `machine` checks (optionally filtered by `--only <name>`).
/// Returns `(failure_count, diagnostics, records)`: one record for each
/// machine that the search ran, as [`report_to_json`] gives it.
pub fn run_all(
    vm: &mut Vm,
    filter: Option<&str>,
    json_mode: bool,
) -> (usize, Vec<AgentDiagnostic>, Vec<Value>) {
    if vm.machines().is_empty() {
        return (0, Vec::new(), Vec::new());
    }
    let reports = vm.run_machines(filter);
    let mut failures = 0usize;
    let mut diagnostics = Vec::new();
    let mut records = Vec::new();
    for report in &reports {
        let record = report_to_json(report);
        if json_mode {
            println!("{record}");
        } else {
            eprintln!("{}", report.format_human());
        }
        records.push(record);
        if !report.status.is_ok() {
            failures += 1;
            let (code, spec_ref) = match report.status {
                MachineStatus::Capped => ("machine-capped", "lina.machine.explore"),
                MachineStatus::InvariantViolated | MachineStatus::EventuallyViolated => {
                    ("machine-counterexample", "lina.machine.counterexample")
                }
                MachineStatus::Passed => ("machine-ok", "lina.machine.explore"),
            };
            diagnostics.push(AgentDiagnostic {
                code: code.into(),
                severity: "error".into(),
                span: None,
                message: report.format_human(),
                rationale: match report.status {
                    MachineStatus::Capped => {
                        "Bounded model check hit its state or depth cap before completing; refusing to report pass.".into()
                    }
                    _ => "Bounded model check found a counterexample trace.".into(),
                },
                spec_ref: Some(spec_ref.into()),
                suggested_fix: None,
            });
        }
    }
    (failures, diagnostics, records)
}
