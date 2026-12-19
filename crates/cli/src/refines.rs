// r[impl lina.refines.law]
// r[impl lina.refines.differential]
//! CLI formatting and JSON emission for differential `@refines` / `law refines` checks.

use serde_json::{Value, json};
use shared::AgentDiagnostic;
use vm::{DEFAULT_REFINES_TRIALS, RefinesReport, Vm};

/// Serialize one [`RefinesReport`] into structured JSON.
pub fn report_to_json(report: &RefinesReport) -> Value {
    let divergence = report.divergence.as_ref().map(|d| {
        let args: Vec<String> = d.args.iter().map(ToString::to_string).collect();
        json!({
            "backend_a": d.backend_a,
            "backend_b": d.backend_b,
            "args": args,
            "out_a": d.out_a,
            "out_b": d.out_b,
            "shrink_steps": d.shrink_steps,
        })
    });
    json!({
        "kind": "refines",
        "fast_fn": report.fast_fn,
        "ref_fn": report.ref_fn,
        "via_law": report.via_law,
        "ok": report.ok,
        "trials": report.trials,
        "backends": report.backends,
        "divergence": divergence,
        "error": report.error,
    })
}

/// Run all loaded `@refines` / `law refines` checks (optionally filtered by `--only <fn>`).
/// Returns `(failure_count, diagnostics)`.
pub fn run_all(
    vm: &mut Vm,
    filter: Option<&str>,
    json_mode: bool,
) -> (usize, Vec<AgentDiagnostic>) {
    if vm.refines().is_empty() {
        return (0, Vec::new());
    }
    let reports = vm.run_refines(filter, DEFAULT_REFINES_TRIALS);
    let mut failures = 0usize;
    let mut diagnostics = Vec::new();
    for report in &reports {
        if json_mode {
            println!("{}", report_to_json(report));
        } else {
            eprintln!("{}", report.format_human());
        }
        if !report.ok {
            failures += 1;
            diagnostics.push(AgentDiagnostic {
                code: "refines-mismatch".into(),
                severity: "error".into(),
                span: None,
                message: report.format_human(),
                rationale: "Differential refinement check found a diverging input or error.".into(),
                spec_ref: Some("lina.refines.differential".into()),
                suggested_fix: None,
            });
        }
    }
    (failures, diagnostics)
}
