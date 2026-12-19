// r[verify lina.refines.law]
// r[verify lina.refines.differential]
use compile::{CompiledRefinesSpec, RefinesParamKind};
use shared::BodyId;
use vm::{
    BACKEND_PARITY_TABLE, DEFAULT_REFINES_SEED, DifferentialBackend, RefinesValue,
    run_refines_differential,
};

struct MockBackend {
    label: &'static str,
    buggy_threshold: Option<i64>,
}

impl DifferentialBackend for MockBackend {
    fn name(&self) -> &'static str {
        self.label
    }

    fn call(
        &mut self,
        fn_name: &str,
        _body: BodyId,
        args: &[RefinesValue],
    ) -> Result<RefinesValue, String> {
        let RefinesValue::Int(x) = args[0] else {
            return Err("expected int arg".to_string());
        };
        if fn_name == "fast_double"
            && let Some(limit) = self.buggy_threshold
            && x >= limit
        {
            return Ok(RefinesValue::Int(x * 2 + 1));
        }
        Ok(RefinesValue::Int(x * 2))
    }
}

fn sample_spec() -> CompiledRefinesSpec {
    CompiledRefinesSpec {
        fast_fn: "fast_double".to_string(),
        ref_fn: "ref_double".to_string(),
        fast_body: BodyId::ZERO,
        ref_body: BodyId::ZERO,
        param_kinds: vec![RefinesParamKind::Int],
        via_law: true,
    }
}

#[test]
fn passing_differential_refines_check() {
    let spec = sample_spec();
    let mut primary = MockBackend {
        label: "vm",
        buggy_threshold: None,
    };
    let mut secondary = MockBackend {
        label: "shokado",
        buggy_threshold: None,
    };
    let report = run_refines_differential(
        &spec,
        32,
        DEFAULT_REFINES_SEED,
        &mut primary,
        Some(&mut secondary),
    );
    assert!(report.ok);
    assert_eq!(report.trials, 32);
    assert_eq!(report.backends, vec!["vm", "shokado"]);
    assert!(report.divergence.is_none());
}

#[test]
fn failing_refines_shrinks_to_minimal_diverging_input() {
    let spec = sample_spec();
    let mut primary = MockBackend {
        label: "vm",
        buggy_threshold: Some(12),
    };
    let report = run_refines_differential(&spec, 32, DEFAULT_REFINES_SEED, &mut primary, None);
    assert!(!report.ok);
    let div = report.divergence.expect("expected divergence report");
    assert_eq!(div.args, vec![RefinesValue::Int(12)]);
    assert_eq!(div.out_a, "25");
    assert_eq!(div.out_b, "24");
}

#[test]
fn secondary_backend_divergence_is_reported() {
    let spec = sample_spec();
    let mut primary = MockBackend {
        label: "vm",
        buggy_threshold: None,
    };
    let mut secondary = MockBackend {
        label: "jit",
        buggy_threshold: Some(5),
    };
    let report = run_refines_differential(
        &spec,
        32,
        DEFAULT_REFINES_SEED,
        &mut primary,
        Some(&mut secondary),
    );
    assert!(!report.ok);
    let div = report.divergence.expect("expected secondary divergence");
    assert_eq!(div.backend_a, "vm::fast_double");
    assert_eq!(div.backend_b, "jit::fast_double");
    assert_eq!(div.args, vec![RefinesValue::Int(5)]);
}

#[test]
fn backend_parity_table_covers_all_eight_backends() {
    let names: Vec<&str> = BACKEND_PARITY_TABLE.iter().map(|e| e.backend).collect();
    for required in [
        "solve", "compile", "vm", "jit", "plgen", "wasmgen", "bcgen", "rsgen",
    ] {
        assert!(
            names.contains(&required),
            "missing backend parity entry for `{required}`"
        );
    }
}
