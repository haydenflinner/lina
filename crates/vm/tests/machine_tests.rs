// r[verify lina.machine.explore]
// r[verify lina.machine.counterexample]
use std::collections::BTreeMap;

use vm::{MachineStatus, explore_bounded};

#[derive(Debug, Clone, PartialEq, Eq)]
struct LightState {
    phase: &'static str,
    ticks: i64,
}

fn render_light(s: &LightState) -> String {
    format!("LightState {{ phase = {}, ticks = {} }}", s.phase, s.ticks)
}

fn fields_light(s: &LightState) -> BTreeMap<String, String> {
    let mut m = BTreeMap::new();
    m.insert("phase".to_string(), s.phase.to_string());
    m.insert("ticks".to_string(), s.ticks.to_string());
    m
}

#[test]
fn passing_safety_and_liveness_within_bounds() {
    let report = explore_bounded(
        "TrafficLight",
        32,
        16,
        || {
            Ok(vec![(
                "init".to_string(),
                LightState {
                    phase: "Red",
                    ticks: 0,
                },
            )])
        },
        vec![("advance".to_string(), |s: &LightState| {
            let next = match s.phase {
                "Red" => "Green",
                "Green" => "Yellow",
                _ => "Red",
            };
            Ok(LightState {
                phase: next,
                ticks: (s.ticks + 1) % 3,
            })
        })],
        vec![(
            "bounded".to_string(),
            (|s: &LightState| Ok(s.ticks < 3)) as fn(&LightState) -> Result<bool, String>,
        )],
        vec![(
            "reaches_green".to_string(),
            (|s: &LightState| Ok(s.phase == "Green")) as fn(&LightState) -> Result<bool, String>,
        )],
        render_light,
        fields_light,
    );
    assert_eq!(report.status, MachineStatus::Passed);
    assert!(!report.capped);
    assert_eq!(report.states_explored, 3);
    assert!(report.steps.is_empty());
}

#[test]
fn bfs_finds_shortest_safety_counterexample_with_field_diffs() {
    // Two paths reach count == 3: a short +2/+1 path (depth 2) and a slow +1/+1/+1 path (depth 3).
    #[derive(Debug, Clone)]
    struct Counter {
        count: i64,
    }
    let report = explore_bounded(
        "ShortestCounter",
        64,
        16,
        || Ok(vec![("init".to_string(), Counter { count: 0 })]),
        vec![
            (
                "inc1".to_string(),
                (|s: &Counter| Ok(Counter { count: s.count + 1 }))
                    as fn(&Counter) -> Result<Counter, String>,
            ),
            (
                "inc2".to_string(),
                (|s: &Counter| Ok(Counter { count: s.count + 2 }))
                    as fn(&Counter) -> Result<Counter, String>,
            ),
        ],
        vec![("under_3".to_string(), |s: &Counter| Ok(s.count < 3))],
        vec![],
        |s| format!("Counter {{ count = {} }}", s.count),
        |s| {
            let mut m = BTreeMap::new();
            m.insert("count".to_string(), s.count.to_string());
            m
        },
    );
    assert_eq!(report.status, MachineStatus::InvariantViolated);
    assert_eq!(report.property.as_deref(), Some("under_3"));
    assert_eq!(report.property_kind.as_deref(), Some("invariant"));
    // Initial state (depth 0) + 2 transitions (depth 2) = 3 steps total.
    assert_eq!(report.steps.len(), 3);
    assert_eq!(report.steps[0].action, "init");
    assert!(!report.steps[2].diffs.is_empty());
    assert_eq!(report.steps[2].diffs[0].field, "count");
}

#[test]
fn liveness_detects_lasso_cycle_counterexample() {
    // Init -> Wait -> Spin <-> Spin (never reaches Done).
    #[derive(Debug, Clone)]
    struct Job {
        stage: &'static str,
    }
    let report = explore_bounded(
        "StuckJob",
        32,
        16,
        || Ok(vec![("init".to_string(), Job { stage: "Init" })]),
        vec![("step".to_string(), |s: &Job| {
            let next = match s.stage {
                "Init" => "Wait",
                "Wait" => "Spin",
                "Spin" => "Retry",
                _ => "Spin",
            };
            Ok(Job { stage: next })
        })],
        vec![],
        vec![("done".to_string(), |s: &Job| Ok(s.stage == "Done"))],
        |s| format!("Job {{ stage = {} }}", s.stage),
        |s| {
            let mut m = BTreeMap::new();
            m.insert("stage".to_string(), s.stage.to_string());
            m
        },
    );
    assert_eq!(report.status, MachineStatus::EventuallyViolated);
    assert_eq!(report.property.as_deref(), Some("done"));
    assert_eq!(report.property_kind.as_deref(), Some("eventually"));
    assert!(report.cycle_start.is_some());
    assert!(report.format_human().contains("loops back to step"));
}

#[test]
fn reports_explicit_cap_instead_of_silently_passing() {
    #[derive(Debug, Clone)]
    struct Unbounded {
        n: i64,
    }
    let state_capped = explore_bounded(
        "UnboundedStates",
        4,
        100,
        || Ok(vec![("init".to_string(), Unbounded { n: 0 })]),
        vec![("inc".to_string(), |s: &Unbounded| {
            Ok(Unbounded { n: s.n + 1 })
        })],
        vec![("nonneg".to_string(), |s: &Unbounded| Ok(s.n >= 0))],
        vec![],
        |s| format!("Unbounded {{ n = {} }}", s.n),
        |_| BTreeMap::new(),
    );
    assert_eq!(state_capped.status, MachineStatus::Capped);
    assert!(state_capped.capped);
    assert_eq!(state_capped.cap_reason.as_deref(), Some("max_states=4"));
    assert!(!state_capped.status.is_ok());

    let depth_capped = explore_bounded(
        "UnboundedDepth",
        100,
        3,
        || Ok(vec![("init".to_string(), Unbounded { n: 0 })]),
        vec![("inc".to_string(), |s: &Unbounded| {
            Ok(Unbounded { n: s.n + 1 })
        })],
        vec![("nonneg".to_string(), |s: &Unbounded| Ok(s.n >= 0))],
        vec![],
        |s| format!("Unbounded {{ n = {} }}", s.n),
        |_| BTreeMap::new(),
    );
    assert_eq!(depth_capped.status, MachineStatus::Capped);
    assert!(depth_capped.capped);
    assert_eq!(depth_capped.cap_reason.as_deref(), Some("max_depth=3"));
}
