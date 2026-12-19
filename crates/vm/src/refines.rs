// r[impl lina.refines.differential]
//! Differential backend equivalence harness for `@refines` / `law refines`.
//!
//! Executes `(fast_fn, ref_fn)` on a deterministic boundary + seeded PRNG input
//! corpus across the VM and any attached secondary [`DifferentialBackend`]
//! (such as JIT, WASM, or an external Shokado evaluator), then greedily shrinks
//! any diverging input to produce a minimal reproducible counterexample.

use compile::{CompiledRefinesSpec, RefinesParamKind};
use shared::BodyId;

use crate::{Inspect, Vm};

/// Default number of generated input trials per refinement obligation.
pub const DEFAULT_REFINES_TRIALS: usize = 64;

/// Default deterministic seed for differential input generation.
pub const DEFAULT_REFINES_SEED: u64 = 0x517c_c1b7_2722_0a95;

/// Static parity audit entry documenting how each compiler/runtime backend
/// supports `machine` and `@refines` lowering without `todo!()` or
/// `unimplemented!()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackendParityEntry {
    pub backend: &'static str,
    pub machine_support: &'static str,
    pub refines_support: &'static str,
    pub notes: &'static str,
}

/// Exhaustive static backend parity table covering all Lina backends.
pub const BACKEND_PARITY_TABLE: &[BackendParityEntry] = &[
    BackendParityEntry {
        backend: "solve",
        machine_support: "full",
        refines_support: "full",
        notes: "Dedicated solve/src/machine.rs and solve/src/refines.rs validate state, transitions, properties, and function signatures.",
    },
    BackendParityEntry {
        backend: "compile",
        machine_support: "full",
        refines_support: "full",
        notes: "Lowers machine clauses into standard IR bodies and emits MachineSpec/CompiledRefinesSpec on Program.",
    },
    BackendParityEntry {
        backend: "vm",
        machine_support: "full",
        refines_support: "full",
        notes: "Primary bounded BFS + lasso-cycle explorer and VmBackend differential runner.",
    },
    BackendParityEntry {
        backend: "jit",
        machine_support: "parity via IR bodies",
        refines_support: "hookable via DifferentialBackend",
        notes: "Consumes ordinary lowered IR/bytecode bodies; zero new opcodes required.",
    },
    BackendParityEntry {
        backend: "plgen",
        machine_support: "parity via IR bodies",
        refines_support: "hookable via DifferentialBackend",
        notes: "Lowers ordinary IR bodies with zero new opcodes; no ItemKind match.",
    },
    BackendParityEntry {
        backend: "wasmgen",
        machine_support: "parity via IR bodies",
        refines_support: "hookable via DifferentialBackend",
        notes: "Lowers ordinary IR bodies with zero new opcodes; no ItemKind match.",
    },
    BackendParityEntry {
        backend: "bcgen",
        machine_support: "parity via IR bodies",
        refines_support: "hookable via DifferentialBackend",
        notes: "Specializes ordinary bytecode chunks with zero new opcodes; no ItemKind match.",
    },
    BackendParityEntry {
        backend: "rsgen",
        machine_support: "ignored (non-fn item)",
        refines_support: "ignored (non-fn item)",
        notes: "Function-subset generator skips non-Function items cleanly without panicking.",
    },
];

/// Gc-free comparable value passed to and returned from [`DifferentialBackend`]s.
#[derive(Debug, Clone)]
pub enum RefinesValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    List(Vec<RefinesValue>),
    Other(String),
}

impl RefinesValue {
    /// Convert a [`RefinesValue`] into an [`Inspect`] snapshot for VM calls.
    pub fn to_inspect(&self) -> Inspect {
        match self {
            Self::Null => Inspect::Null,
            Self::Bool(b) => Inspect::Bool(*b),
            Self::Int(i) => Inspect::Int(*i),
            Self::Float(f) => Inspect::Float(*f),
            Self::Str(s) => Inspect::Str(s.clone()),
            Self::List(items) => Inspect::Array(items.iter().map(Self::to_inspect).collect()),
            Self::Other(s) => Inspect::Str(s.clone()),
        }
    }

    /// Convert an [`Inspect`] snapshot into a comparable [`RefinesValue`].
    pub fn from_inspect(val: &Inspect) -> Self {
        match val {
            Inspect::Null => Self::Null,
            Inspect::Bool(b) => Self::Bool(*b),
            Inspect::Int(i) => Self::Int(*i),
            Inspect::Float(f) => Self::Float(*f),
            Inspect::Str(s) => Self::Str(s.clone()),
            Inspect::Array(items) => Self::List(items.iter().map(Self::from_inspect).collect()),
            Inspect::Ints(items) => Self::List(items.iter().copied().map(Self::Int).collect()),
            Inspect::Floats(items) => Self::List(items.iter().copied().map(Self::Float).collect()),
            other => Self::Other(crate::machine::format_inspect_canonical(other)),
        }
    }

    /// Deterministic equivalence treating NaN == NaN and -0.0 == +0.0.
    pub fn equiv(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Null, Self::Null) => true,
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::Int(a), Self::Int(b)) => a == b,
            (Self::Float(a), Self::Float(b)) => {
                (a.is_nan() && b.is_nan()) || (*a == 0.0 && *b == 0.0) || (a == b)
            }
            (Self::Str(a), Self::Str(b)) => a == b,
            (Self::List(a), Self::List(b)) => {
                a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.equiv(y))
            }
            (Self::Other(a), Self::Other(b)) => a == b,
            _ => false,
        }
    }
}

impl std::fmt::Display for RefinesValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Null => f.write_str("null"),
            Self::Bool(b) => write!(f, "{b}"),
            Self::Int(i) => write!(f, "{i}"),
            Self::Float(x) => {
                if x.is_nan() {
                    f.write_str("NaN")
                } else {
                    write!(f, "{x}")
                }
            }
            Self::Str(s) => write!(f, "{s:?}"),
            Self::List(items) => {
                f.write_str("[")?;
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{item}")?;
                }
                f.write_str("]")
            }
            Self::Other(s) => f.write_str(s),
        }
    }
}

impl PartialEq for RefinesValue {
    fn eq(&self, other: &Self) -> bool {
        self.equiv(other)
    }
}

impl Eq for RefinesValue {}

/// Pluggable execution backend for differential `@refines` comparisons.
///
/// Implement this trait to compare the primary VM against JIT, WASM, or an
/// external evaluator such as `shokado-wasm`'s `skd_vm` runner.
pub trait DifferentialBackend {
    fn name(&self) -> &'static str;
    fn call(
        &mut self,
        fn_name: &str,
        body: BodyId,
        args: &[RefinesValue],
    ) -> Result<RefinesValue, String>;
}

/// Primary VM implementation of [`DifferentialBackend`].
pub struct VmBackend<'a> {
    pub vm: &'a mut Vm,
}

impl DifferentialBackend for VmBackend<'_> {
    fn name(&self) -> &'static str {
        "vm"
    }

    fn call(
        &mut self,
        _fn_name: &str,
        body: BodyId,
        args: &[RefinesValue],
    ) -> Result<RefinesValue, String> {
        let inspect_args: Vec<Inspect> = args.iter().map(RefinesValue::to_inspect).collect();
        self.vm
            .call_body_inspect(body, &inspect_args)
            .map(|v| RefinesValue::from_inspect(&v))
            .map_err(|e| e.to_string())
    }
}

/// Minimal reproducible divergence discovered by differential testing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RefinesDivergence {
    pub backend_a: String,
    pub backend_b: String,
    pub args: Vec<RefinesValue>,
    pub out_a: String,
    pub out_b: String,
    pub shrink_steps: usize,
}

/// Verification report for one `@refines` / `law refines` obligation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RefinesReport {
    pub fast_fn: String,
    pub ref_fn: String,
    pub via_law: bool,
    pub ok: bool,
    pub trials: usize,
    pub backends: Vec<String>,
    pub divergence: Option<RefinesDivergence>,
    pub error: Option<String>,
}

impl RefinesReport {
    /// Render a concise human-readable differential report.
    pub fn format_human(&self) -> String {
        if let Some(err) = &self.error {
            return format!("refines({}, {}): error — {err}", self.fast_fn, self.ref_fn);
        }
        if self.ok {
            return format!(
                "refines({}, {}): ok ({} trials across [{}])",
                self.fast_fn,
                self.ref_fn,
                self.trials,
                self.backends.join(", ")
            );
        }
        let mut out = format!(
            "refines({}, {}): FAILED after {} trial(s)",
            self.fast_fn, self.ref_fn, self.trials
        );
        if let Some(div) = &self.divergence {
            let args: Vec<String> = div.args.iter().map(ToString::to_string).collect();
            out.push_str(&format!(
                "\n  minimal input: ({})\n  {}: {}\n  {}: {}\n  shrink steps: {}",
                args.join(", "),
                div.backend_a,
                div.out_a,
                div.backend_b,
                div.out_b,
                div.shrink_steps
            ));
        }
        out
    }
}

/// Deterministic SplitMix64 PRNG for reproducible input generation.
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn gen_range_i64(&mut self, lo: i64, hi: i64) -> i64 {
        let span = (hi as i128 - lo as i128 + 1) as u64;
        lo.wrapping_add((self.next_u64() % span.max(1)) as i64)
    }
}

fn gen_value(rng: &mut SplitMix64, kind: &RefinesParamKind, trial: usize) -> RefinesValue {
    const INT_BOUNDARY: &[i64] = &[0, 1, -1, 2, -2, 7, -7, 16, -16, 100, -100, 1024, -1024];
    const FLOAT_BOUNDARY: &[f64] = &[0.0, 1.0, -1.0, 0.5, -0.5, 2.5, 10.0, -10.0];
    const STR_BOUNDARY: &[&str] = &["", "a", "ab", "lina", "0", "hello"];
    const CHARS: &[u8] = b"abcdxyz0123 ";

    match kind {
        RefinesParamKind::Int => {
            if trial < INT_BOUNDARY.len() {
                RefinesValue::Int(INT_BOUNDARY[trial])
            } else {
                RefinesValue::Int(rng.gen_range_i64(-64, 64))
            }
        }
        RefinesParamKind::Float => {
            if trial < FLOAT_BOUNDARY.len() {
                RefinesValue::Float(FLOAT_BOUNDARY[trial])
            } else {
                RefinesValue::Float((rng.gen_range_i64(-100, 100) as f64) * 0.25)
            }
        }
        RefinesParamKind::Bool => RefinesValue::Bool(trial % 2 == 1),
        RefinesParamKind::Str => {
            if trial < STR_BOUNDARY.len() {
                RefinesValue::Str(STR_BOUNDARY[trial].to_string())
            } else {
                let len = (rng.next_u64() % 8) as usize;
                let s: String = (0..len)
                    .map(|_| CHARS[(rng.next_u64() as usize) % CHARS.len()] as char)
                    .collect();
                RefinesValue::Str(s)
            }
        }
        RefinesParamKind::Unit => RefinesValue::Null,
        RefinesParamKind::List(inner) => {
            let len = if trial == 0 {
                0
            } else {
                (rng.next_u64() % 6) as usize
            };
            let items = (0..len).map(|i| gen_value(rng, inner, trial + i)).collect();
            RefinesValue::List(items)
        }
        RefinesParamKind::Unsupported(_) => RefinesValue::Null,
    }
}

fn shrink_candidates(val: &RefinesValue) -> Vec<RefinesValue> {
    match val {
        RefinesValue::Int(n) => {
            if *n == 0 {
                Vec::new()
            } else {
                let mut out = vec![RefinesValue::Int(0)];
                if *n < 0 {
                    out.push(RefinesValue::Int(n.saturating_neg()));
                }
                let half = *n / 2;
                if half != 0 && half != *n {
                    out.push(RefinesValue::Int(half));
                }
                let step = if *n > 0 { n - 1 } else { n + 1 };
                if step != 0 && step != half {
                    out.push(RefinesValue::Int(step));
                }
                out
            }
        }
        RefinesValue::Float(x) => {
            if *x == 0.0 {
                Vec::new()
            } else {
                let mut out = vec![RefinesValue::Float(0.0)];
                if *x < 0.0 {
                    out.push(RefinesValue::Float(-*x));
                }
                out.push(RefinesValue::Float(*x / 2.0));
                out
            }
        }
        RefinesValue::Bool(true) => vec![RefinesValue::Bool(false)],
        RefinesValue::Str(s) => {
            if s.is_empty() {
                Vec::new()
            } else {
                let mut out = vec![RefinesValue::Str(String::new())];
                let chars: Vec<char> = s.chars().collect();
                if chars.len() > 1 {
                    let half = chars.len() / 2;
                    out.push(RefinesValue::Str(chars[..half].iter().collect()));
                    out.push(RefinesValue::Str(chars[half..].iter().collect()));
                }
                out
            }
        }
        RefinesValue::List(items) => {
            if items.is_empty() {
                Vec::new()
            } else {
                let mut out = vec![RefinesValue::List(Vec::new())];
                if items.len() > 1 {
                    let half = items.len() / 2;
                    out.push(RefinesValue::List(items[..half].to_vec()));
                    out.push(RefinesValue::List(items[half..].to_vec()));
                }
                out
            }
        }
        _ => Vec::new(),
    }
}

/// Run a differential equivalence check between `spec.fast_fn` and `spec.ref_fn`
/// on `primary`, and optionally cross-check `fast_fn` against `secondary`.
pub fn run_refines_differential(
    spec: &CompiledRefinesSpec,
    trials: usize,
    seed: u64,
    primary: &mut dyn DifferentialBackend,
    mut secondary: Option<&mut dyn DifferentialBackend>,
) -> RefinesReport {
    let mut backends = vec![primary.name().to_string()];
    if let Some(sec) = secondary.as_deref() {
        backends.push(sec.name().to_string());
    }

    for kind in &spec.param_kinds {
        if let RefinesParamKind::Unsupported(ty_name) = kind {
            return RefinesReport {
                fast_fn: spec.fast_fn.clone(),
                ref_fn: spec.ref_fn.clone(),
                via_law: spec.via_law,
                ok: false,
                trials: 0,
                backends,
                divergence: None,
                error: Some(format!(
                    "unsupported parameter type `{ty_name}` for differential generation"
                )),
            };
        }
    }

    let mut rng = SplitMix64::new(seed);
    let total_trials = trials.max(1);

    for trial in 0..total_trials {
        let args: Vec<RefinesValue> = spec
            .param_kinds
            .iter()
            .map(|k| gen_value(&mut rng, k, trial))
            .collect();

        // Check fast_fn vs ref_fn on primary backend.
        let fast_res = primary.call(&spec.fast_fn, spec.fast_body, &args);
        let ref_res = primary.call(&spec.ref_fn, spec.ref_body, &args);
        if !results_match(&fast_res, &ref_res) {
            let (min_args, min_a, min_b, shrink_steps) = shrink_pair(args, |cand| {
                let a = primary.call(&spec.fast_fn, spec.fast_body, cand);
                let b = primary.call(&spec.ref_fn, spec.ref_body, cand);
                if results_match(&a, &b) {
                    None
                } else {
                    Some((format_result(&a), format_result(&b)))
                }
            });
            return RefinesReport {
                fast_fn: spec.fast_fn.clone(),
                ref_fn: spec.ref_fn.clone(),
                via_law: spec.via_law,
                ok: false,
                trials: trial + 1,
                backends,
                divergence: Some(RefinesDivergence {
                    backend_a: format!("{}::{}", primary.name(), spec.fast_fn),
                    backend_b: format!("{}::{}", primary.name(), spec.ref_fn),
                    args: min_args,
                    out_a: min_a,
                    out_b: min_b,
                    shrink_steps,
                }),
                error: None,
            };
        }

        // Cross-check fast_fn on primary vs secondary backend if provided.
        if let Some(sec) = secondary.as_deref_mut() {
            let sec_res = sec.call(&spec.fast_fn, spec.fast_body, &args);
            if !results_match(&fast_res, &sec_res) {
                let (min_args, min_a, min_b, shrink_steps) = shrink_pair(args, |cand| {
                    let a = primary.call(&spec.fast_fn, spec.fast_body, cand);
                    let b = sec.call(&spec.fast_fn, spec.fast_body, cand);
                    if results_match(&a, &b) {
                        None
                    } else {
                        Some((format_result(&a), format_result(&b)))
                    }
                });
                return RefinesReport {
                    fast_fn: spec.fast_fn.clone(),
                    ref_fn: spec.ref_fn.clone(),
                    via_law: spec.via_law,
                    ok: false,
                    trials: trial + 1,
                    backends,
                    divergence: Some(RefinesDivergence {
                        backend_a: format!("{}::{}", primary.name(), spec.fast_fn),
                        backend_b: format!("{}::{}", sec.name(), spec.fast_fn),
                        args: min_args,
                        out_a: min_a,
                        out_b: min_b,
                        shrink_steps,
                    }),
                    error: None,
                };
            }
        }
    }

    RefinesReport {
        fast_fn: spec.fast_fn.clone(),
        ref_fn: spec.ref_fn.clone(),
        via_law: spec.via_law,
        ok: true,
        trials: total_trials,
        backends,
        divergence: None,
        error: None,
    }
}

fn results_match(a: &Result<RefinesValue, String>, b: &Result<RefinesValue, String>) -> bool {
    match (a, b) {
        (Ok(x), Ok(y)) => x.equiv(y),
        (Err(e1), Err(e2)) => e1 == e2,
        _ => false,
    }
}

fn format_result(r: &Result<RefinesValue, String>) -> String {
    match r {
        Ok(v) => v.to_string(),
        Err(e) => format!("error({e})"),
    }
}

fn shrink_pair<F>(
    mut best_args: Vec<RefinesValue>,
    mut check: F,
) -> (Vec<RefinesValue>, String, String, usize)
where
    F: FnMut(&[RefinesValue]) -> Option<(String, String)>,
{
    let (mut best_a, mut best_b) = check(&best_args).unwrap_or_default();
    let mut steps = 0usize;
    loop {
        let mut improved = false;
        for i in 0..best_args.len() {
            for cand in shrink_candidates(&best_args[i]) {
                let mut trial = best_args.clone();
                trial[i] = cand;
                if let Some((a, b)) = check(&trial) {
                    best_args = trial;
                    best_a = a;
                    best_b = b;
                    steps += 1;
                    improved = true;
                    break;
                }
            }
            if improved {
                break;
            }
        }
        if !improved {
            break;
        }
    }
    (best_args, best_a, best_b, steps)
}

impl Vm {
    /// The compiled `@refines` / `law refines` specs loaded into this VM.
    pub fn refines(&self) -> &[CompiledRefinesSpec] {
        &self.refines
    }

    /// Run differential checks for all loaded `@refines` / `law refines` specs.
    pub fn run_refines(&mut self, filter: Option<&str>, trials: usize) -> Vec<RefinesReport> {
        let specs = self.refines.clone();
        let mut reports = Vec::new();
        for spec in specs {
            if let Some(target) = filter
                && spec.fast_fn != target
                && spec.ref_fn != target
            {
                continue;
            }
            let mut backend = VmBackend { vm: self };
            reports.push(run_refines_differential(
                &spec,
                trials,
                DEFAULT_REFINES_SEED,
                &mut backend,
                None,
            ));
        }
        reports
    }
}
