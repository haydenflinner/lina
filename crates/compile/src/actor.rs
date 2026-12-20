// r[impl lina.actor.region-heap]
// r[impl lina.actor.reduction-budget]
//! Lowered metadata descriptors for isolated actors and reduction budgets.
//!
//! Actors execute standard lowered IR bodies under a per-actor runtime budget,
//! requiring zero new VM opcodes across existing codegen backends.

/// Budget configuration lowered with an actor spawn descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActorBudgetConfig {
    pub quantum: u64,
    pub hard_limit: Option<u64>,
    pub heap_limit_bytes: usize,
}

impl Default for ActorBudgetConfig {
    fn default() -> Self {
        Self {
            quantum: 4_000,
            hard_limit: None,
            heap_limit_bytes: 4 << 20,
        }
    }
}

/// Compiled descriptor for one isolated actor template.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActorSpec {
    pub name: String,
    pub budget: ActorBudgetConfig,
    pub isolated_region_heap: bool,
}

impl ActorSpec {
    /// Construct a default isolated actor descriptor.
    pub fn new(name: impl Into<String>, budget: ActorBudgetConfig) -> Self {
        Self {
            name: name.into(),
            budget: budget,
            isolated_region_heap: true,
        }
    }
}
