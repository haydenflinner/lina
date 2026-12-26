mod utils;
mod vm;
mod bulk;
mod indices;
mod columns;
pub use columns::ColumnVm;
pub use indices::{gather, scatter};

pub use utils::*;
pub use vm::*;

mod errors;
mod val;
pub use errors::*;
pub use val::*;
pub mod adt;
pub mod anon;
pub mod api;
pub mod bc;
pub mod conversion;
pub mod freeze;
mod heap;
pub use heap::*;
pub mod mem;
pub mod region;
pub use region::{INLINE_VALUE_FIELDS, InlineStruct, RegionRef, RegionStack};
pub mod actor;
pub use actor::{
    ACTOR_BACKEND_PARITY_TABLE, ActorBackend, ActorBackendParity, ActorClock, ActorEnvelope,
    ActorError, ActorId, ActorPayload, ActorRecord, ActorRegionHeap, ActorRegionSlot, ActorRuntime,
    ActorRuntimeFixture, ActorSliceOutcome, ActorState, BudgetCheck,
    DEFAULT_ACTOR_HEAP_LIMIT_BYTES, DEFAULT_REDUCTION_BUDGET, DownEvent, ExitReason, MessageCodec,
    MonitorRef, RealClock, ReductionBudget, SchedulerSummary, Selector, Subject, SubjectId,
    TeardownReceipt, TimerId, VirtualClock, actor_backend_parity, run_vm_slice,
};
pub mod supervisor;
pub mod dbg_trace;
pub mod observer;
mod native;
pub use native::*;
pub mod fixtures;
pub use fixtures::*;
pub mod tier;
mod snapshot;
pub use snapshot::*;
mod rebind;
pub use rebind::*;
mod graph;
pub use graph::*;
pub mod machine;
pub use machine::*;
pub mod refines;
pub use refines::*;
mod math;
#[cfg(feature = "tensor")]
pub mod tensor;
pub mod units;
pub use ::glam;
pub use units::{
    Beats, Bits, Hz, Len, Px, PxDown, PxRight, PxS, PxS2, PxUp, PxX, PxY, Rad, Secs, Sheet,
    SheetDown, SheetRight, SheetX, SheetY, Spx, SpxDown, SpxRight, SpxUp, SpxX, SpxY, St, Tempo, Wpx,
    WpxDown, WpxRight, WpxUp, WpxX, WpxY,
};

// re-exports the LinaEnum / LinaStruct derives resolve against -- saves user crates from
// depending on mimas-api / mimas-shared directly.
pub use ::api::{AdtBinding, ApiAdtKind, ApiVariantFields, Registry};
pub use ::compile::{Constant, Function, Module, Type, Vis};
pub use ::macros::{LinaEnum, LinaStruct, lina, native};
pub use ::shared::{BodyId, FnHeader, Literal, Ty};
pub use conversion::{Arg, Args};

// the `#[lina]` attribute macro expands to `vm::inventory::submit!{ ... }`, so the inventory
// crate has to be reachable through `vm`. re-exporting it here means downstream crates that
// author natives only need a `vm` dependency, never a direct `inventory` one.
pub use ::inventory;

// `Vm::function_dataflow`'s return type -- re-exported so a `vm`-only dependent (the inspector,
// say) can name `vm::DataflowGraph` etc. without also depending on `mimas-compile` directly.
// `BinOp`/`UnaryOp` join them: `Api::add_bin_op`/`add_unary_op` take them as args.
pub use ::compile::{
    BinOp, DataflowEdge, DataflowError, DataflowGraph, DataflowNode, NodeKind, Program, UnaryOp,
};
// `compile_parts` in one typed-effects specialization mode on this thread,
// for hosts that hold generated bodies of the other one.
pub use ::compile::{layout_fingerprint, with_mono_mode};

/// `is_instance`: an instance of the adt, or — for the primitive sentinels
/// (`AdtId::PRIM_INT` and friends) — a value of that primitive kind, which
/// is how `impl Num for float` takes its arm in a pact dispatch chain.
/// r[impl lina.pact.primitive]
pub fn val_is_instance(v: &Val<'_>, adt: u32) -> bool {
    use shared::{AdtId, Id};
    let id = AdtId::new(adt);
    match v {
        _ if id == AdtId::PRIM_INT => matches!(v, Val::Int(_)),
        _ if id == AdtId::PRIM_FLOAT => matches!(v, Val::Float(_)),
        _ if id == AdtId::PRIM_STR => matches!(v, Val::Str(_)),
        _ if id == AdtId::PRIM_BOOL => matches!(v, Val::Bool(_)),
        _ if id == AdtId::PRIM_DEC => matches!(v, Val::Dec(_)),
        _ if id == AdtId::PRIM_LIST => {
            matches!(v, Val::Array(_) | Val::IntArray(_) | Val::FloatArray(_))
        }
        _ if id == AdtId::PRIM_DICT => matches!(v, Val::Dict(_)),
        #[cfg(feature = "dataframe")]
        _ if id == AdtId::PRIM_FRAME => matches!(v, Val::DataFrame(_)),
        Val::Instance(i) => i.0.borrow().struct_id == adt,
        Val::InlineStruct(s) => s.struct_id() == adt,
        _ => false,
    }
}
