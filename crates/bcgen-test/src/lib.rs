//! Support crate for the bcgen parity tests. `generated::<fixture>` modules are
//! emitted by `build.rs` from `fixtures/*.mimas`; `natives` is the shared
//! native table (see `natives.rs`).

pub mod natives {
    include!("../natives.rs");
}

pub mod generated {
    pub mod basic {
        include!(concat!(env!("OUT_DIR"), "/basic.rs"));
    }
    pub mod deep {
        include!(concat!(env!("OUT_DIR"), "/deep.rs"));
    }
    pub mod cold {
        include!(concat!(env!("OUT_DIR"), "/cold.rs"));
    }
    pub mod mixed {
        include!(concat!(env!("OUT_DIR"), "/mixed.rs"));
    }
    pub mod effects {
        include!(concat!(env!("OUT_DIR"), "/effects.rs"));
    }
    pub mod effects_fault {
        include!(concat!(env!("OUT_DIR"), "/effects_fault.rs"));
    }
    pub mod pact_prim {
        include!(concat!(env!("OUT_DIR"), "/pact_prim.rs"));
    }
    pub mod show {
        include!(concat!(env!("OUT_DIR"), "/show.rs"));
    }
    pub mod same_size_a {
        include!(concat!(env!("OUT_DIR"), "/same_size_a.rs"));
    }
    pub mod same_size_b {
        include!(concat!(env!("OUT_DIR"), "/same_size_b.rs"));
    }
    pub mod raise_mono {
        include!(concat!(env!("OUT_DIR"), "/raise_mono.rs"));
    }
    pub mod raise_plain {
        include!(concat!(env!("OUT_DIR"), "/raise_plain.rs"));
    }
    pub mod indirect_mono {
        include!(concat!(env!("OUT_DIR"), "/indirect_mono.rs"));
    }
    pub mod indirect_plain {
        include!(concat!(env!("OUT_DIR"), "/indirect_plain.rs"));
    }
    pub mod caught_many {
        include!(concat!(env!("OUT_DIR"), "/caught_many.rs"));
    }
    pub mod bulk_collect {
        include!(concat!(env!("OUT_DIR"), "/bulk_collect.rs"));
    }
    pub mod rem_parity {
        include!(concat!(env!("OUT_DIR"), "/rem_parity.rs"));
    }
}
