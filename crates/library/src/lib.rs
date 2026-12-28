//! `library::std` is the standard-library install closure passed to [`vm::Vm::install_library`].
//! It registers everything explicitly (the `#[native]` fns + `#[derive(LinaEnum)]` adts) so the
//! std lib reaches every host with zero build config -- `library::std` directly names each item, so
//! they're always linked. (Authoring via `#[lina]` would defer registration through `inventory`,
//! which only collects items whose object file is linked; for a dependency rlib like this, that
//! isn't guaranteed without the host setting `codegen-units = 1`. We eat the explicit boilerplate
//! here so downstream doesn't have to, because we love you. `#[lina]` + the VM's install-time
//! sweep stay available for a *host's own* natives, which are reliably linked when defined in their
//! binary.)
mod methods {
    pub(crate) mod accessor_cleanup;
    pub(crate) mod array;
    pub(crate) mod array_num;
    pub(crate) mod bool;
    pub(crate) mod dec;
    pub(crate) mod dict;
    pub(crate) mod float;
    pub(crate) mod generator;
    pub(crate) mod int;
    pub(crate) mod rng;
    pub(crate) mod str;
}

mod std_lib {
    pub(crate) mod actor;
    pub(crate) mod child;
    #[cfg(feature = "archive")]
    pub(crate) mod archive;
    pub(crate) mod bits;
    pub(crate) mod bytes;
    pub(crate) mod bytes_tree;
    pub(crate) mod colrow;
    pub(crate) mod crypto;
    pub(crate) mod cuckoo;
    #[cfg(feature = "darkly")]
    pub(crate) mod darkly;
    #[cfg(feature = "dataframe")]
    pub(crate) mod dataframe;
    pub(crate) mod debug;
    pub(crate) mod ecs;
    pub(crate) mod fmt;
    pub(crate) mod fs;
    pub(crate) mod group;
    #[cfg(feature = "http")]
    pub(crate) mod http;
    pub(crate) mod inference;
    pub(crate) mod interval;
    pub(crate) mod iso;
    pub(crate) mod json;
    pub(crate) mod log;
    pub(crate) mod cli;
    pub(crate) mod math;
    pub(crate) mod mmap;
    pub(crate) mod net;
    #[cfg(feature = "parquet")]
    pub(crate) mod parquet;
    pub(crate) mod parse;
    pub(crate) mod path;
    pub(crate) mod percent;
    pub(crate) mod process;
    pub(crate) mod proto;
    pub(crate) mod regex;
    #[cfg(feature = "sqlite")]
    pub(crate) mod sqlite;
    pub(crate) mod sys;
    pub(crate) mod template;
    #[cfg(feature = "tensor")]
    pub(crate) mod tensor;
    pub(crate) mod time;
    pub(crate) mod tty;
    pub(crate) mod unicode;
    pub(crate) mod moment;
    pub(crate) mod scalar;
    pub(crate) mod vocab;
    #[cfg(feature = "http")]
    pub(crate) mod ws;
    #[cfg(feature = "xlsx")]
    pub(crate) mod xlsx;
    pub(crate) mod zc;
    pub(crate) mod zc_shm;
}

mod prelude;

/// The Z-set algebra behind `query z { … }`, shared with hosts that run
/// generated Rust.
#[cfg(feature = "dataframe")]
pub mod zset;

/// The sum of `xs`, compensated as Python's `sum` is (Neumaier): each
/// step keeps the low bits that rounding dropped and adds them back at the
/// end, so ten `0.1`s make `1.0` and `1e16 + 1 - 1e16` makes `1.0`. It
/// costs about a third of a nanosecond per number over a plain sum.
/// r[impl lina.agg.compensated]
pub fn fsum(xs: impl IntoIterator<Item = f64>) -> f64 {
    let (mut s, mut c) = (0.0f64, 0.0f64);
    for x in xs {
        let t = s + x;
        if s.abs() >= x.abs() {
            c += (s - t) + x;
        } else {
            c += (x - t) + s;
        }
        s = t;
    }
    s + c
}

/// `std::parse`'s `Value` adt, re-exported so host natives (e.g. `use
/// cad`'s mesh/STEP emitters) can hand a `model-gen` card the same
/// `Object`/`String` shapes a page builds in source.
pub use std_lib::parse::Value as JsonValue;
pub use std_lib::sys::{ExitTrap, ScriptArgs};
pub use std_lib::child::ChildGrants;
pub use std_lib::zc_shm::{
    MappedFile as ZcMappedFile, SharedReader as ZcSharedReader, SharedWriter as ZcSharedWriter,
};

use vm::api::Api;

/// Single entry point passed to `Vm::install_library`. Each `install` call registers its module's
/// natives explicitly (into both the solver metadata and the arena callable table).
/// Std's operations on the built-in opps, written in mimas (`opp.mim`) and
/// shipped with std through `Library::add_source`.
pub const OPP_SRC: &str = include_str!("opp.lina");
/// Approximate equality, the `Approx` pact behind `a ≈ b`, written in mimas
/// (`approx.mim`) and shipped with std.
pub const APPROX_SRC: &str = include_str!("approx.lina");

/// Abelian groups, streams over any of them and tallies (light Z-sets),
/// written in mimas (`group.mim`) and shipped with std.
pub const GROUP_SRC: &str = include_str!("group.lina");

/// Incremental operators over the group kit's streams and tallies: `∫`,
/// `∇` and `z⁻¹` one step at a time, and map, filter, join, distinct and
/// group-by that turn a change into the output's change with kept state
/// (DBSP's `q^Δ` per operator), written in mimas (`incremental.mim`) and
/// shipped with std.
pub const INCREMENTAL_SRC: &str = include_str!("incremental.lina");

/// Streams of Z-sets (`stream(zs)`), the stream glyphs' methods
/// (`∫ ∇ Δ Δ⁻¹ z⁻¹`) and `incremental` (`q^Δ`), written in mimas
/// (`zset.mim`) and shipped with `std::polars`.
#[cfg(feature = "dataframe")]
pub const ZSET_SRC: &str = include_str!("zset.lina");

/// `Show` and `Ord`, the protocols `print`, f-strings and `<` read
/// (`protocols.mim`), shipped with std. r[impl lina.protocol.show]
pub const PROTOCOLS_SRC: &str = include_str!("protocols.lina");

/// Higher-level methods (`join_with`) and `Show` impl on `Template` (`t"..."`).
pub const TEMPLATE_SRC: &str = include_str!("template.lina");
/// `Show` impl on flat `std::Path`.
pub const PATH_SRC: &str = include_str!("path.lina");
/// `Show` impls on flat `std::Sqlite` and `std::sqlite::SqlValue`.
#[cfg(feature = "sqlite")]
pub const SQLITE_SRC: &str = include_str!("sqlite.lina");

/// Exact forward-mode automatic differentiation (`Dual`, `autodiff`, `autodiff_grad`).
pub const AUTODIFF_SRC: &str = include_str!("autodiff.lina");
/// APL / Vector Pascal array helpers (`ι`, `iota`, `scan`, `reduce`).
pub const ARRAY_OPS_SRC: &str = include_str!("array_ops.lina");
/// Disjoint set union-find (`std::dsu`: ordinary `Dsu` and `RollbackDsu`).
pub const DSU_SRC: &str = include_str!("dsu.lina");
/// Compact O(1) Cuckoo filter (`std::cuckoo`).
pub const CUCKOO_SRC: &str = include_str!("cuckoo.lina");
/// Pure-Lina `ui::Face` cell-grid TUI renderer (`std::tui`).
pub const TUI_SRC: &str = include_str!("tui.lina");
pub const UI_SRC: &str = include_str!("ui.lina");

/// `Arbitrary`, the pact a law's expansion uses to draw and shrink sample
/// values (`arb.mim`), shipped with std.
pub const ARB_SRC: &str = include_str!("arb.lina");

/// Closed timeless vocabulary enums and the `Cyclic` pact (`std::vocab`).
pub const VOCAB_SRC: &str = include_str!("vocab.lina");

/// Build-time precomputed declaration/body-span index for bundled stdlib files.
pub const BUILT_DECLS_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/bundled_decls.bin"));

/// `Cyclic`, `.glyph()`, and `Show`/`Ord` impls for the Rust-defined enums in `std`.
pub const VOCAB_IMPLS_SRC: &str = include_str!("vocab_impls.lina");

/// Typed `Log` pact effect, `LogRecord`, `MemLog`, and `HostLog` (`log.lina`).
pub const LOG_SRC: &str = include_str!("log.lina");
/// Build Systems à la Carte (`std::build`): typed artifacts, derived edges,
/// separated scheduler & rebuilder, canonical serialization, and Zig 0.16 eject.
pub const BUILD_SRC: &str = include_str!("build.lina");

/// The natives generated code can call into: `inout` arms defer
/// cleanup through `__cleanup_*` and guard borrows with
/// `__place_live`; value generators are `__generator` closures fed by
/// `__generator_yield`; and `&list[i]`/`&dict[k]` places synthesize
/// `read`/`write`/`remove` closures over the collection methods. An
/// embedder that compiles source needs these even when it installs no
/// other part of std — this is the subset [`std`] installs for the
/// language's own lowering.
pub fn codegen<'gc>(api: &mut Api<'_, 'gc>) {
    methods::accessor_cleanup::install(api);
    methods::array::install(api);
    methods::dict::install(api);
    methods::generator::install(api);
}

/// The natives that straight-line numeric code needs, and nothing more:
/// [`codegen`], the scalar methods (`float`, `int`, `bool`) and the
/// prelude's fns (`print`, `check`'s hooks). It adds none of std's
/// Mimas sources. A host that compiles generated code at run time, such
/// as the SDF flattener (`tools/sdfflatten`), installs this in place of
/// [`std`]: each compile then skips solving and lowering the ~75 KB of
/// std source, which is most of a small program's compile time.
pub fn scalar<'gc>(api: &mut Api<'_, 'gc>) {
    prelude::install(api);
    codegen(api);
    methods::float::install(api);
    methods::int::install(api);
    methods::bool::install(api);
}

/// Install only for a compiler that emits structured output calls.
pub fn structured_output<'gc>(api: &mut Api<'_, 'gc>) -> api::NativeId {
    api.add(prelude::__structured_output)
}

pub fn std<'gc>(api: &mut Api<'_, 'gc>) {
    install(api, false);
}

/// Runtime-only standard library install for precompiled standalone binaries
/// (`lina-rt` and `lina build --eject-rust`): installs the exact same Rust
/// natives in the exact same `NativeId` order as [`std`], while omitting
/// `BUILT_DECLS_BYTES` and all bundled `.lina` source strings so fat-LTO drops
/// them from the executable.
pub fn std_runtime<'gc>(api: &mut Api<'_, 'gc>) {
    install_host_natives_no_child(api, true, &mut Vec::new());
}

/// The host natives that a sealed run may call, by module and name. Each
/// one reads and changes nothing outside the process:
///
/// - `std::crypto::sha256` and `sha256_bytes` give the digest of their
///   argument.
/// - `std::fs::read` reads one file. A model file reads the page or the
///   source that it checks.
/// - `std::sys::arg`, `args` and `file` read what the command line gave.
///
/// No entry starts a process, writes a file, opens a socket, reads a clock
/// or ends the process. Add a name only after you read its body.
const SEALED_HOST: [&str; 6] = [
    "std::crypto::sha256",
    "std::crypto::sha256_bytes",
    "std::fs::read",
    "std::sys::arg",
    "std::sys::args",
    "std::sys::file",
];

/// Which natives of one installed library a sealed run may call.
///
/// [`std_sealed`] installs the whole standard library, so a program and
/// each file that it imports compile as they do for `lina run`. It notes
/// the natives that an in-process child also gets: the list that
/// `std::vm` gives to source that the host does not trust. A sealed run
/// may call those and the names of [`SEALED_HOST`]. [`SealAllow::denied`]
/// gives each other native of the library, also one that another crate
/// links in, for [`vm::Vm::seal`].
#[derive(Default)]
pub struct SealAllow {
    spans: Vec<std::ops::Range<usize>>,
}

impl SealAllow {
    /// Each function and method of `library` that a sealed run may not
    /// call, with the name that the refusal shows.
    pub fn denied(&self, library: &::api::Library<()>) -> Vec<(::api::NativeId, String)> {
        let mut out = Vec::new();
        for (index, (id, entry)) in library.natives().enumerate() {
            let name = match entry {
                ::api::ApiEntry::Function(f) if f.module.is_empty() => f.name.clone(),
                ::api::ApiEntry::Function(f) => format!("{}::{}", f.module.join("::"), f.name),
                ::api::ApiEntry::Method(m) => format!("{}.{}", m.recv_ty, m.name),
                ::api::ApiEntry::Constant(_) => continue,
            };
            let child = self.spans.iter().any(|span| span.contains(&index));
            if !child && !SEALED_HOST.contains(&name.as_str()) {
                out.push((id, name));
            }
        }
        out
    }

    /// [`structured_output`] for a sealed run. The compiler emits the call
    /// for each `print`, and the native writes only to the sink that the
    /// host gave.
    pub fn structured_output<'gc>(&mut self, api: &mut Api<'_, 'gc>) -> api::NativeId {
        let first = api.library.natives().count();
        let id = structured_output(api);
        self.spans.push(first..api.library.natives().count());
        id
    }
}

/// [`std`] for a sealed run: the same library, and the note of what the
/// run may call. A child of a sealed run can get `FsRead` and no other
/// grant: the host sets [`sealed_grants`] as the ceiling.
pub fn std_sealed<'gc>(api: &mut Api<'_, 'gc>) -> SealAllow {
    let mut allow = SealAllow::default();
    install_noting(api, false, true, &mut allow.spans);
    allow
}

/// The ceiling of the grants of a child of a sealed run.
pub fn sealed_grants() -> ChildGrants {
    ChildGrants {
        fs_read: true,
        ..ChildGrants::default()
    }
}

fn install<'gc>(api: &mut Api<'_, 'gc>, child: bool) {
    install_noting(api, child, true, &mut Vec::new());
}

/// For hosts that do not offer ECS. Its iterators ship generator bodies,
/// which make the entire program ineligible for native tiering.
pub fn std_without_ecs<'gc>(api: &mut Api<'_, 'gc>) {
    install_noting(api, false, false, &mut Vec::new());
}

/// Install the library. `spans` gets the index range of each group of
/// natives that a child also gets. The host installs more.
fn install_noting<'gc>(
    api: &mut Api<'_, 'gc>,
    child: bool,
    ecs: bool,
    spans: &mut Vec<std::ops::Range<usize>>,
) {
    api.library.set_built_decls(BUILT_DECLS_BYTES);
    api.library.add_stdlib_source("<std::opp>", OPP_SRC);
    api.library.add_stdlib_source("<std::approx>", APPROX_SRC);
    api.library.add_stdlib_source("<std::protocols>", PROTOCOLS_SRC);
    api.library.add_stdlib_source("<std::template>", TEMPLATE_SRC);
    if !child {
        api.library.add_stdlib_source("<std::path>", PATH_SRC);
        api.library.add_stdlib_source("<std::moment>", include_str!("moment.lina"));
        api.library.add_stdlib_source("<std::log>", LOG_SRC);
        api.library.add_stdlib_source("<std::build>", BUILD_SRC);
        api.library.add_stdlib_source("<std::tui>", TUI_SRC);
        #[cfg(feature = "sqlite")]
        api.library.add_stdlib_source("<std::sqlite>", SQLITE_SRC);
    }
    api.library.add_stdlib_source("<std::arb>", ARB_SRC);
    api.library.add_stdlib_source("<std::group>", GROUP_SRC);
    api.library.add_stdlib_source("<std::incremental>", INCREMENTAL_SRC);
    api.library.add_stdlib_source("<std::autodiff>", AUTODIFF_SRC);
    api.library.add_stdlib_source("<std::array_ops>", ARRAY_OPS_SRC);
    api.library.add_stdlib_source("<std::dsu>", DSU_SRC);
    api.library.add_stdlib_source("<std::cuckoo>", CUCKOO_SRC);
    api.library.add_stdlib_source("<ui>", UI_SRC);
    if ecs {
        api.library.add_stdlib_source("<std::ecs>", include_str!("ecs.lina"));
    }
    // The compiler tables as rows, and the lint rules over them.
    api.library.add_stdlib_source("<std::meta>", include_str!("meta.lina"));
    api.library.add_stdlib_source("<std::vocab>", VOCAB_SRC);
    api.library.add_stdlib_source("<std::vocab_impls>", VOCAB_IMPLS_SRC);
    if child {
        install_child_natives(api, ecs, spans);
    } else {
        install_host_natives_no_child(api, ecs, spans);
        shared_with_child(api, spans, std_lib::child::install);
    }
}

fn install_common_prelude_natives<'gc>(
    api: &mut Api<'_, 'gc>,
    ecs: bool,
    spans: &mut Vec<std::ops::Range<usize>>,
) {
    let first = api.library.native_count();
    std_lib::vocab::install(api);
    if ecs {
        std_lib::ecs::install(api);
    }
    std_lib::group::install(api);
    methods::dec::install(api);
    prelude::install(api);
    methods::array::install(api);
    methods::dict::install(api);
    methods::float::install(api);
    methods::int::install(api);
    methods::str::install(api);
    methods::bool::install(api);
    methods::rng::install(api);
    methods::generator::install(api);
    methods::accessor_cleanup::install(api);
    // Each native up to here is one that a child gets too.
    spans.push(first..api.library.native_count());
}

fn install_child_natives<'gc>(
    api: &mut Api<'_, 'gc>,
    ecs: bool,
    spans: &mut Vec<std::ops::Range<usize>>,
) {
    install_common_prelude_natives(api, ecs, spans);
    // Explicit allowlist. Adding an adapter to the host below must
    // never implicitly make it available to untrusted source.
    std_lib::bits::install(api);
    std_lib::bytes::install(api);
    std_lib::bytes_tree::install(api);
    std_lib::cuckoo::install(api);
    std_lib::unicode::install(api);
    std_lib::fmt::install(api);
    std_lib::interval::install(api);
    std_lib::percent::install(api);
    std_lib::template::install(api);
    std_lib::iso::install(api);
    std_lib::json::install(api);
    std_lib::math::install(api);
    std_lib::parse::install(api);
    std_lib::regex::install(api);
    std_lib::sys::install_child(api);
    std_lib::child::install(api);
}

/// Host natives excluding `std_lib::child` (in-process compiler dispatch).
/// Called directly by [`std_runtime`] so precompiled binaries never reference
/// `Vm::compile*`, `BUILT_DECLS_BYTES`, `lina-parse`, or `lina-solve`.
fn install_host_natives_no_child<'gc>(
    api: &mut Api<'_, 'gc>,
    ecs: bool,
    spans: &mut Vec<std::ops::Range<usize>>,
) {
    install_common_prelude_natives(api, ecs, spans);
    #[cfg(feature = "dataframe")]
    std_lib::dataframe::install(api);
    #[cfg(feature = "tensor")]
    std_lib::tensor::install(api);
    #[cfg(feature = "xlsx")]
    std_lib::xlsx::install(api);
    #[cfg(feature = "parquet")]
    std_lib::parquet::install(api);
    #[cfg(feature = "darkly")]
    std_lib::darkly::install(api);
    std_lib::colrow::install(api);
    // `bytes` installs the `Bytes` type that crypto, fs, http, process and archive take.
    shared_with_child(api, spans, std_lib::bits::install);
    shared_with_child(api, spans, std_lib::bytes::install);
    shared_with_child(api, spans, std_lib::bytes_tree::install);
    shared_with_child(api, spans, std_lib::cuckoo::install);
    shared_with_child(api, spans, std_lib::unicode::install);
    std_lib::crypto::install(api);
    std_lib::debug::install(api);
    std_lib::actor::install(api);
    // `path` must install before `fs` and `process` because they reference `FileLock` and `Path`.
    std_lib::path::install(api);
    std_lib::fs::install(api);
    std_lib::mmap::install(api);
    std_lib::tty::install(api);
    shared_with_child(api, spans, std_lib::fmt::install);
    #[cfg(feature = "http")]
    std_lib::http::install(api);
    std_lib::inference::install(api);
    shared_with_child(api, spans, std_lib::interval::install);
    shared_with_child(api, spans, std_lib::percent::install);
    shared_with_child(api, spans, std_lib::template::install);
    shared_with_child(api, spans, std_lib::iso::install);
    shared_with_child(api, spans, std_lib::json::install);
    std_lib::log::install(api);
    std_lib::cli::install(api);
    shared_with_child(api, spans, std_lib::math::install);
    std_lib::net::install(api);
    shared_with_child(api, spans, std_lib::parse::install);
    std_lib::process::install(api);
    std_lib::proto::install(api);
    std_lib::zc::install(api);
    shared_with_child(api, spans, std_lib::regex::install);
    #[cfg(feature = "archive")]
    std_lib::archive::install(api);
    #[cfg(feature = "sqlite")]
    std_lib::sqlite::install(api);
    std_lib::sys::install(api);
    std_lib::time::install(api);
    std_lib::moment::install(api);
    std_lib::scalar::install(api);
    #[cfg(feature = "http")]
    std_lib::ws::install(api);
}

/// Run one install that a child also gets, and note its natives.
fn shared_with_child<'gc>(
    api: &mut Api<'_, 'gc>,
    spans: &mut Vec<std::ops::Range<usize>>,
    install: fn(&mut Api<'_, 'gc>),
) {
    let first = api.library.natives().count();
    install(api);
    spans.push(first..api.library.native_count());
}

#[cfg(test)]
mod tests {
    // `#[lina]` items local to this test binary -- mirrors how a downstream *binary* registers its
    // own natives, and exercises the VM's install-time inventory sweep for each item kind. binary-
    // local submissions are always linked, so this is reliable regardless of codegen-units.
    #[vm::lina(testing)]
    fn answer() -> i64 {
        42
    }

    #[vm::lina(testing)]
    const ANSWER: i64 = 42;

    #[vm::lina]
    struct Point(i64, i64);

    #[test]
    fn std_and_host_natives_resolve() {
        let snippets = [
            "print(\"x\");",                    // explicit prelude
            "use std::fs; fs::cwd();",          // explicit std module fn
            "std::parse::from_json(\"null\");", // explicit std fn + Value adt
            "use std::math::PI; print(PI);",    // explicit std const
            "print(testing::answer());",        // host #[lina] fn, collected via the VM sweep
            "print(testing::ANSWER);",          // host #[lina] const, collected via the VM sweep
            "print(Point(1, 2));",              // host #[lina] struct adt, constructed in mimas
        ];
        for src in snippets {
            vm::Vm::compile(src, crate::std)
                .unwrap_or_else(|e| panic!("native failed to resolve for {src:?}: {e:?}"));
        }
    }

    // a `&mut Vec<anon::T>` native: a type-safe generic push where the pushed value must match the
    // array's element type (unlike `&mut Vec<Val>`, which is permissive). `anon::T` borrows the gc
    // storage mutably with no copy because it's a transparent `Val`.
    #[vm::native]
    fn push_typed<'gc>(ctx: vm::Ctx<'gc>, arr: &mut Vec<vm::anon::T<'gc>>, val: vm::anon::T<'gc>) {
        arr.push(val);
    }

    fn install_push_typed<'gc>(api: &mut vm::api::Api<'_, 'gc>) {
        crate::std(api);
        api.add_method(push_typed);
    }

    // read-only anon borrows are zero-copy AND keep their slot: `T`/`U` stay independent, and an
    // explicit `Anon<'gc, N>` links a borrow-shape param to a plain param through the same slot.
    #[vm::native]
    fn first_pair<'gc>(
        a: &[vm::anon::T<'gc>],
        b: &[vm::anon::U<'gc>],
    ) -> (vm::anon::T<'gc>, vm::anon::U<'gc>) {
        (a[0], b[0])
    }

    #[vm::native]
    fn pick<'gc>(
        a: &[vm::anon::Anon<'gc, 5>],
        fallback: vm::anon::Anon<'gc, 5>,
    ) -> vm::anon::Anon<'gc, 5> {
        if a.is_empty() { fallback } else { a[0] }
    }

    fn install_anon_natives<'gc>(api: &mut vm::api::Api<'_, 'gc>) {
        crate::std(api);
        api.add_method(first_pair);
        api.add_method(pick);
    }

    #[test]
    fn anon_slots_survive_borrow_shapes() {
        vm::Vm::execute(
            "let p = [1, 2].first_pair([\"a\"]); print(p.0 + 1); print(p.1.len());",
            install_anon_natives,
        )
        .expect("T and U element types should stay independent");
        vm::Vm::execute(
            "let a: [int] = []; print(a.pick(9) + 1);",
            install_anon_natives,
        )
        .expect("explicit Anon<'gc, 5> should register and link");
        assert!(
            vm::Vm::compile("let _ = [1].pick(\"x\");", install_anon_natives).is_err(),
            "fallback must link to the array's element type through slot 5",
        );
    }

    #[test]
    fn mut_anon_array_native() {
        // value matches the element type -> mutates in place and runs.
        vm::Vm::execute(
            "let a = [1, 2]; a.push_typed(3); print(a.len());",
            install_push_typed,
        )
        .expect("type-safe push of a matching element should run");
        // value mismatches the element type -> type error (the anon::T linkage enforces it).
        assert!(
            vm::Vm::compile("let a = [1]; a.push_typed(\"x\");", install_push_typed).is_err(),
            "pushing a str into an int array should be a type error",
        );
    }

    // the full host-state pattern: a FreezeCell fixture lends `&mut World` to natives for the
    // duration of one run (mirrors mistria's World-through-ctx wiring)
    mod world_fixture {
        use vm::{
            Ctx,
            freeze::{Freeze, FreezeCell},
        };

        struct World {
            score: i64,
        }

        type WorldCell = FreezeCell<Freeze![&'freeze mut World]>;

        trait WorldCtx<'gc> {
            fn world_mut<R>(self, f: impl FnOnce(&mut World) -> R) -> R;
        }
        impl<'gc> WorldCtx<'gc> for Ctx<'gc> {
            fn world_mut<R>(self, f: impl FnOnce(&mut World) -> R) -> R {
                self.fixture::<WorldCell>()
                    .with_mut(|w| f(w))
                    .expect("World accessed outside a freeze scope")
            }
        }

        #[vm::native]
        fn add_score<'gc>(ctx: Ctx<'gc>, n: i64) -> i64 {
            ctx.world_mut(|w| {
                w.score += n;
                w.score
            })
        }

        fn install(api: &mut vm::api::Api<'_, '_>) {
            crate::std(api);
            api.add(add_score);
        }

        #[test]
        fn natives_reach_host_world_through_freeze_fixture() {
            let mut world = World { score: 10 };
            let mut vm =
                vm::Vm::compile("print(add_score(5)); print(add_score(3));", install).unwrap();
            let cell = vm.fixture::<WorldCell>();
            cell.freeze(&mut world, || vm.run().unwrap());
            assert_eq!(world.score, 18);
        }
    }
}
