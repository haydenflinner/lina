//! Differential harness for pipeline checkpointing.
//!
//! For each program this compiles once through the process's reused prepared
//! solver and once through a freshly built prepared solver, then compares the
//! emitted byte stream and whole-program shape. It also measures what cloning
//! the post-std solver checkpoint costs today. Run release:
//! `cargo run -p mimas --release --no-default-features --example ckptdiff`.

use std::hint::black_box;
use std::time::Instant;

use api::{ApiEntry, Library};
use compile::{BodyId, Compiler, Ir, Program};
use mimas::{library, vm::Vm};
use solve::{Prepared, Resolutions};

fn compile_with(
    prepared: &Prepared,
    library: &Library<()>,
    src: &str,
    checkpoint_cache: bool,
) -> (Program, usize, Vec<String>) {
    // The same flag means both production checkpoint layers here: codegen's
    // bodycache decision below and the solver's foreign-prefix artifact.
    // Single-threaded harness, and every call sets it before parsing.
    unsafe { std::env::set_var("MIMAS_SOLVECKPT", if checkpoint_cache { "trace" } else { "0" }) };
    let loaded = prepared.solve([("page", src)]);
    assert!(
        loaded.errors.is_empty(),
        "compile errors: {:?}",
        loaded.errors
    );
    let warnings = loaded.warnings.len();
    eprintln!("SUBS std-dirty {}", loaded.std_substitutions_dirty);
    let std_stmts: Vec<_> = loaded
        .shipped_asts
        .iter()
        .flat_map(|ast| ast.stmts())
        .collect();
    let user_stmts: Vec<_> = loaded.asts.iter().flat_map(|ast| ast.stmts()).collect();
    let resolutions = Resolutions::from(loaded.solver);
    let mut fx: Vec<String> = resolutions
        .script_effects
        .iter()
        .map(|(file, fx)| format!("{file}:{fx:?}"))
        .collect();
    fx.sort();
    let mut ir = Ir::new(
        resolutions,
        library.intrinsics().iter().map(|(a, b)| (*a, *b)).collect(),
    );
    ir.checkpoint_key = Some(library.fingerprint());
    ir.reserve_item_bodies(&std_stmts);
    ir.std_body_end = Some(ir.bodies.len());
    let stmts: Vec<_> = user_stmts.into_iter().chain(std_stmts).collect();
    ir.lower(&stmts);
    let frame_natives = library.natives().filter_map(|(id, entry)| match entry {
        ApiEntry::Function(f)
            if f.module.first().is_some_and(|m| m == "std")
                && f.module.get(1).is_some_and(|m| m == "debug") =>
        {
            Some(id)
        }
        _ => None,
    });
    let mutating_natives = library.natives().filter_map(|(id, entry)| match entry {
        ApiEntry::Method(m) if m.mutates_recv => Some(id),
        _ => None,
    });
    let program = Compiler::new()
        .with_frame_natives(frame_natives)
        .with_mutating_natives(mutating_natives)
        .with_checkpoint_cache(checkpoint_cache)
        .compile(&mut ir);
    (program, warnings, fx)
}

fn assert_same(
    label: &str,
    cached: &(Program, usize, Vec<String>),
    fresh: &(Program, usize, Vec<String>),
) {
    let (cp, cw, cf) = cached;
    let (fp, fw, ff) = fresh;
    if cp.bytes != fp.bytes {
        eprintln!("{label}: byte lengths cache={} fresh={}", cp.bytes.len(), fp.bytes.len());
        for i in 0..cp.chunks.len().min(fp.chunks.len()) {
            let cend = cp.chunks.get(BodyId::from((i + 1) as u32)).map_or(cp.bytes.len(), |c| c.offset);
            let fend = fp.chunks.get(BodyId::from((i + 1) as u32)).map_or(fp.bytes.len(), |c| c.offset);
            let c = &cp.bytes[cp.chunks[BodyId::from(i as u32)].offset..cend];
            let f = &fp.bytes[fp.chunks[BodyId::from(i as u32)].offset..fend];
            let cc = &cp.chunks[BodyId::from(i as u32)];
            let ff = &fp.chunks[BodyId::from(i as u32)];
            if c != f || cc.args != ff.args || cc.regs != ff.regs || cc.params != ff.params || cc.captures != ff.captures {
                let at = c.iter().zip(f).position(|(a, b)| a != b);
                eprintln!(
                    "{label}: first differing body {i}: cache len={} regs={} args={} params={:?} captures={:?}; fresh len={} regs={} args={} params={:?} captures={:?}; first-byte-diff={at:?}",
                    c.len(), cc.regs, cc.args, cc.params, cc.captures,
                    f.len(), ff.regs, ff.args, ff.params, ff.captures,
                );
                eprintln!("cache locals {:?} scoped {:?}", cc.locals, cc.scoped);
                eprintln!("fresh locals {:?} scoped {:?}", ff.locals, ff.scoped);
                eprintln!("cache bytes {:?}", c);
                eprintln!("fresh bytes {:?}", f);
                break;
            }
        }
        panic!("{label}: emitted bytes differ");
    }
    assert_eq!(
        cp.chunks.len(),
        fp.chunks.len(),
        "{label}: chunk count differs"
    );
    assert_eq!(
        cp.signatures.len(),
        fp.signatures.len(),
        "{label}: signature count differs"
    );
    assert_eq!(cp.tests, fp.tests, "{label}: test list differs");
    assert_eq!(cw, fw, "{label}: warning count differs");
    assert_eq!(cf, ff, "{label}: script effects differ");
    println!(
        "DIFF {label}: identical ({} bytes, {} bodies)",
        cp.bytes.len(),
        cp.chunks.len()
    );
}

fn main() {
    // Exercise the production checkpoint path explicitly; the harness is
    // single-threaded, so setting the guard here is safe.
    unsafe { std::env::set_var("MIMAS_CHECKPOINT", "1") };
    let mut probe = Vm::new();
    let lib = probe.install_library(library::std);
    let prepared = Prepared::new(&lib).expect("std prepares");

    for i in 0..5 {
        let (clone, drop, stats) = prepared.measure_solver_clone();
        black_box((clone, drop));
        println!(
            "CLONE solver[{i}]: clone {clone:?} drop {drop:?} counts decs={} adts={} node_tys={} node_decs={} rewrites={} pact_impls={} pact_members={} sources={}",
            stats.decs,
            stats.adts,
            stats.node_tys,
            stats.node_decs,
            stats.rewrites,
            stats.pact_impls,
            stats.pact_members,
            stats.sources
        );
    }

    let cases = [
        ("tiny", "let x = 1;"),
        (
            "user_show_impl",
            "struct Dot { x: int }\nimpl Show for Dot { fn show(self) -> str { f\"dot {self.x}\" } }\nfn render(d: Show) -> str { d.show() }\nlet out = render(Dot { x = 7 });",
        ),
        (
            "closure_units",
            "fn scale(n: int) -> int { n * 2 }\nlet f = |x| scale(x) + 1;\nlet y = f(3);",
        ),
        (
            "mutation_heavy_generics",
            "let xs = [1, 2, 3, 4];\nlet ys = xs.map(|x| x + 1).filter(|x| x > 2);\nlet total = ys.fold(0, |a, x| a + x);\nlet firsts = [[1], [2, 3]].map(|xs| xs[0]);",
        ),
        // The adversarial checkpoint case: user implementations of std's
        // operator pacts flow through std's own generic stream machinery.
        (
            "user_group_through_std_stream",
            "struct Money { c: int }\nimpl Add for Money { type Out = Money; fn add(self, o: Money) -> Money { Money { c: self.c + o.c } } }\nimpl Sub for Money { type Out = Money; fn sub(self, o: Money) -> Money { Money { c: self.c - o.c } } }\nimpl Neg for Money { type Out = Money; fn neg(self) -> Money { Money { c: -self.c } } }\nimpl AbelianGroup for Money { fn zero(self) -> Money { Money { c: 0 } } }\nlet total = (∫ stream([Money { c: 1 }, Money { c: 2 }])).last().c;",
        ),
    ];
    for (label, src) in cases {
        // Prime the process bodycache so the timed checkpoint compile is the
        // warm edit shape this lane cares about, not first-compile codegen.
        let _ = compile_with(&prepared, &lib, src, true);
        let c0 = Instant::now();
        let cached = compile_with(&prepared, &lib, src, true);
        let cached_t = c0.elapsed();
        let f0 = Instant::now();
        let fresh_prepared = Prepared::new(&lib).expect("std prepares fresh");
        let fresh = compile_with(&fresh_prepared, &lib, src, false);
        let fresh_t = f0.elapsed();
        assert_same(label, &cached, &fresh);
        println!(
            "TIME {label}: checkpoint-compile {cached_t:?}, fresh-prepare-and-compile {fresh_t:?}"
        );
    }

    // Browser-shaped splices: a padded foreign kit region ahead of the
    // first unnamed page mark. The padding only carries the incremental
    // parse path over its small-page floor; the adversary is the coupling
    // back into the own suffix. `foreign_total` dispatches through a pact
    // whose implementer lives below the checkpoint boundary, and
    // `foreign_render` calls an own fn whose inference is visible to the
    // foreign body by hoisting.
    let pad = "// foreign-kit padding to exercise the real splice path\n".repeat(28);
    let spliced = format!(
        "//# page: kit\n{pad}fn foreign_total(ms) {{ (∫ stream(ms)).last() }}\nfn foreign_render(x) {{ own_describe(x) }}\n//# page: \nstruct Money {{ c: int }}\nimpl Add for Money {{ type Out = Money; fn add(self, o: Money) -> Money {{ Money {{ c: self.c + o.c }} }} }}\nimpl Sub for Money {{ type Out = Money; fn sub(self, o: Money) -> Money {{ Money {{ c: self.c - o.c }} }} }}\nimpl Neg for Money {{ type Out = Money; fn neg(self) -> Money {{ Money {{ c: -self.c }} }} }}\nimpl AbelianGroup for Money {{ fn zero(self) -> Money {{ Money {{ c: 0 }} }} }}\nfn own_describe(m: Money) -> str {{ f\"money {{m.c}}\" }}\nlet total = foreign_total([Money {{ c = 1 }}, Money {{ c = 2 }}]).c;\nlet rendered = foreign_render(Money {{ c = 4 }});"
    );
    {
        let label = "foreign_pact_impl_through_kit";
        // Prime once so the second compile is the checkpoint-hit shape;
        // compare both against a fresh unprepared whole compile.
        let _ = compile_with(&prepared, &lib, &spliced, true);
        let cached = compile_with(&prepared, &lib, &spliced, true);
        let fresh_prepared = Prepared::new(&lib).expect("std prepares fresh");
        let fresh = compile_with(&fresh_prepared, &lib, &spliced, false);
        assert_same(label, &cached, &fresh);
    }

    if let Some(path) = std::env::args().nth(1) {
        let src = std::fs::read_to_string(&path).expect("page source reads");
        let label = "real_page";
        let _ = compile_with(&prepared, &lib, &src, true);
        let off_first = compile_with(&prepared, &lib, &src, false);
        let on_first = compile_with(&prepared, &lib, &src, true);
        assert_same(label, &on_first, &off_first);
        let mut on_times = Vec::new();
        let mut off_times = Vec::new();
        for _ in 0..3 {
            let t = Instant::now();
            let on = compile_with(&prepared, &lib, &src, true);
            on_times.push(t.elapsed());
            assert_same(label, &on, &off_first);
            let t = Instant::now();
            let off = compile_with(&prepared, &lib, &src, false);
            off_times.push(t.elapsed());
            assert_same(label, &on_first, &off);
        }
        println!(
            "REALPAGE {path}: bytes {} bodies {} cache-on {on_times:?} cache-off {off_times:?}",
            on_first.0.bytes.len(),
            on_first.0.chunks.len()
        );
    }

    // Hot-edit invalidation: the implementer set does not change here, but
    // gaining and then losing the `zero` override rewrites dispatch callees.
    // The checkpoint key must invalidate both transitions rather than revive
    // the pre-override artifact on the last compile.
    let no_override = "struct Money { c: int }\nimpl Add for Money { type Out = Money; fn add(self, o: Money) -> Money { Money { c: self.c + o.c } } }\nimpl Sub for Money { type Out = Money; fn sub(self, o: Money) -> Money { Money { c: self.c - o.c } } }\nimpl Neg for Money { type Out = Money; fn neg(self) -> Money { Money { c: -self.c } } }\nimpl AbelianGroup for Money {}\nlet total = (∫ stream([Money { c: 1 }, Money { c: 2 }])).last().c;";
    let zero_override = "struct Money { c: int }\nimpl Add for Money { type Out = Money; fn add(self, o: Money) -> Money { Money { c: self.c + o.c } } }\nimpl Sub for Money { type Out = Money; fn sub(self, o: Money) -> Money { Money { c: self.c - o.c } } }\nimpl Neg for Money { type Out = Money; fn neg(self) -> Money { Money { c: -self.c } } }\nimpl AbelianGroup for Money { fn zero(self) -> Money { Money { c: 0 } } }\nlet total = (∫ stream([Money { c: 1 }, Money { c: 2 }])).last().c;";
    for (label, src) in [
        ("override_before", no_override),
        ("override_added", zero_override),
        ("override_removed", no_override),
    ] {
        let cached = compile_with(&prepared, &lib, src, true);
        let fresh_prepared = Prepared::new(&lib).expect("std prepares fresh");
        let fresh = compile_with(&fresh_prepared, &lib, src, false);
        assert_same(label, &cached, &fresh);
    }
}
