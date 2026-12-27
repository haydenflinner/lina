use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::Arc,
};

use api::Library;
use miette::NamedSource;
use parse::{Ast, Parser, lex::Lexer, parse_file_extending_with_regions};
use shared::FileId;
use walkdir::WalkDir;

use crate::{Error, Solver};

/// The files of one program, parsed and solved together. File ids follow the order the files
/// were given in.
pub struct Loaded {
    /// The program's own parsed files. The prepared shipped files ride
    /// shared in `shipped_asts` instead of being cloned into every compile.
    pub asts: Vec<Ast>,
    pub shipped_asts: std::rc::Rc<Vec<Ast>>,
    pub sources: HashMap<FileId, NamedSource<Arc<str>>>,
    pub errors: Vec<Error>,
    /// Severity-warning diagnostics from the grades pass's lint suite -- the solve
    /// succeeded, these are for the host to render (or gate page eval on).
    pub warnings: Vec<miette::Report>,
    /// User solving refined at least one type variable minted while the
    /// shipped prefix solved. Frozen std resolution artifacts may only be
    /// reused when this is false (or when the affected artifact is
    /// invalidated more precisely).
    pub std_substitutions_dirty: bool,
    /// True when this solve ran against a verified build-time stdlib compiler
    /// image with zero parsed `shipped_asts` and proved no shipped body was reached.
    pub from_stdlib_image: bool,
    pub solver: Solver,
}

/// What every program has, in mimas source. `Opp` is the pact an `opp`
/// declaration implements: two ends and a flip — `!x` is `x.inv()`, the
/// other end, and `!(!x) == x`. `bool` is the first opp (its `!` is
/// built in; `impl Opp for bool` waits on impls for primitive types); the
/// rest are the pairs pages kept spelling as bools or ±1 — a shared
/// vocabulary, so `LightDark::Dark` on one page means what it means on the next.
/// Declarations only — a program built without std has it too. Std's
/// opp-taking operations (`StartEnd::End.of(xs)`, `AscDesc::Desc.sort(xs)`) ship
/// with std as library source (`Library::add_source`).
// r[impl lina.opp.builtin]
pub const BUILTIN_SRC: &str = include_str!("builtin.lina");
/// The built-in source's file name.
pub const BUILTIN_NAME: &str = "<builtin>";

/// Shipped files (the built-in source, the library's own `.mim`) take ids
/// from here up, so a program's own files keep `0..` whatever was prepared
/// before them. Nothing indexes a table by file id past a program's own
/// files; the id only keys `sources` and locates diagnostics.
pub const SHIPPED_FILE_BASE: FileId = 1 << 20;

/// A host's answer to `data "name"`: what the checker should believe about
/// that source's columns (see [`DataSchema`]), or `None` for a name it
/// doesn't know -- which the solve reports as an error at the `data` site.
/// The resolver does no I/O itself: the host pre-resolves (card schemas
/// derived from fetched payloads, url heads already pulled through its
/// proxy) and closes over that map.
pub type DataResolver = std::rc::Rc<dyn Fn(&str) -> Option<DataSchema>>;

/// What a [`DataResolver`] knows about one `data "…"` source.
#[derive(Debug, Clone)]
pub enum DataSchema {
    /// A `df.schema("…")`-style spec (`"zone:int fare:float kwh:kWh"`) --
    /// the frame's columns become a closed schema, checked by name.
    Spec(String),
    /// The source exists but its columns aren't known (a card whose
    /// payload hasn't been fetched yet) -- the frame stays permissive
    /// like a `from_csv` one, no error.
    Opaque,
}

thread_local! {
    /// The ambient resolver `Prepared::solve` installs on each program's
    /// solver -- the type-provider hook a host sets before compiling, like
    /// the unit table `units::install` sets. `None` (the default) leaves
    /// `data "…"` frames opaque rather than erroring.
    static DATA_RESOLVER: std::cell::RefCell<Option<DataResolver>> =
        std::cell::RefCell::new(None);
}

/// Install the ambient [`DataResolver`] for this thread's solves,
/// returning the previous one so a host can save and restore it.
pub fn set_data_resolver(resolver: Option<DataResolver>) -> Option<DataResolver> {
    DATA_RESOLVER.with(|r| r.replace(resolver))
}

/// The ambient resolver, if the host installed one.
pub(crate) fn ambient_data_resolver() -> Option<DataResolver> {
    DATA_RESOLVER.with(|r| r.borrow().clone())
}

/// A solver with a library and the shipped sources already taken in —
/// everything a program's solve needs before reading its first file, and
/// the fixed cost of every solve (hoisting a few hundred natives, solving
/// the prelude). Build one per library and `solve` any number of programs
/// from it: each starts from a clone of this state, so programs never see
/// each other. Sans I/O: it reads nothing and touches no global but the
/// thread's unit table and type-name registries, which it installs itself.
#[derive(Clone)]
pub struct Prepared {
    solver: Solver,
    /// `(name, text)` of each shipped file, in id order from `SHIPPED_FILE_BASE`.
    shipped: Vec<(String, String)>,
    /// Precomputed operator-word shadow sets for `shipped` so user compiles
    /// never rescan the bundled standard library text.
    shipped_shadows: Vec<[bool; 3]>,
    /// True when precomputed `built_decls` proved no shipped file contains any
    /// `use "..."` directive, allowing user compiles to skip rescanning shipped
    /// source bytes completely.
    shipped_has_uses: bool,
    /// Parsed shipped ASTs. Starts as `None` when loaded from a build-time
    /// stdlib image and hydrates lazily on demand (for pact laws, deferred
    /// bodies, reflection, or eager stdlib bodies).
    shipped_asts: std::cell::RefCell<Option<std::rc::Rc<Vec<Ast>>>>,
    shipped_sources: HashMap<FileId, NamedSource<Arc<str>>>,
    /// The unit table as the shipped sources left it; a solve starts from
    /// it, and a program's own `unit` declarations copy it before writing.
    units: std::rc::Rc<shared::units::CustomUnits>,
    /// What the shipped sources themselves warned (nothing, by policy).
    shipped_warnings: Vec<std::rc::Rc<miette::Report>>,
    fingerprint: u64,
    /// True when constructed from a verified build-time stdlib compiler image.
    from_image: bool,
    /// Names looked up by `parse::expand_laws` for impls in user code.
    image_law_pacts: Vec<String>,
}

/// Counts of the large tables a clone of the prepared solver carries.
/// This is measurement surface for pipeline checkpointing, not language API.
#[derive(Debug, Clone, Copy)]
pub struct PreparedStats {
    pub decs: usize,
    pub adts: usize,
    pub node_tys: usize,
    pub node_decs: usize,
    pub rewrites: usize,
    pub pact_impls: usize,
    pub pact_members: usize,
    pub sources: usize,
}

impl Prepared {
    /// Take in `library` and its shipped sources. `Err` carries the shipped
    /// sources' own parse or solve errors — a broken prelude has no program.
    pub fn new(library: &Library<()>) -> std::result::Result<Self, Vec<Error>> {
        Self::new_with_mode(library, crate::lazy_std::enabled())
    }

    /// Like [`new`](Self::new), always checking all shipped stdlib bodies eagerly.
    pub fn new_eager(library: &Library<()>) -> std::result::Result<Self, Vec<Error>> {
        Self::new_with_mode(library, false)
    }

    /// Like [`new`](Self::new), deferring eligible bundled stdlib bodies until
    /// transitively reached by each program.
    pub fn new_lazy(library: &Library<()>) -> std::result::Result<Self, Vec<Error>> {
        Self::new_with_mode(library, true)
    }

    fn new_with_mode(
        library: &Library<()>,
        lazy: bool,
    ) -> std::result::Result<Self, Vec<Error>> {
        let timing = std::env::var_os("LINA_SOLVE_TIMING")
            .or_else(|| std::env::var_os("MIMAS_SOLVE_TIMING"))
            .is_some();
        let _prep_span = shared::trace::span("solve.prepare", "solve");
        let mut laps = shared::trace::LapTimer::new("PREPARE_NEW", "solve.prepare", timing);
        let mut lap = move |step: &str| {
            laps.lap(step);
        };
        shared::units::clear();
        parse::clear_macros();
        let shipped: Vec<(String, String)> = std::iter::once((BUILTIN_NAME, BUILTIN_SRC))
            .chain(library.sources().iter().copied())
            .map(|(n, t)| (n.to_string(), t.to_string()))
            .collect();
        let files: Vec<(&str, &str)> = shipped
            .iter()
            .map(|(n, t)| (n.as_str(), t.as_str()))
            .collect();
        let lazy_enabled = lazy;
        let built_enabled = lazy_enabled && parse::built_decls::enabled();
        let prelude_hash = parse::built_decls::hash_bytes_128(parse::PRELUDE_SRC.as_bytes());
        let built_index = built_enabled
            .then(|| library.built_decls())
            .flatten()
            .and_then(parse::built_decls::BuiltDeclIndex::decode)
            .filter(|idx| idx.prelude_hash == prelude_hash);
        let matched_built: Vec<Option<&parse::built_decls::BuiltFileIndex>> = files
            .iter()
            .map(|(name, text)| built_index.as_ref().and_then(|idx| idx.find(name, text)))
            .collect();
        let all_built_matched = matched_built.iter().all(Option::is_some);
        let (inherited, shipped_shadows, shipped_has_uses) = if all_built_matched {
            let names: Vec<&str> = files.iter().map(|(n, _)| *n).collect();
            let own: Vec<[bool; 3]> = matched_built
                .iter()
                .map(|e| e.unwrap().own_shadow)
                .collect();
            let uses: Vec<&[String]> = matched_built
                .iter()
                .map(|e| e.unwrap().uses.as_slice())
                .collect();
            let has_uses = uses.iter().any(|u| !u.is_empty());
            let (inh, sets) = parse::lex::shadows_from_precomputed(&names, &own, &uses);
            (inh, sets, has_uses)
        } else {
            (
                parse::lex::inherited_shadow(&files),
                parse::lex::shadow_sets(&files),
                true,
            )
        };
        lap("shadows");
        let mut asts = Vec::new();
        let mut sources = HashMap::new();
        let mut errors = Vec::new();
        let mut stub_spans_by_file: crate::FxHashMap<
            (usize, usize, Option<usize>),
            parse::built_decls::StubBodySpan,
        > = Default::default();
        let mut any_stubbed = false;
        for (i, (name, text)) in files.iter().enumerate() {
            let file_id = SHIPPED_FILE_BASE + i;
            sources.insert(file_id, NamedSource::new(*name, Arc::from(*text)));
            let (ast, parse_errors, used_stub) = if lazy_enabled
                && library.is_lazy_source(name)
                && let Some(entry) = matched_built[i]
                && entry.stub_safe
                && inherited[i] == [false; 3]
                && !entry.stub_bodies.is_empty()
            {
                parse::built_decls::parse_file_with_built_index(
                    text,
                    file_id,
                    name,
                    inherited[i],
                    entry,
                )
            } else {
                let lexer =
                    Lexer::new(text, file_id, name.to_string()).with_inherited(inherited[i]);
                let (ast, parse_errors) = Parser::new_extending(lexer).into_ast();
                (ast, parse_errors, false)
            };
            if used_stub && parse_errors.is_empty() {
                let entry = matched_built[i].unwrap();
                let prelude_len = ast.stmts().len().saturating_sub(ast.own_stmts().len());
                let mut verified = true;
                let mut pending = Vec::with_capacity(entry.stub_bodies.len());
                for b in &entry.stub_bodies {
                    let stmt_idx = prelude_len + b.stmt_index as usize;
                    let ok = match ast.stmts().get(stmt_idx).map(|s| s.kind()) {
                        Some(parse::StmtKind::Item(item)) => match (b.impl_item_index, item.kind()) {
                            (None, parse::ItemKind::Function(f)) => f.name.lexeme == b.item_name,
                            (Some(mi), parse::ItemKind::Impl(imp)) => imp
                                .items
                                .get(mi as usize)
                                .and_then(|it| match it.kind() {
                                    parse::ItemKind::Function(f) => {
                                        Some(f.name.lexeme == b.item_name)
                                    }
                                    _ => None,
                                })
                                .unwrap_or(false),
                            _ => false,
                        },
                        _ => false,
                    };
                    if !ok {
                        verified = false;
                        break;
                    }
                    pending.push((
                        (i, stmt_idx, b.impl_item_index.map(|m| m as usize)),
                        b.clone(),
                    ));
                }
                let verified = verified && crate::lazy_std::file_is_lazy_safe(&ast);
                if verified {
                    any_stubbed = true;
                    for (k, v) in pending {
                        stub_spans_by_file.insert(k, v);
                    }
                    asts.push(ast);
                    continue;
                }
                // Cross-check failed: fall back transparently to a full parse.
                let lexer =
                    Lexer::new(text, file_id, name.to_string()).with_inherited(inherited[i]);
                let (full_ast, full_errors) = Parser::new_extending(lexer).into_ast();
                errors.extend(full_errors);
                asts.push(full_ast);
                continue;
            }
            errors.extend(parse_errors);
            asts.push(ast);
        }
        // the prelude rides inside every ast above but is its own text:
        // a span on one of its statements slices `prelude.mim`, not the
        // file it rode into.
        sources.insert(
            shared::PRELUDE_FILE,
            NamedSource::new("prelude.mim", Arc::from(parse::PRELUDE_SRC)),
        );
        lap("parse_shipped");
        if !errors.is_empty() {
            return Err(errors);
        }
        let mut solver = Solver::new();
        solver.install_library(library);
        lap("solver_install_library");
        solver.set_sources(sources.clone());
        lap("solver_set_sources");
        if lazy_enabled {
            let mut prep = crate::lazy_std::LazyPrepareState {
                active: true,
                stub_spans: stub_spans_by_file,
                ..Default::default()
            };
            if any_stubbed {
                prep.index.stub_sources = shipped
                    .iter()
                    .enumerate()
                    .map(|(i, (name, text))| (name.clone(), text.clone(), inherited[i]))
                    .collect();
            }
            for (i, (name, _)) in files.iter().enumerate() {
                if library.is_lazy_source(name) && crate::lazy_std::file_is_lazy_safe(&asts[i]) {
                    let fid = SHIPPED_FILE_BASE + i;
                    prep.lazy_files.insert(fid);
                    prep.file_ast_idx.insert(fid, i);
                }
            }
            if !prep.lazy_files.is_empty() {
                solver.lazy_prepare = Some(prep);
            }
        }
        lap("lazy_check");
        // r[impl lina.prelude.shadow]
        // the built-in and library sources solve first, to completion: their
        // impls bind to their own types before a program is even hoisted, so
        // a user `enum PosNeg` shadows the built-in `PosNeg` for user code
        // without catching the built-in `impl Opp for PosNeg` mid-hoist.
        solver.in_prelude = true;
        let prelude = solver.solve_all(asts.iter());
        solver.in_prelude = false;
        prelude.map_err(|e| vec![e])?;
        lap("solve_all_shipped");
        solver.finalize_lazy_std_index();
        lap("finalize_lazy_std_index");
        solver.freeze_checkpoint();
        lap("freeze_checkpoint");
        let fp = library.fingerprint();
        solver.library_fingerprint = Some(fp);
        let shipped_warnings = std::mem::take(&mut solver.warnings);
        lap("fingerprint");
        Ok(Self {
            solver,
            shipped,
            shipped_shadows,
            shipped_has_uses,
            shipped_asts: std::cell::RefCell::new(Some(std::rc::Rc::new(asts))),
            shipped_sources: sources,
            units: shared::units::snapshot(),
            shipped_warnings,
            fingerprint: fp,
            from_image: false,
            image_law_pacts: Vec::new(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_image_parts(
        solver: Solver,
        shipped: Vec<(String, String)>,
        shipped_shadows: Vec<[bool; 3]>,
        shipped_has_uses: bool,
        shipped_sources: HashMap<FileId, NamedSource<Arc<str>>>,
        units: std::rc::Rc<shared::units::CustomUnits>,
        fingerprint: u64,
        image_law_pacts: Vec<String>,
    ) -> Self {
        Self {
            solver,
            shipped,
            shipped_shadows,
            shipped_has_uses,
            shipped_asts: std::cell::RefCell::new(None),
            shipped_sources,
            units,
            shipped_warnings: Vec::new(),
            fingerprint,
            from_image: true,
            image_law_pacts,
        }
    }

    pub(crate) fn solver_ref(&self) -> &Solver {
        &self.solver
    }

    pub(crate) fn shipped_ref(&self) -> &[(String, String)] {
        &self.shipped
    }

    pub(crate) fn shipped_shadows_ref(&self) -> &[[bool; 3]] {
        &self.shipped_shadows
    }

    pub(crate) fn shipped_has_uses(&self) -> bool {
        self.shipped_has_uses
    }

    pub(crate) fn units_ref(&self) -> &shared::units::CustomUnits {
        &self.units
    }

    pub fn is_from_image(&self) -> bool {
        self.from_image
    }

    /// Return parsed shipped ASTs, parsing them lazily on first need when
    /// loaded from a build-time stdlib compiler image.
    pub(crate) fn ensure_shipped_asts(&self) -> std::rc::Rc<Vec<Ast>> {
        if let Some(existing) = self.shipped_asts.borrow().clone() {
            return existing;
        }
        let mut asts = Vec::with_capacity(self.shipped.len());
        for (i, (name, text)) in self.shipped.iter().enumerate() {
            let file_id = SHIPPED_FILE_BASE + i;
            let lexer =
                Lexer::new(text, file_id, name.clone()).with_inherited(self.shipped_shadows[i]);
            let (ast, _parse_errors) = Parser::new_extending(lexer).into_ast();
            asts.push(ast);
        }
        let rc = std::rc::Rc::new(asts);
        *self.shipped_asts.borrow_mut() = Some(rc.clone());
        rc
    }

    /// The library this was prepared for, by [`Library::fingerprint`].
    pub fn fingerprint(&self) -> u64 {
        self.fingerprint
    }

    /// Clone the checkpoint once and report wall time plus table counts.
    /// `wasm32` hosts do not call this measurement path (`Instant` panics
    /// there); the compiler's production checkpoints do not either.
    #[doc(hidden)]
    pub fn measure_solver_clone(&self) -> (std::time::Duration, std::time::Duration, PreparedStats) {
        let clone_start = std::time::Instant::now();
        let solver = self.solver.clone();
        let clone = clone_start.elapsed();
        let drop_start = std::time::Instant::now();
        drop(solver);
        let drop = drop_start.elapsed();
        let stats = PreparedStats {
            decs: self.solver.decs.len(),
            adts: self.solver.adts.len(),
            node_tys: self.solver.node_to_vid.len(),
            node_decs: self.solver.node_decs.len(),
            rewrites: self.solver.rewrites.len(),
            pact_impls: self.solver.pact_impls.len(),
            pact_members: self.solver.pact_members.len(),
            sources: self.solver.sources.len(),
        };
        (clone, drop, stats)
    }

    /// Parse and solve one program's `files` (each a name and its text)
    /// on top of the prepared state. File ids follow the order given; the
    /// shipped asts follow the program's in `asts`, as `load_files` always
    /// returned them. The solver can't take poison yet, so a parse error in
    /// any file skips the solve.
    pub fn solve<'a>(&self, files: impl IntoIterator<Item = (&'a str, &'a str)>) -> Loaded {
        self.solve_selected(files, None, None)
    }

    /// Like [`solve`](Self::solve), but attaches an optional file-level region
    /// namespace to each file so bare `use "…";` includes stay isolated from
    /// each other (`Graph`/`graph_of`) without prepending header lines.
    pub fn solve_with_regions<'a>(
        &self,
        files: impl IntoIterator<Item = (&'a str, &'a str, Option<&'a str>)>,
    ) -> Loaded {
        self.solve_regions(files, None)
    }

    fn solve_regions<'a>(
        &self,
        files: impl IntoIterator<Item = (&'a str, &'a str, Option<&'a str>)>,
        owned: Option<Solver>,
    ) -> Loaded {
        let mut pairs = Vec::new();
        let mut regions = Vec::new();
        for (name, text, region) in files {
            pairs.push((name, text));
            regions.push(region.map(str::to_owned));
        }
        self.solve_inner(pairs, None, Some(&regions), owned)
    }

    pub(crate) fn solve_selected<'a>(
        &self,
        files: impl IntoIterator<Item = (&'a str, &'a str)>,
        cached: Option<crate::FxHashSet<(usize, usize)>>,
        file_regions: Option<&[Option<String>]>,
    ) -> Loaded {
        self.solve_inner(files, cached, file_regions, None)
    }

    fn solve_inner<'a>(
        &self,
        files: impl IntoIterator<Item = (&'a str, &'a str)>,
        cached: Option<crate::FxHashSet<(usize, usize)>>,
        file_regions: Option<&[Option<String>]>,
        owned: Option<Solver>,
    ) -> Loaded {
        // the program's `unit` declarations build on the shipped table and
        // copy it before writing, so the next program starts clean
        // `MIMAS_SOLVE_TIMING=1`: the solve's fixed costs, to stderr
        let timing = std::env::var_os("LINA_SOLVE_TIMING").or_else(|| std::env::var_os("MIMAS_SOLVE_TIMING")).is_some();
        let _solve_user_span = shared::trace::span("solve.user", "solve");
        let mut laps = shared::trace::LapTimer::new("PREPARED", "solve.user", timing);
        let mut lap = move |step: &str| {
            laps.lap(step);
        };
        shared::units::install(&self.units);
        // a program sees only the macros its own files declare
        parse::clear_macros();
        let user: Vec<(&str, &str)> = files.into_iter().collect();
        // shadowed operator words: a kit's `fn not` makes `not` a name in the
        // kit and in the files that `use` it, never upstream — computed over
        // the program and the shipped files together, as a page may `use` one
        let inherited = if !self.shipped_has_uses {
            let shipped_names: Vec<&str> = self.shipped.iter().map(|(n, _)| n.as_str()).collect();
            parse::lex::inherited_shadow_with_closed_shipped(
                &user,
                &shipped_names,
                &self.shipped_shadows,
            )
        } else {
            let shipped_refs: Vec<(&str, &str)> = self
                .shipped
                .iter()
                .map(|(n, t)| (n.as_str(), t.as_str()))
                .collect();
            parse::lex::inherited_shadow_with_shipped(&user, &shipped_refs, &self.shipped_shadows)
        };
        let shipped_cap = self
            .shipped_asts
            .borrow()
            .as_ref()
            .map_or(0, |a| a.len());
        let mut asts = Vec::with_capacity(user.len() + shipped_cap);
        let mut sources = self.shipped_sources.clone();
        let mut errors = Vec::new();
        let known_regions: Vec<String> = file_regions
            .map(|rs| {
                rs.iter()
                    .filter_map(|r| r.as_deref().filter(|s| !s.is_empty()).map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        for (file_id, (name, text)) in user.iter().enumerate() {
            sources.insert(file_id, NamedSource::new(*name, Arc::from(*text)));
            let (ast, parse_errors) = parse_file_extending_with_regions(
                text,
                file_id,
                name,
                inherited[file_id],
                &known_regions,
            );
            errors.extend(parse_errors);
            asts.push(ast);
        }
        // Only hydrate shipped ASTs for `expand_laws` when user code declares
        // an `impl`, a `pact` with laws, or a `fn` with `ensures`.
        // Also fall back safely when a user `const` might call a non-native
        // shipped function (whose `const_items` body lives in `shipped_asts`).
        let needs_laws = asts.iter().any(|ast| {
            ast.own_stmts().iter().any(|s| match s.kind() {
                parse::StmtKind::Item(item) => match item.kind() {
                    // An image needs shipped sources only if there is a law to
                    // expand. A user-defined law still triggers the Pact arm.
                    parse::ItemKind::Impl(i) => !self.from_image || i.pact.as_ref()
                        .is_some_and(|p| self.image_law_pacts.contains(&p.lexeme)),
                    // Scalar literals cannot invoke a shipped const function.
                    parse::ItemKind::Const(c) => !self.from_image || !matches!(
                        c.right.kind(),
                        parse::ExprKind::Literal(
                            parse::Literal::True | parse::Literal::False | parse::Literal::Null |
                            parse::Literal::Unit | parse::Literal::String(_) | parse::Literal::Int(_) |
                            parse::Literal::Float(_) | parse::Literal::Hex(_)
                        )
                    ),
                    parse::ItemKind::Pact(p) => !p.laws.is_empty(),
                    parse::ItemKind::Function(f) => !f.ensures.is_empty(),
                    _ => false,
                },
                _ => false,
            })
        });
        let mut shipped_rc = self.shipped_asts.borrow().clone();
        if errors.is_empty() && needs_laws {
            if self.from_image && shipped_rc.is_none() {
                let mut solver = Solver::new();
                solver.needs_shipped_asts = true;
                return Loaded {
                    asts,
                    shipped_asts: std::rc::Rc::new(Vec::new()),
                    sources,
                    errors,
                    warnings: Vec::new(),
                    std_substitutions_dirty: false,
                    from_stdlib_image: true,
                    solver,
                };
            }
            let s = shipped_rc.get_or_insert_with(|| self.ensure_shipped_asts());
            let laws = parse::expand_laws(&mut asts, s.as_slice());
            sources.extend(parse::law_sources(&laws));
            errors.extend(laws.errors);
        }
        lap("parse");
        let solver_step = if owned.is_some() { "take solver" } else { "clone solver" };
        let mut solver = owned.unwrap_or_else(|| self.solver.clone());
        solver.shipped_asts = shipped_rc.clone();
        if let Some(regions) = file_regions {
            for (file_id, region) in regions.iter().enumerate() {
                if let Some(name) = region {
                    solver.file_regions.insert(file_id, name.clone());
                }
            }
        }
        if let Some(cached) = cached {
            solver.cached_bodies = cached;
            solver.checked_bodies = Some(Default::default());
        }
        lap(solver_step);
        // the host's `data "…"` resolver rides on the program's solver --
        // per-program input, like the sources below
        solver.data_resolver = ambient_data_resolver();
        solver.set_sources(sources.clone());
        lap("set_sources");
        if errors.is_empty() {
            if let Err(error) = solver.solve_all(asts.iter()) {
                errors.push(error);
            }
        }
        lap("solve_all");
        let mut warnings = self.shipped_warnings.clone();
        warnings.append(&mut solver.warnings);
        lap("shipped asts");
        let std_substitutions_dirty = solver.std_substitutions_dirty();
        let shipped_asts = if self.from_image && solver.needs_shipped_asts {
            std::rc::Rc::new(Vec::new())
        } else if self.from_image {
            std::rc::Rc::new(Vec::new())
        } else {
            solver
                .materialized_shipped_asts
                .clone()
                .or(shipped_rc)
                .unwrap_or_else(|| self.ensure_shipped_asts())
        };
        Loaded {
            asts,
            shipped_asts,
            sources,
            errors,
            warnings: unwrap_warnings(warnings),
            std_substitutions_dirty,
            from_stdlib_image: self.from_image,
            solver,
        }
    }
}

/// `Rc<Report>`s back to the reports a host renders: a warning minted in
/// this solve is unique and unwraps; one shared with a prepared state is
/// re-rendered from its own text.
pub(crate) fn unwrap_warnings(warnings: Vec<std::rc::Rc<miette::Report>>) -> Vec<miette::Report> {
    warnings
        .into_iter()
        .map(|w| std::rc::Rc::try_unwrap(w).unwrap_or_else(|shared| miette::miette!("{shared:?}")))
        .collect()
}

struct RegisteredImage {
    bytes: &'static [u8],
    build_fingerprint: u64,
    features_mask: u64,
}

static STDLIB_IMAGE: std::sync::OnceLock<RegisteredImage> = std::sync::OnceLock::new();

impl RegisteredImage {
    fn decode(&self, library: &Library<()>) -> std::result::Result<Prepared, String> {
        let timing = std::env::var_os("LINA_SOLVE_TIMING")
            .or_else(|| std::env::var_os("MIMAS_SOLVE_TIMING"))
            .is_some();
        let start = timing.then(std::time::Instant::now);
        let result = crate::stdlib_image::decode_prepared_static(
            self.bytes, library, shipped_pairs(library), self.build_fingerprint, self.features_mask,
        );
        if let Some(start) = start {
            match &result {
                Ok(_) => eprintln!("PREPARE_IMAGE decode: {:?}", start.elapsed()),
                Err(why) => eprintln!("PREPARE_IMAGE fallback: {why}"),
            }
        }
        result
    }
}

/// Register a build-time immutable stdlib compiler image (`LINASI01`) for this
/// process. Validated against the live `Library<()>` and environment on load;
/// falls back safely to canonical `Prepared::new` on any mismatch.
pub fn register_stdlib_image(bytes: &'static [u8], build_fingerprint: u64, features_mask: u64) {
    let _ = STDLIB_IMAGE.set(RegisteredImage {
        bytes,
        build_fingerprint,
        features_mask,
    });
}

thread_local! {
    /// The solvers prepared on this thread, by `(library fingerprint, lazy, built_decls, use_image)` —
    /// one per distinct library and checking mode, built on first use.
    static PREPARED: std::cell::RefCell<HashMap<(u64, bool, bool, bool), std::rc::Rc<Prepared>>> =
        std::cell::RefCell::new(HashMap::new());
}

fn shipped_pairs(library: &Library<()>) -> Vec<(String, String)> {
    std::iter::once((BUILTIN_NAME, BUILTIN_SRC))
        .chain(library.sources().iter().copied())
        .map(|(n, t)| (n.to_string(), t.to_string()))
        .collect()
}

/// The thread's canonical (non-image) prepared solver for `library`.
pub fn prepared_canonical(
    library: &Library<()>,
) -> std::result::Result<std::rc::Rc<Prepared>, Vec<Error>> {
    let lazy = crate::lazy_std::enabled();
    let built = lazy && parse::built_decls::enabled();
    let key = (library.fingerprint(), lazy, built, false);
    if let Some(p) = PREPARED.with(|m| m.borrow().get(&key).cloned()) {
        shared::trace::mark(
            shared::trace::TID_MAIN,
            "solve.prepare.cache_hit",
            "solve",
            "skipped",
            "ok",
            Some("reused thread-local Prepared solver"),
        );
        return Ok(p);
    }
    let p = std::rc::Rc::new(Prepared::new(library)?);
    PREPARED.with(|m| m.borrow_mut().insert(key, p.clone()));
    Ok(p)
}

/// The thread's prepared solver for `library`, built on first use.
/// Uses a verified build-time stdlib compiler image when registered and enabled.
pub fn prepared(library: &Library<()>) -> std::result::Result<std::rc::Rc<Prepared>, Vec<Error>> {
    let lazy = crate::lazy_std::enabled();
    let built = lazy && parse::built_decls::enabled();
    let try_image = lazy && built && crate::stdlib_image::enabled() && STDLIB_IMAGE.get().is_some();
    if try_image {
        let key = (library.fingerprint(), lazy, built, true);
        if let Some(p) = PREPARED.with(|m| m.borrow().get(&key).cloned()) {
            return Ok(p);
        }
        if let Some(img) = STDLIB_IMAGE.get() {
            match img.decode(library) {
                Ok(p) => {
                    let rc = std::rc::Rc::new(p);
                    PREPARED.with(|m| m.borrow_mut().insert(key, rc.clone()));
                    return Ok(rc);
                }
                Err(why) => {
                    if library.is_callable_only() {
                        return Err(vec![miette::miette!("stdlib image rejected: {why}")]);
                    }
                }
            }
        }
    }
    prepared_canonical(library)
}

/// Parses and solves `files` (each a name and its text) against `library`,
/// on the thread's [`prepared`] solver for it. The solver can't take poison
/// yet, so a parse error in any file skips the solve.
pub fn load_files<'a>(
    files: impl IntoIterator<Item = (&'a str, &'a str)>,
    library: &Library<()>,
) -> Loaded {
    load_files_with_regions(
        files.into_iter().map(|(n, t)| (n, t, None)),
        library,
    )
}

/// Like [`load_files`], preserving file-level region namespaces for bare
/// `use "…";` includes returned by [`crate::file_uses::include_files`].
pub fn load_files_with_regions<'a>(
    files: impl IntoIterator<Item = (&'a str, &'a str, Option<&'a str>)>,
    library: &Library<()>,
) -> Loaded {
    let collected: Vec<(&'a str, &'a str, Option<&'a str>)> = files.into_iter().collect();
    match prepared(library) {
        Ok(p) => {
            let loaded = p.solve_with_regions(collected.iter().copied());
            if loaded.from_stdlib_image && loaded.solver.needs_shipped_asts {
                if library.is_callable_only() {
                    // Caller must reinstall full metadata library before canonical retry.
                    return loaded;
                }
                if std::env::var_os("LINA_SOLVE_TIMING")
                    .or_else(|| std::env::var_os("MIMAS_SOLVE_TIMING"))
                    .is_some()
                {
                    eprintln!("PREPARE_IMAGE retry_canonical: reached shipped body/law/reflection");
                }
                return match prepared_canonical(library) {
                    Ok(cp) => cp.solve_with_regions(collected),
                    Err(errors) => preparation_failed(errors),
                };
            }
            loaded
        }
        Err(errors) => preparation_failed(errors),
    }
}

/// Move a fresh solver into a single program. With a callable-only library,
/// the caller must reinstall full metadata on image rejection or if the
/// program needs shipped ASTs. Full metadata always takes the canonical path.
pub fn load_files_once<'a>(
    files: impl IntoIterator<Item = (&'a str, &'a str, Option<&'a str>)>,
    library: &Library<()>,
) -> Loaded {
    let prepared = if library.is_callable_only() {
        STDLIB_IMAGE.get()
            .ok_or_else(|| "no registered image".to_string())
            .and_then(|image| image.decode(library))
            .map_err(|why| vec![miette::miette!("stdlib image rejected: {why}")])
    } else {
        Prepared::new(library)
    };
    match prepared {
        // The image's precomputed resolutions use pointer identity to
        // detect edits to shared tables. Keep the original alive through
        // solving so even an in-place method addition triggers copy-on-write.
        Ok(p) if p.is_from_image() => p.solve_with_regions(files),
        Ok(mut p) => {
            let solver = std::mem::take(&mut p.solver);
            p.solve_regions(files, Some(solver))
        }
        Err(errors) => preparation_failed(errors),
    }
}

fn preparation_failed(errors: Vec<Error>) -> Loaded {
    Loaded {
        asts: Vec::new(),
        shipped_asts: std::rc::Rc::new(Vec::new()),
        sources: HashMap::new(),
        errors,
        warnings: Vec::new(),
        std_substitutions_dirty: false,
        from_stdlib_image: false,
        solver: Solver::new(),
    }
}

#[test]
fn single_program_leaves_no_prepared_library_in_the_cache() {
    let mut library = Library::new();
    library.add_source("math", "fn twice(n: int) -> int { n * 2 }\n");
    let files = [("main", "let answer: int = twice(3)\n", None)];
    let before = PREPARED.with(|cache| cache.borrow().len());
    let once = load_files_once(files, &library);
    assert!(once.errors.is_empty(), "{:?}", once.errors);
    assert_eq!(PREPARED.with(|cache| cache.borrow().len()), before);
    let cached = load_files_with_regions(files, &library);
    assert!(cached.errors.is_empty(), "{:?}", cached.errors);
    assert_eq!(once.solver.decs.len(), cached.solver.decs.len());
    assert_eq!(once.shipped_asts.len(), cached.shipped_asts.len());
    assert_eq!(once.std_substitutions_dirty, cached.std_substitutions_dirty);
}

/// Every `.mim` file under `root`, sorted by path, with whatever the walk couldn't read.
pub fn mim_files(root: &Path) -> (Vec<PathBuf>, Vec<std::io::Error>) {
    let mut files = Vec::new();
    let mut errors = Vec::new();
    for entry in WalkDir::new(root) {
        match entry {
            Ok(entry) => {
                let is_mim = entry.file_type().is_file()
                    && matches!(entry.path().extension().and_then(|e| e.to_str()), Some("lina" | "mimas" | "mim"));
                if is_mim {
                    files.push(entry.into_path());
                }
            }
            Err(e) => errors.push(std::io::Error::other(format!("{}: {e}", root.display()))),
        }
    }
    files.sort();
    (files, errors)
}
