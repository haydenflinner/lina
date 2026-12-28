use std::{collections::HashMap, rc::Rc, sync::Arc};

use api::Registry;
use compile::{
    AccessKind, BinOp, BodyId, Chunk, Constant, Decode, Decoder, Function, Module, OpCode,
    OpFormatPart, Program, Reg, Shadow, UnaryOp,
};
use gc_arena::{Arena, Gc, Rootable};
use shared::{Error, FnHeader, IdVec, StrInterner};
use smallvec::SmallVec;

use crate::{
    Closure, Ctx, DictMap, Fields, Frame, INLINE_FIELDS, Inspect, LocatedRtErr, RtErr, RtResult,
    Sources, StackFrame, Stashed, State, ThreadState, Val,
    conversion::{Args, LinaType},
    fixtures::DebugInfo,
};

const FUEL: usize = 1024;

/// Whether `chunk` is a generator body (`__generator(|__generator_type| ...)`).
/// Generator bodies own a separate register stack and rely on `run_dispatch`'s
/// interpreted resume path, so compiled tiers must leave them interpreted.
pub fn is_generator_chunk(chunk: &Chunk) -> bool {
    chunk.locals.contains_key("__generator_type")
}

#[cfg(feature = "op-count")]
mod op_count {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use compile::OpCode;

    pub static COUNTS: [AtomicU64; OpCode::COUNT] = [const { AtomicU64::new(0) }; OpCode::COUNT];

    /// Ops tallied against the running frame's `chunk` — the same
    /// per-op fetch_add the opcode table pays, but indexed by the
    /// function the op ran in, so the report can name hot functions
    /// rather than hot opcodes. Chunks past `CHUNK_CAP` fall into the
    /// last slot under the label `chunk>=cap`.
    pub const CHUNK_CAP: usize = 1 << 15;

    pub static CHUNKS: [AtomicU64; CHUNK_CAP + 1] = [const { AtomicU64::new(0) }; CHUNK_CAP + 1];

    pub fn note(body: compile::BodyId) {
        CHUNKS[body.index().min(CHUNK_CAP)].fetch_add(1, Relaxed);
    }

    /// Zero every counter — the statics accumulate across `Vm`s in the
    /// process, so a host profiling per-program resets between runs.
    pub fn reset() {
        for c in &CHUNKS {
            c.store(0, Relaxed);
        }
        for c in &COUNTS {
            c.store(0, Relaxed);
        }
    }

    pub fn report() {
        let mut rows: Vec<(OpCode, u64)> = (0..OpCode::COUNT)
            // SAFETY: repr(u8) enum, i < COUNT, same as the decode transmute
            .map(|i| {
                (
                    unsafe { std::mem::transmute::<u8, OpCode>(i as u8) },
                    COUNTS[i].load(Relaxed),
                )
            })
            .collect();
        rows.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        let total: u64 = rows.iter().map(|&(_, n)| n).sum();
        eprintln!("op counts ({total} total):");
        for (op, n) in rows {
            eprintln!("{n:>14}  {:>6.2}%  {op:?}", n as f64 / total as f64 * 100.0);
        }
    }
}

/// Result of [`Vm::resolve_for_scene`]: either a value drew itself via `img::Draw`, or (no such
/// method) the plain to-string fallback.
#[derive(Debug)]
pub enum SceneResult {
    Drawn(Inspect),
    Fallback(String),
}

/// One scalar in a host-built argument bag — [`Vm::resolve_for_call`] fills the callee's
/// declared parameter shape from `&[(&str, ArgVal)]` field entries (a struct's declared
/// field names, or a dict's keys).
#[derive(Debug, Clone)]
pub enum ArgVal {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
}

/// A `DataFrame` flattened to display cells — column names plus up to
/// `cap` rows of `AnyValue` display strings. [`Inspect`] flattens a frame to
/// `Other`, so a host that typesets `show_*` results as tables reads the
/// cells out with [`Vm::call_fn_read`] + [`table_data`]. Rows past `cap`
/// fold into `dropped` rather than being read out.
#[cfg(feature = "dataframe")]
#[derive(Debug)]
pub struct TableData {
    pub cols: Vec<String>,
    pub rows: Vec<Vec<String>>,
    /// Rows the `cap` left unread.
    pub dropped: usize,
}

/// [`TableData`] for a returned dataframe: strings come through unquoted,
/// everything else as `AnyValue`'s own display form (the same text the
/// frame's `Display` prints per cell).
#[cfg(feature = "dataframe")]
pub fn table_data(df: &crate::DataFrame<'_>, cap: usize) -> TableData {
    use polars::prelude::AnyValue;
    let borrowed = df.0.borrow();
    let df = &*crate::val::shown_frame(&borrowed.0);
    let cols: Vec<String> = df
        .get_column_names()
        .iter()
        .map(|n| n.as_str().to_string())
        .collect();
    let series: Vec<polars::prelude::Series> = df
        .get_column_names()
        .iter()
        .filter_map(|n| df.column(n.as_str()).ok())
        .map(|c| c.as_materialized_series().clone())
        .collect();
    let shown = df.height().min(cap);
    let mut rows = Vec::with_capacity(shown);
    for i in 0..shown {
        rows.push(
            series
                .iter()
                .map(|s| match s.get(i) {
                    Ok(AnyValue::String(s)) => s.to_string(),
                    Ok(AnyValue::StringOwned(s)) => s.as_str().to_string(),
                    Ok(v) => format!("{v}"),
                    Err(_) => String::new(),
                })
                .collect(),
        );
    }
    TableData {
        cols,
        rows,
        dropped: df.height() - shown,
    }
}

/// One call-stack frame's introspectable state -- for debuggers/visualizers built on top of
/// [`Vm`], not used by the interpreter itself. See [`Vm::frames`].
#[derive(Debug)]
pub struct FrameView {
    /// Stable identity for this specific live call, for diffing two snapshots against each
    /// other (see [`DebugEvent`]) -- unique among frames alive at once, since it's the frame's
    /// register-window offset into `ThreadState.regs`, and never reused while the frame lives.
    pub base: usize,
    pub chunk: BodyId,
    /// The source-level name of the function this frame is running, when it's a named
    /// top-level item (see [`Vm::chunk_name`]) -- `None` for closures and other synthetic
    /// chunks, which a coder-facing view has no source name to show anyway.
    pub function_name: Option<String>,
    pub ip: usize,
    pub loc: shared::Location,
    /// Every register in this frame's window, positional -- the raw, VM-shaped view. Meant
    /// for a "see deeper" / internals panel, not the coder-facing default.
    pub registers: Vec<Captured>,
    /// The subset of `registers` that are named source locals (`let x = ...`, params), in
    /// declaration order -- what a coder-facing view should actually show.
    pub locals: Vec<(String, Captured)>,
    /// `locals`, but name-labeled all the way down (struct name + field names, not positional)
    /// -- what a structural inspector should show instead of `locals`'s flat `Captured` dump.
    pub locals_inspect: Vec<(String, Inspect)>,
}

/// What changed on a single [`Vm::debug_step`], in source-level terms -- the vocabulary a
/// coder-facing debugger/visualizer should drive its display from, rather than raw register
/// writes. See [`Vm::debug_step_events`].
#[derive(Debug, Clone)]
pub enum DebugEvent {
    /// A frame for `function_name` came into existence -- a call was made.
    Called {
        base: usize,
        function_name: Option<String>,
    },
    /// A frame went out of existence -- it returned (or unwound via a raise).
    Returned { base: usize },
    /// A named local in a still-live frame took on a value it didn't have a moment ago --
    /// freshly bound (`was: None`) or reassigned (`was: Some(..)`).
    LocalChanged {
        base: usize,
        name: String,
        was: Option<Captured>,
        value: Captured,
    },
}

/// Outcome of running one `#[test]` function via [`Vm::run_tests`]. `error` is `None` on pass.
/// `PartialEq` but not `Eq` — `operands` holds `Inspect` trees, which carry floats.
#[derive(Debug, Clone, PartialEq)]
pub struct TestResult {
    pub name: String,
    pub error: Option<String>,
    /// The operand values a failing `check`/`assert!` compared, as
    /// [`Inspect`] trees — an example a debugger can open, not just the
    /// text inside `error`. `left, right` for a comparison or `in`,
    /// the predicate's arguments for a call check, the checked value
    /// alone for a bare `check x`. Empty on a pass, on a `#[tests]`
    /// expression that returned `false` (no assert rewrite records
    /// operands), and on faults outside an assert's operand list.
    pub operands: Vec<Inspect>,
    /// Ops the check's own call consumed — the vm's deterministic
    /// instruction count, the same on every run of the same program,
    /// so a run's cost compares on work, not wall time. `0` for a check
    /// that never ran. r[impl check.ops]
    pub ops: u64,
    /// A `check` inside a block that no run reached: neither passed nor
    /// failed (r[impl check.block.unreached]).
    pub not_reached: bool,
}

impl TestResult {
    /// Ran and held. A check no run reached has not passed.
    pub fn passed(&self) -> bool {
        self.error.is_none() && !self.not_reached
    }

    /// Ran and failed.
    pub fn failed(&self) -> bool {
        self.error.is_some()
    }
}

/// What `build_program` produces: the runnable program plus the
/// grades-pass artifacts a host surfaces (lint warnings, effect footprint).
/// A compiled program and what its compile reported, kept so that more
/// than one [`Vm`] can load it ([`Vm::compile_files_kept`],
/// [`Vm::from_kept`]). A host runs one text several times for one edit
/// (its live pass, then a probe of the same text, then a message
/// dispatch): it compiles the text once and loads this for the rest.
///
/// A Vm loaded from it is the Vm a fresh compile of the same files gives:
/// the program is a copy, and no Vm writes to what it shares (the
/// warnings).
pub struct Kept {
    allowed: Option<shared::Fx>,
    /// [`::api::Library::fingerprint`] of the library the compile had
    library: u64,
    program: Program,
    sources: Sources,
    warnings: Rc<Vec<miette::Report>>,
    script_fx: Vec<(String, shared::Fx)>,
    script_segments: Vec<(String, shared::Location, shared::Fx)>,
    field_hints: Vec<(shared::Location, String)>,
}

enum LitValChange {
    Int(i64, i64),
    Float(f64, f64),
    Str(String, String),
}

struct LitEdit {
    old_start: usize,
    old_end: usize,
    new_len: usize,
    change: LitValChange,
}

fn own_mark_boundary(source: &str) -> usize {
    let mut at = 0usize;
    let mut in_island = false;
    for line in source.split_inclusive('\n') {
        let end = at + line.len();
        if !parse::lex::line_in_island(line, &mut in_island)
            && let Some(name) = line.strip_prefix(parse::lex::PAGE_MARK)
            && name.trim().is_empty()
        {
            return end;
        }
        at = end;
    }
    0
}

fn is_safe_lit_prev(kind: parse::lex::TokKind<'_>) -> bool {
    use parse::lex::TokKind;
    matches!(
        kind,
        TokKind::LeftParenthesis
            | TokKind::Comma
            | TokKind::LeftSquare
            | TokKind::LeftBrace
            | TokKind::Equal
    )
}

fn is_safe_lit_next(kind: parse::lex::TokKind<'_>) -> bool {
    use parse::lex::TokKind;
    matches!(
        kind,
        TokKind::Comma
            | TokKind::RightParenthesis
            | TokKind::RightSquare
            | TokKind::RightBrace
            | TokKind::SemiColon
    )
}

/// Detect whether `old_source -> new_source` is a pure standalone literal edit
/// (Int/Float/Str of identical type, not adjacent to any operator, inside a
/// `fn` or `impl` method body, outside `const`/`check`/`where`/`ensures`).
pub fn diff_body_literal_edits(old_source: &str, new_source: &str) -> Option<Vec<(usize, usize, usize)>> {
    let edits = collect_body_literal_edits(old_source, new_source)?;
    Some(
        edits
            .into_iter()
            .map(|e| (e.old_start, e.old_end, e.new_len))
            .collect(),
    )
}

fn collect_body_literal_edits(old_source: &str, new_source: &str) -> Option<Vec<LitEdit>> {
    use parse::lex::{Lexer, TokKind};

    let split = own_mark_boundary(old_source);
    if split != own_mark_boundary(new_source) {
        return None;
    }
    if old_source.get(..split)? != new_source.get(..split)? {
        return None;
    }
    let old_own = &old_source[split..];
    let new_own = &new_source[split..];
    let mut lex_old = Lexer::new(old_own, 0, "old".into());
    let old_toks: Vec<_> = (&mut lex_old)
        .filter(|t| !t.kind.is_comment())
        .collect();
    if !lex_old.take_errors().is_empty() {
        return None;
    }
    let mut lex_new = Lexer::new(new_own, 0, "new".into());
    let new_toks: Vec<_> = (&mut lex_new)
        .filter(|t| !t.kind.is_comment())
        .collect();
    if !lex_new.take_errors().is_empty() || old_toks.len() != new_toks.len() {
        return None;
    }

    let mut edits = Vec::new();
    let mut brace_depth: usize = 0;
    let mut awaiting_fn_brace = false;
    let mut fn_body_depth: Option<usize> = None;
    let mut forbidden_stmt = false;

    for i in 0..old_toks.len() {
        let ot = &old_toks[i];
        let nt = &new_toks[i];
        if ot.kind != nt.kind {
            if fn_body_depth.is_none() || forbidden_stmt {
                return None;
            }
            if i == 0 || i + 1 >= old_toks.len() {
                return None;
            }
            if !is_safe_lit_prev(old_toks[i - 1].kind) || !is_safe_lit_next(old_toks[i + 1].kind) {
                return None;
            }
            let osp = ot.location.span();
            let nsp = nt.location.span();
            // Reject unit-suffixed numeric literals (next token starts right at end).
            if old_toks[i + 1].location.span().start() == osp.end()
                && matches!(old_toks[i + 1].kind, TokKind::Ident(_))
            {
                return None;
            }
            let change = match (ot.kind, nt.kind) {
                (TokKind::Int(a), TokKind::Int(b)) => LitValChange::Int(a, b),
                (TokKind::Float(a), TokKind::Float(b)) => LitValChange::Float(a, b),
                (TokKind::String(a), TokKind::String(b)) => LitValChange::Str(
                    parse::lex::unescape_str(a, &['"']),
                    parse::lex::unescape_str(b, &['"']),
                ),
                _ => return None,
            };
            edits.push(LitEdit {
                old_start: split + osp.start(),
                old_end: split + osp.end(),
                new_len: nsp.end() - nsp.start(),
                change,
            });
            if edits.len() > 32 {
                return None;
            }
        } else {
            match ot.kind {
                TokKind::Fn => {
                    awaiting_fn_brace = true;
                    forbidden_stmt = false;
                }
                TokKind::Const | TokKind::Ident("check" | "where" | "ensures") => {
                    if fn_body_depth.is_none() {
                        forbidden_stmt = true;
                    }
                }
                TokKind::LeftBrace => {
                    brace_depth += 1;
                    if awaiting_fn_brace {
                        awaiting_fn_brace = false;
                        fn_body_depth = Some(brace_depth);
                    }
                }
                TokKind::RightBrace => {
                    if fn_body_depth == Some(brace_depth) {
                        fn_body_depth = None;
                    }
                    brace_depth = brace_depth.saturating_sub(1);
                    if brace_depth == 0 {
                        forbidden_stmt = false;
                    }
                }
                _ => {}
            }
        }
    }
    if edits.is_empty() {
        None
    } else {
        Some(edits)
    }
}

fn shift_span(span: shared::Span, edits: &[LitEdit]) -> shared::Span {
    let mut ds: isize = 0;
    let mut de: isize = 0;
    for e in edits {
        let delta = e.new_len as isize - (e.old_end - e.old_start) as isize;
        if e.old_end <= span.start {
            ds += delta;
        }
        if e.old_end <= span.end {
            de += delta;
        } else if e.old_start == span.start && e.old_end == span.end {
            de += delta;
        }
    }
    shared::Span::new(
        (span.start as isize + ds).max(0) as usize,
        (span.end as isize + de).max(0) as usize,
    )
}

fn shift_loc(loc: shared::Location, edits: &[LitEdit]) -> shared::Location {
    if loc.file_id != 0 || loc.is_synthetic() {
        return loc;
    }
    shared::Location::new(loc.file_id, shift_span(loc.span, edits))
}

enum PatchWrite {
    Int(usize, i64),
    Float(usize, f64),
    Str(usize, String),
}

fn find_literal_patches(
    chunks: &IdVec<BodyId, Chunk>,
    bytes: &[u8],
    strs: &StrInterner,
    old_source: &str,
    new_source: &str,
) -> Option<(Vec<LitEdit>, Vec<PatchWrite>)> {
    let edits = collect_body_literal_edits(old_source, new_source)?;
    let mut ranges: Vec<(BodyId, usize, usize)> = chunks
        .iter()
        .map(|(id, c)| (id, c.offset, 0))
        .collect();
    ranges.sort_by_key(|(_, off, _)| *off);
    let total_bytes = bytes.len();
    for idx in 0..ranges.len() {
        let end = ranges
            .get(idx + 1)
            .map_or(total_bytes, |(_, next_off, _)| *next_off);
        ranges[idx].2 = end;
    }

    let mut patches: Vec<PatchWrite> = Vec::new();
    let mut matched = vec![0usize; edits.len()];

    for (body_id, start, end) in ranges {
        let chunk = &chunks[body_id];
        // Quick skip: only decode chunks that have at least one FileId(0) loc
        // matching an edit span.
        let touches = chunk.locs.iter().any(|(_, loc)| {
            loc.file_id == 0
                && edits
                    .iter()
                    .any(|e| e.old_start == loc.span.start && e.old_end == loc.span.end)
        });
        if !touches {
            continue;
        }
        let mut decoder = Decoder {
            bytes: bytes[start..end].to_vec(),
            ip: 0,
        };
        while decoder.ip < decoder.bytes.len() {
            let rel_start = decoder.ip;
            let op = compile::Op::decode(&mut decoder);
            let loc = chunk.loc_at(rel_start as u32);
            if loc.file_id != 0 {
                continue;
            }
            let Some(eidx) = edits
                .iter()
                .position(|e| e.old_start == loc.span.start && e.old_end == loc.span.end)
            else {
                continue;
            };
            let abs_payload = start + rel_start + 4;
            match (op, &edits[eidx].change) {
                (
                    compile::Op::LoadConst {
                        constant: Constant::Int(v),
                        ..
                    },
                    LitValChange::Int(old_v, new_v),
                ) if v == *old_v => {
                    patches.push(PatchWrite::Int(abs_payload, *new_v));
                    matched[eidx] += 1;
                }
                (
                    compile::Op::LoadConst {
                        constant: Constant::Float(v),
                        ..
                    },
                    LitValChange::Float(old_v, new_v),
                ) if v.to_bits() == old_v.to_bits() => {
                    patches.push(PatchWrite::Float(abs_payload, *new_v));
                    matched[eidx] += 1;
                }
                (
                    compile::Op::LoadConst {
                        constant: Constant::Str(sid),
                        ..
                    },
                    LitValChange::Str(old_s, new_s),
                ) if strs.get(sid) == old_s.as_str() => {
                    patches.push(PatchWrite::Str(abs_payload, new_s.clone()));
                    matched[eidx] += 1;
                }
                _ => return None,
            }
        }
    }
    if matched.iter().any(|&c| c == 0) {
        return None;
    }
    Some((edits, patches))
}

impl Kept {
    /// O(1) literal-only incremental relink: when `old_source -> new_source`
    /// only modifies standalone `Int`/`Float`/`Str` literals inside function
    /// or `impl` method bodies (verified token-for-token and op-for-op against
    /// `chunk.locs`), patch the fixed-width `LoadConst` operands in `program.bytes`
    /// directly and return an updated `Kept` in sub-millisecond time.
    pub fn patch_literals(&self, old_source: &str, new_source: &str) -> Option<Rc<Kept>> {
        let (edits, patches) = find_literal_patches(
            &self.program.chunks,
            &self.program.bytes,
            &self.program.strs,
            old_source,
            new_source,
        )?;

        let mut program = self.program.clone();
        for p in patches {
            match p {
                PatchWrite::Int(pos, v) => {
                    program.bytes[pos..pos + 8].copy_from_slice(&v.to_le_bytes());
                }
                PatchWrite::Float(pos, v) => {
                    program.bytes[pos..pos + 8].copy_from_slice(&v.to_le_bytes());
                }
                PatchWrite::Str(pos, s) => {
                    let sid = program.strs.intern(&s);
                    program.bytes[pos..pos + 4].copy_from_slice(&(sid.index() as u32).to_le_bytes());
                }
            }
        }
        let has_len_shift = edits
            .iter()
            .any(|e| e.new_len != (e.old_end - e.old_start));
        if has_len_shift {
            for (_, chunk) in program.chunks.iter_mut() {
                for (_, loc) in &mut chunk.locs {
                    *loc = shift_loc(*loc, &edits);
                }
            }
            program.print_dims = program
                .print_dims
                .into_iter()
                .map(|(loc, d)| (shift_loc(loc, &edits), d))
                .collect();
            program.echo_units = program
                .echo_units
                .into_iter()
                .map(|(loc, u)| (shift_loc(loc, &edits), u))
                .collect();
            program.print_shapes = program
                .print_shapes
                .into_iter()
                .map(|(loc, s)| (shift_loc(loc, &edits), s))
                .collect();
        }
        let mut sources = self.sources.clone();
        if let Some(prev) = sources.get(&0) {
            let name = prev.name().to_string();
            sources.insert(0, miette::NamedSource::new(name, Arc::from(new_source)));
        }
        let script_segments = if has_len_shift {
            self.script_segments
                .iter()
                .map(|(f, loc, fx)| (f.clone(), shift_loc(*loc, &edits), *fx))
                .collect()
        } else {
            self.script_segments.clone()
        };
        let field_hints = if has_len_shift {
            self.field_hints
                .iter()
                .map(|(loc, s)| (shift_loc(*loc, &edits), s.clone()))
                .collect()
        } else {
            self.field_hints.clone()
        };
        Some(Rc::new(Kept {
            allowed: self.allowed,
            library: self.library,
            program,
            sources,
            warnings: self.warnings.clone(),
            script_fx: self.script_fx.clone(),
            script_segments,
            field_hints,
        }))
    }
}

struct BuiltProgram {
    program: Program,
    /// The compiler IR the program was lowered from — `compile` only drains
    /// the pieces it serializes (`str_interner`, `resolutions.root`, tests,
    /// `closure_bodies`); bodies/insts/type resolutions stay live for
    /// consumers like wasmgen that want SSA structure rather than bytecode.
    ir: compile::Ir,
    sources: Sources,
    warnings: Vec<miette::Report>,
    /// `(file, inferred top-level Fx)` per solved file.
    script_fx: Vec<(String, shared::Fx)>,
    /// `(file, site, inferred Fx)` per top-level statement.
    script_segments: Vec<(String, shared::Location, shared::Fx)>,
    /// Values filling a struct field without naming it, with the field.
    field_hints: Vec<(shared::Location, String)>,
}

/// Why [`Vm::install_bc_for`] refused a body table: it was generated for
/// another program layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BcMismatch {
    pub built: u64,
    pub loaded: u64,
    pub built_bodies: usize,
    pub loaded_bodies: usize,
}

impl std::fmt::Display for BcMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "generated bodies are for another program: built for layout {:#018x} with {} bodies, loaded layout {:#018x} has {}",
            self.built, self.built_bodies, self.loaded, self.loaded_bodies
        )
    }
}

impl std::error::Error for BcMismatch {}

pub struct Vm {
    pub(crate) entry: BodyId,
    pub(crate) code: Decoder,
    pub(crate) chunks: IdVec<BodyId, Chunk>,
    pub(crate) signatures: Rc<IdVec<BodyId, Option<Function>>>,
    /// as in, strings from the compiler, not "c string". i know this is dumb and yet here I am
    pub(crate) c_strs: StrInterner,
    pub(crate) arena: Arena<Rootable![State<'_>]>,
    pub(crate) sources: Sources,
    /// Flattened `path::to::fn` -> `BodyId` view of `root`, kept for the call-path and
    /// test-running consumers that predate the module tree.
    pub(crate) items: HashMap<String, BodyId>,
    /// Functions marked `#[test]`, in source order. Each name is a key in `items`.
    pub(crate) tests: Vec<String>,
    /// The top level ran to its end since the last reset, so its `let`s
    /// hold values a check can read. [`Vm::run_tests`] runs it first when not.
    pub(crate) top_level_ran: bool,
    /// `items` inverted, for labeling a frame with its source-level function name -- see
    /// [`Vm::chunk_name`]. Rebuilt whenever `items` is (`load_program`).
    pub(crate) chunk_names: HashMap<BodyId, String>,
    /// Method name -> `BodyId` per struct, indexed by `struct_id` exactly like `struct_names`
    /// (`State.struct_names`) is -- see [`Vm::call_method_on_first_instance`].
    pub(crate) methods: Vec<HashMap<String, BodyId>>,
    /// Declared field names per struct, indexed by `struct_id` like `methods` -- see
    /// [`Val::inspect`] and [`Vm::frames`]'s `locals_inspect`.
    pub(crate) field_names: Vec<Vec<String>>,
    /// For a `struct_id` that is an enum variant's layout, the variant's
    /// declaration-order index (`Some`); `None` for structs -- the third table
    /// [`Val::inspect`] needs, so an inspected `Instance` carries its variant
    /// ordinal (a numeric channel reads `Playing` as 0 like the old int flags).
    pub(crate) variant_ordinals: Vec<Option<u32>>,
    /// Declared unit per field, parallel to `field_names` -- see [`Vm::graph`].
    pub(crate) field_dims: Vec<Vec<Option<shared::units::Dim>>>,
    /// Per struct, whether the program never mutates it -- a value, which a host draws
    /// inline (`Program::value_adts`).
    pub(crate) value_adts: Vec<bool>,
    pub(crate) root: Rc<Module>,
    pub(crate) registry: Registry,
    /// Compiled body fns as raw machine words, one slot per `BodyId` (zero =
    /// no generated body, that chunk dispatches through `step_one` as usual).
    /// Installed via [`Vm::install_bc`]. Generated callers index this same
    /// table through `BodyEnv`, so a later tier-up is visible to modules
    /// compiled before their callee.
    pub(crate) bc: Option<Vec<usize>>,
    /// The adaptive-tiering controller — see [`crate::tier`]. When `Some`,
    /// it owns the `bc` table: entries appear as chunks compile, and a host
    /// must not mix its own `install_bc` with tiering on one Vm.
    pub(crate) tier: Option<crate::tier::Ctl>,
    /// Lint warnings the grades pass emitted while loading this program
    /// (unused bindings, dead stores, `must_use` discards). Compile used to
    /// drop them; a host renders them on the source cells instead. Shared
    /// with every other Vm loaded from the same [`Kept`] program.
    pub(crate) warnings: Rc<Vec<miette::Report>>,
    /// `(file, inferred top-level Fx)` from the same load — the program's
    /// effect footprint, for hosts that badge a page with what it may do.
    pub(crate) script_fx: Vec<(String, shared::Fx)>,
    /// `(file, site, inferred Fx)` per top-level statement from the same
    /// load — a `check` line or `use`-spliced stmt's own footprint.
    pub(crate) script_segments: Vec<(String, shared::Location, shared::Fx)>,
    /// Each value that fills a struct field without naming it (`V(0, -1)`),
    /// with the field it fills: a host editor shows the long form.
    pub(crate) field_hints: Vec<(shared::Location, String)>,
    /// The program's `unit` declarations, installed into the live units
    /// table at every dispatch entry — another program's compile between
    /// this Vm's load and run must not make `.to("tile")` stop resolving.
    pub(crate) units: std::rc::Rc<shared::units::CustomUnits>,
    /// Compiled `machine` specifications loaded from `Program::machines`.
    pub(crate) machines: Vec<compile::MachineSpec>,
    /// Compiled `@refines` / `law refines` specs loaded from `Program::refines`.
    pub(crate) refines: Vec<compile::CompiledRefinesSpec>,
}

impl Vm {
    pub fn new() -> Self {
        // clippy wants `Arena::new(State::new)`, but that doesn't compile -- the closure is what
        // lets inference tie `State<'_>` to `Rootable::Root<'gc>`
        #[allow(clippy::redundant_closure)]
        let arena = Arena::new(|mc| State::new(mc));
        Self {
            top_level_ran: false,
            entry: BodyId::ZERO,
            code: Decoder {
                bytes: Vec::new(),
                ip: 0,
            },
            chunks: IdVec::new(),
            signatures: Rc::default(),
            c_strs: StrInterner::new(),
            arena,
            sources: Sources::new(),
            items: HashMap::default(),
            tests: Vec::new(),
            chunk_names: HashMap::default(),
            methods: Vec::new(),
            field_names: Vec::new(),
            variant_ordinals: Vec::new(),
            field_dims: Vec::new(),
            value_adts: Vec::new(),
            root: Rc::default(),
            registry: Registry::new(),
            bc: None,
            tier: None,
            warnings: Rc::default(),
            script_fx: Vec::new(),
            script_segments: Vec::new(),
            field_hints: Vec::new(),
            units: Default::default(),
            machines: Vec::new(),
            refines: Vec::new(),
        }
    }

    /// Installs generated bodies only when they were built for the loaded
    /// program. `fingerprint` is the [`compile::layout_fingerprint`] the
    /// generator saw (bcgen output carries it as `fingerprint()`). A body
    /// built from other IR bakes in other registers, offsets, string ids
    /// and proved checks, so it is refused here with nothing installed,
    /// even when the two tables hold the same number of bodies.
    /// r[impl lina.bc.layout]
    pub fn install_bc_for(
        &mut self,
        fingerprint: u64,
        bodies: Vec<Option<crate::bc::BodyFn>>,
    ) -> std::result::Result<(), BcMismatch> {
        let loaded = compile::layout_fingerprint(self.entry, &self.chunks, &self.code.bytes, &self.c_strs);
        if fingerprint != loaded || bodies.len() != self.chunks.len() {
            return Err(BcMismatch {
                built: fingerprint,
                loaded,
                built_bodies: bodies.len(),
                loaded_bodies: self.chunks.len(),
            });
        }
        self.install_bc(bodies);
        Ok(())
    }

    /// Install bcgen-specialized body fns, one slot per `BodyId`. Bodies with a
    /// `Some` entry dispatch through the generated fn instead of `step_one`;
    /// generated code still produces the same `Flow`s, so calls, returns, fuel,
    /// pauses and snapshots ride the usual machinery. Nothing here checks that
    /// the bodies were built from the loaded program: that holds for JIT bodies
    /// compiled from it, and prebuilt bodies go through
    /// [`Vm::install_bc_for`].
    pub fn install_bc(&mut self, mut bodies: Vec<Option<crate::bc::BodyFn>>) {
        // Compiled callees index this table raw from generated code, so it must
        // cover every BodyId even when a host hands in a sparse/shorter vector.
        // Generator bodies own a separate register stack and rely on
        // `run_dispatch`'s interpreted resume path, so keep their slots empty
        // while allowing non-generator bodies in the same program to install.
        bodies.resize(self.chunks.len(), None);
        let words = bodies
            .into_iter()
            .enumerate()
            .map(|(i, f)| {
                if is_generator_chunk(&self.chunks[BodyId::from(i as u32)]) {
                    0
                } else {
                    f.map_or(0, |f| f as usize)
                }
            })
            .collect::<Vec<_>>();
        self.bc = if words.iter().any(|&w| w != 0) {
            Some(words)
        } else {
            None
        };
    }

    /// Turn on adaptive tiering with the original inline compiler seam —
    /// HotSpot's loop, reduced to its mechanics. The dispatch loop counts
    /// ops per chunk; a chunk whose count crosses `config.threshold` becomes
    /// a compile request at the next dispatch-batch boundary. This adapter
    /// compiles inline for backward compatibility. Hosts with a real compile
    /// mechanism should use [`Vm::enable_tiering_sink`]. The tier controller
    /// owns the `bc` table from here on: a host must not mix its own
    /// `install_bc` with tiering on one Vm. Generator body chunks are marked
    /// inert and never compiled or installed; other chunks remain eligible.
    pub fn enable_tiering(
        &mut self,
        compiler: Box<dyn crate::tier::Compiler>,
        config: crate::tier::Config,
    ) {
        self.enable_tiering_sink(
            Box::new(crate::tier::InlineCompileSink::new(compiler)),
            config,
        );
    }

    /// Turn on adaptive tiering with a host-provided compile sink. The VM
    /// submits owned compile requests and drains completions only at
    /// dispatch-batch safepoints; interpretation continues in between. See
    /// [`crate::tier`] for the epoch, backpressure and installation rules.
    pub fn enable_tiering_sink(
        &mut self,
        sink: Box<dyn crate::tier::CompileSink>,
        config: crate::tier::Config,
    ) {
        self.tier = Some(crate::tier::Ctl::new(sink, config));
        self.tier_sync_program();
    }

    /// The tiering controller's state — compiled chunks, failures, counters.
    /// `None` when tiering was never enabled.
    pub fn tier_report(&self) -> Option<crate::tier::Report> {
        let ctl = self.tier.as_ref()?;
        let counts = self
            .arena
            .mutate(|_, state| state.tier_hot.counts.borrow().clone());
        let native_counts = self
            .arena
            .mutate(|_, state| state.tier_hot.native_counts.borrow().clone());
        let interpreted_ops = counts.iter().sum();
        let native_ops = native_counts.iter().sum();
        Some(crate::tier::Report {
            inert: ctl.inert,
            inert_bodies: ctl.inert_bodies.clone(),
            compiled: ctl.compiled.clone(),
            failed: ctl.failed.clone(),
            counts,
            native_counts,
            interpreted_ops,
            native_ops,
            total_ops: interpreted_ops + native_ops,
            compile_time_total: ctl.compile_time_total,
            requests: ctl.requests,
            inflight_bodies: ctl.inflight_bodies(),
            dropped_completions: ctl.dropped_completions,
            backpressure_boundaries: ctl.backpressure_boundaries,
        })
    }

    /// Size the controller and the counters to the program just loaded (or
    /// to the program already loaded when tiering is enabled). Old compiled
    /// modules are dropped — their `BodyId`s mean nothing in the new
    /// program — so the body table goes first.
    fn tier_sync_program(&mut self) {
        let Some(ctl) = &mut self.tier else {
            return;
        };
        if ctl.table.iter().any(Option::is_some) {
            self.bc = None;
        }
        let n = self.chunks.len();
        let mut inert_bodies = Vec::new();
        ctl.table = vec![None; n];
        ctl.state = self
            .chunks
            .iter()
            .map(|(id, c)| {
                if is_generator_chunk(c) {
                    inert_bodies.push(id);
                    crate::tier::SlotState::Inert
                } else {
                    crate::tier::SlotState::Cold
                }
            })
            .collect();
        ctl.keepalives.clear();
        ctl.compiled.clear();
        ctl.failed.clear();
        ctl.compile_time_total = std::time::Duration::ZERO;
        ctl.program_epoch = ctl.program_epoch.wrapping_add(1);
        ctl.input = Some(std::sync::Arc::new(crate::tier::CompileInput {
            chunks: self.chunks.clone(),
            bytes: self.code.bytes.clone(),
        }));
        ctl.inflight.clear();
        ctl.requests = 0;
        ctl.dropped_completions = 0;
        ctl.backpressure_boundaries = 0;
        ctl.armed_at = std::time::Instant::now();
        ctl.inert = n > 0 && inert_bodies.len() == n;
        ctl.inert_bodies = inert_bodies;
        let threshold = ctl.config.threshold;
        let inert = ctl.inert;
        self.arena.mutate(|_, state| {
            // empty counts mark the inert state — the dispatch loop reads
            // emptiness once per entry and never increments
            *state.tier_hot.counts.borrow_mut() = if inert { Vec::new() } else { vec![0; n] };
            *state.tier_hot.native_counts.borrow_mut() =
                if inert { Vec::new() } else { vec![0; n] };
            state.tier_hot.dirty.set(false);
            state.tier_hot.threshold.set(threshold as u64);
        });
    }

    /// Exact decoded-op count for one chunk. Decoding one candidate at a
    /// batch boundary is cheap next to even a rejected cranelift compile.
    fn chunk_op_count(chunks: &IdVec<BodyId, compile::Chunk>, bytes: &[u8], body: BodyId) -> usize {
        let chunk = &chunks[body];
        let end = chunks
            .iter()
            .map(|(_, c)| c.offset)
            .filter(|o| *o > chunk.offset)
            .min()
            .unwrap_or(bytes.len());
        let mut decoder = compile::Decoder {
            bytes: bytes.to_vec(),
            ip: chunk.offset,
        };
        let mut n = 0;
        while decoder.ip < end {
            let _ = <compile::Op as compile::Decode>::decode(&mut decoder);
            n += 1;
        }
        n
    }

    /// Drain every compile completion now available and install the valid
    /// artifacts. This is the only installation path: artifacts never enter
    /// the body table from a compile thread. Stale epochs, unknown request
    /// ids, duplicate completions and bodies no longer in `Compiling` are
    /// dropped; see the epoch rules in [`crate::tier`].
    fn tier_drain_completions(&mut self) {
        let Some(ctl) = self.tier.as_mut() else {
            return;
        };
        let completions = ctl.sink.drain();
        if completions.is_empty() {
            return;
        }
        let mut installed = false;
        for completion in completions {
            if completion.epoch != ctl.program_epoch {
                ctl.dropped_completions += 1;
                continue;
            }
            let Some((bodies, knobs, submit_elapsed)) = ctl.inflight.remove(&completion.id) else {
                ctl.dropped_completions += 1;
                continue;
            };
            if completion.results.len() != bodies.len() {
                let e = format!(
                    "compiler returned {} results for a {}-body batch",
                    completion.results.len(),
                    bodies.len()
                );
                for bid in bodies {
                    if ctl.state.get(bid.index()) == Some(&crate::tier::SlotState::Compiling) {
                        ctl.state[bid.index()] = crate::tier::SlotState::Failed;
                        ctl.failed.push((bid, e.clone()));
                    }
                }
                continue;
            }
            let n = bodies.len() as u32;
            let share = completion.compile_time / n;
            let remainder = completion.compile_time - share * n;
            for ((ix, result), bid) in completion.results.into_iter().enumerate().zip(bodies) {
                let body = bid.index();
                if ctl.state.get(body) != Some(&crate::tier::SlotState::Compiling)
                    || is_generator_chunk(&self.chunks[bid])
                {
                    ctl.dropped_completions += 1;
                    continue;
                }
                // A batch has one wall-clock compile, while the report is
                // per body. Amortize evenly and put rounding loss on the
                // first member so their sum remains the measured total.
                let compile_time = if ix == 0 { share + remainder } else { share };
                match result {
                    Ok(compiled) => {
                        ctl.table[body] = Some(compiled.body);
                        ctl.state[body] = crate::tier::SlotState::Compiled;
                        let shape = compiled.shape;
                        let source = self.chunks[bid]
                            .locs
                            .iter()
                            .find(|(_, loc)| !loc.is_synthetic())
                            .map(|(_, loc)| *loc);
                        let source_file = source.and_then(|loc| {
                            self.sources
                                .get(&loc.file_id)
                                .map(|src| src.name().to_string())
                        });
                        ctl.compiled.push(crate::tier::CompiledRecord {
                            body: bid,
                            code_size: compiled.code_size,
                            compile_time,
                            submit_elapsed,
                            install_elapsed: ctl.armed_at.elapsed(),
                            knobs: knobs.clone(),
                            chunk_ops: shape.chunk_ops,
                            registers: shape.registers,
                            shadow_ints: shape.shadow_ints,
                            shadow_floats: shape.shadow_floats,
                            flush_sites: shape.flush_sites,
                            flush_entries: shape.flush_entries,
                            name: self.chunk_names.get(&bid).cloned(),
                            source,
                            source_file,
                        });
                        ctl.keepalives.push(compiled.keepalive);
                        ctl.compile_time_total += compile_time;
                        installed = true;
                    }
                    Err(e) => {
                        // A failed compile leaves the chunk interpreted,
                        // which is always correct — record it and don't retry.
                        ctl.state[body] = crate::tier::SlotState::Failed;
                        ctl.failed.push((bid, e));
                    }
                }
            }
        }
        if installed {
            let table = ctl.table.clone();
            self.install_bc(table);
        }
    }

    /// Build compile requests for hot cold bodies and submit them to the
    /// sink. Returns true when backpressure or the per-boundary scan cap left
    /// eligible work for a later boundary. No body is ever requested twice:
    /// submission moves it from `Cold` to `Compiling` before the sink call.
    fn tier_submit_requests(&mut self, counts: Vec<u64>) -> bool {
        let Some(ctl) = self.tier.as_mut() else {
            return false;
        };
        let threshold = ctl.config.threshold;
        // hot, still-cold chunks, hottest first
        let mut pending: Vec<(u64, usize)> = counts
            .iter()
            .enumerate()
            .filter(|(i, c)| {
                **c >= threshold as u64 && ctl.state.get(*i) == Some(&crate::tier::SlotState::Cold)
            })
            .map(|(i, c)| (*c, i))
            .collect();
        pending.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        let capacity = ctl
            .config
            .max_inflight_bodies
            .saturating_sub(ctl.inflight_bodies());
        if !pending.is_empty() && pending.len() > capacity {
            ctl.backpressure_boundaries += 1;
        }
        let allowed = ctl.config.max_compiles_per_boundary.min(capacity);
        let mut remaining = false;
        if pending.len() > allowed {
            remaining = true;
            pending.truncate(allowed);
        }
        struct Ready {
            body: usize,
            bid: BodyId,
            knobs: crate::tier::Knobs,
        }

        let mut ready = Vec::new();
        for (ops, body) in pending {
            let bid = BodyId::from(body as u32);
            let chunk = &self.chunks[bid];
            if is_generator_chunk(chunk) {
                ctl.state[body] = crate::tier::SlotState::Inert;
                continue;
            }
            let chunk_ops = Self::chunk_op_count(&self.chunks, &self.code.bytes, bid);
            let mut refuse = Vec::new();
            if let Some(max) = ctl.config.admission.max_chunk_ops {
                if chunk_ops > max {
                    refuse.push(format!("{chunk_ops} ops over cap {max}"));
                }
            }
            if let Some(max) = ctl.config.admission.max_registers {
                if chunk.regs > max {
                    refuse.push(format!("{} registers over cap {max}", chunk.regs));
                }
            }
            if !refuse.is_empty() {
                ctl.state[body] = crate::tier::SlotState::Failed;
                ctl.failed
                    .push((bid, format!("admission refused: {}", refuse.join(", "))));
                continue;
            }
            let knobs = match &mut ctl.config.policy {
                Some(policy) => policy(&crate::tier::Query {
                    body: bid,
                    ops,
                    chunk_ops,
                    chunk,
                }),
                None => ctl.config.knobs.clone(),
            };
            ready.push(Ready { body, bid, knobs });
        }

        // Chunks that tier in at the same boundary with the same knobs form
        // one backend batch. A backend can then share its module fixed costs
        // and resolve static calls inside the batch directly; different knob
        // vectors preserve the old one-at-a-time behavior.
        let Some(input) = ctl.input.clone() else {
            return remaining;
        };
        let mut at = 0;
        while at < ready.len() {
            let mut end = at + 1;
            while end < ready.len() && ready[end].knobs == ready[at].knobs {
                end += 1;
            }
            let group = &ready[at..end];
            let bids: Vec<BodyId> = group.iter().map(|r| r.bid).collect();
            let knobs = group[0].knobs.clone();
            let id = ctl.next_request;
            ctl.next_request = ctl.next_request.wrapping_add(1);
            for r in group {
                ctl.state[r.body] = crate::tier::SlotState::Compiling;
            }
            let submit_elapsed = ctl.armed_at.elapsed();
            ctl.inflight
                .insert(id, (bids.clone(), knobs.clone(), submit_elapsed));
            ctl.requests += 1;
            ctl.sink.submit(crate::tier::CompileRequest {
                epoch: ctl.program_epoch,
                id,
                bodies: bids,
                input: input.clone(),
                knobs,
            });
            at = end;
        }
        remaining
    }

    /// The compile-protocol safepoint, called between dispatch batches (see
    /// [`crate::tier`]). Completions are drained even when no hotness scan is
    /// due; that is the small fixed cost of asynchronous tiering on the
    /// interpreted path. Requests are scanned only when the dirty flag says a
    /// counter crossed. A second drain after submission installs an inline or
    /// genuinely instant completion at the same safepoint, preserving the old
    /// synchronous adapter's timing semantics.
    fn tier_boundary(&mut self) {
        if self.tier.is_none() {
            return;
        }
        self.tier_drain_completions();
        let counts = self.arena.mutate(|_, state| {
            if !state.tier_hot.dirty.get() {
                return None;
            }
            state.tier_hot.dirty.set(false);
            Some(state.tier_hot.counts.borrow().clone())
        });
        let Some(counts) = counts else {
            return;
        };
        let remaining = self.tier_submit_requests(counts);
        self.tier_drain_completions();
        if remaining {
            self.arena.mutate(|_, state| state.tier_hot.dirty.set(true));
        }
    }

    /// Load `program`, replacing whatever this Vm was running.
    pub fn load_program(&mut self, program: Program) {
        let Program {
            entry,
            chunks,
            signatures,
            strs,
            bytes,
            root,
            struct_names,
            methods,
            field_names,
            variant_ordinals,
            field_dims,
            print_dims,
            echo_units,
            print_shapes,
            hole_shapes,
            field_shapes,
            shown_units,
            show_bodies,
            field_tys: _,
            value_adts,
            unboxed_adts,
            tests,
            units,
            pact_vtables,
            bulk_plans,
            proved_traps,
            machines,
            refines,
        } = program;
        self.machines = machines;
        self.refines = refines;
        self.value_adts = value_adts.into_values().collect();
        let unboxed_adts: Vec<bool> = unboxed_adts.into_values().collect();
        self.units = units;
        self.entry = entry;
        self.code = Decoder { bytes, ip: 0 };
        self.chunks = chunks;
        self.c_strs = strs;
        self.root = Rc::new(root);
        self.install_signatures(signatures);

        // flatten the module tree into the `items` map the pre-`root` consumers (call paths,
        // chunk_names, tests) still read.
        fn flatten(module: &Module, prefix: String, items: &mut HashMap<String, BodyId>) {
            for (name, f) in &module.functions {
                items.insert(format!("{prefix}{name}"), f.body);
            }
            // r[impl check.test.impl] a type's members call as
            // `Type::member` — `#[test]` on a self-less member registers
            // that path
            for (ty_name, ty) in &module.types {
                for (name, f) in &ty.methods {
                    items.insert(format!("{prefix}{ty_name}::{name}"), f.body);
                }
            }
            for (name, m) in &module.modules {
                flatten(m, format!("{prefix}{name}::"), items);
            }
        }
        let mut items = HashMap::new();
        flatten(&self.root, String::new(), &mut items);
        // one body may export under two keys: a page region's item answers to
        // `game_loop` and to `game-kit::game_loop` (C2). The name a body
        // shows (a pause point, a trace frame) must not follow the HashMap's
        // iteration order, which differs per process: take the shortest
        // key, ties in byte order, so it is a function of the source alone.
        let mut chunk_names: HashMap<BodyId, String> = HashMap::default();
        for (name, &body) in &items {
            match chunk_names.get(&body) {
                Some(have) if (have.len(), have.as_str()) <= (name.len(), name.as_str()) => {}
                _ => {
                    chunk_names.insert(body, name.clone());
                }
            }
        }
        self.chunk_names = chunk_names;
        self.items = items;
        self.tests = tests;
        self.methods = methods.into_values().collect();
        let field_names: Vec<Vec<String>> = field_names.into_values().collect();
        self.field_names = field_names.clone();
        let variant_ordinals: Vec<Option<u32>> = variant_ordinals.into_values().collect();
        self.variant_ordinals = variant_ordinals.clone();
        self.field_dims = field_dims.into_values().collect();
        let chunks = &self.chunks;
        let code_len = self.code.bytes.len();
        // `next[ip]` for the ordered path recorder: ops are variable
        // length, so "the next op" needs one decode walk per program.
        let mut next_op = vec![u32::MAX; code_len];
        let mut starts: Vec<usize> = chunks.iter().map(|(_, c)| c.offset).collect();
        starts.sort_unstable();
        for (i, &start) in starts.iter().enumerate() {
            let end = starts.get(i + 1).copied().unwrap_or(code_len);
            self.code.ip = start;
            while self.code.ip < end {
                let at = self.code.ip;
                compile::Op::decode(&mut self.code);
                next_op[at] = self.code.ip as u32;
            }
        }
        self.code.ip = 0;
        self.arena.mutate(|mc, state| {
            *state.struct_names.borrow_mut(mc) = struct_names.into_values().collect();
            *state.field_names.borrow_mut(mc) = field_names;
            *state.variant_ordinals.borrow_mut(mc) = variant_ordinals;
            *state.chunk_names.borrow_mut() = self.chunk_names.clone();
            *state.pact_vtables.borrow_mut() = pact_vtables;
            *state.bulk_plans.borrow_mut() = bulk_plans;
            let mut proved_ips = std::collections::HashSet::new();
            for (_, chunk) in self.chunks.iter() {
                for &rel in &chunk.proved_ops {
                    proved_ips.insert(chunk.offset + rel as usize);
                }
            }
            *state.proved_ips.borrow_mut() = proved_ips;
            *state.proved_traps.borrow_mut() = proved_traps;
            *state.unboxed_adts.borrow_mut(mc) = unboxed_adts;
            state.regions.borrow_mut(mc).clear();
            // refresh the debug fixture's loc tables so `std::dbg` maps (chunk, ip) → loc
            // against the program just loaded, never a stale one
            let dbg = state.fixtures.get::<DebugInfo>();
            *dbg.locs.borrow_mut() = chunks
                .iter()
                .map(|(_, chunk)| chunk.locs.clone())
                .collect::<Vec<_>>()
                .into();
            *dbg.offsets.borrow_mut() = chunks
                .iter()
                .map(|(_, chunk)| chunk.offset as u32)
                .collect::<Vec<_>>()
                .into();
            // the call-site unit table ships with the program — refresh it so
            // `print`/`dbg`/`warn` of a quantity can name its unit (`25000 W`)
            *state
                .fixtures
                .get::<crate::fixtures::PrintDims>()
                .dims
                .borrow_mut() = print_dims;
            *state
                .fixtures
                .get::<crate::fixtures::PrintDims>()
                .shown
                .borrow_mut() = echo_units;
            // r[impl lina.display.one] what the renderer knows beyond values
            let shapes = state.fixtures.get::<crate::fixtures::DisplayShapes>();
            *shapes.sites.borrow_mut() = print_shapes;
            *shapes.holes.borrow_mut() = hole_shapes;
            *shapes.fields.borrow_mut() = field_shapes.into_values().collect();
            *shapes.units.borrow_mut() = shown_units;
            *shapes.show_bodies.borrow_mut() = show_bodies.into_values().collect();
            state
                .any_show
                .set(shapes.show_bodies.borrow().iter().any(Option::is_some));
            // fresh program = fresh trace: re-size the op counter to the
            // new code length and drop edges that named dead BodyIds
            let trace = state.fixtures.get::<crate::fixtures::Trace>();
            *trace.hits.borrow_mut() = vec![0; code_len];
            trace.calls.borrow_mut().clear();
            trace.path.borrow_mut().reset(next_op);
            trace.edge_ops.borrow_mut().clear();
            trace.reset_frames();
        });
        // a new program's BodyIds mean new chunks: the tiering controller
        // drops the old program's compiled modules and re-arms the counters
        self.tier_sync_program();
        self.reset_to_entry();
    }

    /// Reset transient execution state on an already-loaded Vm so it can run
    /// again from the entry chunk without re-installing the native library,
    /// re-decoding bytecode offsets, or rebuilding GC metadata tables.
    pub fn reset_for_rerun(&mut self) {
        self.reset_to_entry();
        self.arena.mutate(|mc, state| {
            state.regions.borrow_mut(mc).clear();
            state.active_thread.set(mc, state.thread);
            state.entry_regs.set(std::ptr::null_mut());
            state.generator_parents.borrow_mut().clear();
            state.generator_value.set(mc, None);
            state.paused.set(false);
            state.retry_call.set(false);
            state.unwinding_cleanup.set(false);
            state.show_replay.set(false);
            state.show_pending.set(false);
            let prints = state.fixtures.get::<crate::fixtures::Prints>();
            prints.lines.borrow_mut().clear();
            prints.warned.borrow_mut().clear();
            prints.dropped.set(0);
            let echoes = state.fixtures.get::<crate::fixtures::Echoes>();
            echoes.lines.borrow_mut().clear();
            echoes.dropped.set(0);
            let _ = state.fixtures.get::<crate::fixtures::Witnesses>().take();
            let show_calls = state.fixtures.get::<crate::fixtures::ShowCalls>();
            show_calls.texts.borrow_mut().clear();
            show_calls.pending.borrow_mut().clear();
            show_calls.running.borrow_mut().clear();
            show_calls.op.set(0);
            state
                .fixtures
                .get::<crate::fixtures::EnsuresWitness>()
                .current
                .borrow_mut()
                .clear();
            let trace = state.fixtures.get::<crate::fixtures::Trace>();
            trace.calls.borrow_mut().clear();
            trace.edge_ops.borrow_mut().clear();
        });
        // Sweep dead objects from the previous run while thread regs/frames/roots
        // are empty (minimal live set) and reset `mem.since` so the next run does
        // not trigger a full mark/sweep while large view trees are live.
        self.mem_settle();
    }

    /// Patch standalone `Int`/`Float`/`Str` literals inside function or `impl`
    /// method bodies in place on this already-loaded Vm without rebuilding the
    /// native library, GC arena, or bytecode decode tables.
    ///
    /// Returns `true` when every edit was verified and patched in place. When
    /// `false` is returned, the Vm is left unmodified.
    pub fn patch_loaded_literals(&mut self, old_source: &str, new_source: &str) -> bool {
        let Some((edits, patches)) = find_literal_patches(
            &self.chunks,
            &self.code.bytes,
            &self.c_strs,
            old_source,
            new_source,
        ) else {
            return false;
        };
        for p in patches {
            match p {
                PatchWrite::Int(pos, v) => {
                    self.code.bytes[pos..pos + 8].copy_from_slice(&v.to_le_bytes());
                }
                PatchWrite::Float(pos, v) => {
                    self.code.bytes[pos..pos + 8].copy_from_slice(&v.to_le_bytes());
                }
                PatchWrite::Str(pos, s) => {
                    let sid = self.c_strs.intern(&s);
                    self.code.bytes[pos..pos + 4]
                        .copy_from_slice(&(sid.index() as u32).to_le_bytes());
                }
            }
        }
        let has_len_shift = edits
            .iter()
            .any(|e| e.new_len != (e.old_end - e.old_start));
        if has_len_shift {
            for (_, chunk) in self.chunks.iter_mut() {
                for (_, loc) in &mut chunk.locs {
                    *loc = shift_loc(*loc, &edits);
                }
            }
            for (_, loc, _) in &mut self.script_segments {
                *loc = shift_loc(*loc, &edits);
            }
            for (loc, _) in &mut self.field_hints {
                *loc = shift_loc(*loc, &edits);
            }
            let chunks = &self.chunks;
            self.arena.mutate(|_, state| {
                let dbg = state.fixtures.get::<DebugInfo>();
                *dbg.locs.borrow_mut() = chunks
                    .iter()
                    .map(|(_, chunk)| chunk.locs.clone())
                    .collect::<Vec<_>>()
                    .into();
                let pdims = state.fixtures.get::<crate::fixtures::PrintDims>();
                let next_dims = std::mem::take(&mut *pdims.dims.borrow_mut())
                    .into_iter()
                    .map(|(loc, d)| (shift_loc(loc, &edits), d))
                    .collect();
                *pdims.dims.borrow_mut() = next_dims;
                let next_shown = std::mem::take(&mut *pdims.shown.borrow_mut())
                    .into_iter()
                    .map(|(loc, u)| (shift_loc(loc, &edits), u))
                    .collect();
                *pdims.shown.borrow_mut() = next_shown;
                let shapes = state.fixtures.get::<crate::fixtures::DisplayShapes>();
                let next_sites = std::mem::take(&mut *shapes.sites.borrow_mut())
                    .into_iter()
                    .map(|(loc, s)| (shift_loc(loc, &edits), s))
                    .collect();
                *shapes.sites.borrow_mut() = next_sites;
            });
        }
        if let Some(prev) = self.sources.get(&0) {
            let name = prev.name().to_string();
            self.sources
                .insert(0, miette::NamedSource::new(name, Arc::from(new_source)));
        }
        if self.bc.is_some() || self.tier.is_some() {
            self.bc = None;
            self.tier_sync_program();
        }
        true
    }

    /// Rewind the thread to a fresh entry frame so a later `debug_step`/`run` starts at the
    /// program root. Used after an injected call (`call_fn`, `run_tests`) that would otherwise
    /// leave register 0 / extra frames dirty.
    fn reset_to_entry(&mut self) {
        self.top_level_ran = false;
        self.fixture::<crate::fixtures::BlockChecks>().clear();
        let entry_chunk = &self.chunks[self.entry];
        let regs_count = entry_chunk.regs as usize;
        let entry_offset = entry_chunk.offset;
        let entry_body = self.entry;
        self.code.ip = entry_offset;
        self.arena.mutate(|mc, state| {
            let ctx = state.ctx(mc);
            ctx.reset_roots();
            let mut t = state.thread.borrow_mut(mc);
            t.cleanups.borrow_mut(mc).clear();
            state.active_cleanups.set(mc, t.cleanups);
            t.regs.clear();
            t.regs.resize(regs_count, Val::Null);
            t.frames.clear();
            t.frames.push(Frame {
                chunk: entry_body,
                ip: entry_offset,
                return_reg: 0,
                base: 0,
            });
            let trace = state.fixtures.get::<crate::fixtures::Trace>();
            trace.reset_frames();
            trace.push_frame(u32::MAX, entry_body.index() as u32);
            // the frames every `with rng` / `with inference` scope hung on are gone — restore
            // the state the outermost one saved
            // r[impl lina.fx.with.restore]
            ctx.fixture::<crate::fixtures::Rng>().reconcile(0);
            ctx.fixture::<crate::fixtures::InferenceHost>().reconcile(0);
        });
    }

    /// Install `signatures` as the loaded program's table.
    fn install_signatures(&mut self, signatures: IdVec<BodyId, Option<Function>>) {
        self.signatures = Rc::new(signatures);
        let signatures = Rc::clone(&self.signatures);
        self.arena.mutate(|mc, state| {
            *state
                .ctx(mc)
                .fixture::<crate::heap::Signatures>()
                .0
                .borrow_mut() = signatures;
        });
    }

    pub fn set_sources(&mut self, sources: Sources) {
        self.arena.mutate(|_, state| {
            *state.fixtures.get::<DebugInfo>().sources.borrow_mut() = sources
                .iter()
                .map(|(id, src)| (*id, src.inner().clone()))
                .collect();
        });
        self.sources = sources;
    }

    /// Get a stable handle to a per-Vm fixture (e.g. a `FreezeCell`). The handle has no
    /// lifetime ties to `&self`, so it can be held across later `&mut self` calls like
    /// `run`. The caller must ensure the handle is dropped before the Vm itself. See the
    /// [fixtures](crate::fixtures) module docs for the full story.
    pub fn fixture<T: crate::fixtures::Fixture>(&self) -> FixtureRef<T> {
        let ptr: *const T = self
            .arena
            .mutate(|mc, state| state.ctx(mc).fixture::<T>() as *const T);
        FixtureRef { ptr }
    }

    /// Let the thread run at most `ops` more ops before `RtErr::OutOfFuel` (re-arm per entry:
    /// per check, per live scene, per game frame). `u64::MAX` lifts the limit.
    pub fn set_op_budget(&mut self, ops: u64) {
        self.arena.mutate(|mc, state| {
            state.thread.borrow_mut(mc).ops_left = ops;
            // ops a native charged against the previous entry don't carry into this one
            let m = &state.mem;
            m.ops_debt.set(0);
            m.signal.set(m.signal.get() & !crate::mem::SIG_OPS);
        });
    }

    /// Let the heap hold at most `bytes` (see [`crate::mem`]); past it the program fails with
    /// `RtErr::OutOfMemory`. [`crate::mem::UNLIMITED`] (the default) turns the budget off. Unlike
    /// the op budget this is not re-armed per entry: it caps what the program holds over its
    /// whole life.
    pub fn set_mem_budget(&mut self, bytes: usize) {
        self.arena.mutate(|_, state| {
            let m = &state.mem;
            m.limit.set(bytes);
            m.signal.set(m.signal.get() & crate::mem::SIG_OPS);
        });
        if bytes != crate::mem::UNLIMITED {
            self.mem_settle();
        }
    }

    /// The limit [`set_mem_budget`](Self::set_mem_budget) set.
    pub fn mem_budget(&self) -> usize {
        self.arena.mutate(|_, state| state.mem.limit.get())
    }

    /// Cumulative GC bytes charged since the last settle or reset.
    pub fn gc_bytes_charged(&self) -> usize {
        self.arena.mutate(|_, state| state.mem.since.get())
    }

    /// Reset the per-run GC charge counter (`mem.since`) to zero for delta measurements.
    pub fn reset_gc_charge_counter(&mut self) {
        self.arena.mutate(|_, state| state.mem.since.set(0));
    }

    /// Scoped region arena counters: `(total_allocs, total_resets, live_slots)`.
    pub fn region_stats(&self) -> (u64, u64, usize) {
        self.arena.mutate(|_, state| {
            let r = state.regions.borrow();
            (r.total_allocs, r.total_resets, r.live_slots())
        })
    }

    /// The budget's current upper bound on heap bytes: measured at the last settle plus charged
    /// since.
    pub fn mem_estimate(&self) -> usize {
        self.arena.mutate(|_, state| state.mem.estimate())
    }

    /// Let the thread hold at most `frames` calls in progress; one more fails with
    /// `RtErr::RecursionTooDeep`. Default [`crate::mem::DEFAULT_MAX_FRAMES`].
    pub fn set_max_depth(&mut self, frames: usize) {
        self.arena
            .mutate(|mc, state| state.thread.borrow_mut(mc).max_frames = frames.max(1));
    }

    /// Calls in progress on the thread, the entry frame included (`1` between host calls once the
    /// entry body has run).
    pub fn depth(&self) -> usize {
        self.arena
            .mutate(|_, state| state.thread.borrow().frames.len())
    }

    /// Collect fully and measure the live heap (see [`crate::mem`]): returns the live bytes. When
    /// they pass the limit, the next op fails with `RtErr::OutOfMemory`.
    pub fn mem_settle(&mut self) -> usize {
        use gc_arena::arena::CollectionPhase;
        // finish a cycle already in progress: its mark saw mutation, so its tally is not clean
        if self.arena.collection_phase() != CollectionPhase::Sleeping {
            self.arena.finish_cycle();
        }
        crate::mem::reset_traced();
        let strings = match self.arena.finish_marking() {
            Some(marked) => marked.finalize(|fc, root| root.strings.prune_dead(fc)),
            None => 0,
        };
        let traced = crate::mem::take_traced();
        self.arena.finish_cycle();
        let boxes = self.arena.metrics().total_gc_count() * crate::mem::BOX_BYTES;
        let live = traced.saturating_add(strings).saturating_add(boxes);
        self.arena.mutate(|_, state| {
            let m = &state.mem;
            m.live.set(live);
            m.since.set(0);
            let ops = m.signal.get() & crate::mem::SIG_OPS;
            let fatal = if live > m.limit.get() {
                crate::mem::SIG_FATAL
            } else {
                0
            };
            m.signal.set(ops | fatal);
        });
        live
    }

    /// An entry boundary: settle when the budget asks for it (cheap otherwise).
    pub(crate) fn mem_boundary(&mut self) {
        if self.arena.mutate(|_, state| state.mem.wants_settle()) {
            self.mem_settle();
        }
    }

    /// Between dispatch batches: pay the arena's debt, then settle if the budget asks.
    fn collect_boundary(&mut self) {
        self.arena.collect_debt();
        self.mem_boundary();
    }

    pub fn run(&mut self) -> Result<(), Error> {
        shared::units::install(&self.units);
        self.mem_boundary();
        loop {
            let Vm {
                code,
                chunks,
                signatures,
                c_strs: strs,
                arena,
                sources,
                bc,
                ..
            } = self;
            let done = arena.mutate(|mc, state| {
                let ctx = state.ctx(mc);
                let mut thread = state.thread.borrow_mut(mc);
                let done = run_dispatch(
                    ctx,
                    code,
                    chunks,
                    signatures,
                    strs,
                    sources,
                    &mut thread,
                    bc.as_deref(),
                    FUEL,
                    1,
                );
                if done.is_err() {
                    // a fault ends the program — restore every `with rng`
                    // scope its dying frames left installed
                    ctx.fixture::<crate::fixtures::Rng>().reconcile(0);
                }
                let done = done?;
                // No frame host to hand control to — a pause native (a
                // `use game` program run to completion) is a no-op here.
                state.paused.set(false);
                state.retry_call.set(false);
                Ok::<bool, Error>(done)
            })?;
            if done {
                #[cfg(feature = "op-count")]
                op_count::report();
                self.top_level_ran = true;
                return Ok(());
            }
            self.tier_boundary();
            self.collect_boundary();
        }
    }

    /// `run()` for cooperative frames: FUEL-batched dispatch until the
    /// program ends, an error (including the host's op budget), or a
    /// native pauses it. Returns `true` when the program finished.
    /// `frame`-style hosts call this once per frame instead of stepping
    /// op-by-op through [`Vm::debug_step`] — the `paused` flag costs one
    /// predicted branch inside the dispatch loop rather than a full
    /// `mutate`/`collect_debt` boundary per op. The flag is cleared on
    /// entry; ops budgeted via [`Vm::set_op_budget`].
    pub fn run_frame(&mut self) -> Result<bool, Error> {
        shared::units::install(&self.units);
        self.mem_boundary();
        self.arena.mutate(|_, state| state.retry_call.set(false));
        self.arena.mutate(|_, state| state.paused.set(false));
        loop {
            let Vm {
                code,
                chunks,
                signatures,
                c_strs: strs,
                arena,
                sources,
                bc,
                ..
            } = self;
            let (done, paused) = arena.mutate(|mc, state| {
                let ctx = state.ctx(mc);
                let mut thread = state.thread.borrow_mut(mc);
                let done = run_dispatch(
                    ctx,
                    code,
                    chunks,
                    signatures,
                    strs,
                    sources,
                    &mut thread,
                    bc.as_deref(),
                    FUEL,
                    1,
                );
                if done.is_err() {
                    // a fault ends the program — restore every `with rng`
                    // scope its dying frames left installed
                    ctx.fixture::<crate::fixtures::Rng>().reconcile(0);
                }
                let done = done?;
                Ok::<(bool, bool), Error>((done, state.paused.get()))
            })?;
            if done || paused {
                // A frame that pauses inside its first FUEL batch (most
                // game frames: a few hundred ops) never reaches the
                // `collect_boundary` below. Pay the arena's debt here, or
                // a 60 Hz game collects only when the budget's settle
                // fires, after some hundred MB of garbage.
                self.arena.collect_debt();
                // the frame boundary is the natural tier-up point for a
                // run_frame host: compile what this frame proved hot
                self.tier_boundary();
                return Ok(done);
            }
            self.tier_boundary();
            self.collect_boundary();
        }
    }

    /// Ops left on the entry budget set by [`Vm::set_op_budget`] —
    /// `budget - ops_left()` is what the last entry consumed.
    pub fn ops_left(&self) -> u64 {
        self.arena
            .mutate(|mc, state| state.thread.borrow_mut(mc).ops_left)
    }

    /// Inspect a [`Ctx::stash`]ed value: the read half of a host
    /// watch channel — the program stashes a live object each frame
    /// and the host inspects it on demand, so the answer follows the
    /// world as it is now, not a copy from when it was stashed.
    pub fn inspect_stashed(&self, stashed: &Stashed) -> Option<Inspect> {
        let field_names = &self.field_names;
        let variant_ordinals = &self.variant_ordinals;
        self.arena.mutate(|mc, state| {
            let ctx = state.ctx(mc);
            let struct_names = state.struct_names.borrow();
            let mut seen = std::collections::HashSet::new();
            Some(ctx.fetch(stashed).inspect(
                &struct_names,
                field_names,
                variant_ordinals,
                &mut seen,
            ))
        })
    }

    /// Per-chunk op tallies from the dispatch loop — `counts[i]` is how
    /// many `step_one`s ran with chunk `i`'s frame on top. The counters
    /// are process-global statics, so they accumulate across `Vm`s:
    /// hosts profiling one program at a time call [`reset_op_counts`]
    /// before the run. The interpreter's lane only — generated `bc`
    /// bodies don't `note` (a native run contributes nothing).
    #[cfg(feature = "op-count")]
    pub fn chunk_op_counts() -> Vec<u64> {
        use std::sync::atomic::Ordering::Relaxed;
        op_count::CHUNKS.iter().map(|c| c.load(Relaxed)).collect()
    }

    /// Zero the [`chunk_op_counts`]/`op_histogram` tallies between runs.
    #[cfg(feature = "op-count")]
    pub fn reset_op_counts() {
        op_count::reset();
    }

    /// The `op-count` feature's per-function tally: `(name, ops)` rows
    /// sorted largest first. The answer to "which function ate the
    /// frame budget" — `name` is the chunk's source name (`fn` or
    /// operator), `body#N` when the chunk has no name.
    #[cfg(feature = "op-count")]
    pub fn op_histogram(&self) -> Vec<(String, u64)> {
        use std::sync::atomic::Ordering::Relaxed;
        let mut rows: Vec<(String, u64)> = op_count::CHUNKS
            .iter()
            .enumerate()
            .filter_map(|(i, c)| {
                let n = c.load(Relaxed);
                (n > 0).then(|| {
                    let name = if i == op_count::CHUNK_CAP {
                        "chunk>=cap".to_string()
                    } else {
                        let body = compile::BodyId::from(i as u32);
                        self.chunk_names
                            .get(&body)
                            .cloned()
                            .unwrap_or_else(|| format!("body#{}", i))
                    };
                    (name, n)
                })
            })
            .collect();
        rows.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        rows
    }

    /// The op-cost call tree: `(depth, name, incl, own)` rows in DFS
    /// order. `incl` is every op dispatched while that callee frame sat
    /// under that caller, deeper calls included — the `u32::MAX`→entry
    /// edge is the root. `own` is `incl` minus the callee's outgoing
    /// edges: ops spent in the callee itself, clamped at 0 — a callee
    /// shared by several callers carries each edge's share under that
    /// caller, but its outgoing edges aggregate all callers, so `own`
    /// can read low. A call cycle is walked once and the revisit
    /// marked `↻`. Frames still open at the read (the entry frame
    /// among them) charge their ops-so-far.
    pub fn op_tree(&self) -> Vec<(usize, String, u64, u64)> {
        let (mut edges, open, clock) = self.arena.mutate(|_, state| {
            let trace = state.fixtures.get::<crate::fixtures::Trace>();
            (
                trace.edge_ops.borrow().clone(),
                trace.edge_stack.borrow().clone(),
                trace.ops_total.get(),
            )
        });
        for &(caller, callee, start) in &open {
            *edges
                .entry(((caller as u64) << 32) | callee as u64)
                .or_default() += clock.saturating_sub(start);
        }
        let mut children: std::collections::HashMap<u32, Vec<(u32, u64)>> =
            std::collections::HashMap::new();
        let mut outgoing: std::collections::HashMap<u32, u64> = std::collections::HashMap::new();
        for (key, ops) in &edges {
            let (caller, callee) = ((key >> 32) as u32, *key as u32);
            children.entry(caller).or_default().push((callee, *ops));
            *outgoing.entry(callee).or_default() += *ops;
        }
        let name_of = |body: u32| {
            self.chunk_names
                .get(&compile::BodyId::from(body))
                .cloned()
                .unwrap_or_else(|| format!("body#{body}"))
        };
        let mut rows = Vec::new();
        let mut on_path = std::collections::HashSet::new();
        // `stack` is the DFS path of callee chunks; `next` holds each
        // level's remaining edges, biggest first.
        let mut stack: Vec<u32> = Vec::new();
        let kids = |caller: u32| -> std::vec::IntoIter<(u32, u64)> {
            let mut k = children.get(&caller).cloned().unwrap_or_default();
            k.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
            k.into_iter()
        };
        let mut next = vec![kids(u32::MAX)];
        while let Some(it) = next.last_mut() {
            match it.next() {
                None => {
                    next.pop();
                    if let Some(callee) = stack.pop() {
                        on_path.remove(&callee);
                    }
                }
                Some((callee, incl)) => {
                    let own = incl.saturating_sub(*outgoing.get(&callee).unwrap_or(&0));
                    let depth = stack.len();
                    if on_path.contains(&callee) {
                        rows.push((depth, format!("{} ↻", name_of(callee)), incl, own));
                    } else {
                        rows.push((depth, name_of(callee), incl, own));
                        on_path.insert(callee);
                        stack.push(callee);
                        next.push(kids(callee));
                    }
                }
            }
        }
        rows
    }

    /// Call frequency per callee: `(name, count)` rows sorted largest
    /// first — how many times each function was *entered*, next to the
    /// op histogram's how much each cost. Reads the `Trace.calls` map
    /// without draining it; a fn called only through bcgen in-body
    /// calls misses the count, the same blind spot `calls` documents.
    pub fn call_histogram(&self) -> Vec<(String, u64)> {
        let calls = self.arena.mutate(|_, state| {
            state
                .fixtures
                .get::<crate::fixtures::Trace>()
                .calls
                .borrow()
                .clone()
        });
        let mut by_callee: std::collections::HashMap<u32, u64> = std::collections::HashMap::new();
        for (key, n) in calls {
            *by_callee.entry(key as u32).or_default() += n as u64;
        }
        let mut rows: Vec<(String, u64)> = by_callee
            .into_iter()
            .map(|(body, n)| {
                let name = self
                    .chunk_names
                    .get(&compile::BodyId::from(body))
                    .cloned()
                    .unwrap_or_else(|| format!("body#{body}"));
                (name, n)
            })
            .collect();
        rows.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        rows
    }

    /// `pc → (fn, loc)` tables for the loaded program — one call per
    /// compile. A [`trace_take`](Self::trace_take) `ip` is a byte offset
    /// into the shared code bytes: subtract the owning chunk's `offset`
    /// and binary-search `locs` (same rule as `Chunk::loc_at`) for its
    /// `(file, span)`.
    pub fn trace_map(&self) -> Vec<TraceMapChunk> {
        let hashes = compile::content_hashes(&self.chunks, &self.code.bytes);
        self.chunks
            .iter()
            .map(|(body, chunk)| TraceMapChunk {
                body: body.index(),
                name: self
                    .chunk_names
                    .get(&body)
                    .cloned()
                    .unwrap_or_else(|| format!("body#{}", body.index())),
                offset: chunk.offset as u32,
                hash: hashes[body.index()],
                locs: chunk
                    .locs
                    .iter()
                    .map(|(ip, loc)| {
                        (
                            *ip,
                            loc.file_id as u32,
                            loc.span.start as u32,
                            loc.span.end as u32,
                        )
                    })
                    .collect(),
            })
            .collect()
    }

    /// Drain the [`Trace`](crate::fixtures::Trace) counters: flat
    /// `(ip, count)…` op hits and `(caller_body, callee_body, count)…`
    /// call edges since the last call — the sonifier's raw deltas. Empty
    /// while nothing has run.
    pub fn trace_take(&mut self) -> (Vec<u32>, Vec<u32>) {
        self.arena.mutate(|_, state| {
            let trace = state.fixtures.get::<crate::fixtures::Trace>();
            let mut hits = Vec::new();
            for (ip, n) in trace.take_hits() {
                hits.push(ip);
                hits.push(n);
            }
            let mut calls = Vec::new();
            for (edge, n) in trace.take_calls() {
                calls.push((edge >> 32) as u32);
                calls.push(edge as u32);
                calls.push(n);
            }
            (hits, calls)
        })
    }

    /// Start or stop the ordered path recorder (see
    /// [`Path`](crate::fixtures::Path)). Off by default; a host that
    /// turns it on must drain it with [`trace_path_take`](Self::trace_path_take).
    pub fn trace_path_enable(&mut self, on: bool) {
        self.arena.mutate(|_, state| {
            let trace = state.fixtures.get::<crate::fixtures::Trace>();
            trace.path_on.set(on);
            if !on {
                trace.path.borrow_mut().take();
            }
        })
    }

    /// Start or stop the frame-span recorder (see
    /// [`Trace::spans_on`](crate::fixtures::Trace)). Off by default: a
    /// wall-clock read per call edge is real noise, so only a host that
    /// drains it with [`trace_spans_take`](Self::trace_spans_take)
    /// turns it on. Enabling captures the span epoch.
    pub fn trace_spans_enable(&mut self, on: bool) {
        self.arena.mutate(|_, state| {
            state
                .fixtures
                .get::<crate::fixtures::Trace>()
                .spans_enable(on);
        })
    }

    /// Drain finished frame spans: `[dropped, callee, t0_us, dur_us,
    /// …]` flat — body promoted to f64 for one wire type. `t0`/`dur`
    /// are µs on the `Instant` `trace_spans_enable` captured
    /// (`performance.now`'s clock on wasm).
    pub fn trace_spans_take(&mut self) -> Vec<f64> {
        self.arena
            .mutate(|_, state| state.fixtures.get::<crate::fixtures::Trace>().take_spans())
    }

    /// Drain the ordered path: `[start, end, items…]`, every op since
    /// the last take in run order, stored as taken jumps with loops
    /// folded. Empty while nothing has run.
    pub fn trace_path_take(&mut self) -> Vec<u32> {
        self.arena.mutate(|_, state| {
            state
                .fixtures
                .get::<crate::fixtures::Trace>()
                .path
                .borrow_mut()
                .take()
        })
    }

    /// The `next[ip]` fallthrough table a host needs to expand a
    /// [`trace_path_take`](Self::trace_path_take) payload — ops are
    /// variable length, so the table travels with the trace map.
    pub fn trace_path_next(&mut self) -> Vec<u32> {
        self.arena.mutate(|_, state| {
            state
                .fixtures
                .get::<crate::fixtures::Trace>()
                .path
                .borrow()
                .next
                .clone()
        })
    }

    /// A taken path expanded to one ip per op, in run order.
    pub fn trace_path_expand(&mut self, path: &[u32]) -> Vec<u32> {
        self.arena.mutate(|_, state| {
            let mut out = Vec::new();
            state
                .fixtures
                .get::<crate::fixtures::Trace>()
                .path
                .borrow()
                .expand(path, |ip| out.push(ip));
            out
        })
    }
}

/// One body's slice of [`Vm::trace_map`].
#[derive(Debug)]
pub struct TraceMapChunk {
    /// The body's `BodyId` index — what call-edge tuples carry.
    pub body: usize,
    /// Source-level name (`update`, `helper::f`); unnamed bodies get
    /// `body#N` so a host still has something to print.
    pub name: String,
    /// Byte offset of this body's code within the program's shared `bytes`.
    pub offset: u32,
    /// Content hash of the body's code — see
    /// [`compile::content_hashes`]. `BodyId` operands are folded as
    /// callee *content*, not index, so a recompile that only reorders
    /// bodies leaves this untouched; a host can tell "same body,
    /// recompiled elsewhere" from "different body that landed on the
    /// same index". The sonifier voices anonymous `body#N` chunks by
    /// this; named chunks key on the name.
    pub hash: u32,
    /// `(chunk-relative ip, file_id, span start, span end)` — sparse
    /// ascending like `Chunk::locs`: an entry's loc applies until the next.
    pub locs: Vec<(u32, u32, u32, u32)>,
}

/// Where [`Vm::call_batched`]'s callee returns: a scratch register pushed past the caller's
/// window, so no live register of the caller (a top-level `let`'s slot) is written by the
/// return.
struct CallSlot {
    /// Absolute index of the scratch register the callee returns into.
    scratch: usize,
    /// `regs.len()` before the scratch was pushed.
    regs_len: usize,
}

impl CallSlot {
    /// Take the callee's return value out of the scratch slot and drop the slot.
    fn take<'gc>(self, thread: &mut ThreadState<'gc>) -> Option<Val<'gc>> {
        let out = thread.regs.get(self.scratch).copied();
        thread.regs.truncate(self.regs_len);
        out
    }
}

/// Push a scratch register past the top frame's window for a host-made call to return into,
/// and name it relative to the top frame's base. Returning into the caller's `r0` instead
/// overwrote whatever lived there, and the old save-and-restore of `r0` undid a callee's write
/// to a top-level `let` held in that slot. r[impl lina.global.host-call]
fn push_return_slot(thread: &mut ThreadState<'_>) -> (usize, Reg) {
    let base = thread.frames.last().unwrap().base;
    let scratch = thread.regs.len();
    thread.regs.push(Val::Null);
    (scratch, Reg::from((scratch - base) as u32))
}

impl Default for Vm {
    fn default() -> Self {
        Self::new()
    }
}

/// Stable reference to a Vm fixture. Lifetime-free so it doesn't conflict with
/// later `&mut Vm` borrows; the caller is responsible for not letting it outlive
/// its source `Vm`.
pub struct FixtureRef<T: 'static> {
    ptr: *const T,
}

impl<T: 'static> std::ops::Deref for FixtureRef<T> {
    type Target = T;
    fn deref(&self) -> &T {
        // SAFETY: T: 'static so it has no internal 'gc-dependent slots. The Gc
        // allocation lives for the arena, which outlives any FixtureRef under
        // the caller's discipline of dropping the handle before the Vm.
        unsafe { &*self.ptr }
    }
}

/// What `step_one` hands back to the dispatch loop: keep going, or a frame transition that has
/// to touch `thread` -- and so can only run once the register window borrow has been dropped.
/// `pub` for `bc`-generated bodies, which produce the same `Flow`s.
pub enum Flow<'gc> {
    Next,
    Call {
        target: CallTarget<'gc>,
        dst: Reg,
        args: SmallVec<[Val<'gc>; 8]>,
    },
    Return(Val<'gc>),
}

/// `pub` for `bc`-generated bodies — see [`Flow`].
pub enum CallTarget<'gc> {
    Fn(BodyId),
    Value(BodyId),
    Closure(Closure<'gc>),
}

/// Read a register out of the current frame's window. `$regs` is the local `&mut [Val]` slice;
/// codegen guarantees every index is `< chunk.regs == window len`, so the bounds check is dead.
macro_rules! rd {
    ($regs:expr, $r:expr) => {{
        let r = $r;
        debug_assert!(r.index() < $regs.len());
        // SAFETY: register indices are compiler-allocated in 0..chunk.regs == window len.
        unsafe { *$regs.get_unchecked(r.index()) }
    }};
}

/// Write a register in the current frame's window. Evaluates the value before taking the
/// `&mut` so `wr!(regs, d, rd!(regs, s))` stays legal.
macro_rules! wr {
    ($regs:expr, $r:expr, $v:expr) => {{
        let r = $r;
        let v = $v;
        debug_assert!(r.index() < $regs.len());
        // SAFETY: as in `rd!`.
        unsafe { *$regs.get_unchecked_mut(r.index()) = v };
    }};
}

// The fast-path macros below all share one shape: decode operands, try the in-type case inline,
// and on any other type combination `return` the matching cold helper. The `return` (not `?`) is
// load-bearing: it puts the cold call in tail position so the arm forwards the helper's
// `RtResult<Flow>` verbatim -- no per-arm Err-widening, and the operands are consumed by value by
// the cold fn and never read again here, so they never need a stack home across the tag check.
// r[impl lina.int.checked]
#[inline]
fn is_proved_ip(ctx: Ctx<'_>, op_ip: usize) -> bool {
    ctx.state().proved_ips.borrow().contains(&op_ip)
}

macro_rules! int_arith {
    ($regs:ident, $code:ident, $ctx:ident, $op_ip:ident, $checked:ident, $wrapping:ident, $op:expr) => {{
        let dst = Reg::decode($code);
        let left = Reg::decode($code);
        let right = Reg::decode($code);
        match (rd!($regs, left), rd!($regs, right)) {
            (Val::Int(a), Val::Int(b)) => {
                // Checked and wrapping arithmetic agree unless the result overflows.
                let v = match a.$checked(b) {
                    Some(v) => v,
                    None if is_proved_ip($ctx, $op_ip) => a.$wrapping(b),
                    None => return Err(RtErr::IntegerOverflow),
                };
                wr!($regs, dst, Val::Int(v));
            }
            _ => return bin_cold($regs, dst, left, right, $ctx, $op),
        }
    }};
}

macro_rules! int_eval {
    ($regs:ident, $code:ident, $ctx:ident, $rust_op:tt, $op:expr) => {{
        let dst = Reg::decode($code);
        let left = Reg::decode($code);
        let right = Reg::decode($code);
        match (rd!($regs, left), rd!($regs, right)) {
            (Val::Int(a), Val::Int(b)) => wr!($regs, dst, Val::Bool(a $rust_op b)),
            _ => return bin_cold($regs, dst, left, right, $ctx, $op),
        }
    }};
}

macro_rules! float_arith {
    ($regs:ident, $code:ident, $ctx:ident, $rust_op:tt, $op:expr) => {{
        let dst = Reg::decode($code);
        let left = Reg::decode($code);
        let right = Reg::decode($code);
        match (rd!($regs, left), rd!($regs, right)) {
            (Val::Float(a), Val::Float(b)) => wr!($regs, dst, Val::Float(a $rust_op b)),
            _ => return bin_cold($regs, dst, left, right, $ctx, $op),
        }
    }};
}

macro_rules! float_eval {
    ($regs:ident, $code:ident, $ctx:ident, $rust_op:tt, $op:expr) => {{
        let dst = Reg::decode($code);
        let left = Reg::decode($code);
        let right = Reg::decode($code);
        match (rd!($regs, left), rd!($regs, right)) {
            (Val::Float(a), Val::Float(b)) => wr!($regs, dst, Val::Bool(a $rust_op b)),
            _ => return bin_cold($regs, dst, left, right, $ctx, $op),
        }
    }};
}

macro_rules! str_eval {
    ($regs:ident, $code:ident, $ctx:ident, $rust_op:tt, $op:expr) => {{
        let dst = Reg::decode($code);
        let left = Reg::decode($code);
        let right = Reg::decode($code);
        match (rd!($regs, left), rd!($regs, right)) {
            (Val::Str(a), Val::Str(b)) => wr!($regs, dst, Val::Bool(a $rust_op b)),
            _ => return bin_cold($regs, dst, left, right, $ctx, $op),
        }
    }};
}

macro_rules! branch_int {
    ($regs:ident, $code:ident, $ctx:ident, $rust_op:tt, $op:expr) => {{
        let target = $code.u32() as usize;
        let left = Reg::decode($code);
        let right = Reg::decode($code);
        let is_true = bool::decode($code);
        let hit = match (rd!($regs, left), rd!($regs, right)) {
            (Val::Int(a), Val::Int(b)) => a $rust_op b,
            _ => return branch_cold($regs, $code, target, is_true, left, right, $ctx, $op),
        };
        if hit == is_true {
            $code.ip = target;
        }
    }};
}

macro_rules! branch_float {
    ($regs:ident, $code:ident, $ctx:ident, $rust_op:tt, $op:expr) => {{
        let target = $code.u32() as usize;
        let left = Reg::decode($code);
        let right = Reg::decode($code);
        let is_true = bool::decode($code);
        let hit = match (rd!($regs, left), rd!($regs, right)) {
            (Val::Float(a), Val::Float(b)) => a $rust_op b,
            _ => return branch_cold($regs, $code, target, is_true, left, right, $ctx, $op),
        };
        if hit == is_true {
            $code.ip = target;
        }
    }};
}

macro_rules! int_arith_imm {
    ($regs:ident, $code:ident, $ctx:ident, $op_ip:ident, $checked:ident, $wrapping:ident, $op:expr) => {{
        let dst = Reg::decode($code);
        let left = Reg::decode($code);
        let val = $code.i64();
        match rd!($regs, left) {
            Val::Int(a) => {
                // Checked and wrapping arithmetic agree unless the result overflows.
                let v = match a.$checked(val) {
                    Some(v) => v,
                    None if is_proved_ip($ctx, $op_ip) => a.$wrapping(val),
                    None => return Err(RtErr::IntegerOverflow),
                };
                wr!($regs, dst, Val::Int(v));
            }
            _ => return bin_cold_imm_int($regs, dst, left, val, $ctx, $op),
        }
    }};
}

macro_rules! int_eval_imm {
    ($regs:ident, $code:ident, $ctx:ident, $rust_op:tt, $op:expr) => {{
        let dst = Reg::decode($code);
        let left = Reg::decode($code);
        let val = $code.i64();
        match rd!($regs, left) {
            Val::Int(a) => wr!($regs, dst, Val::Bool(a $rust_op val)),
            _ => return bin_cold_imm_int($regs, dst, left, val, $ctx, $op),
        }
    }};
}

macro_rules! branch_int_imm {
    ($regs:ident, $code:ident, $ctx:ident, $rust_op:tt, $op:expr) => {{
        let target = $code.u32() as usize;
        let left = Reg::decode($code);
        let val = $code.i64();
        let is_true = bool::decode($code);
        let hit = match rd!($regs, left) {
            Val::Int(a) => a $rust_op val,
            _ => return branch_cold_imm_int($regs, $code, target, is_true, left, val, $ctx, $op),
        };
        if hit == is_true {
            $code.ip = target;
        }
    }};
}

macro_rules! float_arith_imm {
    ($regs:ident, $code:ident, $ctx:ident, $rust_op:tt, $op:expr) => {{
        let dst = Reg::decode($code);
        let left = Reg::decode($code);
        let val = f64::from_bits($code.i64() as u64);
        let v = match rd!($regs, left) {
            Val::Float(l) => Val::Float(l $rust_op val),
            _ => return bin_cold_imm_float($regs, dst, left, val, $ctx, $op),
        };
        wr!($regs, dst, v);
    }};
}

macro_rules! float_eval_imm {
    ($regs:ident, $code:ident, $ctx:ident, $rust_op:tt, $op:expr) => {{
        let dst = Reg::decode($code);
        let left = Reg::decode($code);
        let val = f64::from_bits($code.i64() as u64);
        match rd!($regs, left) {
            Val::Float(a) => wr!($regs, dst, Val::Bool(a $rust_op val)),
            _ => return bin_cold_imm_float($regs, dst, left, val, $ctx, $op),
        }
    }};
}

macro_rules! branch_float_imm {
    ($regs:ident, $code:ident, $ctx:ident, $rust_op:tt, $op:expr) => {{
        let target = $code.u32() as usize;
        let left = Reg::decode($code);
        let val = f64::from_bits($code.i64() as u64);
        let is_true = bool::decode($code);
        let hit = match rd!($regs, left) {
            Val::Float(l) => l $rust_op val,
            _ => return branch_cold_imm_float($regs, $code, target, is_true, left, val, $ctx, $op),
        };
        if hit == is_true {
            $code.ip = target;
        }
    }};
}

/// The dispatch driver. One flat loop: each op gets a fresh `noalias` `&mut [Val]` window built
/// from a raw `(ptr, len)` via `from_raw_parts_mut` -- `noalias` keeps register access fast in the
/// hot loop, and building from a raw pointer (rather than borrowing `thread.regs`) lets call/return
/// resize `thread.regs` *inline* without a borrow conflict. The window is refreshed after every
/// `thread.regs` mutation so the pointer never dangles and never overlaps another live borrow.
/// `stop_depth` is the frame floor: returning out of frame `stop_depth` ends the dispatch.
/// `Vm::run` passes 1 (the entry frame's own return is the end of the program); `Vm::call`
/// passes the pre-call depth + 1 so dispatch stops -- result written, entry ip untouched --
/// when the injected call returns, instead of running off the end of the entry's bytecode.
#[allow(clippy::too_many_arguments)]
fn run_dispatch<'gc>(
    ctx: Ctx<'gc>,
    code: &mut Decoder,
    chunks: &IdVec<BodyId, Chunk>,
    signatures: &IdVec<BodyId, Option<Function>>,
    strs: &StrInterner,
    sources: &Sources,
    thread: &mut ThreadState<'gc>,
    bc: Option<&[usize]>,
    fuel: usize,
    stop_depth: usize,
) -> Result<bool, Error> {
    // op replays for `show` are on for this dispatch, and back as they were
    // after it (r[impl lina.show.runtime])
    let replay_outer = ctx.state().show_replay.replace(true);
    let mut result = run_dispatch_inner(
        ctx, code, chunks, signatures, strs, sources, thread, bc, fuel, stop_depth,
    );
    // an op stopped for the `show`s of values it displays: run them, then
    // enter again at that op, which now finds their texts
    let mut rounds = 0;
    while matches!(result, Ok(false)) && ctx.state().show_pending.get() {
        ctx.state().show_pending.set(false);
        if let Err(e) = run_shows(ctx, code, chunks, signatures, strs, sources, thread) {
            result = Err(e);
            break;
        }
        rounds += 1;
        // a safety stop: the replayed op meets the same values, so one
        // round answers it; past a few, displays keep the built-in form
        ctx.state().show_replay.set(rounds < 8);
        result = run_dispatch_inner(
            ctx, code, chunks, signatures, strs, sources, thread, bc, fuel, stop_depth,
        );
    }
    ctx.state().show_replay.set(replay_outer);
    if result.is_err() {
        unwind_cleanups(
            ctx, code, chunks, signatures, strs, sources, thread, bc, stop_depth,
        );
    }
    result
}

// r[impl lina.sub.end]
// r[impl lina.sub.cleanup-fault]
// r[impl lina.sub.cleanup-budget]
#[allow(clippy::too_many_arguments)]
fn unwind_cleanups<'gc>(
    ctx: Ctx<'gc>,
    code: &mut Decoder,
    chunks: &IdVec<BodyId, Chunk>,
    signatures: &IdVec<BodyId, Option<Function>>,
    strs: &StrInterner,
    sources: &Sources,
    thread: &mut ThreadState<'gc>,
    bc: Option<&[usize]>,
    floor: usize,
) {
    // One reserve covers the whole unwind, including nested cleanup faults.
    // A looping finalizer cannot prevent the host from regaining control.
    let nested = ctx.state().unwinding_cleanup.replace(true);
    let old_ops = thread.ops_left;
    let old_max = thread.max_frames;
    let old_ip = code.ip;
    let old_pause = ctx.state().paused.replace(false);
    let old_signal = ctx.state().mem.signal.replace(0);
    if !nested {
        thread.ops_left = 4096;
    }
    if !nested {
        thread.max_frames = old_max.saturating_add(32);
    }
    loop {
        let next = {
            let mut stack = thread.cleanups.borrow_mut(&ctx);
            if stack.last().is_some_and(|c| c.depth >= floor) {
                stack.pop()
            } else {
                None
            }
        };
        let Some(cleanup) = next else {
            break;
        };
        if thread.ops_left == 0 {
            continue;
        }
        let trace = ctx.state().fixtures.get::<crate::fixtures::Trace>();
        trace.pop_frames(
            &thread.frames[cleanup.depth..]
                .iter()
                .map(|f| f.chunk.index() as u32)
                .collect::<Vec<_>>(),
        );
        thread.frames.truncate(cleanup.depth);
        let Some(owner) = thread.frames.last() else {
            continue;
        };
        let base = owner.base;
        thread
            .regs
            .truncate(base + chunks[owner.chunk].regs as usize);
        let (body, captures) = match cleanup.action {
            Val::Closure(c) => (c.0.function, Gc::as_ref(c.0).captures.as_slice()),
            Val::Fn(body) => (body, &[][..]),
            _ => continue,
        };
        let depth = thread.frames.len();
        let regs = thread.regs.len();
        let calls = &ctx.state().mem.nested;
        if calls.get() >= crate::mem::MAX_NESTED_CALLS {
            continue;
        }
        calls.set(calls.get() + 1);
        let (_, dst) = push_return_slot(thread);
        if enter_call(thread, code, chunks, body, dst, &[], captures).is_ok() {
            loop {
                let ran = run_dispatch(
                    ctx,
                    code,
                    chunks,
                    signatures,
                    strs,
                    sources,
                    thread,
                    bc,
                    usize::MAX,
                    depth + 1,
                );
                if matches!(ran, Ok(false)) {
                    ctx.state().paused.set(false);
                } else {
                    break;
                }
            }
        }
        calls.set(calls.get() - 1);
        trace.pop_frames(
            &thread.frames[depth..]
                .iter()
                .map(|f| f.chunk.index() as u32)
                .collect::<Vec<_>>(),
        );
        thread.frames.truncate(depth);
        thread.regs.truncate(regs);
    }
    if !nested {
        thread.ops_left = old_ops;
    }
    thread.max_frames = old_max;
    code.ip = old_ip;
    ctx.state().paused.set(old_pause);
    ctx.state()
        .mem
        .signal
        .set(ctx.state().mem.signal.get() | old_signal);
    ctx.state().unwinding_cleanup.set(nested);
}

struct HotSegment {
    counts: *mut u64,
    dirty: *const std::cell::Cell<bool>,
    threshold: u64,
    body: usize,
    fuel0: usize,
    fuel: *const usize,
}

impl HotSegment {
    fn new(hot: &crate::tier::Hot, body: usize, fuel: *const usize) -> Self {
        let threshold = hot.threshold.get();
        let counts = {
            let mut counts = hot.counts.borrow_mut();
            if counts.is_empty() || threshold == 0 {
                std::ptr::null_mut()
            } else {
                counts.as_mut_ptr()
            }
        };
        HotSegment {
            counts,
            dirty: &hot.dirty,
            threshold,
            body,
            fuel0: unsafe { *fuel },
            fuel,
        }
    }

    #[inline(always)]
    fn rearm(&mut self, body: usize, fuel: usize) {
        self.body = body;
        self.fuel0 = fuel;
    }

    #[inline(always)]
    fn flush(&mut self, fuel: usize) {
        if self.counts.is_null() {
            return;
        }
        let ops = self.fuel0.saturating_sub(fuel) as u64;
        self.fuel0 = fuel;
        if ops == 0 {
            return;
        }
        unsafe {
            let slot = self.counts.add(self.body);
            let old = slot.read();
            let new = old.saturating_add(ops);
            slot.write(new);
            if old < self.threshold && new >= self.threshold {
                (*self.dirty).set(true);
            }
        }
    }
}

impl Drop for HotSegment {
    fn drop(&mut self) {
        let fuel = unsafe { *self.fuel };
        self.flush(fuel);
    }
}

#[allow(clippy::too_many_arguments)]
fn run_dispatch_inner<'gc>(
    ctx: Ctx<'gc>,
    code: &mut Decoder,
    chunks: &IdVec<BodyId, Chunk>,
    signatures: &IdVec<BodyId, Option<Function>>,
    strs: &StrInterner,
    sources: &Sources,
    thread: &mut ThreadState<'gc>,
    bc: Option<&[usize]>,
    mut fuel: usize,
    stop_depth: usize,
) -> Result<bool, Error> {
    let bc = bc.filter(|_| Gc::ptr_eq(ctx.thread(), ctx.state().thread));
    let (mut regs_ptr, mut regs_len) = window(thread, chunks);
    let trace = ctx.state().fixtures.get::<crate::fixtures::Trace>();
    // The compiled-body dispatch bundle is constant for this whole dispatch
    // entry: `fuel`, `op_ip` and the result slot are stable stack cells, and
    // the thread/code/context pointers never change. Build it once instead of
    // writing eleven pointer words on every body re-entry. The result slot is
    // seeded because helper writers assign through `*out = …`, which drops the
    // previous occupant; after each move out of the slot, reseed it with
    // `ptr::write` so the moved value is never dropped twice.
    let mut body_slot = std::mem::MaybeUninit::new(Ok(Flow::Next));
    let mut op_ip = code.ip;
    let tier_native_counts = {
        let mut c = ctx.state().tier_hot.native_counts.borrow_mut();
        if c.is_empty() {
            std::ptr::null_mut()
        } else {
            c.as_mut_ptr()
        }
    };
    let body_env = crate::bc::BodyEnv {
        thread,
        code,
        mutation: ctx.mutation(),
        state: ctx.state(),
        strs,
        chunks,
        signatures,
        fuel: &mut fuel,
        op_ip: &mut op_ip,
        out: body_slot.as_mut_ptr(),
        bodies: bc.map(|t| t.as_ptr()).unwrap_or(std::ptr::null()),
        tier_native_counts,
    };
    let limits = ctx.fixture::<crate::DispatchLimits>();
    let mut hot = HotSegment::new(
        &ctx.state().tier_hot,
        thread.frames.last().unwrap().chunk.index(),
        &fuel,
    );
    loop {
        // Cooperative pause (`yield_frame` and friends) — the native set
        // `State::paused` rather than touching the thread, which the
        // loop already holds borrowed. Top frame's `ip` is a save slot;
        // sync it like `debug_step` does for callers between dispatches.
        // Ordered before the fuel check so a pause landing on the exact
        // batch boundary still leaves the save slot fresh.
        if ctx.state().paused.get() {
            if let Some(top) = thread.frames.last_mut() {
                top.ip = code.ip;
            }
            return Ok(false);
        }
        if fuel == 0 {
            return Ok(false);
        }
        // the memory budget (see `crate::mem`): a charge past the limit ends the batch so the
        // entry can collect and measure, or fails where it can't collect
        let mut mem_signal = ctx.state().mem.signal.get();
        if mem_signal & crate::mem::SIG_OPS != 0 {
            let m = &ctx.state().mem;
            let debt = m.ops_debt.replace(0);
            trace.charge(debt);
            thread.ops_left = thread.ops_left.saturating_sub(debt);
            mem_signal &= !crate::mem::SIG_OPS;
            m.signal.set(mem_signal);
            if thread.ops_left == 0 {
                return Err(locate(
                    RtErr::OutOfFuel,
                    code.ip,
                    thread,
                    chunks,
                    sources,
                    &ctx.state().chunk_names.borrow(),
                    None,
                ));
            }
        }
        if mem_signal != 0 {
            if mem_signal & crate::mem::SIG_FATAL != 0 || fuel == usize::MAX {
                let limit = ctx.state().mem.limit.get();
                return Err(locate(
                    RtErr::OutOfMemory { limit },
                    code.ip,
                    thread,
                    chunks,
                    sources,
                    &ctx.state().chunk_names.borrow(),
                    None,
                ));
            }
            if let Some(top) = thread.frames.last_mut() {
                top.ip = code.ip;
            }
            return Ok(false);
        }
        // the host's budget for this entry (checks, live scenes, game frames): a loop with no
        // end becomes an error instead of a hung page
        if thread.ops_left == 0 {
            return Err(locate(
                RtErr::OutOfFuel,
                code.ip,
                thread,
                chunks,
                sources,
                &ctx.state().chunk_names.borrow(),
                None,
            ));
        }
        // a body with a bcgen-generated fn runs it instead of `step_one` -- same
        // `Flow` contract, plus the in-body call fast path (see `bc::BodyFn`).
        // Looping bodies decrement fuel and ops_left themselves and report the
        // faulting ip via `op_ip`.
        let step = bc
            .and_then(|t| t.get(thread.frames.last().unwrap().chunk.index()).copied())
            .filter(|&w| w != 0)
            .map(|w| unsafe {
                // SAFETY: nonzero words enter this table only by erasing a
                // valid installed BodyFn in `install_bc`; zero is filtered above.
                std::mem::transmute::<usize, crate::bc::BodyFn>(w)
            });
        op_ip = code.ip;
        trace.tick(op_ip);
        let res = match step {
            Some(f) => {
                // SAFETY: all pointers in the hoisted `body_env` borrow live
                // driver state; the BodyFn contract requires `*env.out` to be
                // written before returning BODYRET_MEMORY. Move the written value
                // out, then reseed the slot without dropping the moved value.
                let res = unsafe {
                    let word = f(&body_env);
                    if word == crate::bc::BODYRET_MEMORY {
                        #[cfg(feature = "flow-probe")]
                        {
                            crate::bc::jit::flow_probe(crate::bc::jit::FLOW_PROBE_MEMORY);
                            if matches!(&*body_slot.as_ptr(), Ok(Flow::Next)) {
                                crate::bc::jit::flow_probe(crate::bc::jit::FLOW_PROBE_MEMORY_NEXT);
                            }
                        }
                        let r = body_slot.as_ptr().read();
                        body_slot.as_mut_ptr().write(Ok(Flow::Next));
                        r
                    } else {
                        crate::bc::bodyret_fast(word).expect("nonzero body result decodes")
                    }
                };
                hot.rearm(thread.frames.last().unwrap().chunk.index(), fuel);
                res
            }
            None => {
                fuel -= 1;
                thread.ops_left -= 1;
                #[cfg(feature = "op-count")]
                {
                    op_count::COUNTS[code.bytes[op_ip] as usize]
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if let Some(top) = thread.frames.last() {
                        op_count::note(top.chunk);
                    }
                }
                // SAFETY: regs_ptr/regs_len describe the current top frame's window
                // (regs[base..base+count]), refreshed after every resize/truncate
                // below. The pointer is the only live reference into the window.
                let regs = unsafe { std::slice::from_raw_parts_mut(regs_ptr, regs_len) };
                if code.bytes[op_ip] == OpCode::CallNative as u8 {
                    limits.remaining.set(thread.ops_left);
                }
                // r[impl lina.show.runtime] in this lane an op that displays a
                // `Show` value may stop, have its `show`s run, and run again
                step_one(regs, code, ctx, strs, &thread.frames)
            }
        };
        match res {
            // Compiled bodies can resize and re-truncate registers mid-turn.
            // The interpreter only receives a fixed slice on Flow::Next.
            Ok(Flow::Next) => {
                // r[impl app.console.ws]
                // A native may ask to be called again after a pause (`ws` ops
                // fetch a receipt the host can only answer between frames):
                // rewind to this op so the resumed dispatch re-executes the
                // whole call — args read fresh from untouched registers — and
                // the second pass writes `dst` for real. Same rewind the
                // generator `resume` retry does below.
                if ctx.state().retry_call.replace(false) {
                    code.ip = op_ip;
                    if let Some(top) = thread.frames.last_mut() {
                        top.ip = op_ip;
                    }
                    ctx.state().paused.set(true);
                    return Ok(false);
                }
                if step.is_some() {
                    (regs_ptr, regs_len) = window(thread, chunks);
                }
            }
            Ok(Flow::Call { target, dst, args }) => {
                // r[impl lina.generator.pull]
                // r[impl lina.generator.end]
                // r[impl lina.generator.budget]
                if let CallTarget::Closure(c) = &target {
                    if let Some(saved) = c.0.generator {
                        if Gc::ptr_eq(ctx.thread(), ctx.state().thread) {
                            // The root stack stays fixed while the child dispatch runs.
                            ctx.state().entry_regs.set(thread.regs.as_mut_ptr().cast());
                        }
                        if !args.is_empty() {
                            return Err(Error::msg(RtErr::WrongArity {
                                wanted: 0,
                                got: args.len(),
                            }));
                        }
                        let caller_ip = code.ip;
                        let mut child = saved.try_borrow_mut(&ctx).map_err(|_| {
                            Error::msg(RtErr::Custom("a generator cannot resume itself".into()))
                        })?;
                        let mut value = Val::Null;
                        if !child.frames.is_empty() || child.regs.is_empty() {
                            child.ops_left = thread.ops_left;
                            child.max_frames =
                                thread.max_frames.saturating_sub(thread.frames.len());
                            if child.max_frames == 0 {
                                return Err(Error::msg(RtErr::RecursionTooDeep {
                                    depth: thread.max_frames,
                                }));
                            }
                            if child.frames.is_empty() {
                                let chunk = &chunks[c.0.function];
                                child.regs.resize(chunk.regs as usize, Val::Null);
                                for (reg, cap) in chunk.captures.iter().zip(&c.0.captures) {
                                    child.regs[reg.index()] = *cap;
                                }
                                child.frames.push(Frame {
                                    chunk: c.0.function,
                                    ip: chunk.offset,
                                    return_reg: 0,
                                    base: 0,
                                });
                                trace.push_frame(
                                    thread.frames.last().unwrap().chunk.index() as u32,
                                    c.0.function.index() as u32,
                                );
                            }
                            code.ip = child.frames.last().unwrap().ip;
                            let previous = ctx.state().active_thread.get();
                            ctx.state().active_thread.set(&ctx, saved);
                            let previous_cleanups = ctx.state().active_cleanups.get();
                            ctx.state().active_cleanups.set(&ctx, child.cleanups);
                            let nested = &ctx.state().mem.nested;
                            if nested.get() >= crate::mem::MAX_NESTED_CALLS {
                                ctx.state().active_thread.set(&ctx, previous);
                                ctx.state().active_cleanups.set(&ctx, previous_cleanups);
                                code.ip = caller_ip;
                                return Err(Error::msg(RtErr::RecursionTooDeep {
                                    depth: thread.frames.len(),
                                }));
                            }
                            nested.set(nested.get() + 1);
                            let parents = ctx.state().generator_parents.borrow().len();
                            ctx.state()
                                .generator_parents
                                .borrow_mut()
                                .extend(thread.frames.iter().cloned());
                            let ran = run_dispatch(
                                ctx,
                                code,
                                chunks,
                                signatures,
                                strs,
                                sources,
                                &mut child,
                                None,
                                usize::MAX,
                                1,
                            );
                            nested.set(nested.get() - 1);
                            ctx.state().generator_parents.borrow_mut().truncate(parents);
                            ctx.state().active_thread.set(&ctx, previous);
                            ctx.state().active_cleanups.set(&ctx, previous_cleanups);
                            thread.ops_left = child.ops_left;
                            if let Some(top) = child.frames.last_mut() {
                                top.ip = code.ip;
                            }
                            code.ip = caller_ip;
                            let emitted = ctx.state().generator_value.get();
                            ctx.state().generator_value.set(&ctx, None);
                            let frame_pause = ctx.state().paused.get() && emitted.is_none();
                            ctx.state().paused.set(false);
                            if matches!(ran, Ok(false)) && frame_pause {
                                // Retry only this call op next frame. Its arguments are already
                                // in registers, and the child's own ip is saved above.
                                code.ip = op_ip;
                                thread.frames.last_mut().unwrap().ip = op_ip;
                                ctx.state().paused.set(true);
                                return Ok(false);
                            }
                            match ran {
                                Ok(true) | Err(_) => {
                                    trace.pop_frames(
                                        &child
                                            .frames
                                            .iter()
                                            .map(|f| f.chunk.index() as u32)
                                            .collect::<Vec<_>>(),
                                    );
                                    child.frames.clear();
                                    child.regs.clear();
                                    child.regs.push(Val::Null);
                                }
                                Ok(false) => {}
                            }
                            ran?;
                            value = emitted.unwrap_or(Val::Null);
                        }
                        let base = thread.frames.last().unwrap().base;
                        thread.regs[base + dst.index()] = value;
                        (regs_ptr, regs_len) = window(thread, chunks);
                        continue;
                    }
                }
                let (body, captures): (BodyId, &[Val<'gc>]) = match &target {
                    CallTarget::Fn(b) => (*b, &[]),
                    CallTarget::Value(b) => {
                        if signatures.get(*b).and_then(Option::as_ref).is_none() {
                            let kind = not_callable(Val::Fn(*b));
                            return Err(locate(
                                kind,
                                op_ip,
                                thread,
                                chunks,
                                sources,
                                &ctx.state().chunk_names.borrow(),
                                None,
                            ));
                        }
                        (*b, &[])
                    }
                    CallTarget::Closure(c) => {
                        let data = Gc::as_ref(c.0);
                        (data.function, &data.captures)
                    }
                };
                let caller_chunk = thread.frames.last().unwrap().chunk.index() as u32;
                trace.call(caller_chunk, body.index() as u32);
                hot.flush(fuel);
                if let Err(kind) = enter_call(thread, code, chunks, body, dst, &args, captures) {
                    return Err(locate(
                        kind,
                        op_ip,
                        thread,
                        chunks,
                        sources,
                        &ctx.state().chunk_names.borrow(),
                        None,
                    ));
                }
                hot.rearm(body.index(), fuel);
                trace.push_frame(caller_chunk, body.index() as u32);
                (regs_ptr, regs_len) = window(thread, chunks);
            }
            Ok(Flow::Return(value)) => {
                if thread.frames.len() == 1 {
                    thread.frames.last_mut().unwrap().ip = code.ip;
                    return Ok(true);
                }
                hot.flush(fuel);
                let popped = thread.frames.pop().unwrap();
                trace.pop_frame(popped.chunk.index() as u32);
                thread.regs.truncate(popped.base);
                let caller = thread.frames.last().unwrap();
                hot.rearm(caller.chunk.index(), fuel);
                code.ip = caller.ip;
                let caller_base = caller.base;
                thread.regs[caller_base + popped.return_reg as usize] = value;
                if thread.frames.len() < stop_depth {
                    return Ok(true);
                }
                (regs_ptr, regs_len) = window(thread, chunks);
            }
            // r[impl lina.show.runtime] an op that displayed a `Show` value
            // stopped: run the `show`s it left pending, then replay it
            // (the `run_dispatch` wrapper runs them and enters again here)
            Err(RtErr::ShowPending) => {
                code.ip = op_ip;
                if let Some(top) = thread.frames.last_mut() {
                    top.ip = op_ip;
                }
                return Ok(false);
            }
            Err(RtErr::BulkFault(bf)) => {
                let plans = ctx.state().bulk_plans.borrow();
                let site = plans
                    .get(bf.plan_idx)
                    .and_then(|plan| plan.step_site(bf.step));
                return Err(locate(
                    bf.kind,
                    op_ip,
                    thread,
                    chunks,
                    sources,
                    &ctx.state().chunk_names.borrow(),
                    site,
                ));
            }
            Err(kind) => {
                return Err(locate(
                    kind,
                    op_ip,
                    thread,
                    chunks,
                    sources,
                    &ctx.state().chunk_names.borrow(),
                    None,
                ));
            }
        }
    }
}

/// The ops one `show` call may spend before its value falls back to the
/// built-in form (r[impl lina.show.runtime]).
const SHOW_OPS: u64 = 1_000_000;

/// Runs the `show` of each value a display left pending, each on a thread
/// of its own under its own op budget, and keeps the texts for the replayed
/// op. A `show` that faults or runs out of ops leaves a note instead; the
/// value then prints in its built-in form (r[impl lina.show.runtime]).
#[allow(clippy::too_many_arguments)]
#[cold]
#[inline(never)]
fn run_shows<'gc>(
    ctx: Ctx<'gc>,
    code: &mut Decoder,
    chunks: &IdVec<BodyId, Chunk>,
    signatures: &IdVec<BodyId, Option<Function>>,
    strs: &StrInterner,
    sources: &Sources,
    thread: &mut ThreadState<'gc>,
) -> Result<(), Error> {
    let calls = ctx.fixture::<crate::fixtures::ShowCalls>();
    let pending = std::mem::take(&mut *calls.pending.borrow_mut());
    if calls.running.borrow().is_empty() {
        calls.texts.borrow_mut().clear();
    }
    let ip = code.ip;
    for (key, stashed, body) in pending {
        let value = ctx.fetch(&stashed);
        let budget = thread.ops_left.min(SHOW_OPS);
        let mut child = ThreadState {
            regs: vec![Val::Null],
            // a caller frame for the call to return into: never resumed
            frames: vec![Frame {
                chunk: body,
                ip: chunks[body].offset,
                return_reg: 0,
                base: 0,
            }],
            cleanups: Gc::new(&ctx, gc_arena::lock::RefLock::new(vec![])),
            ops_left: budget,
            max_frames: thread.max_frames.saturating_sub(thread.frames.len()).max(2),
        };
        let nested = &ctx.state().mem.nested;
        let text = if nested.get() >= crate::mem::MAX_NESTED_CALLS {
            crate::fixtures::ShowText::Failed("`show` nests too deep".into())
        } else if let Err(e) = enter_call(&mut child, code, chunks, body, Reg::ZERO, &[value], &[])
        {
            crate::fixtures::ShowText::Failed(e.to_string())
        } else {
            nested.set(nested.get() + 1);
            calls.running.borrow_mut().push(body);
            let previous_cleanups = ctx.state().active_cleanups.get();
            ctx.state().active_cleanups.set(&ctx, child.cleanups);
            let ran = run_dispatch(
                ctx,
                code,
                chunks,
                signatures,
                strs,
                sources,
                &mut child,
                None,
                usize::MAX,
                2,
            );
            ctx.state().active_cleanups.set(&ctx, previous_cleanups);
            calls.running.borrow_mut().pop();
            nested.set(nested.get() - 1);
            thread.ops_left = thread.ops_left.saturating_sub(budget - child.ops_left);
            match ran {
                Ok(_) => match child.regs.first() {
                    Some(Val::Str(t)) => crate::fixtures::ShowText::Text(t.as_str().to_string()),
                    _ => crate::fixtures::ShowText::Failed("`show` gave no text".into()),
                },
                Err(e) => {
                    let trace = ctx.state().fixtures.get::<crate::fixtures::Trace>();
                    trace.pop_frames(
                        &child.frames[1..]
                            .iter()
                            .map(|f| f.chunk.index() as u32)
                            .collect::<Vec<_>>(),
                    );
                    ctx.fixture::<crate::fixtures::Rng>().reconcile(1);
                    let msg = e.to_string();
                    let first = msg.lines().next().unwrap_or("").to_string();
                    crate::fixtures::ShowText::Failed(first)
                }
            }
        };
        calls.texts.borrow_mut().insert(key, text);
    }
    code.ip = ip;
    // the texts answer the replayed op alone: the next op to tick
    let trace = ctx.state().fixtures.get::<crate::fixtures::Trace>();
    calls.op.set(trace.ops_total.get() + 1);
    Ok(())
}

/// Raw `(ptr, len)` for the current top frame's register window. Must ALWAYS be recomputed after
/// every `thread.regs` resize/truncate so callers never hold a stale pointer across a realloc.
#[inline(always)]
fn window<'gc>(
    thread: &mut ThreadState<'gc>,
    chunks: &IdVec<BodyId, Chunk>,
) -> (*mut Val<'gc>, usize) {
    let f = thread.frames.last().unwrap();
    let base = f.base;
    let count = chunks[f.chunk].regs as usize;
    debug_assert!(base + count <= thread.regs.len());
    // SAFETY: the top frame's window is regs[base..base + count], same as we measure
    (unsafe { thread.regs.as_mut_ptr().add(base) }, count)
}

/// Run one op against the current frame's register window. This is the main guy!
///
/// What goes in the direct hot match below and what gets placed in cold matters a _lot_. The
/// stack frame here is shared by every arm (sized by the fattest one) and set up on every
/// dispatched op, so one fat arm taxes all of them. Use the op-count feature
/// (`--features op-count`) to identify how much an op is being used within a given run. For any
/// change you make, you should check the prologue:
///
/// ```text
/// otool -tv -p (nm target/release/mimas | grep step_one | awk '{print $3}') target/release/mimas | head -4
/// ```
///
/// The expected frame size is currently 96 bytes (0x60). Raising that is bad!
///
/// Additionally, avoid any (non-inlined) calls anywhere but the tail position, as to not force
/// stack homes for values that don't otherwise need them.
///
/// Generally speaking, ops that just carry registers, do some basic operations, and perform
/// reads/writes are safe for hot dispatch. Anything that allocates or needs variable-length
/// scratch goes to `cold_dispatch` via the wildcard arm -- or, for a hot op with a rare slow
/// path, a `#[cold]` tail-call helper like the `bin_cold` family. (The Call arms look like a
/// violation but aren't: their SmallVec is built straight into the `Flow` return slot, which
/// lives in the caller's frame, not this one.)
#[inline(never)]
pub(crate) fn step_one<'gc>(
    regs: &mut [Val<'gc>],
    code: &mut Decoder,
    ctx: Ctx<'gc>,
    strs: &StrInterner,
    frames: &[Frame],
) -> RtResult<Flow<'gc>> {
    let op_ip = code.ip;
    match OpCode::decode(code) {
        OpCode::LoadConst => {
            let reg = Reg::decode(code);
            let con = Constant::decode(code);
            let val = constant_to_val(con, ctx, strs);
            wr!(regs, reg, val);
        }
        OpCode::Move => {
            let dst = Reg::decode(code);
            let src = Reg::decode(code);
            wr!(regs, dst, rd!(regs, src));
        }
        OpCode::LoadEntry => {
            let dst = Reg::decode(code);
            let slot = Reg::decode(code);
            // `slot` is an absolute index into `thread.regs` -- the entry frame always sits
            // at base 0. These ops are only emitted outside the entry body, so the window
            // lies strictly above the slots they touch: `regs.as_ptr() - base` is
            // `thread.regs[0]`, disjoint from the live `&mut [Val]` window.
            let base = frames.last().map(|f| f.base).unwrap_or(0);
            let entry = if Gc::ptr_eq(ctx.thread(), ctx.state().thread) {
                debug_assert!(base > 0, "entry-frame op ran in the entry frame");
                unsafe { regs.as_ptr().sub(base) }
            } else {
                ctx.state().entry_regs.get().cast::<Val<'_>>() as *const Val<'_>
            };
            // SAFETY: a generator runs only while its root dispatch is suspended.
            let v = unsafe { *entry.add(slot.index()) };
            wr!(regs, dst, v);
        }
        OpCode::StoreEntry => {
            let slot = Reg::decode(code);
            let src = Reg::decode(code);
            let base = frames.last().map(|f| f.base).unwrap_or(0);
            let entry = if Gc::ptr_eq(ctx.thread(), ctx.state().thread) {
                debug_assert!(base > 0, "entry-frame op ran in the entry frame");
                unsafe { regs.as_mut_ptr().sub(base) }
            } else {
                ctx.state().entry_regs.get().cast::<Val<'_>>()
            };
            let v = rd!(regs, src);
            // SAFETY: the root slots are disjoint from this live frame's window.
            unsafe { *entry.add(slot.index()) = v };
        }
        OpCode::Jump => {
            code.ip = code.u32() as usize;
        }
        OpCode::Shadow => {
            // the debugger's copy of a dissolved struct local's part
            let slot = Reg::decode(code);
            let src = Reg::decode(code);
            wr!(regs, slot, rd!(regs, src));
        }
        OpCode::TraceEdge => {
            // an inlined call: count the edge the frame no longer takes
            let callee = code.u32();
            ctx.state()
                .fixtures
                .get::<crate::fixtures::Trace>()
                .call(frames.last().unwrap().chunk.index() as u32, callee);
        }
        OpCode::EnterRegion => {
            ctx.enter_region();
        }
        OpCode::ExitRegion => {
            ctx.exit_region();
        }
        OpCode::JumpIf => {
            let cond = Reg::decode(code);
            let target = code.u32() as usize;
            let is_true = code.u8();
            if rd!(regs, cond) == Val::Bool(is_true != 0) {
                code.ip = target;
            }
        }
        OpCode::ForNext => {
            let idx = Reg::decode(code);
            let bound = Reg::decode(code);
            let target = code.u32() as usize;
            let Val::Int(i) = rd!(regs, idx) else {
                unreachable!("for_next idx is statically int")
            };
            let Val::Int(b) = rd!(regs, bound) else {
                unreachable!("for_next bound is statically int")
            };
            let i = i + 1;
            wr!(regs, idx, Val::Int(i));
            if i < b {
                code.ip = target;
            }
        }
        OpCode::GetIndex => {
            let dst = Reg::decode(code);
            let set = Reg::decode(code);
            let index = Reg::decode(code);
            let kind = AccessKind::decode(code);
            let v = get_index(ctx, rd!(regs, set), rd!(regs, index), kind)?;
            wr!(regs, dst, v);
        }
        OpCode::SetIndex => {
            let set = Reg::decode(code);
            let index = Reg::decode(code);
            let value = Reg::decode(code);
            set_index(ctx, rd!(regs, set), rd!(regs, index), rd!(regs, value))?;
        }
        OpCode::GetField => {
            let dst = Reg::decode(code);
            let src = Reg::decode(code);
            let slot = code.u32() as usize;
            let kind = AccessKind::decode(code);
            let receiver = rd!(regs, src);
            if kind == AccessKind::Option && receiver == Val::Null {
                wr!(regs, dst, Val::Null);
                return Ok(Flow::Next);
            }
            let v = match receiver {
                Val::Instance(i) => i.0.borrow().fields[slot],
                Val::InlineStruct(s) => s.get_field(slot),
                Val::RegionInstance(r) => ctx.region_get_field(r, slot)?,
                Val::Array(a) => a.0.borrow()[slot],
                // positional `v.k` reads box the element back out
                Val::IntArray(a) | Val::FloatArray(a) => a.0.borrow().at(slot),
                Val::Null => return Err(RtErr::UnwrappedNull),
                other => {
                    return Err(RtErr::Custom(format!("no fields on {:?}", other.capture())));
                }
            };
            wr!(regs, dst, v);
        }
        OpCode::SetField => {
            let receiver_reg = Reg::decode(code);
            let slot = code.u32() as usize;
            let value_reg = Reg::decode(code);
            let receiver = rd!(regs, receiver_reg);
            let value = rd!(regs, value_reg);
            // a frozen value (a `const`) refuses the write lock
            let frozen = |_| RtErr::const_write();
            match receiver {
                Val::Instance(i) => i.0.try_borrow_mut(&ctx).map_err(frozen)?.fields[slot] = value,
                Val::InlineStruct(mut s) => {
                    if !s.try_set_field(slot, value) {
                        return Err(RtErr::Custom(
                            "non-scalar write to unboxed value struct".into(),
                        ));
                    }
                    wr!(regs, receiver_reg, Val::InlineStruct(s));
                }
                Val::RegionInstance(r) => ctx.region_set_field(r, slot, value)?,
                Val::Array(a) => a.0.try_borrow_mut(&ctx).map_err(frozen)?[slot] = value,
                Val::IntArray(a) | Val::FloatArray(a) => {
                    a.0.try_borrow_mut(&ctx)
                        .map_err(frozen)?
                        .set(ctx, slot, value)
                }
                Val::Null => return Err(RtErr::UnwrappedNull),
                other => {
                    return Err(RtErr::Custom(format!("no fields on {:?}", other.capture())));
                }
            }
        }
        OpCode::Push => {
            let array_reg = Reg::decode(code);
            let value_reg = Reg::decode(code);
            let value = rd!(regs, value_reg);
            match rd!(regs, array_reg) {
                Val::Array(a) => {
                    ctx.charge(std::mem::size_of::<Val>());
                    a.0.try_borrow_mut(&ctx)
                        .map_err(|_| RtErr::const_write())?
                        .push(value)
                }
                // `IntArray`/`FloatArray`/`Anything` — typed push + demote,
                // or the old `unwrap` panic for non-sequences
                arr => {
                    if ctx.is_frozen(arr) {
                        return Err(RtErr::const_write());
                    }
                    seq_push(ctx, arr, value)
                }
            }
        }
        OpCode::Len => {
            let dst = Reg::decode(code);
            let src = Reg::decode(code);
            let len = match rd!(regs, src) {
                Val::Array(a) => a.0.borrow().len(),
                Val::IntArray(a) | Val::FloatArray(a) => a.0.borrow().len(),
                Val::Dict(d) => d.0.borrow().len(),
                Val::Str(s) => s.as_str().chars().count(),
                Val::Int(i) => i as usize,
                // `null.len()` (a missing cell read as a string, say) is a runtime error, not a
                // VM abort
                other => {
                    return Err(RtErr::Custom(format!(
                        "len: {:?} has no length",
                        other.capture()
                    )));
                }
            };
            wr!(regs, dst, Val::Int(len as i64));
        }
        OpCode::ToFloat => {
            let dst = Reg::decode(code);
            let Val::Int(i) = rd!(regs, Reg::decode(code)) else {
                unreachable!("to_float can only be placed on an int by the compiler!")
            };
            wr!(regs, dst, Val::Float(i as f64));
        }
        OpCode::ToInt => {
            let dst = Reg::decode(code);
            let Val::Float(f) = rd!(regs, Reg::decode(code)) else {
                unreachable!("to_int can only be placed on a float by the compiler!")
            };
            wr!(regs, dst, Val::Int(f as i64));
        }
        OpCode::Sqrt => {
            let dst = Reg::decode(code);
            let Val::Float(f) = rd!(regs, Reg::decode(code)) else {
                unreachable!("to_float can only be placed on a float by the compiler!")
            };
            wr!(regs, dst, Val::Float(f.sqrt()));
        }
        OpCode::Unwrap => {
            let dst = Reg::decode(code);
            let src = Reg::decode(code);
            let v = rd!(regs, src);
            match v {
                Val::Null => return Err(RtErr::UnwrappedNull),
                Val::Raised(err) => {
                    return Err(RtErr::UnwrappedRaised(ctx.to_string(*err)?));
                }
                _ => wr!(regs, dst, v),
            }
        }
        OpCode::In => {
            let dst = Reg::decode(code);
            let needle = Reg::decode(code);
            let haystack = Reg::decode(code);
            let condition = bool::decode(code);
            let v = contains(rd!(regs, needle), rd!(regs, haystack), condition)?;
            wr!(regs, dst, v);
        }
        OpCode::LoadBody => {
            let dst = Reg::decode(code);
            let body = BodyId::decode(code);
            wr!(regs, dst, Val::Fn(body));
        }
        OpCode::Call => {
            let dst = Reg::decode(code);
            let callee = Reg::decode(code);
            let len = code.u8() as usize;
            let target = match rd!(regs, callee) {
                Val::Fn(body) => CallTarget::Value(body),
                Val::Closure(closure) => CallTarget::Closure(closure),
                other => return Err(not_callable(other)),
            };
            let mut args = SmallVec::<[Val; 8]>::new();
            for _ in 0..len {
                let r = Reg::decode(code);
                args.push(rd!(regs, r));
            }
            return Ok(Flow::Call { target, dst, args });
        }
        OpCode::CallDirect => {
            let dst = Reg::decode(code);
            let body = BodyId::decode(code);
            let len = code.u8() as usize;
            let mut args = SmallVec::<[Val; 8]>::new();
            for _ in 0..len {
                let r = Reg::decode(code);
                args.push(rd!(regs, r));
            }
            return Ok(Flow::Call {
                target: CallTarget::Fn(body),
                dst,
                args,
            });
        }
        OpCode::Return => {
            let reg = Reg::decode(code);
            return Ok(Flow::Return(rd!(regs, reg)));
        }
        OpCode::CallNative => {
            let dst = Reg::decode(code);
            let id = api::NativeId::decode(code);
            let len = code.u8() as usize;
            let mut args = SmallVec::<[Val; 8]>::new();
            for _ in 0..len {
                let reg = Reg::decode(code);
                args.push(rd!(regs, reg));
            }
            let native = {
                let table = ctx.state().natives.borrow();
                *table
                    .get(id.index())
                    .and_then(|o| o.as_ref())
                    .expect("native id has no installed entry")
            };
            // refresh the debug mirror before the native runs: natives can't borrow `thread`
            // (dispatch holds it for the whole run), so `std::dbg` reads this copy -- the top
            // entry's ip sits just past this call op, which loc_at maps to the call's span
            if native.needs_debug_stack() {
                let mut stack = ctx.fixture::<DebugInfo>().stack.borrow_mut();
                stack.clear();
                stack.extend(
                    ctx.state()
                        .generator_parents
                        .borrow()
                        .iter()
                        .map(|f| (f.chunk, f.ip as u32)),
                );
                stack.extend(frames.iter().map(|f| (f.chunk, f.ip as u32)));
                if let Some(top) = stack.last_mut() {
                    top.1 = code.ip as u32;
                }
            }
            let v = native.call(ctx, &args)?;
            wr!(regs, dst, v);
        }
        OpCode::BulkEval => {
            let dst = Reg::decode(code);
            let plan_idx = code.u32() as usize;
            let len = code.u8() as usize;
            let mut args = SmallVec::<[Val; 8]>::new();
            for _ in 0..len {
                let reg = Reg::decode(code);
                args.push(rd!(regs, reg));
            }
            let plans = ctx.state().bulk_plans.borrow();
            let plan = plans
                .get(plan_idx)
                .ok_or_else(|| RtErr::Custom(format!("missing bulk plan #{plan_idx}")))?;
            let v = match crate::bulk::exec(ctx, plan, &args) {
                Ok(v) => v,
                Err(crate::bulk::BulkExecErr::Op(err)) => return Err(err),
                Err(crate::bulk::BulkExecErr::Step { kind, step }) => {
                    return Err(RtErr::BulkFault(Box::new(crate::errors::BulkFault {
                        kind,
                        plan_idx,
                        step,
                    })));
                }
            };
            wr!(regs, dst, v);
        }
        OpCode::CallPact => {
            let dst = Reg::decode(code);
            let table = code.u32() as usize;
            let recv_reg = Reg::decode(code);
            let len = code.u8() as usize;
            let mut args = SmallVec::<[Val; 8]>::new();
            for _ in 0..len {
                let reg = Reg::decode(code);
                args.push(rd!(regs, reg));
            }
            let recv = rd!(regs, recv_reg);
            let target = {
                let vtables = ctx.state().pact_vtables.borrow();
                vtables
                    .get(table)
                    .and_then(|vt| lookup_pact_target(vt, &recv, ctx))
            };
            match target {
                Some(compile::PactTarget::Body(body)) => {
                    return Ok(Flow::Call {
                        target: CallTarget::Fn(body),
                        dst,
                        args,
                    });
                }
                Some(compile::PactTarget::Native(id)) => {
                    let native = {
                        let table = ctx.state().natives.borrow();
                        *table
                            .get(id.index())
                            .and_then(|o| o.as_ref())
                            .expect("native id has no installed entry")
                    };
                    {
                        let mut stack = ctx.fixture::<DebugInfo>().stack.borrow_mut();
                        stack.clear();
                        stack.extend(
                            ctx.state()
                                .generator_parents
                                .borrow()
                                .iter()
                                .map(|f| (f.chunk, f.ip as u32)),
                        );
                        stack.extend(frames.iter().map(|f| (f.chunk, f.ip as u32)));
                        if let Some(top) = stack.last_mut() {
                            top.1 = code.ip as u32;
                        }
                    }
                    let v = native.call(ctx, &args)?;
                    wr!(regs, dst, v);
                }
                Some(compile::PactTarget::BinOp(op)) => {
                    let v = crate::val::bin(args[0], ctx, args[1], op)?;
                    wr!(regs, dst, v);
                }
                Some(compile::PactTarget::UnaryOp(op)) => {
                    let v = crate::val::unary(args[0], ctx, op)?;
                    wr!(regs, dst, v);
                }
                None => return Err(RtErr::MatchPanicReached),
            }
        }
        OpCode::BoolEq => {
            let dst = Reg::decode(code);
            let l = Reg::decode(code);
            let r = Reg::decode(code);
            let Val::Bool(l) = rd!(regs, l) else {
                unreachable!("illegal bool eq op")
            };
            let Val::Bool(r) = rd!(regs, r) else {
                unreachable!("illegal bool eq op");
            };
            wr!(regs, dst, Val::Bool(l == r));
        }
        OpCode::BoolNe => {
            let dst = Reg::decode(code);
            let l = Reg::decode(code);
            let r = Reg::decode(code);
            let Val::Bool(l) = rd!(regs, l) else {
                unreachable!("illegal bool ne op")
            };
            let Val::Bool(r) = rd!(regs, r) else {
                unreachable!("illegal bool ne op");
            };
            wr!(regs, dst, Val::Bool(l != r));
        }
        OpCode::AddInt => int_arith!(
            regs,
            code,
            ctx,
            op_ip,
            checked_add,
            wrapping_add,
            BinOp::Add
        ),
        OpCode::ModInt => {
            let dst = Reg::decode(code);
            let left = Reg::decode(code);
            let right = Reg::decode(code);
            match (rd!(regs, left), rd!(regs, right)) {
                (Val::Int(a), Val::Int(b)) => {
                    if b == 0 && !is_proved_ip(ctx, op_ip) {
                        return Err(RtErr::ModByZero);
                    }
                    let Some(v) = a.checked_rem(b) else {
                        return Err(RtErr::IntegerOverflow);
                    };
                    wr!(regs, dst, Val::Int(v));
                }
                _ => return bin_cold(regs, dst, left, right, ctx, BinOp::Mod),
            }
        }
        OpCode::SubInt => int_arith!(
            regs,
            code,
            ctx,
            op_ip,
            checked_sub,
            wrapping_sub,
            BinOp::Sub
        ),
        OpCode::MultInt => int_arith!(
            regs,
            code,
            ctx,
            op_ip,
            checked_mul,
            wrapping_mul,
            BinOp::Mult
        ),
        OpCode::IntLt => int_eval!(regs, code, ctx, <, BinOp::LessThan),
        OpCode::IntLe => int_eval!(regs, code, ctx, <=, BinOp::LessEqual),
        OpCode::IntGt => int_eval!(regs, code, ctx, >, BinOp::GreaterThan),
        OpCode::IntGe => int_eval!(regs, code, ctx, >=, BinOp::GreaterEqual),
        OpCode::IntEq => int_eval!(regs, code, ctx, ==, BinOp::Identity),
        OpCode::IntNe => int_eval!(regs, code, ctx, !=, BinOp::NotEqual),
        OpCode::AddFloat => float_arith!(regs, code, ctx, +, BinOp::Add),
        OpCode::SubFloat => float_arith!(regs, code, ctx, -, BinOp::Sub),
        OpCode::MultFloat => float_arith!(regs, code, ctx, *, BinOp::Mult),
        OpCode::DivFloat => float_arith!(regs, code, ctx, /, BinOp::Div),
        OpCode::FloatLt => float_eval!(regs, code, ctx, <, BinOp::LessThan),
        OpCode::FloatLe => float_eval!(regs, code, ctx, <=, BinOp::LessEqual),
        OpCode::FloatGt => float_eval!(regs, code, ctx, >, BinOp::GreaterThan),
        OpCode::FloatGe => float_eval!(regs, code, ctx, >=, BinOp::GreaterEqual),
        OpCode::FloatEq => float_eval!(regs, code, ctx, ==, BinOp::Identity),
        OpCode::FloatNe => float_eval!(regs, code, ctx, !=, BinOp::NotEqual),
        OpCode::StrEq => str_eval!(regs, code, ctx, ==, BinOp::Identity),
        OpCode::StrNe => str_eval!(regs, code, ctx, !=, BinOp::NotEqual),
        OpCode::BIntLt => branch_int!(regs, code, ctx, <, BinOp::LessThan),
        OpCode::BIntLe => branch_int!(regs, code, ctx, <=, BinOp::LessEqual),
        OpCode::BIntGt => branch_int!(regs, code, ctx, >, BinOp::GreaterThan),
        OpCode::BIntGe => branch_int!(regs, code, ctx, >=, BinOp::GreaterEqual),
        OpCode::BIntEq => branch_int!(regs, code, ctx, ==, BinOp::Identity),
        OpCode::BIntNe => branch_int!(regs, code, ctx, !=, BinOp::NotEqual),
        OpCode::AddIntImm => int_arith_imm!(
            regs,
            code,
            ctx,
            op_ip,
            checked_add,
            wrapping_add,
            BinOp::Add
        ),
        OpCode::SubIntImm => int_arith_imm!(
            regs,
            code,
            ctx,
            op_ip,
            checked_sub,
            wrapping_sub,
            BinOp::Sub
        ),
        OpCode::MultIntImm => int_arith_imm!(
            regs,
            code,
            ctx,
            op_ip,
            checked_mul,
            wrapping_mul,
            BinOp::Mult
        ),
        OpCode::ModIntImm => {
            let dst = Reg::decode(code);
            let left = Reg::decode(code);
            let val = code.i64();
            match rd!(regs, left) {
                Val::Int(a) => {
                    if val == 0 && !is_proved_ip(ctx, op_ip) {
                        return Err(RtErr::ModByZero);
                    }
                    let Some(v) = a.checked_rem(val) else {
                        return Err(RtErr::IntegerOverflow);
                    };
                    wr!(regs, dst, Val::Int(v));
                }
                _ => return bin_cold_imm_int(regs, dst, left, val, ctx, BinOp::Mod),
            }
        }
        OpCode::IntLtImm => int_eval_imm!(regs, code, ctx, <, BinOp::LessThan),
        OpCode::IntLeImm => int_eval_imm!(regs, code, ctx, <=, BinOp::LessEqual),
        OpCode::IntGtImm => int_eval_imm!(regs, code, ctx, >, BinOp::GreaterThan),
        OpCode::IntGeImm => int_eval_imm!(regs, code, ctx, >=, BinOp::GreaterEqual),
        OpCode::IntEqImm => int_eval_imm!(regs, code, ctx, ==, BinOp::Identity),
        OpCode::IntNeImm => int_eval_imm!(regs, code, ctx, !=, BinOp::NotEqual),
        OpCode::BIntLtImm => branch_int_imm!(regs, code, ctx, <, BinOp::LessThan),
        OpCode::BIntLeImm => branch_int_imm!(regs, code, ctx, <=, BinOp::LessEqual),
        OpCode::BIntGtImm => branch_int_imm!(regs, code, ctx, >, BinOp::GreaterThan),
        OpCode::BIntGeImm => branch_int_imm!(regs, code, ctx, >=, BinOp::GreaterEqual),
        OpCode::BIntEqImm => branch_int_imm!(regs, code, ctx, ==, BinOp::Identity),
        OpCode::BIntNeImm => branch_int_imm!(regs, code, ctx, !=, BinOp::NotEqual),
        OpCode::BFloatLt => branch_float!(regs, code, ctx, <, BinOp::LessThan),
        OpCode::BFloatLe => branch_float!(regs, code, ctx, <=, BinOp::LessEqual),
        OpCode::BFloatGt => branch_float!(regs, code, ctx, >, BinOp::GreaterThan),
        OpCode::BFloatGe => branch_float!(regs, code, ctx, >=, BinOp::GreaterEqual),
        OpCode::BFloatEq => branch_float!(regs, code, ctx, ==, BinOp::Identity),
        OpCode::BFloatNe => branch_float!(regs, code, ctx, !=, BinOp::NotEqual),
        OpCode::AddFloatImm => float_arith_imm!(regs, code, ctx, +, BinOp::Add),
        OpCode::SubFloatImm => float_arith_imm!(regs, code, ctx, -, BinOp::Sub),
        OpCode::MultFloatImm => float_arith_imm!(regs, code, ctx, *, BinOp::Mult),
        OpCode::ModFloatImm => float_arith_imm!(regs, code, ctx, %, BinOp::Mod),
        OpCode::FloatLtImm => float_eval_imm!(regs, code, ctx, <, BinOp::LessThan),
        OpCode::FloatLeImm => float_eval_imm!(regs, code, ctx, <=, BinOp::LessEqual),
        OpCode::FloatGtImm => float_eval_imm!(regs, code, ctx, >, BinOp::GreaterThan),
        OpCode::FloatGeImm => float_eval_imm!(regs, code, ctx, >=, BinOp::GreaterEqual),
        OpCode::FloatEqImm => float_eval_imm!(regs, code, ctx, ==, BinOp::Identity),
        OpCode::FloatNeImm => float_eval_imm!(regs, code, ctx, !=, BinOp::NotEqual),
        OpCode::BFloatLtImm => branch_float_imm!(regs, code, ctx, <, BinOp::LessThan),
        OpCode::BFloatLeImm => branch_float_imm!(regs, code, ctx, <=, BinOp::LessEqual),
        OpCode::BFloatGtImm => branch_float_imm!(regs, code, ctx, >, BinOp::GreaterThan),
        OpCode::BFloatGeImm => branch_float_imm!(regs, code, ctx, >=, BinOp::GreaterEqual),
        OpCode::BFloatEqImm => branch_float_imm!(regs, code, ctx, ==, BinOp::Identity),
        OpCode::BFloatNeImm => branch_float_imm!(regs, code, ctx, !=, BinOp::NotEqual),
        op => return cold_dispatch(code, regs, ctx, op, strs),
    }
    Ok(Flow::Next)
}

/// A frame's named locals in register order (which reads as declaration order), each as
/// its live value: a slot's register, or a struct local the optimizer dissolved, rebuilt
/// from its shadow registers (see [`compile::Shadow`]) -- a fresh instance per call, since
/// the registers hold its parts and no object.
pub(crate) fn frame_locals<'gc>(
    ctx: Ctx<'gc>,
    chunk: &Chunk,
    window: &[Val<'gc>],
) -> Vec<(String, Val<'gc>)> {
    let mut out: Vec<(usize, String, Val<'gc>)> = chunk
        .locals
        .iter()
        .filter(|(name, _)| !chunk.shadows.contains_key(*name))
        .map(|(name, reg)| (reg.index(), name.clone(), slot_val(chunk, *reg, window)))
        .collect();
    for (name, sh) in &chunk.shadows {
        let first = sh
            .leaves()
            .iter()
            .map(|r| r.index())
            .min()
            .unwrap_or(usize::MAX);
        out.push((first, name.clone(), shadow_val(ctx, sh, window)));
    }
    out.sort_by_key(|(i, _, _)| *i);
    out.into_iter().map(|(_, n, v)| (n, v)).collect()
}

/// One named local of a frame -- see [`frame_locals`].
pub(crate) fn frame_local<'gc>(
    ctx: Ctx<'gc>,
    chunk: &Chunk,
    window: &[Val<'gc>],
    name: &str,
) -> Option<Val<'gc>> {
    if let Some(sh) = chunk.shadows.get(name) {
        return Some(shadow_val(ctx, sh, window));
    }
    chunk
        .locals
        .get(name)
        .map(|reg| slot_val(chunk, *reg, window))
}

/// A named local's value in its register: a local in a capture cell reads the
/// cell's one slot. r[impl lina.closure.capture-cell]
fn slot_val<'gc>(chunk: &Chunk, reg: Reg, window: &[Val<'gc>]) -> Val<'gc> {
    let v = window[reg.index()];
    if chunk.cells.contains(&reg)
        && let Val::Instance(i) = v
    {
        return i.0.borrow().fields.as_slice().first().copied().unwrap_or(v);
    }
    v
}

/// A shadow tree's value: a leaf's register, or a struct rebuilt from its parts. A
/// struct whose every leaf is still `Null` reads as `Null` -- the local is not live yet.
fn shadow_val<'gc>(ctx: Ctx<'gc>, sh: &Shadow<Reg>, window: &[Val<'gc>]) -> Val<'gc> {
    match sh {
        Shadow::Slot(r) => window[r.index()],
        Shadow::Struct { adt, fields } => {
            if sh
                .leaves()
                .iter()
                .all(|r| matches!(window[r.index()], Val::Null))
            {
                return Val::Null;
            }
            let vals: Vec<Val<'gc>> = fields.iter().map(|f| shadow_val(ctx, f, window)).collect();
            Val::Instance(ctx.new_instance(adt.index() as u32, Fields::new(vals)))
        }
    }
}

/// Top-level binding `name`'s value — the receiver both
/// `Vm::resolve_for_scene`/`resolve_for_call` call methods on.
fn top_level_receiver<'gc>(
    thread: &ThreadState<'gc>,
    chunks: &IdVec<BodyId, Chunk>,
    name: &str,
) -> Option<Val<'gc>> {
    let frame = thread.frames.first()?;
    let reg = *chunks[frame.chunk].locals.get(name)?;
    Some(*thread.regs.get(frame.base + reg.index())?)
}

fn instance_struct_id(v: Val<'_>) -> Option<usize> {
    match v {
        Val::Instance(i) => Some(i.0.borrow().struct_id as usize),
        Val::InlineStruct(s) => Some(s.struct_id() as usize),
        _ => None,
    }
}

/// Build the one argument [`Vm::resolve_for_call`] passes. The callee's declared parameter
/// type drives the shape: an adt becomes an `Instance` whose declared fields fill by name
/// (names the bag didn't supply land as `Null`), anything else a `{…}` dict of the entries.
fn arg_val<'gc>(
    ctx: Ctx<'gc>,
    field_names: &[Vec<String>],
    ty: &shared::Ty,
    fields: &[(&str, ArgVal)],
) -> Val<'gc> {
    let scalar = |v: &ArgVal| -> Val<'gc> {
        match v {
            ArgVal::Null => Val::Null,
            ArgVal::Bool(b) => Val::Bool(*b),
            ArgVal::Int(i) => Val::Int(*i),
            ArgVal::Float(f) => Val::Float(*f),
            ArgVal::Str(s) => Val::Str(ctx.intern(s)),
        }
    };
    let (shared::Ty::Adt(aid, _) | shared::Ty::Identity(aid, _)) = ty else {
        let map: DictMap = fields
            .iter()
            .map(|(k, v)| (ctx.intern(k), scalar(v)))
            .collect();
        return Val::Dict(ctx.new_dict(map));
    };
    let sid = aid.index();
    let Some(names) = field_names.get(sid) else {
        return Val::Null;
    };
    let vals: Vec<Val> = names
        .iter()
        .map(|n| {
            fields
                .iter()
                .find(|(k, _)| *k == n.as_str())
                .map(|(_, v)| scalar(v))
                .unwrap_or(Val::Null)
        })
        .collect();
    Val::Instance(ctx.new_instance(sid as u32, Fields::new(vals)))
}

/// Push a new frame for `body`: grow `regs`, copy args into the param registers and captures into
/// the capture registers, save the caller's ip, and jump. The window pointer in `run_dispatch` is
/// stale after the `resize` here, which is why the driver re-derives it on the next `'frame` pass.
#[doc(hidden)] // `pub` for bcgen-specialized bodies — they run this inline for calls to specialized callees
pub fn enter_call<'gc>(
    thread: &mut ThreadState<'gc>,
    code: &mut Decoder,
    chunks: &IdVec<BodyId, Chunk>,
    body: BodyId,
    dst: Reg,
    args: &[Val<'gc>],
    captures: &[Val<'gc>],
) -> Result<(), RtErr> {
    let chunk = &chunks[body];
    // a dynamic call reaches here with whatever the script had in hand, so this is a real check
    // rather than an invariant -- entering with the wrong count would read foreign registers
    if args.len() != chunk.args as usize {
        return Err(RtErr::WrongArity {
            wanted: chunk.args as usize,
            got: args.len(),
        });
    }
    debug_assert_eq!(captures.len(), chunk.captures.len());
    if thread.frames.len() >= thread.max_frames {
        return Err(RtErr::RecursionTooDeep {
            depth: thread.max_frames,
        });
    }
    let new_base = thread.regs.len();
    // hiiiiighwayyyyy toooo theeeee danger zone (be very careful now lol)
    thread
        .regs
        .resize(new_base + chunk.regs as usize, Val::Null);
    for (param_reg, &arg) in chunk.params.iter().zip(args) {
        thread.regs[new_base + param_reg.index()] = arg;
    }
    for (cap_reg, &cap) in chunk.captures.iter().zip(captures) {
        thread.regs[new_base + cap_reg.index()] = cap;
    }
    thread.frames.last_mut().unwrap().ip = code.ip;
    thread.frames.push(Frame {
        chunk: body,
        ip: chunk.offset,
        return_reg: dst.index() as u32,
        base: new_base,
    });
    code.ip = chunk.offset;
    Ok(())
}

/// `enter_call` for generated bodies: args are read straight out of the
/// caller's register window (indices stay valid across the `resize` —
/// the Vec may move but the slots don't), skipping the `SmallVec` a
/// `Flow::Call` would need to carry. Same arity check, same copy order.
#[doc(hidden)]
pub fn enter_call_regs<'gc>(
    thread: &mut ThreadState<'gc>,
    code: &mut Decoder,
    chunks: &IdVec<BodyId, Chunk>,
    body: BodyId,
    dst: Reg,
    arg_regs: &[Reg],
    captures: &[Val<'gc>],
) -> Result<(), RtErr> {
    let chunk = &chunks[body];
    if arg_regs.len() != chunk.args as usize {
        return Err(RtErr::WrongArity {
            wanted: chunk.args as usize,
            got: arg_regs.len(),
        });
    }
    debug_assert_eq!(captures.len(), chunk.captures.len());
    if thread.frames.len() >= thread.max_frames {
        return Err(RtErr::RecursionTooDeep {
            depth: thread.max_frames,
        });
    }
    let caller_base = thread.frames.last().unwrap().base;
    let new_base = thread.regs.len();
    thread
        .regs
        .resize(new_base + chunk.regs as usize, Val::Null);
    // the caller's window is below `new_base`, so each read is still a live
    // slot even after the grow
    for (param_reg, &arg) in chunk.params.iter().zip(arg_regs) {
        thread.regs[new_base + param_reg.index()] = thread.regs[caller_base + arg.index()];
    }
    for (cap_reg, &cap) in chunk.captures.iter().zip(captures) {
        thread.regs[new_base + cap_reg.index()] = cap;
    }
    thread.frames.last_mut().unwrap().ip = code.ip;
    thread.frames.push(Frame {
        chunk: body,
        ip: chunk.offset,
        return_reg: dst.index() as u32,
        base: new_base,
    });
    code.ip = chunk.offset;
    Ok(())
}

/// The callee of a dynamic call wasn't a fn or a closure. Cold so the `Call` arm's shared frame
/// doesn't pay for the capture.
#[cold]
#[inline(never)]
#[doc(hidden)]
pub fn not_callable(callee: Val<'_>) -> RtErr {
    RtErr::NotCallable {
        callee: callee.capture(),
    }
}

/// The argument values of a host call, with any trailing parameter the caller left off filled from
/// the fn's own default.
fn call_args<'gc>(
    ctx: Ctx<'gc>,
    strs: &StrInterner,
    f: &Function,
    args: impl Args,
) -> Vec<Val<'gc>> {
    let mut values = args.into_values(ctx);
    for default in f.defaults.iter().skip(values.len()).flatten() {
        values.push(constant_to_val(default.clone(), ctx, strs));
    }
    values
}

/// Run `body` to its return as if the entry frame had called it and hand back what it returned.
/// A fault unwinds to the pre-call depth so the Vm is still usable afterwards.
#[allow(clippy::too_many_arguments)]
fn inject_call<'gc>(
    ctx: Ctx<'gc>,
    code: &mut Decoder,
    chunks: &IdVec<BodyId, Chunk>,
    signatures: &IdVec<BodyId, Option<Function>>,
    strs: &StrInterner,
    sources: &Sources,
    thread_bc: Option<&[usize]>,
    body: BodyId,
    values: &[Val<'gc>],
    captures: &[Val<'gc>],
) -> Result<Val<'gc>, Error> {
    // each nested host-to-script call is Rust stack (a native that calls a closure that calls
    // the native ...): stop before the host's stack does
    let nested = &ctx.state().mem.nested;
    if nested.get() >= crate::mem::MAX_NESTED_CALLS {
        let depth = ctx.thread().borrow().frames.len();
        return Err(Error::msg(RtErr::RecursionTooDeep { depth }));
    }
    nested.set(nested.get() + 1);
    let out = inject_call_inner(
        ctx, code, chunks, signatures, strs, sources, thread_bc, body, values, captures,
    );
    nested.set(nested.get() - 1);
    out
}

#[allow(clippy::too_many_arguments)]
fn inject_call_inner<'gc>(
    ctx: Ctx<'gc>,
    code: &mut Decoder,
    chunks: &IdVec<BodyId, Chunk>,
    signatures: &IdVec<BodyId, Option<Function>>,
    strs: &StrInterner,
    sources: &Sources,
    thread_bc: Option<&[usize]>,
    body: BodyId,
    values: &[Val<'gc>],
    captures: &[Val<'gc>],
) -> Result<Val<'gc>, Error> {
    let mut thread = ctx.thread().borrow_mut(&ctx);
    let (depth, regs, ip) = (thread.frames.len(), thread.regs.len(), code.ip);
    // the callee returns into a scratch slot past the caller's window, never into a live
    // register of the caller
    let (scratch, dst) = push_return_slot(&mut thread);
    if let Err(e) = enter_call(&mut thread, code, chunks, body, dst, values, captures) {
        thread.regs.truncate(regs);
        return Err(Error::msg(e));
    }
    // A host-injected call isn't a frame: `paused` (yield_frame) must not
    // stop it partway, or the read of `regs[base]` below picks up garbage.
    // Run the callee to completion like `Vm::run` does — but if the callee
    // itself yielded, relatch the flag on the way out so the pause still
    // lands at the caller's next dispatch boundary.
    ctx.state().paused.set(false);
    let mut yielded = false;
    let ran = loop {
        let ran = run_dispatch(
            ctx,
            code,
            chunks,
            signatures,
            strs,
            sources,
            &mut thread,
            thread_bc,
            usize::MAX,
            depth + 1,
        );
        match ran {
            Ok(false) => {
                yielded = true;
                ctx.state().paused.set(false);
            }
            _ => break ran,
        }
    };
    if yielded {
        ctx.state().paused.set(true);
    }
    // a fault returns without unwinding, so the callee's frames are still stacked
    if ran.is_err() {
        ctx.state()
            .fixtures
            .get::<crate::fixtures::Trace>()
            .pop_frames(
                &thread.frames[depth..]
                    .iter()
                    .map(|f| f.chunk.index() as u32)
                    .collect::<Vec<_>>(),
            );
        thread.frames.truncate(depth);
        thread.regs.truncate(regs);
        code.ip = ip;
        // `with rng` scopes the unwound frames left behind restore here
        ctx.fixture::<crate::fixtures::Rng>().reconcile(depth);
    }
    // a fault already truncated the scratch slot away
    let value = thread.regs.get(scratch).copied().unwrap_or(Val::Null);
    thread.regs.truncate(regs);
    drop(thread);
    ran?;
    Ok(value)
}

/// O(1) vtable lookup for `OpCode::CallPact` based on the receiver's runtime type.
#[inline]
fn lookup_pact_target<'gc>(
    vt: &compile::PactVtable,
    recv: &Val<'gc>,
    ctx: Ctx<'gc>,
) -> Option<compile::PactTarget> {
    match recv {
        Val::Instance(i) => vt
            .adts
            .get(i.0.borrow().struct_id as usize)
            .copied()
            .flatten(),
        Val::InlineStruct(s) => vt.adts.get(s.struct_id() as usize).copied().flatten(),
        Val::RegionInstance(r) => ctx
            .region_struct_id(*r)
            .and_then(|sid| vt.adts.get(sid as usize).copied().flatten()),
        Val::Int(_) => vt.prims[compile::PACT_PRIM_INT],
        Val::Float(_) => vt.prims[compile::PACT_PRIM_FLOAT],
        Val::Str(_) => vt.prims[compile::PACT_PRIM_STR],
        Val::Bool(_) => vt.prims[compile::PACT_PRIM_BOOL],
        Val::Dec(_) => vt.prims[compile::PACT_PRIM_DEC],
        Val::Array(_) | Val::IntArray(_) | Val::FloatArray(_) => vt.prims[compile::PACT_PRIM_LIST],
        Val::Dict(_) => vt.prims[compile::PACT_PRIM_DICT],
        #[cfg(feature = "dataframe")]
        Val::DataFrame(_) => vt.prims[compile::PACT_PRIM_FRAME],
        _ => None,
    }
}

/// Map a byte offset in `text` to 1-based `(line, col)` coordinates.
fn byte_offset_to_line_col(text: &str, byte_off: usize) -> (usize, usize) {
    let clamped = byte_off.min(text.len());
    let prefix = match text.get(..clamped) {
        Some(s) => s,
        None => {
            let mut end = clamped;
            while end > 0 && !text.is_char_boundary(end) {
                end -= 1;
            }
            &text[..end]
        }
    };
    let line = prefix.bytes().filter(|&b| b == b'\n').count() + 1;
    let line_start = prefix.rfind('\n').map(|i| i + 1).unwrap_or(0);
    let col = prefix[line_start..].chars().count() + 1;
    (line, col)
}

fn loc_to_stack_frame(
    function: Option<String>,
    loc: shared::Location,
    sources: &Sources,
) -> StackFrame {
    if loc.is_synthetic() {
        StackFrame {
            function,
            file: "<synthetic>".to_string(),
            line: 0,
            col: 0,
        }
    } else if let Some(named) = sources.get(&loc.file_id) {
        let (line, col) = byte_offset_to_line_col(named.inner(), loc.span().start());
        StackFrame {
            function,
            file: named.name().to_string(),
            line,
            col,
        }
    } else {
        StackFrame {
            function,
            file: "<unknown>".to_string(),
            line: 0,
            col: 0,
        }
    }
}

/// Attach a source location and full Mimas call-stack backtrace to a runtime fault.
/// `op_ip` is the byte the faulting op was decoded from; the current top frame is
/// still the one that faulted. When `bulk_site` is present, its exact step location
/// and statically inlined helper call chain refine the primary span and prepend the
/// inlined helper frames without replaying effects or fabricating frames.
#[cold]
fn locate(
    kind: RtErr,
    op_ip: usize,
    thread: &ThreadState<'_>,
    chunks: &IdVec<BodyId, Chunk>,
    sources: &Sources,
    chunk_names: &HashMap<BodyId, String>,
    bulk_site: Option<&compile::BulkStepSite>,
) -> Error {
    let frame_chunk = thread.frames.last().unwrap().chunk;
    let chunk = &chunks[frame_chunk];
    let rel = u32::try_from(op_ip.saturating_sub(chunk.offset)).unwrap_or(0);
    let op_loc = chunk.loc_at(rel);
    let primary_loc = bulk_site
        .map(|s| s.loc)
        .filter(|l| !l.is_synthetic())
        .unwrap_or(op_loc);
    // synthetic locs (no real source) point at an empty stub source -- nothing meaningful to
    // highlight, but the kind's title still renders.
    let (src, at) = if primary_loc.is_synthetic() {
        (
            miette::NamedSource::new("<synthetic>", Arc::<str>::from("")),
            miette::SourceSpan::from(0..0),
        )
    } else {
        let source = sources
            .get(&primary_loc.file_id)
            .cloned()
            .unwrap_or_else(|| miette::NamedSource::new("<unknown>", Arc::<str>::from("")));
        (source, primary_loc.into())
    };

    // Capture the full Mimas call stack, innermost (faulting) frame first.
    let mut backtrace: Vec<StackFrame> = Vec::with_capacity(
        thread.frames.len() + bulk_site.map_or(0, |s| s.inline_stack.len()),
    );
    if let Some(site) = bulk_site {
        for i in (0..site.inline_stack.len()).rev() {
            let frame_loc = if i + 1 == site.inline_stack.len() {
                primary_loc
            } else {
                let next_call = site.inline_stack[i + 1].call_loc;
                if next_call.is_synthetic() {
                    op_loc
                } else {
                    next_call
                }
            };
            backtrace.push(loc_to_stack_frame(
                Some(site.inline_stack[i].function.clone()),
                frame_loc,
                sources,
            ));
        }
    }
    let top_idx = thread.frames.len().saturating_sub(1);
    for (idx, frame) in thread.frames.iter().enumerate().rev() {
        let fchunk = &chunks[frame.chunk];
        let floc = if idx == top_idx {
            if let Some(site) = bulk_site {
                if let Some(outermost) = site.inline_stack.first() {
                    if outermost.call_loc.is_synthetic() {
                        op_loc
                    } else {
                        outermost.call_loc
                    }
                } else {
                    primary_loc
                }
            } else {
                op_loc
            }
        } else {
            // Caller frames saved `code.ip` after decoding their call op; stepping back
            // one byte lands inside the call instruction's loc entry.
            let frel = u32::try_from(frame.ip.saturating_sub(fchunk.offset).saturating_sub(1))
                .unwrap_or(0);
            fchunk.loc_at(frel)
        };
        let function = chunk_names
            .get(&frame.chunk)
            .cloned()
            .or_else(|| (idx == 0).then(|| "<entry>".to_string()));
        backtrace.push(loc_to_stack_frame(function, floc, sources));
    }
    let backtrace_text = LocatedRtErr::format_backtrace(&backtrace);
    LocatedRtErr {
        src,
        at,
        kind,
        backtrace,
        backtrace_text,
    }
    .into()
}

#[inline(always)]
#[doc(hidden)]
pub fn get_index<'gc>(
    ctx: Ctx<'gc>,
    set: Val<'gc>,
    index: Val<'gc>,
    kind: AccessKind,
) -> RtResult<Val<'gc>> {
    if matches!(kind, AccessKind::Option | AccessKind::OptionalMask) && set == Val::Null {
        return Ok(Val::Null);
    }
    if matches!(kind, AccessKind::Mask | AccessKind::OptionalMask)
        && set.seq_len() != index.seq_len()
    {
        return Err(crate::indices::mismatch());
    }
    fn pos(i: i64, len: usize) -> RtResult<usize> {
        let u = usize::try_from(i).map_err(|_| RtErr::IndexOutOfBounds)?;
        if u >= len {
            Err(RtErr::IndexOutOfBounds)?
        }
        Ok(u)
    }
    Ok(match (set, index) {
        (Val::Array(a), Val::Int(i)) => {
            let v = a.0.borrow();
            v[pos(i, v.len())?]
        }
        // typed arrays read boxed — `a[i]` still yields `Val::Int`/`Val::Float`
        (Val::IntArray(a) | Val::FloatArray(a), Val::Int(i)) => {
            let v = a.0.borrow();
            v.get(pos(i, v.len())?).unwrap()
        }
        // r[impl lina.dict.key.index]
        (Val::Dict(d), Val::Str(key)) => d.0.borrow().get(&key).copied().unwrap_or(Val::Null),
        // a `for` loop's walk: the `i`th entry as a `(key, value)` pair
        (Val::Dict(d), Val::Int(i)) if kind == AccessKind::Entry => {
            let m = d.0.borrow();
            let (k, v) = m.entry_at(pos(i, m.len())?);
            Val::Array(ctx.new_array(vec![k, v]))
        }
        (Val::Dict(d), key) => d.0.borrow().get_key(key).copied().unwrap_or(Val::Null),
        (Val::Instance(inst), Val::Int(i)) => {
            let inst = inst.0.borrow();
            inst.fields[pos(i, inst.fields.len())?]
        }
        (Val::InlineStruct(s), Val::Int(i)) => s.get_field(pos(i, s.len())?),
        (Val::Str(s), Val::Int(i)) => {
            let st = s.as_str();
            let ch = if st.is_ascii() {
                st.as_bytes()[pos(i, st.len())?] as char
            } else {
                let p = pos(i, st.chars().count())?;
                st.chars().nth(p).ok_or(RtErr::IndexOutOfBounds)?
            };
            Val::Str(ctx.intern(ch.encode_utf8(&mut [0; 4])))
        }
        (Val::Int(_), Val::Int(_)) => index,
        // `xs[idxs]` gathers: one read per index, nested lists nesting the result
        (set, idx) if set.is_seq() && idx.is_seq() => {
            if !idx.seq_get(0).is_some_and(|x| x.is_seq()) {
                return crate::gather(ctx, set, idx);
            }
            let n = idx.seq_len().unwrap();
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                out.push(get_index(ctx, set, idx.seq_get(i).unwrap(), kind)?);
            }
            ctx.array_val(out)
        }
        _ => return Err(RtErr::invalid_index(set, index)),
    })
}

#[inline(always)]
#[doc(hidden)]
pub fn set_index<'gc>(
    ctx: Ctx<'gc>,
    set: Val<'gc>,
    index: Val<'gc>,
    value: Val<'gc>,
) -> RtResult<()> {
    #[inline(always)]
    fn pos(i: i64, len: usize) -> RtResult<usize> {
        let u = usize::try_from(i).map_err(|_| RtErr::IndexOutOfBounds)?;
        if u >= len {
            Err(RtErr::IndexOutOfBounds)?
        }
        Ok(u)
    }
    match (set, index) {
        (xs, idx) if xs.is_seq() && idx.is_seq() => {
            return crate::scatter(ctx, xs, idx, value, false);
        }
        (Val::Array(a), Val::Int(i)) => {
            let mut v = a.0.try_borrow_mut(&ctx).map_err(|_| RtErr::const_write())?;
            let p = pos(i, v.len())?;
            v[p] = value;
        }
        // typed write — stores the scalar in place, or demotes the whole
        // sequence to `Vals` when `value` doesn't fit the backing kind
        (Val::IntArray(a) | Val::FloatArray(a), Val::Int(i)) => {
            let mut s = a.0.try_borrow_mut(&ctx).map_err(|_| RtErr::const_write())?;
            let p = pos(i, s.len())?;
            s.set(ctx, p, value);
        }
        (Val::Dict(d), Val::Str(key)) => {
            d.0.try_borrow_mut(&ctx)
                .map_err(|_| RtErr::const_write())?
                .insert(key, value);
        }
        (Val::Dict(d), key) => {
            let mut m = d.0.try_borrow_mut(&ctx).map_err(|_| RtErr::const_write())?;
            // an existing key keeps the copy it was stored under: no new copy, no check
            if let Some(slot) = m.get_key_mut(key) {
                *slot = value;
            } else {
                drop(m);
                let key = ctx.dict_key(key)?;
                d.0.borrow_mut(&ctx).insert_key(key, value);
            }
        }
        (Val::Instance(inst), Val::Int(i)) => {
            let mut inst = inst
                .0
                .try_borrow_mut(&ctx)
                .map_err(|_| RtErr::const_write())?;
            let p = pos(i, inst.fields.len())?;
            inst.fields[p] = value;
        }
        _ => return Err(RtErr::invalid_index(set, index)),
    }
    Ok(())
}

/// `Op::Push`'s shared body for generated/JIT code — and the interpreter's
/// non-`Array` arm. A typed array pushes through its `ArrayStore` (picking
/// the store kind on `Empty`, demoting through an incompatible element);
/// anything that isn't a sequence at all is the old `as_array().unwrap()`
/// panic, kept as an explicit message.
#[doc(hidden)]
pub fn seq_push<'gc>(ctx: Ctx<'gc>, arr: Val<'gc>, value: Val<'gc>) {
    match arr {
        Val::Array(a) => {
            ctx.charge(std::mem::size_of::<Val>());
            a.0.borrow_mut(&ctx).push(value)
        }
        Val::IntArray(a) | Val::FloatArray(a) => a.0.borrow_mut(&ctx).push(ctx, value),
        _ => panic!("push: `array` register held a non-array"),
    }
}

#[doc(hidden)]
pub fn contains<'gc>(needle: Val<'gc>, haystack: Val<'gc>, condition: bool) -> RtResult<Val<'gc>> {
    let c = match haystack {
        Val::Array(a) => a.0.borrow().contains(&needle),
        Val::IntArray(a) | Val::FloatArray(a) => a.0.borrow().contains(needle),
        // r[impl lina.dict.key.in]
        Val::Dict(d) => d.0.borrow().contains(needle),
        Val::Str(s) => match needle {
            Val::Str(n) => s.as_str().contains(n.as_str()),
            other => {
                return Err(RtErr::InvalidArgument(format!(
                    "`in` on str expects a str needle, got {:?}",
                    other.capture()
                )));
            }
        },
        other => {
            return Err(RtErr::InvalidArgument(format!(
                "`in` does not support haystack {:?}",
                other.capture()
            )));
        }
    };
    Ok(Val::Bool(c == condition))
}

// Each of these absorbs everything the arm would otherwise do inline on the slow path: the generic
// `bin`/`unary` call, the register write (or branch / ip update), and -- because they return
// `RtResult<Flow>` directly -- the error widening. The fast-path macros reach them with `return`,
// so the arm forwards this result verbatim. That keeps the operands `Val`-by-value (never spilled
// across the tag check in the hot arm) and collapses the per-arm error epilogues into one shared
// tail. They MUST stay trivial past the `bin`/`unary` call: anything that takes the address of a
// local in here reintroduces an escape (in this frame, harmless to `step_one`, but don't let these
// balloon and then get inlined).

#[cold]
#[inline(never)]
#[doc(hidden)]
pub fn bin_cold<'gc>(
    regs: &mut [Val<'gc>],
    dst: Reg,
    left: Reg,
    right: Reg,
    ctx: Ctx<'gc>,
    op: BinOp,
) -> RtResult<Flow<'gc>> {
    let v = crate::val::bin(rd!(regs, left), ctx, rd!(regs, right), op)?;
    wr!(regs, dst, v);
    Ok(Flow::Next)
}

#[cold]
#[inline(never)]
#[doc(hidden)]
pub fn bin_cold_imm_int<'gc>(
    regs: &mut [Val<'gc>],
    dst: Reg,
    left: Reg,
    val: i64,
    ctx: Ctx<'gc>,
    op: BinOp,
) -> RtResult<Flow<'gc>> {
    let v = crate::val::bin(rd!(regs, left), ctx, Val::Int(val), op)?;
    wr!(regs, dst, v);
    Ok(Flow::Next)
}

#[cold]
#[inline(never)]
#[doc(hidden)]
pub fn bin_cold_imm_float<'gc>(
    regs: &mut [Val<'gc>],
    dst: Reg,
    left: Reg,
    val: f64,
    ctx: Ctx<'gc>,
    op: BinOp,
) -> RtResult<Flow<'gc>> {
    let v = crate::val::bin(rd!(regs, left), ctx, Val::Float(val), op)?;
    wr!(regs, dst, v);
    Ok(Flow::Next)
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
#[doc(hidden)]
pub fn branch_cold<'gc>(
    regs: &mut [Val<'gc>],
    code: &mut Decoder,
    target: usize,
    is_true: bool,
    left: Reg,
    right: Reg,
    ctx: Ctx<'gc>,
    op: BinOp,
) -> RtResult<Flow<'gc>> {
    let hit = matches!(
        crate::val::bin(rd!(regs, left), ctx, rd!(regs, right), op)?,
        Val::Bool(true)
    );
    if hit == is_true {
        code.ip = target;
    }
    Ok(Flow::Next)
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
#[doc(hidden)]
pub fn branch_cold_imm_int<'gc>(
    regs: &mut [Val<'gc>],
    code: &mut Decoder,
    target: usize,
    is_true: bool,
    left: Reg,
    val: i64,
    ctx: Ctx<'gc>,
    op: BinOp,
) -> RtResult<Flow<'gc>> {
    let hit = matches!(
        crate::val::bin(rd!(regs, left), ctx, Val::Int(val), op)?,
        Val::Bool(true)
    );
    if hit == is_true {
        code.ip = target;
    }
    Ok(Flow::Next)
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
#[doc(hidden)]
pub fn branch_cold_imm_float<'gc>(
    regs: &mut [Val<'gc>],
    code: &mut Decoder,
    target: usize,
    is_true: bool,
    left: Reg,
    val: f64,
    ctx: Ctx<'gc>,
    op: BinOp,
) -> RtResult<Flow<'gc>> {
    let hit = matches!(
        crate::val::bin(rd!(regs, left), ctx, Val::Float(val), op)?,
        Val::Bool(true)
    );
    if hit == is_true {
        code.ip = target;
    }
    Ok(Flow::Next)
}

/// The genuinely-cold ops: ones that allocate, build collections, call out, or are otherwise rare
/// enough that keeping their bodies (and their large per-op scratch) out of `step_one`'s frame is
/// strictly a win. Reached via the wildcard arm with `return cold_dispatch(...)`.
#[cold]
#[inline(never)]
#[doc(hidden)]
pub fn cold_dispatch<'gc>(
    code: &mut Decoder,
    regs: &mut [Val<'gc>],
    ctx: Ctx<'gc>,
    op: OpCode,
    strs: &StrInterner,
) -> RtResult<Flow<'gc>> {
    match op {
        OpCode::Bin => {
            let dst = Reg::decode(code);
            let left = Reg::decode(code);
            let op = BinOp::decode(code);
            let right = Reg::decode(code);
            let v = crate::val::bin(rd!(regs, left), ctx, rd!(regs, right), op)?;
            wr!(regs, dst, v);
        }
        OpCode::Unary => {
            let dst = Reg::decode(code);
            let op = UnaryOp::decode(code);
            let src = Reg::decode(code);
            let v = crate::val::unary(rd!(regs, src), ctx, op)?;
            wr!(regs, dst, v);
        }
        OpCode::Switch => {
            let scrut = Reg::decode(code);
            let base = code.u32();
            let default = code.u32() as usize;
            let len = code.u16() as usize;
            let table = code.ip;
            let target = match rd!(regs, scrut) {
                Val::Instance(i) => {
                    let idx = i.0.borrow().struct_id.wrapping_sub(base) as usize;
                    if idx < len {
                        code.peek_u32(table + idx * 4) as usize
                    } else {
                        default
                    }
                }
                Val::InlineStruct(s) => {
                    let idx = s.struct_id().wrapping_sub(base) as usize;
                    if idx < len {
                        code.peek_u32(table + idx * 4) as usize
                    } else {
                        default
                    }
                }
                Val::RegionInstance(r) => {
                    if let Some(sid) = ctx.region_struct_id(r) {
                        let idx = sid.wrapping_sub(base) as usize;
                        if idx < len {
                            code.peek_u32(table + idx * 4) as usize
                        } else {
                            default
                        }
                    } else {
                        default
                    }
                }
                Val::Int(v) => {
                    let idx = v.wrapping_sub(base as i64);
                    if idx >= 0 && (idx as usize) < len {
                        code.peek_u32(table + idx as usize * 4) as usize
                    } else {
                        default
                    }
                }
                _ => default,
            };
            code.ip = target;
        }
        OpCode::NewArray => {
            let dst = Reg::decode(code);
            wr!(regs, dst, ctx.new_seq());
        }
        OpCode::NewDict => {
            let dst = Reg::decode(code);
            wr!(regs, dst, Val::Dict(ctx.new_dict(DictMap::new())));
        }
        OpCode::Insert => {
            let dict_reg = Reg::decode(code);
            let key_id = shared::StrId::from(code.u32());
            let value_reg = Reg::decode(code);
            let dict = rd!(regs, dict_reg).as_dict().unwrap();
            let value = rd!(regs, value_reg);
            let key = ctx.intern(strs.get(key_id));
            dict.0
                .try_borrow_mut(&ctx)
                .map_err(|_| RtErr::const_write())?
                .insert(key, value);
        }
        OpCode::Format => {
            let dst = Reg::decode(code);
            let len = code.u16();
            let mut text = String::with_capacity(32); // gives us a little size just to start
            for _ in 0..len {
                match OpFormatPart::decode(code) {
                    OpFormatPart::Literal(str_id) => text.push_str(strs.get(str_id)),
                    OpFormatPart::Value(reg) => ctx.render_text_into(&mut text, rd!(regs, reg))?,
                }
            }
            // every hole's `show`s are asked for at once (r[impl lina.show.runtime])
            ctx.shows_ready()?;
            wr!(regs, dst, Val::Str(ctx.intern(&text)));
        }
        OpCode::NewInstance => {
            let dst = Reg::decode(code);
            let adt = code.u32();
            let len = code.u8() as usize;
            if ctx.is_unboxed_adt(adt) && len <= crate::region::INLINE_VALUE_FIELDS {
                let mut vals = [Val::Null; crate::region::INLINE_VALUE_FIELDS];
                for slot in vals.iter_mut().take(len) {
                    let reg = Reg::decode(code);
                    *slot = rd!(regs, reg);
                }
                if let Some(inline) = crate::region::InlineStruct::try_new(adt, &vals[..len]) {
                    wr!(regs, dst, Val::InlineStruct(inline));
                    return Ok(Flow::Next);
                }
                let fields = Fields::new(vals[..len].to_vec());
                let inst = ctx.new_instance(adt, fields);
                wr!(regs, dst, Val::Instance(inst));
                return Ok(Flow::Next);
            }
            let fields = if len <= INLINE_FIELDS {
                let mut data = [Val::Null; INLINE_FIELDS];
                for slot in data.iter_mut().take(len) {
                    let reg = Reg::decode(code);
                    *slot = rd!(regs, reg);
                }
                Fields::Inline {
                    len: len as u8,
                    data,
                }
            } else {
                let mut v = Vec::with_capacity(len);
                for _ in 0..len {
                    let reg = Reg::decode(code);
                    v.push(rd!(regs, reg));
                }
                Fields::Spilled(v)
            };
            if ctx.in_region() {
                let r = ctx.new_region_instance(adt, fields);
                wr!(regs, dst, Val::RegionInstance(r));
            } else {
                let inst = ctx.new_instance(adt, fields);
                wr!(regs, dst, Val::Instance(inst));
            }
        }
        OpCode::Panic => return Err(RtErr::MatchPanicReached),
        OpCode::IsInstance => {
            let dst = Reg::decode(code);
            let src = Reg::decode(code);
            let adt = code.u32();
            let val = rd!(regs, src);
            let matches = match val {
                Val::RegionInstance(r) => ctx.region_struct_id(r) == Some(adt),
                _ => crate::val_is_instance(&val, adt),
            };
            wr!(regs, dst, Val::Bool(matches));
        }
        OpCode::NewClosure => {
            let dst = Reg::decode(code);
            let body = BodyId::decode(code);
            let len = code.u8() as usize;
            let mut captures = Vec::with_capacity(len);
            for _ in 0..len {
                let reg = Reg::decode(code);
                captures.push(rd!(regs, reg));
            }
            let closure = ctx.new_closure(body, captures);
            wr!(regs, dst, Val::Closure(closure));
        }
        OpCode::Raise => {
            let src = Reg::decode(code);
            let err = rd!(regs, src);
            return Ok(Flow::Return(Val::Raised(Gc::new(ctx.mutation(), err))));
        }

        OpCode::IsRaised => {
            let dst = Reg::decode(code);
            let src = Reg::decode(code);
            let v = rd!(regs, src);
            wr!(regs, dst, Val::Bool(matches!(v, Val::Raised(_))));
        }
        OpCode::UnwrapRaised => {
            let dst = Reg::decode(code);
            let src = Reg::decode(code);
            let Val::Raised(err) = rd!(regs, src) else {
                unreachable!("UnwrapRaised on non-raised value")
            };
            wr!(regs, dst, *err);
        }
        OpCode::UnwrapUnit => {
            // `()`'s repr is Null, so no null check; only Raised faults. Any
            // other value reads back as unit.
            let dst = Reg::decode(code);
            let src = Reg::decode(code);
            match rd!(regs, src) {
                Val::Raised(err) => {
                    return Err(RtErr::UnwrappedRaised(ctx.to_string(*err)?));
                }
                _ => wr!(regs, dst, Val::Null),
            }
        }
        _ => unreachable!("failed to find cold op"),
    }

    Ok(Flow::Next)
}

/// Convert a compile-time `Constant` into a runtime `Val<'gc>`. Str constants resolve
/// through the chunk's string pool into the arena's interner.
#[doc(hidden)]
pub fn constant_to_val<'gc>(c: Constant, ctx: Ctx<'gc>, c_cstrs: &StrInterner) -> Val<'gc> {
    match c {
        Constant::Bool(b) => Val::Bool(b),
        Constant::Int(i) => Val::Int(i),
        Constant::Float(f) => Val::Float(f),
        Constant::Dec(b) => Val::Dec(shared::dec::Dec::from_bits(b)),
        Constant::Str(id) => Val::Str(ctx.intern(c_cstrs.get(id))),
        Constant::Array(items) => {
            let out: Vec<Val<'gc>> = items
                .into_iter()
                .map(|c| constant_to_val(c, ctx, c_cstrs))
                .collect();
            ctx.array_val(out)
        }
        Constant::Null => Val::Null,
    }
}

/// The diff behind [`Vm::debug_step_events`]: which frames appeared/disappeared and which
/// locals changed value, between two [`FrameView`] snapshots taken a single [`Vm::debug_step`]
/// apart.
///
/// A newly-created frame reports every one of its named locals as changed, not just its
/// parameters -- mimas pre-allocates all of a function's local registers at frame entry (there's
/// no per-line "the register for this `let` now exists" event at the VM level), so a `let` not
/// yet reached shows up bound to `null` immediately, then `LocalChanged` again for real once its
/// assignment actually executes. That's the honest picture of what the VM did, not a gloss over
/// it -- a presentation layer is free to wait for the second event before drawing anything.
fn diff_frames(before: &[FrameView], after: &[FrameView]) -> Vec<DebugEvent> {
    let mut events = Vec::new();
    for a in after {
        let matched = before.iter().find(|b| b.base == a.base);
        if matched.is_none() {
            events.push(DebugEvent::Called {
                base: a.base,
                function_name: a.function_name.clone(),
            });
        }
        let before_locals: &[(String, Captured)] =
            matched.map(|b| b.locals.as_slice()).unwrap_or(&[]);
        for (name, value) in &a.locals {
            let was = before_locals
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, v)| v.clone());
            if was.as_ref() != Some(value) {
                events.push(DebugEvent::LocalChanged {
                    base: a.base,
                    name: name.clone(),
                    was,
                    value: value.clone(),
                });
            }
        }
    }
    for b in before {
        if !after.iter().any(|a| a.base == b.base) {
            events.push(DebugEvent::Returned { base: b.base });
        }
    }
    events
}

impl Vm {
    /// Seal this Vm: each native of `deny` becomes a refusal. A call of one
    /// records its name in the [`Seal`](crate::Seal) fixture and fails with a
    /// runtime error. Every tier reads a native from the one table that this
    /// changes, so no call of a denied native reaches the host.
    ///
    /// The host builds `deny` from the installed library: each native that
    /// it did not allow by name. Call this after the library is installed
    /// and before the program runs.
    pub fn seal(&mut self, deny: Vec<(::api::NativeId, String)>) {
        self.arena.mutate(|mc, state| {
            state.ctx(mc).fixture::<crate::Seal>().turn_on();
            let mut natives = state.natives.borrow_mut(mc);
            for (id, name) in deny {
                let Some(slot) = natives.get_mut(id.index()) else {
                    continue;
                };
                if slot.is_none() {
                    continue;
                }
                *slot = Some(crate::native::make_native(mc, move |ctx, _args| {
                    ctx.fixture::<crate::Seal>().deny(&name);
                    Err(RtErr::Custom(format!(
                        "sealed run: `{name}` needs host access, and a sealed run has none"
                    )))
                }));
            }
        });
    }

    pub fn install_library<F>(&mut self, install_fn: F) -> ::api::Library<()>
    where
        F: for<'gc> FnOnce(&mut crate::api::Api<'_, 'gc>),
    {
        self.arena.mutate(|mc, state| {
            let ctx = state.ctx(mc);
            crate::api::install_into(ctx, install_fn)
        })
    }

    /// Fast-path library install for verified build-time stdlib compiler images:
    /// binds callable closures and `AdtBinding` type-id mappings while skipping
    /// `NATIVE_INFO` inventory sweeps and duplicate `ApiEntry` metadata allocation.
    pub fn install_library_callable_only<F>(&mut self, install_fn: F) -> ::api::Library<()>
    where
        F: for<'gc> FnOnce(&mut crate::api::Api<'_, 'gc>),
    {
        self.arena.mutate(|mc, state| {
            let ctx = state.ctx(mc);
            crate::api::install_into_callable_only(ctx, install_fn)
        })
    }

    /// Look up a top-level local by name from the entry frame and snapshot it into a
    /// gc-free [`Captured`] tree. The arena's `'gc` keeps `Val<'gc>` from escaping; the
    /// snapshot is taken inside `arena.mutate` so the full structure (not just scalars)
    /// can safely cross the boundary.
    pub fn resolve_name(&mut self, lexeme: &str) -> Option<Captured> {
        let chunks = &self.chunks;
        self.arena.mutate(|_mc, state| {
            let t = state.thread.borrow();
            let frame = t.frames.first()?;
            let reg = *chunks[frame.chunk].locals.get(lexeme)?;
            t.regs
                .get(frame.base + reg.index())
                .copied()
                .map(Val::capture)
        })
    }

    /// Like [`Vm::resolve_name`], but renders the value through its real `Display` (the same
    /// path `print` uses) instead of taking a [`Captured`] snapshot. `Captured` is a lossy,
    /// escaped inspection format (e.g. `Captured::Other` for anything it can't see into, like
    /// closures or a native `Val` variant that doesn't decompose into fields, and
    /// `Captured::Str`'s `Display` debug-escapes newlines/quotes) -- this gives the value's
    /// natural rendering instead, for callers (tests, mainly) that want to compare against what
    /// a person would actually see.
    pub fn resolve_name_to_string(&mut self, lexeme: &str) -> Option<RtResult<String>> {
        let chunks = &self.chunks;
        self.arena.mutate(|mc, state| {
            let val = {
                let t = state.thread.borrow();
                let frame = t.frames.first()?;
                let reg = *chunks[frame.chunk].locals.get(lexeme)?;
                t.regs.get(frame.base + reg.index()).copied()?
            };
            Some(state.ctx(mc).to_string(val))
        })
    }

    /// Calls a function by name. Must be within the root of the program. Must require 0 arguments.
    pub fn call_fn(&mut self, name: &str) -> Option<Captured> {
        self.call_fn_result(name).ok()
    }

    /// [`Vm::call_fn`], but surfaces a runtime fault instead of swallowing it. A fault unwinds the
    /// call's frames, so the thread (and every global the program holds) is usable for the next
    /// call -- [`Vm::run_tests`] resets once after its last check so a debug session starts at
    /// program entry.
    pub fn call_fn_result(&mut self, name: &str) -> Result<Captured, Error> {
        shared::units::install(&self.units);
        self.mem_boundary();
        let Some(body_id) = self.items.get(name).copied() else {
            return Err(miette::miette!("no fn {name}"));
        };
        let (slot, ran) = self.call_batched(body_id)?;
        self.arena.mutate(|mc, state| {
            let mut thread = state.thread.borrow_mut(mc);
            let ret = slot.take(&mut thread);
            ran.map(|_| ret.unwrap_or(Val::Null).capture())
        })
    }

    /// Enter script fn `body` as a call from the current top frame and run it to its return in
    /// FUEL batches, collecting (and settling the memory budget) between batches like
    /// [`Vm::run`] does — a 40M-op check would otherwise run inside one arena mutation and keep
    /// every byte of its garbage until it returned. The return lands in the caller's slot 0:
    /// read it, then [`CallSlot::restore`] the caller's own value there. A fault unwinds the
    /// callee's frames.
    fn call_batched(&mut self, body_id: BodyId) -> Result<(CallSlot, Result<(), Error>), Error> {
        let Vm {
            code,
            chunks,
            arena,
            ..
        } = self;
        let ip = code.ip;
        let (scratch, stop_depth, regs_len) = arena.mutate(|mc, state| {
            let mut thread = state.thread.borrow_mut(mc);
            // The callee returns into a scratch slot past the caller's
            // window: the caller's slot 0 is a *live* register once the
            // entry body has run (a top-level `let`'s slot), and a return
            // into it clobbered the first global.
            let stop_depth = thread.frames.len() + 1;
            let regs_len = thread.regs.len();
            let (scratch, dst) = push_return_slot(&mut thread);
            if let Err(e) = enter_call(&mut thread, code, chunks, body_id, dst, &[], &[]) {
                thread.regs.truncate(regs_len);
                return Err(Error::msg(e));
            }
            Ok::<_, Error>((scratch, stop_depth, regs_len))
        })?;
        let slot = CallSlot { scratch, regs_len };
        // a host call isn't a frame: a yield inside it doesn't stop it (as in `inject_call`),
        // but the pause is relatched for the caller's next frame boundary
        self.arena.mutate(|_, state| state.paused.set(false));
        let mut yielded = false;
        let ran = loop {
            let Vm {
                code,
                chunks,
                signatures,
                c_strs: strs,
                arena,
                sources,
                bc,
                ..
            } = self;
            let step = arena.mutate(|mc, state| {
                let ctx = state.ctx(mc);
                let mut thread = state.thread.borrow_mut(mc);
                let done = run_dispatch(
                    ctx,
                    code,
                    chunks,
                    signatures,
                    strs,
                    sources,
                    &mut thread,
                    bc.as_deref(),
                    FUEL,
                    stop_depth,
                )?;
                Ok::<_, Error>((done, state.paused.replace(false)))
            });
            match step {
                Err(e) => break Err(e),
                Ok((true, paused)) => {
                    yielded |= paused;
                    break Ok(());
                }
                Ok((false, paused)) => {
                    yielded |= paused;
                    self.collect_boundary();
                }
            }
        };
        if yielded {
            self.arena.mutate(|_, state| state.paused.set(true));
        }
        // a fault returns without unwinding: drop the callee's frames, as `inject_call` does,
        // so the thread is usable for the next call with the program's state intact
        if ran.is_err() {
            self.code.ip = ip;
            self.arena.mutate(|mc, state| {
                let mut thread = state.thread.borrow_mut(mc);
                state.fixtures.get::<crate::fixtures::Trace>().pop_frames(
                    &thread.frames[stop_depth - 1..]
                        .iter()
                        .map(|f| f.chunk.index() as u32)
                        .collect::<Vec<_>>(),
                );
                thread.frames.truncate(stop_depth - 1);
                thread.regs.truncate(regs_len);
                // `with rng` scopes the unwound frames left behind restore here
                state
                    .ctx(mc)
                    .fixture::<crate::fixtures::Rng>()
                    .reconcile(stop_depth - 1);
            });
        }
        Ok((slot, ran))
    }

    /// The script's items as the host sees them: its fns, consts and types, and the same for
    /// every module. Privacy is a rule for scripts, not for the host, so private items are here
    /// too -- a `Type` carries its own `vis` if you care to check.
    pub fn root(&self) -> &Module {
        &self.root
    }

    /// The host types this program was compiled against, for turning a Rust type into its `Ty`.
    pub fn registry(&self) -> &Registry {
        &self.registry
    }

    /// The signature of a script fn or closure `body`, for a function value the host only knows
    /// by its [`BodyId`]. `None` for a body with no fn type of its own.
    pub fn signature(&self, body: BodyId) -> Option<&FnHeader> {
        self.signatures.get(body)?.as_ref().map(|f| &f.header)
    }

    /// Calls a fn by `::` path (`"update"`, `"game::tick"`) once the program has [run](Self::run).
    /// Arguments and `R` are checked against the signature first; trailing defaults may be left
    /// out; a fault leaves the Vm usable.
    pub fn call<R: for<'gc> LinaType<'gc>>(
        &mut self,
        path: &str,
        args: impl Args,
    ) -> Result<R, Error> {
        self.call_then(path, args, |_| ()).map(|(value, ())| value)
    }

    /// [`call`](Self::call), then `then` with the arena still open -- the fn's frame is gone but
    /// nothing has been collected yet, so whatever a native put aside during the call can still
    /// be read. `then` doesn't run when the call faults.
    pub fn call_then<R, T>(
        &mut self,
        path: &str,
        args: impl Args,
        then: impl for<'gc> FnOnce(Ctx<'gc>) -> T,
    ) -> Result<(R, T), Error>
    where
        R: for<'gc> LinaType<'gc>,
    {
        let root = Rc::clone(&self.root);
        let Some(f) = root.function(path) else {
            return Err(miette::miette!("no fn `{path}` is reachable from the host"));
        };
        f.check(
            path,
            &args.tys(&self.registry),
            R::lina_ty(&self.registry).as_ref(),
        )?;
        self.call_function(f, args, then)
    }

    /// [`call_then`](Self::call_then) for a fn already looked up in [`root`](Self::root), without
    /// checking `args` or `R` against its signature: [`Function::check`] once, then call as often
    /// as needed. A fn from another Vm is a logic error.
    pub fn call_function<R, T>(
        &mut self,
        f: &Function,
        args: impl Args,
        then: impl for<'gc> FnOnce(Ctx<'gc>) -> T,
    ) -> Result<(R, T), Error>
    where
        R: for<'gc> LinaType<'gc>,
    {
        shared::units::install(&self.units);
        self.mem_boundary();
        let Vm {
            code,
            chunks,
            signatures,
            c_strs: strs,
            arena,
            sources,
            bc,
            ..
        } = self;
        let result = arena.mutate(|mc, state| {
            let ctx = state.ctx(mc);
            let values = call_args(ctx, strs, f, args);
            let value = inject_call(
                ctx,
                code,
                chunks,
                signatures,
                strs,
                sources,
                bc.as_deref(),
                f.body,
                &values,
                &[],
            )?;
            let value = R::from_value(ctx, value).map_err(|err| Error::msg(RtErr::from(err)))?;
            Ok((value, then(ctx)))
        });
        self.arena.collect_debt();
        result
    }

    /// [`call_function`](Self::call_function) for a function value the script handed over through
    /// [`Ctx::stash`] -- a fn, or a closure, which is called with whatever it captured. Argument
    /// and return types aren't checked: read the shape with [`signature`](Self::signature) first
    /// if the value came from somewhere the host doesn't control.
    pub fn call_value<R: for<'gc> LinaType<'gc>>(
        &mut self,
        f: &Stashed,
        args: impl Args,
    ) -> Result<R, Error> {
        self.call_value_then(f, args, |_| ())
            .map(|(value, ())| value)
    }

    /// [`call_value`](Self::call_value), then `then` with the arena still open, the way
    /// [`call_then`](Self::call_then) follows [`call`](Self::call).
    pub fn call_value_then<R, T>(
        &mut self,
        f: &Stashed,
        args: impl Args,
        then: impl for<'gc> FnOnce(Ctx<'gc>) -> T,
    ) -> Result<(R, T), Error>
    where
        R: for<'gc> LinaType<'gc>,
    {
        shared::units::install(&self.units);
        self.mem_boundary();
        let Vm {
            code,
            chunks,
            c_strs: strs,
            arena,
            sources,
            signatures,
            bc,
            ..
        } = self;
        let result = arena.mutate(|mc, state| {
            let ctx = state.ctx(mc);
            // a handle from a superseded program names a body that means something else now, so
            // it's rejected here rather than left to `fetch`, which panics on one
            if !ctx.holds(f) {
                return Err(miette::miette!(
                    "the host called a function value stashed against a program that is no longer \
                     loaded"
                ));
            }
            let (body, captures) = match ctx.fetch(f) {
                Val::Fn(body) => (body, &[] as &[_]),
                Val::Closure(closure) => {
                    if closure.0.generator.is_some() {
                        return Err(miette::miette!(
                            "the host cannot call a generator closure directly"
                        ));
                    }
                    (
                        closure.0.function,
                        Gc::as_ref(closure.0).captures.as_slice(),
                    )
                }
                other => {
                    return Err(miette::miette!(
                        "the host called `{}`, which isn't a function",
                        ctx.display(other).unwrap_or_else(|_| "?".into())
                    ));
                }
            };
            // a tuple struct's name is a `Val::Fn` too, carrying a header the solver synthesized
            // and no body to enter -- having a signature is what tells a real fn apart
            let Some(signature) = signatures.get(body).and_then(Option::as_ref) else {
                return Err(miette::miette!(
                    "the host called `{}`, which has no function body",
                    ctx.display(ctx.fetch(f)).unwrap_or_else(|_| "?".into())
                ));
            };
            // `enter_call` is what rejects a wrong argument count, for the host and script alike
            let values = call_args(ctx, strs, signature, args);
            let value = inject_call(
                ctx,
                code,
                chunks,
                signatures,
                strs,
                sources,
                bc.as_deref(),
                body,
                &values,
                captures,
            )?;
            let value = R::from_value(ctx, value).map_err(|err| Error::msg(RtErr::from(err)))?;
            Ok((value, then(ctx)))
        });
        self.arena.collect_debt();
        result
    }

    /// Functions marked `#[test]`, in source order.
    pub fn tests(&self) -> &[String] {
        &self.tests
    }

    /// Keep only the checks `keep` accepts. `lina run --affected` drops the
    /// checks whose cached pass is still valid before it runs the rest.
    pub fn retain_tests(&mut self, mut keep: impl FnMut(&str) -> bool) {
        self.tests.retain(|name| keep(name));
    }

    /// First source line of an item, including a desugared check.
    pub fn item_line(&self, name: &str) -> Option<usize> {
        let (_, loc) = self.chunks[*self.items.get(name)?]
            .locs
            .iter()
            .find(|(_, loc)| !loc.is_synthetic())?;
        let source = self.sources.get(&loc.file_id)?;
        Some(byte_offset_to_line_col(source.inner(), loc.span().start()).0)
    }

    /// Every top-level callable name (the `items` keys), sorted. Hosts that
    /// dispatch on naming conventions — `live*` draw functions, `main` — use
    /// this instead of re-parsing the source.
    pub fn item_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.items.keys().cloned().collect();
        names.sort();
        names
    }

    /// [`Vm::call_fn_result`], but captures the result as a name-labeled
    /// [`Inspect`] tree — for hosts that render a function's return value
    /// (e.g. an `img::Draw` scene) rather than compare it in a test. A
    /// runtime fault rewinds the thread to the entry frame (see
    /// [`Vm::call_fn_read`]).
    pub fn call_fn_inspect(&mut self, name: &str) -> Result<Inspect, Error> {
        Ok(self.call_fn_read(name, |_| ())?.0)
    }

    /// Call a compiled body by [`BodyId`] with [`Inspect`] arguments and return
    /// its result as an [`Inspect`] tree. Keeps the VM reusable after faults.
    pub fn call_body_inspect(&mut self, body: BodyId, args: &[Inspect]) -> Result<Inspect, Error> {
        shared::units::install(&self.units);
        self.mem_boundary();
        let Vm {
            code,
            chunks,
            signatures,
            c_strs: strs,
            arena,
            sources,
            bc,
            ..
        } = self;
        let out = arena.mutate(|mc, state| {
            let ctx = state.ctx(mc);
            let mut values = Vec::with_capacity(args.len());
            for arg in args {
                values.push(
                    crate::machine::inspect_to_val(ctx, arg).map_err(|e| miette::miette!("{e}"))?,
                );
            }
            let val = inject_call(
                ctx,
                code,
                chunks,
                signatures,
                strs,
                sources,
                bc.as_deref(),
                body,
                &values,
                &[],
            )?;
            Ok(ctx.inspect(val))
        });
        self.arena.collect_debt();
        out
    }

    /// [`Vm::call_fn_inspect`], plus `read` applied to the raw [`Val`] while
    /// it's still inside the arena — for value kinds `Inspect` flattens (a
    /// `DataFrame` reads as `Inspect::Other`; a host typesetting it needs the
    /// cells, e.g. [`table_data`]). A faulting call rewinds the thread to the
    /// entry frame first, so the next injected call doesn't read stale
    /// registers — the same reset `run_tests` performs after its last case.
    pub fn call_fn_read<T>(
        &mut self,
        name: &str,
        read: impl FnOnce(&Val<'_>) -> T,
    ) -> Result<(Inspect, T), Error> {
        shared::units::install(&self.units);
        self.mem_boundary();
        let Some(body_id) = self.items.get(name).copied() else {
            return Err(miette::miette!("no fn {name}"));
        };

        // Live calls run back-to-back: `call_batched` returns into a scratch slot, so no call
        // reads the previous call's return value as its first global.
        let (slot, ran) = self.call_batched(body_id)?;
        let field_names = &self.field_names;
        let variant_ordinals = &self.variant_ordinals;
        let out = self.arena.mutate(|mc, state| {
            let val = {
                let mut thread = state.thread.borrow_mut(mc);
                slot.take(&mut thread)
            };
            ran?;
            let val = val.unwrap_or(Val::Null);
            let struct_names = state.struct_names.borrow();
            let mut seen = std::collections::HashSet::new();
            let extra = read(&val);
            Ok((
                val.inspect(&struct_names, field_names, variant_ordinals, &mut seen),
                extra,
            ))
        });
        if out.is_err() {
            self.reset_to_entry();
        }
        out
    }

    /// Runs every `#[test]` function and every `#[tests]` expression (each
    /// `check` line) to completion, not through `debug_step`. A panic or
    /// other runtime fault is a failure, a `false` bool is a failure, and
    /// `true` or unit is a pass.
    ///
    /// The checks see the program's top level, as the page's check runner
    /// does: it runs once first (unless [`Vm::run`] already ran it), and
    /// then the checks run in source order on that one world. A check that
    /// faults is unwound by the call itself, so the globals stay for the
    /// next one. The thread resets to the entry frame after the last check,
    /// so a debug session starts at program entry.
    /// Runs only auto-generated `ensures <fn>: ...` property-test checks (skipping
    /// top-level user execution) under a per-check op budget, returning any failing
    /// counterexample reports with full spans, backtraces, and `spec_ref`.
    // r[impl lina.contract.ensures]
    pub fn run_ensures_checks(&mut self, op_budget: u64) -> Vec<(String, Error)> {
        let names: Vec<String> = self
            .tests
            .iter()
            .filter(|n| n.starts_with("ensures "))
            .cloned()
            .collect();
        let mut failures = Vec::new();
        for name in names {
            self.set_op_budget(op_budget);
            if let Err(err) = self.call_fn_result(&name) {
                failures.push((name, err));
                self.reset_to_entry();
            }
        }
        failures
    }

    pub fn run_tests(&mut self) -> Vec<TestResult> {
        // r[impl check.world]
        let names = self.tests.clone();
        if !self.top_level_ran
            && let Err(e) = self.run()
        {
            let why = format!("not run: the top level failed: {e}");
            self.reset_to_entry();
            return names
                .into_iter()
                .map(|name| TestResult {
                    not_reached: false,
                    name,
                    error: Some(why.clone()),
                    operands: Vec::new(),
                    ops: 0,
                })
                .collect();
        }
        // a top-level `assert!` may have recorded its operands before the
        // run faulted — drop them so they can't ride onto the first check
        let _ = self.fixture::<crate::fixtures::Witnesses>().take();
        // a block check that failed during the top level is its own
        // entry's to report, not the first check's (r[impl check.block])
        let _ = self.fixture::<crate::fixtures::BlockChecks>().take_fresh();
        let mut results = Vec::with_capacity(names.len());
        for name in names {
            // the check's own spend, armed `u64::MAX` or not: the diff
            // across its call (r[impl check.ops])
            let before = self.ops_left();
            let ran = self.call_fn_result(&name);
            if self.fixture::<crate::DispatchLimits>().exit.get().is_some() {
                return results;
            }
            let ops = before.saturating_sub(self.ops_left());
            // the desugared assert records its operands just before the
            // panic unwinds; take whatever this call left, pass or fail
            let operands = self
                .fixture::<crate::fixtures::Witnesses>()
                .take()
                .map(|w| w.operands)
                .unwrap_or_default();
            // a `check` inside a block this call ran failed: the call fails
            // with it, under the test's own name (r[impl check.block])
            let block_miss = self.fixture::<crate::fixtures::BlockChecks>().take_fresh();
            // a block check's entry whose check never ran (r[impl check.block.unreached])
            let not_reached = self
                .fixture::<crate::fixtures::BlockChecks>()
                .take_unreached();
            let error = match ran {
                Err(e) => Some(format!("{e}")),
                Ok(Captured::Bool(false)) => Some("assertion failed".into()),
                // `true` for a check case, unit for a `#[test]` fn (which asserts or panics)
                Ok(Captured::Bool(true) | Captured::Null) => {
                    block_miss.map(|m| format!("panic: {m}"))
                }
                // anything else is a broken check, not a pass
                Ok(other) => Some(format!("check produced {other:?}, expected a bool")),
            };
            results.push(TestResult {
                name,
                error,
                operands,
                ops,
                not_reached,
            });
        }
        // a block check whose entry ran before any test reached it may have
        // been reached by a later one: ask again once every test ran
        // (r[impl check.block.unreached])
        for r in results.iter_mut().filter(|r| r.not_reached) {
            let _ = self
                .fixture::<crate::fixtures::BlockChecks>()
                .take_unreached();
            let ran = self.call_fn_result(&r.name);
            if self
                .fixture::<crate::fixtures::BlockChecks>()
                .take_unreached()
            {
                continue;
            }
            r.not_reached = false;
            r.error = match ran {
                Err(e) => Some(format!("{e}")),
                Ok(Captured::Bool(true)) => None,
                Ok(other) => Some(format!("check produced {other:?}, expected a bool")),
            };
        }
        self.reset_to_entry();
        results
    }

    /// Finds the first live register (outermost frame first, then in register order) holding a
    /// struct instance whose type implements `method_name`, calls that method with no arguments
    /// beyond the implicit receiver, and returns the result -- or `None` if no such instance
    /// exists, the call errors, or it needs more than a receiver.
    ///
    /// Meant for a debugger asking a live value to render itself via a user-defined pact (e.g.
    /// `impl Typeset for Node { fn typeset(self) -> str { .. } }`), without that call needing to
    /// be written into the script's own source. Unlike [`Vm::call_fn`] (which reuses register 0
    /// of the frame it's invoked from -- fine between full runs, not fine mid-debug-session),
    /// the injected call's return value lands in a register appended past everything currently
    /// live, so this can't corrupt a real, still-paused program's state.
    pub fn call_method_on_first_instance(&mut self, method_name: &str) -> Option<Captured> {
        shared::units::install(&self.units);
        let Vm {
            code,
            chunks,
            c_strs: strs,
            signatures,
            arena,
            sources,
            methods,
            bc,
            ..
        } = self;
        arena.mutate(|mc, state| {
            let ctx = state.ctx(mc);
            let mut thread = state.thread.borrow_mut(mc);

            let mut target = None;
            'search: for frame in thread.frames.iter() {
                let window_len = chunks[frame.chunk].regs as usize;
                for reg in &thread.regs[frame.base..frame.base + window_len] {
                    if let Some(struct_id) = instance_struct_id(*reg) {
                        if let Some(&body) = methods.get(struct_id).and_then(|m| m.get(method_name))
                        {
                            target = Some((body, *reg));
                            break 'search;
                        }
                    }
                }
            }
            let (body, receiver) = target?;

            // a fresh register past everything currently live, so the injected call's return
            // value can't land on top of (and corrupt) anything the paused program still needs.
            let return_slot = thread.regs.len();
            thread.regs.push(Val::Null);
            let caller_base = thread.frames.last().unwrap().base;
            let dst = Reg::from((return_slot - caller_base) as u32);

            let stop_depth = thread.frames.len() + 1;
            enter_call(&mut thread, code, chunks, body, dst, &[receiver], &[]).ok()?;
            run_dispatch(
                ctx,
                code,
                chunks,
                signatures,
                strs,
                sources,
                &mut thread,
                bc.as_deref(),
                usize::MAX,
                stop_depth,
            )
            .ok()?;

            let result = thread.regs[return_slot].capture();
            thread.regs.truncate(return_slot);
            Some(result)
        })
    }

    /// Like [`Vm::call_method_on_first_instance`], but captures the result as a name-labeled
    /// [`Inspect`] tree instead of [`Captured`] -- for a caller (a scene renderer, say) that has
    /// to know *which* struct or enum variant a returned value is, not just its shape.
    /// `Captured::Instance` is positional and name-free by design (it's for test equality,
    /// independent of what a struct happens to be called); this is the counterpart for when the
    /// name is exactly the thing you need, e.g. dispatching on an `img::Image` variant.
    pub fn call_method_on_first_instance_inspect(&mut self, method_name: &str) -> Option<Inspect> {
        shared::units::install(&self.units);
        let Vm {
            code,
            chunks,
            c_strs: strs,
            signatures,
            arena,
            sources,
            methods,
            field_names,
            variant_ordinals,
            bc,
            ..
        } = self;
        arena.mutate(|mc, state| {
            let ctx = state.ctx(mc);
            let mut thread = state.thread.borrow_mut(mc);

            let mut target = None;
            'search: for frame in thread.frames.iter() {
                let window_len = chunks[frame.chunk].regs as usize;
                for reg in &thread.regs[frame.base..frame.base + window_len] {
                    if let Some(struct_id) = instance_struct_id(*reg) {
                        if let Some(&body) = methods.get(struct_id).and_then(|m| m.get(method_name))
                        {
                            target = Some((body, *reg));
                            break 'search;
                        }
                    }
                }
            }
            let (body, receiver) = target?;

            let return_slot = thread.regs.len();
            thread.regs.push(Val::Null);
            let caller_base = thread.frames.last().unwrap().base;
            let dst = Reg::from((return_slot - caller_base) as u32);

            let stop_depth = thread.frames.len() + 1;
            enter_call(&mut thread, code, chunks, body, dst, &[receiver], &[]).ok()?;
            run_dispatch(
                ctx,
                code,
                chunks,
                signatures,
                strs,
                sources,
                &mut thread,
                bc.as_deref(),
                usize::MAX,
                stop_depth,
            )
            .ok()?;

            let struct_names = state.struct_names.borrow();
            let mut seen = std::collections::HashSet::new();
            let result = thread.regs[return_slot].inspect(
                &struct_names,
                field_names,
                variant_ordinals,
                &mut seen,
            );
            thread.regs.truncate(return_slot);
            Some(result)
        })
    }

    /// Resolves `name` as a top-level local and renders it for a hover/inspect popup: if its
    /// type has a zero-arg method named `draw_method` (the `img::Draw` pact, in practice), calls
    /// it and returns the resulting `Image` tree as an [`Inspect`] -- same mechanism as
    /// [`Vm::call_method_on_first_instance_inspect`], except the receiver is *this specific*
    /// value instead of a first-match search. Otherwise falls back to the value's own to-string
    /// form (the same text `print` would show), so hovering *any* identifier shows something
    /// instead of nothing. Returns `None` only when `name` isn't a live top-level local at all.
    pub fn resolve_for_scene(&mut self, name: &str, draw_method: &str) -> Option<SceneResult> {
        self.resolve_scene(name, draw_method, true)
    }

    /// [`Vm::resolve_for_scene`] for a caller that wants the drawing and
    /// nothing else: `None` when the value's type has no `draw_method`, or
    /// the call faults. It does not write the value's text. That text is the
    /// whole value, and for a list of 65,536 pixels a caller that only asked
    /// "does it draw itself?" paid for 600 KB of it and threw it away.
    pub fn resolve_draw(&mut self, name: &str, draw_method: &str) -> Option<Inspect> {
        match self.resolve_scene(name, draw_method, false) {
            Some(SceneResult::Drawn(v)) => Some(v),
            _ => None,
        }
    }

    fn resolve_scene(
        &mut self,
        name: &str,
        draw_method: &str,
        fallback: bool,
    ) -> Option<SceneResult> {
        shared::units::install(&self.units);
        let Vm {
            code,
            chunks,
            c_strs: strs,
            signatures,
            arena,
            sources,
            methods,
            field_names,
            variant_ordinals,
            bc,
            ..
        } = self;
        arena.mutate(|mc, state| {
            let ctx = state.ctx(mc);
            // Receiver and method look up under a short thread borrow —
            // `inject_call` re-borrows it to dispatch.
            let (receiver, body) = {
                let thread = state.thread.borrow_mut(mc);
                let receiver = top_level_receiver(&thread, chunks, name)?;
                let body = instance_struct_id(receiver)
                    .and_then(|sid| methods.get(sid).and_then(|m| m.get(draw_method)).copied());
                (receiver, body)
            };
            if let Some(body) = body {
                // `draw(self)` takes the receiver only — a fatter signature
                // can't be injected (same `enter_call` arity refusal as
                // before, just checked ahead of the call).
                if chunks[body].args as usize != 1 {
                    return None;
                }
                match inject_call(
                    ctx,
                    code,
                    chunks,
                    signatures,
                    strs,
                    sources,
                    bc.as_deref(),
                    body,
                    &[receiver],
                    &[],
                ) {
                    Ok(result) => {
                        let struct_names = state.struct_names.borrow();
                        let mut seen = std::collections::HashSet::new();
                        return Some(SceneResult::Drawn(result.inspect(
                            &struct_names,
                            field_names,
                            variant_ordinals,
                            &mut seen,
                        )));
                    }
                    Err(_) => {}
                }
            }
            if !fallback {
                return None;
            }
            ctx.to_string(receiver).ok().map(SceneResult::Fallback)
        })
    }

    /// [`Vm::resolve_for_scene`] on a value the script handed the host through
    /// [`Ctx::stash`] — the operand of a failed check, rooted in the
    /// [`Witnesses`](crate::fixtures::Witnesses) record — rather than a named
    /// top-level local. `None` when the handle isn't live in this program, the
    /// value isn't an instance, its type has no one-argument `draw_method`,
    /// or the call faults. Draws an operand the way a hover draws a `let`.
    pub fn call_method_on_stashed(
        &mut self,
        stashed: &Stashed,
        draw_method: &str,
    ) -> Option<SceneResult> {
        shared::units::install(&self.units);
        let Vm {
            code,
            chunks,
            signatures,
            c_strs: strs,
            arena,
            sources,
            methods,
            field_names,
            variant_ordinals,
            bc,
            ..
        } = self;
        arena.mutate(|mc, state| {
            let ctx = state.ctx(mc);
            // a handle from a superseded program names nothing here — treat
            // it as "no draw" rather than `fetch`'s panic
            if !ctx.holds(stashed) {
                return None;
            }
            let receiver = ctx.fetch(stashed);
            let body = instance_struct_id(receiver)
                .and_then(|sid| methods.get(sid).and_then(|m| m.get(draw_method)).copied());
            if let Some(body) = body {
                // `draw(self)` takes the receiver only — a fatter signature
                // can't be injected (same `enter_call` arity refusal as
                // `resolve_for_scene`, just checked ahead of the call)
                if chunks[body].args as usize != 1 {
                    return None;
                }
                if let Ok(result) = inject_call(
                    ctx,
                    code,
                    chunks,
                    signatures,
                    strs,
                    sources,
                    bc.as_deref(),
                    body,
                    &[receiver],
                    &[],
                ) {
                    let struct_names = state.struct_names.borrow();
                    let mut seen = std::collections::HashSet::new();
                    return Some(SceneResult::Drawn(result.inspect(
                        &struct_names,
                        field_names,
                        variant_ordinals,
                        &mut seen,
                    )));
                }
            }
            ctx.to_string(receiver).ok().map(SceneResult::Fallback)
        })
    }

    /// [`Vm::resolve_for_scene`] over the elements of a top-level array
    /// binding: `(index, scene)` for each element that is an instance whose
    /// type has a one-argument `draw_method`, called and inspected in turn —
    /// how a host paints a `[Card]` as a row of faces rather than a row of
    /// records. `None` when `name` isn't a live local or holds no array;
    /// empty when no element draws. An element whose call faults is left
    /// out, the frames it opened unwound like any probe's.
    pub fn resolve_elems_for_scene(
        &mut self,
        name: &str,
        draw_method: &str,
    ) -> Option<Vec<(usize, Inspect)>> {
        shared::units::install(&self.units);
        let Vm {
            code,
            chunks,
            c_strs: strs,
            signatures,
            arena,
            sources,
            methods,
            field_names,
            variant_ordinals,
            bc,
            ..
        } = self;
        arena.mutate(|mc, state| {
            let ctx = state.ctx(mc);
            let elems: Vec<(usize, Val<'_>, BodyId)> = {
                let thread = state.thread.borrow_mut(mc);
                let recv = top_level_receiver(&thread, chunks, name)?;
                // any sequence shape — a list of instances may sit behind a
                // demoted typed-array store
                let n = recv.seq_len()?;
                (0..n)
                    .filter_map(|i| {
                        let v = recv.seq_get(i)?;
                        let sid = instance_struct_id(v)?;
                        let body = *methods.get(sid)?.get(draw_method)?;
                        (chunks[body].args as usize == 1).then_some((i, v, body))
                    })
                    .collect()
            };
            let mut out = Vec::with_capacity(elems.len());
            for (i, v, body) in elems {
                let Ok(result) = inject_call(
                    ctx,
                    code,
                    chunks,
                    signatures,
                    strs,
                    sources,
                    bc.as_deref(),
                    body,
                    &[v],
                    &[],
                ) else {
                    continue;
                };
                let struct_names = state.struct_names.borrow();
                let mut seen = std::collections::HashSet::new();
                out.push((
                    i,
                    result.inspect(&struct_names, field_names, variant_ordinals, &mut seen),
                ));
            }
            Some(out)
        })
    }

    /// Resolves `name` as a top-level local and calls `methods` on it in turn -- each a
    /// zero-arg method looked up on the value the previous call returned -- and inspects
    /// the last result. `resolve_chain(x, ["inv", "glyph"])` is the other end's glyph. `None`
    /// when `name` isn't a live local, a step's receiver isn't an instance, a method is
    /// missing or takes arguments, or a call faults.
    pub fn resolve_chain(&mut self, name: &str, methods: &[&str]) -> Option<Inspect> {
        shared::units::install(&self.units);
        let Vm {
            code,
            chunks,
            c_strs: strs,
            signatures,
            arena,
            sources,
            methods: tables,
            field_names,
            variant_ordinals,
            bc,
            ..
        } = self;
        arena.mutate(|mc, state| {
            let ctx = state.ctx(mc);
            let mut value = {
                let thread = state.thread.borrow_mut(mc);
                top_level_receiver(&thread, chunks, name)?
            };
            for method in methods {
                let sid = instance_struct_id(value)?;
                let body = *tables.get(sid)?.get(*method)?;
                if chunks[body].args as usize != 1 {
                    return None;
                }
                value = inject_call(
                    ctx,
                    code,
                    chunks,
                    signatures,
                    strs,
                    sources,
                    bc.as_deref(),
                    body,
                    &[value],
                    &[],
                )
                .ok()?;
            }
            let struct_names = state.struct_names.borrow();
            let mut seen = std::collections::HashSet::new();
            Some(value.inspect(&struct_names, field_names, variant_ordinals, &mut seen))
        })
    }

    /// [`Vm::resolve_for_scene`]'s sibling for methods that take one argument beyond `self`:
    /// resolves `name` as a top-level local, looks up `method` on the instance it holds, builds
    /// the argument host-side from `fields` (a named-field bag — see [`ArgVal`]), calls, and
    /// returns the result as an [`Inspect`]. For a livelit `respond(self, ev)` the host
    /// synthesizes `ev` — the method's declared parameter type drives the shape: an adt becomes
    /// an `Instance` whose declared fields fill by name (absent names land as `Null`), anything
    /// else becomes a `{…}` dict of the given entries. `None` when `name` isn't a live
    /// instance-typed local, has no `method`, or `method` doesn't take exactly one parameter.
    /// Faults unwind like any other [`inject_call`] — no injected frame is left behind.
    pub fn resolve_for_call(
        &mut self,
        name: &str,
        method: &str,
        fields: &[(&str, ArgVal)],
    ) -> Option<Inspect> {
        shared::units::install(&self.units);
        let Vm {
            code,
            chunks,
            c_strs: strs,
            signatures,
            arena,
            sources,
            methods,
            field_names,
            variant_ordinals,
            bc,
            ..
        } = self;
        arena.mutate(|mc, state| {
            let ctx = state.ctx(mc);
            // Receiver, method, and header look up under a short thread
            // borrow — `inject_call` re-borrows it to dispatch.
            let (receiver, body, arg) = {
                let thread = state.thread.borrow_mut(mc);
                let receiver = top_level_receiver(&thread, chunks, name)?;
                let sid = instance_struct_id(receiver)?;
                let body = *methods.get(sid)?.get(method)?;
                // `self` *is* `parameters[0]` on a method header (the
                // receiver fills its slot), so `respond(self, ev)` reads
                // as `[self, ev]`.
                let header = &signatures[body].as_ref()?.header;
                if !header.is_method || header.parameters.len() != 2 {
                    return None;
                }
                let arg = arg_val(ctx, field_names, &header.parameters[1].ty, fields);
                (receiver, body, arg)
            };
            let result = inject_call(
                ctx,
                code,
                chunks,
                signatures,
                strs,
                sources,
                bc.as_deref(),
                body,
                &[receiver, arg],
                &[],
            )
            .ok()?;
            let struct_names = state.struct_names.borrow();
            // Literal-bound inspect: a shared acyclic subgraph (e.g. a
            // deck's four `Suit` objects) expands per alias — `repr`
            // can't spell aliasing — while a real cycle still marks
            // `Cycle` for the printer to refuse.
            Some(result.inspect_literal(&struct_names, field_names, variant_ordinals, 100_000))
        })
    }

    /// Executes exactly one bytecode op and reports whether the program has finished. Meant for
    /// single-step debuggers: reuses the same fuel mechanism `run` uses to yield control, just
    /// with a budget of one op instead of [`FUEL`].
    pub fn debug_step(&mut self) -> Result<bool, Error> {
        shared::units::install(&self.units);
        self.mem_boundary();
        let Vm {
            code,
            chunks,
            c_strs: strs,
            signatures,
            arena,
            sources,
            bc,
            ..
        } = self;
        // A step is a fresh entry — clear `paused` or a prior yield would
        // stop this step before it executes anything.
        arena.mutate(|_, state| state.paused.set(false));
        let done = arena.mutate(|mc, state| {
            let ctx = state.ctx(mc);
            let mut thread = state.thread.borrow_mut(mc);
            // When stepping an entry-body `OpCode::BulkEval` that inlined direct
            // user helper calls, redirect to its cold scalar loop so live frame
            // inspection observes real callee frames and scoped locals while
            // ordinary `Vm::run()` stays on the O(1) `BulkEval` fast path.
            if let Some(top) = thread.frames.last_mut() {
                let chunk = &chunks[top.chunk];
                if !chunk.step_fallbacks.is_empty() {
                    let rel =
                        u32::try_from(code.ip.saturating_sub(chunk.offset)).unwrap_or(u32::MAX);
                    if let Ok(idx) = chunk
                        .step_fallbacks
                        .binary_search_by_key(&rel, |&(from, _)| from)
                    {
                        let target = chunk.offset + chunk.step_fallbacks[idx].1 as usize;
                        code.ip = target;
                        top.ip = target;
                    }
                }
            }
            let done = run_dispatch(
                ctx,
                code,
                chunks,
                signatures,
                strs,
                sources,
                &mut thread,
                bc.as_deref(),
                1,
                1,
            )?;
            // `run_dispatch` only writes `code.ip` back into the top frame when a return crosses
            // `stop_depth` (see its Flow::Return arm) -- for every other stopping point (which is
            // all of them, at fuel budget 1) the top frame's own `ip` is stale until we sync it
            // here, same as `Vm::run` relies on for `resolve_name` between calls.
            if let Some(top) = thread.frames.last_mut() {
                top.ip = code.ip;
            }
            Ok(done)
        });
        // `run` pays the arena's allocation debt between FUEL batches; a stepped session (a game
        // stepping frames, a debugger stepping ops) never crosses that boundary, so without a
        // collection here its heap only ever grows. Cheap when nothing is owed: `collect_debt`
        // returns after a metrics check while the allocation debt is still unpaid.
        arena.collect_debt();
        done
    }

    /// [`Vm::debug_step`], plus the source-level diff of what that one op did. Diffs two
    /// [`Vm::frames`] snapshots by frame `base` (stable per live call) rather than hooking the
    /// interpreter itself -- stays correct for free as the instruction set grows, at the cost of
    /// an extra `frames()` pass per step. That's a fine trade for a debugger, not the VM itself.
    pub fn debug_step_events(&mut self) -> Result<(bool, Vec<DebugEvent>), Error> {
        let before = self.frames();
        let done = self.debug_step()?;
        let after = self.frames();
        Ok((done, diff_frames(&before, &after)))
    }

    /// The innermost frame's `(chunk, ip, source location)`, with no register/local capture --
    /// unlike [`Vm::frames`], safe to call once per op. Meant for a debugger's hot inner loop
    /// (e.g. "run until the source line changes"), where capturing every register on every op
    /// would be wasted work at best and, if a live value cycles through `Gc` handles (a
    /// doubly-linked list, say), expensive at every single step -- each capture re-walks the
    /// cycle up to `MAX_CAPTURE_DEPTH` deep.
    pub fn current_position(&mut self) -> Option<(BodyId, usize, shared::Location)> {
        let chunks = &self.chunks;
        self.arena.mutate(|_mc, state| {
            let t = state.thread.borrow();
            let f = t.frames.last()?;
            let chunk = &chunks[f.chunk];
            let rel = u32::try_from(f.ip.saturating_sub(chunk.offset)).unwrap_or(0);
            Some((f.chunk, f.ip, chunk.loc_at(rel)))
        })
    }

    /// Live GC objects in the arena — the leak gauge for stepped sessions, whose heap must stay
    /// bounded across a run, and for hosts charting allocation over time.
    pub fn gc_count(&self) -> usize {
        self.arena.metrics().total_gc_count()
    }

    /// Snapshots every live call frame (oldest/entry frame first, matching `ThreadState.frames`)
    /// for a debugger to render. Not on any hot path -- allocates freely, and its per-register
    /// `Captured` values pay the same cycle-guarded recursion cost `Vm::current_position` avoids.
    pub fn frames(&mut self) -> Vec<FrameView> {
        let chunks = &self.chunks;
        let chunk_names = &self.chunk_names;
        let field_names = &self.field_names;
        let variant_ordinals = &self.variant_ordinals;
        self.arena.mutate(|mc, state| {
            let ctx = state.ctx(mc);
            let struct_names = state.struct_names.borrow();
            let t = state.thread.borrow();

            // the entry frame's named locals = the program's globals (top-level `let`s; a
            // loop's or block's locals are in `Chunk::scoped`, out of every view, except
            // that a debug compile keeps them here) -- visible from every body, so deeper
            // frames surface them too, sourced from `t.regs[0..]` rather than the frame's
            // own window.
            let entry_locals: Vec<(String, Val<'_>)> = t
                .frames
                .first()
                .map(|f| {
                    let chunk = &chunks[f.chunk];
                    frame_locals(ctx, chunk, &t.regs[f.base..f.base + chunk.regs as usize])
                })
                .unwrap_or_default();

            t.frames
                .iter()
                .map(|f| {
                    let chunk = &chunks[f.chunk];
                    let rel = u32::try_from(f.ip.saturating_sub(chunk.offset)).unwrap_or(0);
                    let window = &t.regs[f.base..f.base + chunk.regs as usize];
                    let registers: Vec<Captured> =
                        window.iter().copied().map(Val::capture).collect();

                    // named locals in register order, which reads as "declaration order"
                    // for the common case, since the compiler allocates locals' registers
                    // as it walks the source; a dissolved struct local comes back rebuilt
                    // from its shadow registers
                    let locals: Vec<(String, Val<'_>)> = frame_locals(ctx, chunk, window);
                    // one `seen` set shared across every local in this frame (not reset between
                    // them) -- so two locals that alias into the same structure (a doubly-linked
                    // list's `a`/`b`/`c`, say) only get it expanded once between them, not once
                    // per alias. See `Inspect::Cycle`.
                    let mut seen = std::collections::HashSet::new();
                    let mut locals_inspect: Vec<(String, Inspect)> = locals
                        .iter()
                        .map(|(name, v)| {
                            let v = *v;
                            let mut i =
                                v.inspect(&struct_names, field_names, variant_ordinals, &mut seen);
                            if matches!(i, Inspect::Cycle) {
                                // `v` only reads as a cycle because another
                                // local already expanded this shared object —
                                // not because it cycles through itself. Give
                                // the alias its own pass so the name still
                                // resolves to real content (e.g. `let w =
                                // world` in game-kit's loop).
                                let mut fresh = std::collections::HashSet::new();
                                i = v.inspect(
                                    &struct_names,
                                    field_names,
                                    variant_ordinals,
                                    &mut fresh,
                                );
                            }
                            (name.clone(), i)
                        })
                        .collect();
                    let mut locals: Vec<(String, Captured)> = locals
                        .into_iter()
                        .map(|(name, v)| (name, v.capture()))
                        .collect();

                    // a deeper frame's globals: entry-frame locals it doesn't shadow itself,
                    // read out of `t.regs[0..]` where the entry frame lives.
                    if f.base != 0 {
                        for (name, val) in &entry_locals {
                            if locals.iter().any(|(n, _)| n == name) {
                                continue;
                            }
                            let val = *val;
                            locals.push((name.clone(), val.capture()));
                            locals_inspect.push((
                                name.clone(),
                                val.inspect(
                                    &struct_names,
                                    field_names,
                                    variant_ordinals,
                                    &mut seen,
                                ),
                            ));
                        }
                    }

                    FrameView {
                        base: f.base,
                        chunk: f.chunk,
                        function_name: chunk_names.get(&f.chunk).cloned(),
                        ip: f.ip,
                        loc: chunk.loc_at(rel),
                        registers,
                        locals,
                        locals_inspect,
                    }
                })
                .collect()
        })
    }

    // r[impl lina.array.resident]
    /// Read a live column without expanding it into an Inspect tree.
    /// The caller must copy anything that outlives this arena borrow.
    pub fn read_column<T>(&self, name: &str, read: impl FnOnce(Val<'_>) -> T) -> Option<T> {
        self.arena.mutate(|mc, state| {
            let ctx = state.ctx(mc);
            let t = state.thread.borrow();
            for f in t.frames.iter().rev() {
                let chunk = &self.chunks[f.chunk];
                let window = &t.regs[f.base..f.base + chunk.regs as usize];
                if let Some(v) = frame_local(ctx, chunk, window, name) {
                    return v.is_seq().then(|| read(v));
                }
            }
            None
        })
    }

    /// One live local by name — the innermost frame's own locals, then the
    /// entry frame's globals, matching [`frames()`]'s `locals_inspect`
    /// resolution — inspected with a fresh `seen` so an aliased local
    /// always resolves to real content instead of [`Inspect::Cycle`].
    /// The cheap single-name version for callers that read one path per
    /// step and shouldn't pay to inspect every local of every frame.
    pub fn local_inspect(&mut self, name: &str) -> Option<Inspect> {
        let chunks = &self.chunks;
        let field_names = &self.field_names;
        let variant_ordinals = &self.variant_ordinals;
        self.arena.mutate(|mc, state| {
            let ctx = state.ctx(mc);
            let struct_names = state.struct_names.borrow();
            let t = state.thread.borrow();
            for f in t.frames.iter().rev() {
                let chunk = &chunks[f.chunk];
                if let Some(v) = frame_local(
                    ctx,
                    chunk,
                    &t.regs[f.base..f.base + chunk.regs as usize],
                    name,
                ) {
                    let mut seen = std::collections::HashSet::new();
                    return Some(v.inspect(
                        &struct_names,
                        field_names,
                        variant_ordinals,
                        &mut seen,
                    ));
                }
            }
            None
        })
    }

    /// [`Vm::local_inspect`] in literal form (see [`Val::inspect_literal`]): a shared
    /// acyclic subgraph expands per alias instead of marking [`Inspect::Cycle`], so a host
    /// that spells the value back as source (a livelit write-back) gets every field. A true
    /// cycle still marks `Cycle`. `budget` caps the nodes walked.
    pub fn local_inspect_literal(&mut self, name: &str, budget: usize) -> Option<Inspect> {
        let chunks = &self.chunks;
        let field_names = &self.field_names;
        let variant_ordinals = &self.variant_ordinals;
        self.arena.mutate(|mc, state| {
            let ctx = state.ctx(mc);
            let struct_names = state.struct_names.borrow();
            let t = state.thread.borrow();
            for f in t.frames.iter().rev() {
                let chunk = &chunks[f.chunk];
                if let Some(v) = frame_local(
                    ctx,
                    chunk,
                    &t.regs[f.base..f.base + chunk.regs as usize],
                    name,
                ) {
                    return Some(v.inspect_literal(
                        &struct_names,
                        field_names,
                        variant_ordinals,
                        budget,
                    ));
                }
            }
            None
        })
    }

    /// Source-level name of a chunk, when it's a named top-level item -- `None` for closures
    /// and other synthetic chunks.
    pub fn chunk_name(&self, chunk: BodyId) -> Option<&str> {
        self.chunk_names.get(&chunk).map(String::as_str)
    }

    /// Struct/variant names indexed by `struct_id`, for labeling instances in a debugger UI --
    /// same table [`Ctx::display`] uses.
    pub fn struct_names(&mut self) -> Vec<String> {
        self.arena
            .mutate(|_mc, state| state.struct_names.borrow().clone())
    }

    /// Field names indexed by `struct_id` then field slot — the second table
    /// [`Val::inspect`] needs to label instance fields.
    pub fn field_names(&self) -> Vec<Vec<String>> {
        self.field_names.clone()
    }

    /// Raw source text for a file, for a debugger to highlight the active span against.
    pub fn source_text(&self, file_id: shared::FileId) -> Option<Arc<str>> {
        self.sources.get(&file_id).map(|s| s.inner().clone())
    }

    pub fn execute<F>(source: &str, install_lib: F) -> std::result::Result<Self, ExecuteError>
    where
        F: for<'gc> FnOnce(&mut crate::api::Api<'_, 'gc>),
    {
        Self::execute_files(&[("<execute>", source)], install_lib)
    }

    /// Multi-file variant of [`Self::execute`]. Each `(name, source)` pair becomes its
    /// own compilation unit; `name` is the module stem (e.g. `("foo", "module @; ...")`
    /// is referenced from another file as `foo::...`). One of the files should be named
    /// `main`, which holds the entry statements.
    pub fn execute_files<F>(
        files: &[(&str, &str)],
        install_lib: F,
    ) -> std::result::Result<Self, ExecuteError>
    where
        F: for<'gc> FnOnce(&mut crate::api::Api<'_, 'gc>),
    {
        let mut vm = Self::compile_files(files, install_lib)?;
        vm.run()?;
        Ok(vm)
    }

    pub fn compile<F>(source: &str, install_lib: F) -> std::result::Result<Self, ExecuteError>
    where
        F: for<'gc> FnOnce(&mut crate::api::Api<'_, 'gc>),
    {
        Self::compile_files(&[("<compile>", source)], install_lib)
    }

    /// Multi-file variant of [`Self::compile`].
    pub fn compile_files<F>(
        files: &[(&str, &str)],
        install_lib: F,
    ) -> std::result::Result<Self, ExecuteError>
    where
        F: for<'gc> FnOnce(&mut crate::api::Api<'_, 'gc>),
    {
        Self::compile_files_gated(files, install_lib, None)
    }

    /// `compile_files` with an effect gate: each file's inferred top-level
    /// `Fx` must fit `allowed` or the program refuses to build — the file
    /// never reaches codegen, let alone a frame. `None` skips the check
    /// (the host trusted the sources already).
    ///
    /// This is the load-time half of safely running peer code: `Fx` is a
    /// property of the loaded source, checked once here, before execution.
    /// `UNAUDITED`-flagged sets fit only grants that also carry the flag.
    pub fn compile_files_gated<F>(
        files: &[(&str, &str)],
        install_lib: F,
        allowed: Option<shared::Fx>,
    ) -> std::result::Result<Self, ExecuteError>
    where
        F: for<'gc> FnOnce(&mut crate::api::Api<'_, 'gc>),
    {
        Self::compile_files_opts(files, install_lib, allowed, false)
    }

    /// [`Self::compile`] for a VM a step debugger will read: keeps shadow
    /// copies of every struct local the optimizer dissolves (`compile::Shadow`),
    /// keeps named construct locals visible in the entry frame, and bypasses
    /// opaque `BulkEval` lowering so loop variables and call frames step in
    /// exact source order. A program that only runs is compiled without.
    pub fn compile_debug<F>(source: &str, install_lib: F) -> std::result::Result<Self, ExecuteError>
    where
        F: for<'gc> FnOnce(&mut crate::api::Api<'_, 'gc>),
    {
        Self::compile_files_opts(&[("<compile>", source)], install_lib, None, true)
    }

    /// [`Self::compile_files_gated`] plus the debugger's shadows (`debug`,
    /// see [`Self::compile_debug`]).
    pub fn compile_files_opts<F>(
        files: &[(&str, &str)],
        install_lib: F,
        allowed: Option<shared::Fx>,
        debug: bool,
    ) -> std::result::Result<Self, ExecuteError>
    where
        F: for<'gc> FnOnce(&mut crate::api::Api<'_, 'gc>),
    {
        Self::compile_with_inventory(
            files,
            |api| {
                install_lib(api);
                None
            },
            allowed,
            debug,
            true,
        )
    }

    /// Install only the explicit library. Linked host natives must never
    /// become ambient authority in an embedded program.
    pub fn compile_isolated<F>(files: &[(&str, &str)], install_lib: F) -> Result<Self, ExecuteError>
    where
        F: for<'gc> FnOnce(&mut crate::api::Api<'_, 'gc>) -> ::api::NativeId,
    {
        Self::compile_with_inventory(files, |api| Some(install_lib(api)), None, false, false)
    }

    fn compile_with_inventory<F>(
        files: &[(&str, &str)],
        install_lib: F,
        allowed: Option<shared::Fx>,
        debug: bool,
        inventory: bool,
    ) -> Result<Self, ExecuteError>
    where
        F: for<'gc> FnOnce(&mut crate::api::Api<'_, 'gc>) -> Option<::api::NativeId>,
    {
        // `MIMAS_COMPILE_TIMING=1`: the compile's phases, to stderr.
        let mut lap = compile_lap();
        let mut vm = Self::new();
        vm.fixture::<crate::DispatchLimits>().allowed.set(allowed);
        let mut output = None;
        let library = if inventory {
            vm.install_library(|api| output = install_lib(api))
        } else {
            vm.arena.mutate(|mc, state| {
                let mut library = ::api::Library::new();
                output = install_lib(&mut crate::api::Api {
                    ctx: state.ctx(mc),
                    library: &mut library,
                });
                library.mark_install_span(0, 0);
                library
            })
        };
        lap("install library");
        let built = Self::build_program(files, &library, allowed, debug, false, output)?;
        lap("build program");

        vm.warnings = Rc::new(built.warnings);
        vm.script_fx = built.script_fx;
        vm.script_segments = built.script_segments;
        vm.field_hints = built.field_hints;
        vm.load_program(built.program);
        lap("load program");
        vm.set_sources(built.sources);
        vm.registry = library.into_registry();
        Ok(vm)
    }

    /// [`Self::compile_files_opts`], and the compiled program to keep: a
    /// host hands it to [`Self::from_kept`] for each further Vm it wants
    /// on the same files, and that Vm costs no compile.
    // r[impl lina.kept]
    pub fn compile_files_kept<F>(
        files: &[(&str, &str)],
        install_lib: F,
        allowed: Option<shared::Fx>,
        debug: bool,
    ) -> std::result::Result<(Self, Rc<Kept>), ExecuteError>
    where
        F: for<'gc> FnOnce(&mut crate::api::Api<'_, 'gc>),
    {
        let mut vm = Self::new();
        let library = vm.install_library(install_lib);
        let built = Self::build_program(files, &library, allowed, debug, false, None)?;
        let kept = Rc::new(Kept {
            allowed,
            library: library.fingerprint(),
            program: built.program,
            sources: built.sources,
            warnings: Rc::new(built.warnings),
            script_fx: built.script_fx,
            script_segments: built.script_segments,
            field_hints: built.field_hints,
        });
        vm.load_kept(&kept);
        vm.registry = library.into_registry();
        Ok((vm, kept))
    }

    /// A fresh Vm on a program [`Self::compile_files_kept`] kept: what
    /// `compile_files_opts` would build from the same files, with no parse,
    /// solve or codegen. `install_lib` must install the library the compile
    /// had. `None` when it installs another one (the program's native ids
    /// would name other natives): compile again then.
    // r[impl lina.kept]
    pub fn from_kept<F>(kept: &Kept, install_lib: F) -> Option<Self>
    where
        F: for<'gc> FnOnce(&mut crate::api::Api<'_, 'gc>),
    {
        let mut vm = Self::new();
        let library = vm.install_library(install_lib);
        if library.fingerprint() != kept.library {
            return None;
        }
        vm.load_kept(kept);
        vm.registry = library.into_registry();
        Some(vm)
    }

    /// Like [`Self::from_kept`], but skips rebuilding `ApiEntry` metadata and
    /// `NATIVE_INFO` sweeps when the caller guarantees `install_lib` installs
    /// the exact same native library as the kept program.
    pub fn from_kept_callable<F>(kept: &Kept, install_lib: F) -> Self
    where
        F: for<'gc> FnOnce(&mut crate::api::Api<'_, 'gc>),
    {
        let mut vm = Self::new();
        let library = vm.install_library_callable_only(install_lib);
        vm.load_kept(kept);
        vm.registry = library.into_registry();
        vm
    }

    /// What `compile_files_opts` does with a built program, from a kept copy.
    fn load_kept(&mut self, kept: &Kept) {
        self.fixture::<crate::DispatchLimits>()
            .allowed
            .set(kept.allowed);
        self.warnings = kept.warnings.clone();
        self.script_fx = kept.script_fx.clone();
        self.script_segments = kept.script_segments.clone();
        self.field_hints = kept.field_hints.clone();
        self.load_program(kept.program.clone());
        self.set_sources(kept.sources.clone());
    }

    /// The lint warnings the grades pass emitted while this program loaded
    /// (unused bindings, dead stores, `must_use` discards). Empty for
    /// `load_prebuilt` Vms — `compile_parts` drops them.
    pub fn warnings(&self) -> &[miette::Report] {
        &self.warnings
    }

    /// `(file, inferred top-level Fx)` from this program's load — the
    /// footprint a host badges a page with.
    /// Values that fill a struct field without naming it, each with the
    /// field it fills (`V(0, -1)`, a tuple in a struct's slot). A host
    /// editor shows the long form, `V(x = 0, y = -1)`.
    // r[impl app.field-names]
    pub fn field_hints(&self) -> &[(shared::Location, String)] {
        &self.field_hints
    }

    pub fn script_fx(&self) -> &[(String, shared::Fx)] {
        &self.script_fx
    }

    /// `(file, site, inferred Fx)` per top-level statement from this
    /// program's load — the segment-level footprint a host attributes back
    /// to a `check` line or a `use`-spliced statement. Empty for
    /// `load_prebuilt` Vms — `compile_parts` drops it like `warnings`.
    pub fn script_segments(&self) -> &[(String, shared::Location, shared::Fx)] {
        &self.script_segments
    }

    /// Solve `files` and stop before codegen, returning only what the grades
    /// pass computed: each file's inferred `Fx` plus the lint warnings. The
    /// audit a host runs to *show* a peer page's effect footprint (ShareReview,
    /// cap admission) without executing anything.
    pub fn audit_files<F>(
        files: &[(&str, &str)],
        install_lib: F,
    ) -> std::result::Result<solve::GradeAudit, ExecuteError>
    where
        F: for<'gc> FnOnce(&mut crate::api::Api<'_, 'gc>),
    {
        let mut probe = Self::new();
        let library = probe.install_library(install_lib);
        let mut loaded = solve::load_files(files.iter().copied(), &library);
        if !loaded.errors.is_empty() {
            return Err(loaded.errors.swap_remove(0).into());
        }
        let resolutions = solve::Resolutions::from(loaded.solver);
        Ok(solve::GradeAudit {
            script_effects: resolutions.script_effects,
            script_segments: resolutions.script_segments,
            warnings: loaded.warnings,
        })
    }

    /// Compile `files` into a reusable `(Program, Sources)` pair —
    /// `compile_files` minus the Vm, for callers (sweeps, sims) that
    /// instantiate the same program into many fresh Vms.
    pub fn compile_parts<F>(
        files: &[(&str, &str)],
        install_lib: F,
    ) -> std::result::Result<(compile::Program, Sources), ExecuteError>
    where
        F: for<'gc> FnOnce(&mut crate::api::Api<'_, 'gc>),
    {
        let mut probe = Self::new();
        let library = probe.install_library(install_lib);
        let built = Self::build_program(files, &library, None, false, false, None)?;
        Ok((built.program, built.sources))
    }

    /// [`compile_parts`] that also hands back the compiler [`compile::Ir`]
    /// the program was lowered from — the SSA `Body`s wasmgen's `emit_waffle_ir`
    /// consumes instead of re-deriving dataflow from the flat bytecode.
    pub fn compile_parts_ir<F>(
        files: &[(&str, &str)],
        install_lib: F,
    ) -> std::result::Result<(compile::Program, compile::Ir, Sources), ExecuteError>
    where
        F: for<'gc> FnOnce(&mut crate::api::Api<'_, 'gc>),
    {
        let mut probe = Self::new();
        let library = probe.install_library(install_lib);
        // the caller lowers the IR (wasmgen): every body leaves optimized
        let built = Self::build_program(files, &library, None, false, true, None)?;
        Ok((built.program, built.ir, built.sources))
    }

    /// Load a [`compile_parts`] program into this Vm — same post-load
    /// wiring as `compile_files`, with this Vm's arena installing the
    /// natives fresh (natives live per-Vm, in State fixtures).
    pub fn load_prebuilt<F>(&mut self, program: compile::Program, sources: Sources, install_lib: F)
    where
        F: for<'gc> FnOnce(&mut crate::api::Api<'_, 'gc>),
    {
        let library = self.install_library(install_lib);
        self.load_program(program);
        self.set_sources(sources);
        self.registry = library.into_registry();
    }

    /// Lightweight runtime-only counterpart of [`Self::load_prebuilt`] for
    /// precompiled standalone executables (`lina-rt` and `--eject-rust`):
    /// skips reflection/doc/source metadata construction and touches none of
    /// `parse`, `solve`, or `compile` codegen.
    pub fn load_prebuilt_runtime<F>(&mut self, program: compile::Program, install_lib: F)
    where
        F: for<'gc> FnOnce(&mut crate::api::Api<'_, 'gc>),
    {
        let library = self.install_library_callable_only(install_lib);
        self.load_program(program);
        self.registry = library.into_registry();
    }

    /// The entire compilation process -- parse, solve and compile `files` against `library`, which
    /// is the set of natives the resulting program is built to line up with.
    fn build_program(
        files: &[(&str, &str)],
        library: &::api::Library<()>,
        allowed: Option<shared::Fx>,
        debug: bool,
        ir_out: bool,
        output: Option<::api::NativeId>,
    ) -> std::result::Result<BuiltProgram, ExecuteError> {
        use solve::Resolutions;

        let mut lap = compile_lap();
        let mut loaded = solve::load_files(files.iter().copied(), library);
        lap("  parse + solve");
        // todo: only the first error makes it out
        if !loaded.errors.is_empty() {
            return Err(loaded.errors.swap_remove(0).into());
        }

        let std_stmts: Vec<_> = loaded
            .shipped_asts
            .iter()
            .flat_map(|ast| ast.stmts())
            .collect();
        let user_stmts: Vec<_> = loaded.asts.iter().flat_map(|ast| ast.stmts()).collect();
        let sources = loaded.sources;
        let warnings = loaded.warnings;
        let resolutions = Resolutions::from(loaded.solver);
        let script_fx = resolutions
            .script_effects
            .iter()
            .map(|(f, fx)| (f.clone(), *fx))
            .collect();
        let script_segments = resolutions.script_segments.clone();
        let field_hints = resolutions.field_hints.clone();
        // The gate sits between solve and codegen: a file whose inferred
        // effects escape `allowed` is refused before a single op is built.
        if let Some(allowed) = allowed {
            for (file, fx) in &resolutions.script_effects {
                if !fx.fits(allowed) {
                    let report: Error = solve::errors::FxGate {
                        file: file.clone(),
                        have: fx.to_string(),
                        allowed: allowed.to_string(),
                    }
                    .into();
                    return Err(report.into());
                }
            }
        }
        // todo: there's zero reason to clone this here, im just trying to get a working version --
        // there's probably a much smoother way to get the intrinsics over here
        lap("  resolutions");
        let mut ir = compile::Ir::new(
            resolutions,
            library.intrinsics().iter().map(|(a, b)| (*a, *b)).collect(),
        );
        ir.debug = debug;
        ir.structured_output = output.map(|native| {
            (
                native,
                sources
                    .iter()
                    .map(|(&id, src)| (id, src.inner().clone()))
                    .collect(),
            )
        });
        // Reserve the shipped prefix's unconditional item bodies before any
        // user body can allocate: std body ids are then stable across edits,
        // which is what inline checkpointing keys on. The entry still lowers
        // in the ordinary user-then-shipped source order; reserving only fixes
        // body numbering and must not reorder execution.
        ir.checkpoint_key = Some(library.fingerprint());
        ir.reserve_item_bodies(&std_stmts);
        ir.std_body_end = Some(ir.bodies.len());
        let stmts: Vec<_> = user_stmts.into_iter().chain(std_stmts).collect();
        ir.lower(&stmts);
        // `std::debug` reads the call stack, so a body that calls into it
        // must keep a frame of its own: the optimizer leaves it un-inlined
        let frame_natives = library.natives().filter_map(|(id, e)| match e {
            ::api::ApiEntry::Function(f)
                if f.module.first().is_some_and(|m| m == "std")
                    && f.module.get(1).is_some_and(|m| m == "debug") =>
            {
                Some(id)
            }
            _ => None,
        });
        // a native that mutates its receiver keeps that adt a reference type
        let mutating_natives = library.natives().filter_map(|(id, e)| match e {
            ::api::ApiEntry::Method(m) if m.mutates_recv => Some(id),
            _ => None,
        });
        lap("  ir");
        let program = compile::Compiler::new()
            .with_frame_natives(frame_natives)
            .with_mutating_natives(mutating_natives)
            .with_checkpoint_cache(!debug)
            .with_shadows(debug)
            .with_ir_out(ir_out)
            .compile(&mut ir);
        lap("  codegen");
        Ok(BuiltProgram {
            program,
            ir,
            sources,
            warnings,
            script_fx,
            script_segments,
            field_hints,
        })
    }

    /// Extracts `function_name`'s pure dataflow graph -- see [`compile::function_dataflow`] --
    /// without building a runnable `Vm`. Runs the same parse/solve/lower front end
    /// `compile_files` does (a throwaway `Vm` is spun up only because that's currently the only
    /// way to get a real, natives-registered `Library` for the solver to check calls against;
    /// it's dropped once lowering is done).
    pub fn function_dataflow<F>(
        files: &[(&str, &str)],
        install_lib: F,
        function_name: &str,
    ) -> std::result::Result<compile::DataflowGraph, FunctionDataflowError>
    where
        F: for<'gc> FnOnce(&mut crate::api::Api<'_, 'gc>),
    {
        use parse::{Parser, lex::Lexer};
        use solve::{Resolutions, Solver};

        let mut asts = Vec::with_capacity(files.len());
        let mut sources = Sources::with_capacity(files.len());
        shared::units::clear();
        parse::clear_macros();
        let inherited = parse::lex::inherited_shadow(files);
        for (file_id, (name, source)) in files.iter().enumerate() {
            let lexer =
                Lexer::new(source, file_id, (*name).into()).with_inherited(inherited[file_id]);
            let ast = Parser::new_extending(lexer)
                .try_into_ast()
                .map_err(|mut errs| FunctionDataflowError::from(errs.swap_remove(0)))?;
            asts.push(ast);
            sources.insert(
                file_id,
                miette::NamedSource::new(*name, std::sync::Arc::from(*source)),
            );
        }
        sources.insert(
            shared::PRELUDE_FILE,
            miette::NamedSource::new("prelude.mim", std::sync::Arc::from(parse::PRELUDE_SRC)),
        );

        // a pact's laws become checks on each impl, over the impl type's samples
        let laws = parse::expand_laws(&mut asts, &[]);
        sources.extend(parse::law_sources(&laws));
        if let Some(e) = laws.errors.into_iter().next() {
            return Err(FunctionDataflowError::from(e));
        }

        let mut vm = Self::new();
        let library = vm.install_library(install_lib);

        let mut solver = Solver::new();
        solver.install_library(&library);
        solver.set_sources(sources);
        solver.solve_all(asts.iter())?;

        let stmts: Vec<_> = asts.into_iter().flat_map(|ast| ast.unpack()).collect();
        let resolutions = Resolutions::from(solver);
        let mut ir = compile::Ir::new(
            resolutions,
            library.intrinsics().iter().map(|(a, b)| (*a, *b)).collect(),
        );
        ir.lower(&stmts);

        compile::function_dataflow(&ir, function_name).map_err(FunctionDataflowError::Dataflow)
    }
}

/// Single error surface for [`Vm::execute`]. Every stage (parse, solve, runtime) now emits
/// `miette::Report`s, so they all collapse into one variant; the distinction lives in the
/// `miette::Diagnostic` impl of whatever kind was originally constructed.
#[derive(Debug)]
pub struct ExecuteError(pub Error);

impl From<Error> for ExecuteError {
    fn from(e: Error) -> Self {
        Self(e)
    }
}

impl std::fmt::Display for ExecuteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self.0)
    }
}

/// Error surface for [`Vm::function_dataflow`]: either the source didn't parse/solve (same
/// failure [`Vm::compile_files`] would hit), or it did but the requested function isn't a
/// straight-line body a dataflow graph can represent.
#[derive(Debug)]
pub enum FunctionDataflowError {
    Compile(ExecuteError),
    Dataflow(compile::DataflowError),
}

impl From<Error> for FunctionDataflowError {
    fn from(e: Error) -> Self {
        Self::Compile(ExecuteError(e))
    }
}

impl std::fmt::Display for FunctionDataflowError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Compile(e) => write!(f, "{e}"),
            Self::Dataflow(e) => write!(f, "{e}"),
        }
    }
}

pub use crate::val::Captured;

/// A lap timer for `MIMAS_COMPILE_TIMING=1`: each call prints the time
/// since the last one, to stderr. A no-op when the variable is unset, and
/// it never reads the clock then (`Instant::now` panics on wasm32).
pub(crate) fn compile_lap() -> impl FnMut(&str) {
    let mut last = std::env::var_os("LINA_COMPILE_TIMING")
        .or_else(|| std::env::var_os("MIMAS_COMPILE_TIMING"))
        .map(|_| std::time::Instant::now());
    move |step: &str| {
        if let Some(prev) = last {
            let now = std::time::Instant::now();
            eprintln!("COMPILE {step}: {:?}", now - prev);
            last = Some(now);
        }
    }
}

#[cfg(test)]
mod contains_tests {
    use super::*;

    #[test]
    fn contains_rejects_unsupported_haystack_without_panicking() {
        let err = contains(Val::Int(1), Val::Int(2), true)
            .expect_err("non-collection haystack must return RtErr::InvalidArgument");
        assert!(matches!(err, RtErr::InvalidArgument(_)));
    }

    #[test]
    fn patch_loaded_literals_updates_int_float_and_str_with_len_shift_and_undo() {
        let old_src = r#"
struct Box { x: int, y: float, label: str }
fn build(x: int, y: float, label: str) -> Box { Box { x, y, label } }
fn make() -> Box {
    build(96, 1.5, "Reset")
}
let out = make()
"#;
        let new_src = r#"
struct Box { x: int, y: float, label: str }
fn build(x: int, y: float, label: str) -> Box { Box { x, y, label } }
fn make() -> Box {
    build(1280, 2.75, "Start over")
}
let out = make()
"#;
        let (mut vm, kept) =
            Vm::compile_files_kept(&[("<test>", old_src)], |_| {}, None, false).unwrap();
        vm.run().unwrap();
        let before = vm.call_fn_inspect("make").unwrap();
        assert!(format!("{before:?}").contains("96"));
        assert!(format!("{before:?}").contains("Reset"));

        assert!(vm.patch_loaded_literals(old_src, new_src));
        vm.reset_for_rerun();
        vm.run().unwrap();
        let after = vm.call_fn_inspect("make").unwrap();
        assert!(format!("{after:?}").contains("1280"));
        assert!(format!("{after:?}").contains("2.75"));
        assert!(format!("{after:?}").contains("Start over"));

        // Kept::patch_literals must agree with in-place Vm patching.
        let patched_kept = kept
            .patch_literals(old_src, new_src)
            .expect("Kept::patch_literals should succeed");
        let mut vm2 = Vm::from_kept(&patched_kept, |_| {}).expect("from_kept should match empty lib");
        vm2.run().unwrap();
        assert_eq!(after, vm2.call_fn_inspect("make").unwrap());

        // Undo back to original source also patches cleanly in place.
        assert!(vm.patch_loaded_literals(new_src, old_src));
        vm.reset_for_rerun();
        vm.run().unwrap();
        assert_eq!(before, vm.call_fn_inspect("make").unwrap());

        // Const and operator-adjacent edits must be refused so full compile runs.
        let const_old = "const N: int = 10\nfn f() -> int { N }\n";
        let const_new = "const N: int = 20\nfn f() -> int { N }\n";
        assert!(diff_body_literal_edits(const_old, const_new).is_none());
        let arith_old = "fn f() -> int { 10 + 20 }\n";
        let arith_new = "fn f() -> int { 10 + 30 }\n";
        assert!(diff_body_literal_edits(arith_old, arith_new).is_none());
    }
}
