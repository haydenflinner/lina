use std::{any::TypeId, rc::Rc};

use api::{
    AdtBinding, ApiAdt, ApiAdtKind, ApiConstant, ApiFunction, ApiMethod, ApiVariant, Intrinsic,
    Library, NameLink, NameLinkTarget, NativeId, Registry,
};
use compile::{BinOp, UnaryOp};
use shared::{Fx, Literal, Ty, units::Dim};

pub use api::{LitFault, LitValidator};

use crate::{
    RtErr, RtResult, Val,
    adt::{ApiAdtDescriptor, LinaAdt},
    conversion::{IntoNativeResult, LinaType},
    heap::Ctx,
    native::{NativeRef, make_native},
    val::InstanceOps,
};

/// A single native-registration request, emitted by the `#[lina]` attribute macro and
/// gathered at install time through the [`inventory`](crate::inventory) crate.
///
/// This is what allows the macro to both convert _and_ import your item. The key issue is that
/// there's obviously no way to find and mutate your VM at this stage, so instead we use the
/// inventory crate to collect a series of functions we generate per-impl in the macro that can be
/// called later to do the installation.
///
/// inventory makes **no guarantee** about the order in which submissions are visited. That
/// collides with the load-order rule in [`Api::add_adt`]: a Rust ADT must be registered before
/// any fn whose mimas signature mentions it. `phase` lets `library::std` run a deterministic
/// two-pass sweep -- ADTs ([`Self::PHASE_ADT`]) first, everything else ([`Self::PHASE_FN`])
/// second -- so that rule holds regardless of inventory's iteration order.
pub struct LinaReg {
    pub phase: u8,
    pub register: NativeFnReg,
}

impl LinaReg {
    pub const PHASE_ADT: u8 = 0;
    pub const PHASE_FN: u8 = 1;
}

inventory::collect!(LinaReg);

/// Metadata harvested from a `#[native]` / `#[lina]` item -- its doc comment and the identifiers
/// of its declared parameters -- submitted via [`inventory`] and keyed by the item's full Rust
/// path (`concat!(module_path!(), "::", <ident>)`). The install path joins these onto the
/// [`ApiFunction`]/[`ApiMethod`] it builds by matching the path against
/// [`std::any::type_name_of_val`] of the registered fn, so the receiver/module -- known only at the
/// `api.add_*` call site, not the macro -- never has to travel with the doc.
///
/// `parameters` holds every declared parameter after `ctx`, including a method's receiver --
/// consumers skip the leading slots their `parameters`/`param_dims` vecs don't cover.
///
/// Like every inventory registry this is subject to the link-pruning footgun (a submission in an
/// unreferenced object file can be dropped under `codegen-units > 1`). That only affects the
/// doc-generation build, which we own and can pin to `codegen-units = 1`; missing metadata
/// degrades to `arg{i}` names and an empty doc, never a wrong signature.
pub struct NativeMeta {
    pub path: &'static str,
    pub parameters: &'static [&'static str],
    pub doc: &'static str,
    /// Indices into `parameters` (receiver counts) named by `#[consumes(...)]` --
    /// the grades pass kills the binding passed to one of these slots.
    pub consumes: &'static [usize],
    /// `#[must_use]` on the item -- discarding the return warns.
    pub must_use: bool,
}

inventory::collect!(NativeMeta);

/// Marks a parameter of a `#[native]` / `#[lina]` fn as `&mut`, submitted via [`inventory`]
/// and keyed by the item's full Rust path exactly like [`NativeMeta`]. `index` counts from the
/// receiver: 0 is `self` (or the first param of a free fn), 1.. are the declared params.
///
/// Only `index == 0` is consumed today, joined onto [`ApiMethod::mutates_recv`] at
/// `install_method` time so the solver can reject mutating a collection mid-`for`. Mutating
/// *non-receiver* params (a `&mut` collection passed to a free fn) are recorded for the same
/// check to grow into later.
///
/// Subject to the same link-pruning footgun as [`NativeMeta`]: a pruned submission degrades to
/// `mutates_recv: false` -- it can only ever weaken the lint, never corrupt a signature.
pub struct NativeMutates {
    pub path: &'static str,
    pub index: usize,
}

inventory::collect!(NativeMutates);

/// A literal-call validator for a `#[native]` / `#[lina]` fn, submitted via [`inventory`] and
/// keyed by the item's full Rust path exactly like [`NativeMeta`]. When every call argument is a
/// literal the solver runs `validate` on them: `Ok` proves the call can't raise so a `T!`
/// return narrows to `T`; `Err(msg)` becomes a compile error. See [`api::LitValidator`].
///
/// Subject to the same link-pruning footgun as [`NativeMeta`]: a pruned submission degrades to
/// `validate: None` -- the call just keeps its honest `T!`, never a wrong one.
pub struct NativeValidator {
    pub path: &'static str,
    pub validate: api::LitValidator,
}

inventory::collect!(NativeValidator);

/// A native's definition site (`file!()`/`line!()` at the item), submitted via [`inventory`]
/// and keyed by the item's full Rust path exactly like [`NativeMeta`]. The install path joins
/// it onto [`ApiFunction::src`]/[`ApiMethod::src`] so a host can link a built-in's symbol menu
/// straight to its source.
///
/// Subject to the same link-pruning footgun as [`NativeMeta`]: a pruned submission degrades to
/// `src: None` -- the menu just keeps its old "no source here" line.
pub struct NativeSrc {
    pub path: &'static str,
    /// `file!()` at the def site -- relative to the workspace root the crate compiled under.
    pub file: &'static str,
    /// `env!("CARGO_MANIFEST_DIR")` of the defining crate -- locates which workspace `file` is
    /// relative to.
    pub manifest: &'static str,
    pub line: u32,
}

inventory::collect!(NativeSrc);

/// A native's declared side-effect footprint, submitted via [`inventory`] and keyed by the
/// item's full Rust path exactly like [`NativeMutates`]. `#[effects(net, io)]` on a
/// `#[native]`/`#[lina]` fn emits this; the install path joins it onto
/// [`ApiFunction::effects`]/[`ApiMethod::effects`]. `effects` packs [`shared::Fx`] bits.
///
/// Subject to the same link-pruning footgun as [`NativeMeta`]: a pruned submission degrades
/// to `effects: None`, which inference reads as `Fx::unknown()` -- fails closed, never
/// wrong.
pub struct NativeEffects {
    pub path: &'static str,
    pub effects: u8,
}

inventory::collect!(NativeEffects);

/// Weak `@alias("...")` and peer `@glyph("...")` links submitted by `#[native]`/`#[lina]`
/// items via [`inventory`], keyed by the item's full Rust path like [`NativeMeta`].
pub struct NativeLinks {
    pub path: &'static str,
    pub aliases: &'static [&'static str],
    pub glyph: Option<&'static str>,
}

inventory::collect!(NativeLinks);

/// A native's field-constructor declaration, submitted via [`inventory`] and keyed by the
/// item's full Rust path exactly like [`NativeMutates`]. Usually inferred, not written: the
/// `#[native]`/`#[lina]` macro sees a body that is one struct literal over its params
/// (`Self { x, y }`) and submits each field's supplying parameter in `map`; `#[ctor]` is the
/// explicit form for a fn whose body the macro can't see and submits an empty `map`, the
/// positional contract (field `i` is arg `i`). The install path joins it onto
/// [`ApiMethod::ctor`], so a `T::f(const…)` call reduces at solve to the struct literal —
/// a `const` may hold one.
///
/// Subject to the same link-pruning footgun as [`NativeMeta`]: a pruned submission degrades
/// to a runtime-only ctor — never a wrong constant, just the old `NonConstantValue`.
pub struct NativeCtor {
    pub path: &'static str,
    /// `(field name, param index)` per field the body's literal packs, in written order;
    /// empty means the positional contract — field `i` is arg `i`.
    pub map: &'static [(&'static str, u8)],
}

inventory::collect!(NativeCtor);

pub type NativeFnReg = for<'a, 'gc> fn(&mut Api<'a, 'gc>);

pub struct Api<'a, 'gc> {
    pub ctx: Ctx<'gc>,
    pub library: &'a mut Library<()>,
}

/// The inventory registries are static once the binary links, but each
/// install asked them linear questions per registered fn -- an O(n²) scan
/// over every `#[lina]` submission, repeated on every Vm spawn (a fuzz
/// sweep spawns thousands). Index all seven registries once per process
/// into a single `FxHashMap` so each registered native pays one lookup.
#[derive(Clone, Copy, Default)]
struct NativeInfo {
    meta: Option<&'static NativeMeta>,
    src: Option<api::NativeSrc>,
    mutates_recv: bool,
    validator: Option<api::LitValidator>,
    effects: Option<Fx>,
    ctor: Option<&'static NativeCtor>,
    links: Option<&'static NativeLinks>,
}

static NATIVE_VALIDATORS: std::sync::LazyLock<
    rustc_hash::FxHashMap<&'static str, api::LitValidator>,
> = std::sync::LazyLock::new(|| {
    let mut map = rustc_hash::FxHashMap::default();
    for v in inventory::iter::<NativeValidator> {
        map.insert(v.path, v.validate);
    }
    map
});

/// True when any `#[lina]` host item is linked into this binary via `inventory`.
pub fn has_host_lina_regs() -> bool {
    inventory::iter::<LinaReg>.into_iter().next().is_some()
}

static NATIVE_INFO: std::sync::LazyLock<
    rustc_hash::FxHashMap<&'static str, NativeInfo>,
> = std::sync::LazyLock::new(|| {
    let mut map: rustc_hash::FxHashMap<&'static str, NativeInfo> =
        rustc_hash::FxHashMap::default();
    for m in inventory::iter::<NativeMeta> {
        map.entry(m.path).or_default().meta = Some(m);
    }
    for s in inventory::iter::<NativeSrc> {
        map.entry(s.path).or_default().src = Some((s.file, s.manifest, s.line));
    }
    for m in inventory::iter::<NativeMutates> {
        if m.index == 0 {
            map.entry(m.path).or_default().mutates_recv = true;
        }
    }
    for v in inventory::iter::<NativeValidator> {
        map.entry(v.path).or_default().validator = Some(v.validate);
    }
    for e in inventory::iter::<NativeEffects> {
        map.entry(e.path).or_default().effects = Some(Fx::from_bits_truncate(e.effects));
    }
    for c in inventory::iter::<NativeCtor> {
        map.entry(c.path).or_default().ctor = Some(c);
    }
    for l in inventory::iter::<NativeLinks> {
        map.entry(l.path).or_default().links = Some(l);
    }
    map
});

/// Look up `path` in `NATIVE_INFO`, retrying once with the penultimate
/// (`impl`-name) segment stripped without heap-allocating for normal paths.
fn lookup_native_info_with_stripped<T>(
    path: &str,
    exact: Option<&NativeInfo>,
    pick: impl Fn(&NativeInfo) -> Option<T>,
) -> Option<T> {
    if let Some(v) = exact.and_then(&pick) {
        return Some(v);
    }
    let (rest, last) = path.rsplit_once("::")?;
    let (head, _) = rest.rsplit_once("::")?;
    let needed = head.len() + 2 + last.len();
    if needed <= 256 {
        let mut buf = [0u8; 256];
        buf[..head.len()].copy_from_slice(head.as_bytes());
        buf[head.len()..head.len() + 2].copy_from_slice(b"::");
        buf[head.len() + 2..needed].copy_from_slice(last.as_bytes());
        // SAFETY: `head`, `"::"`, and `last` are valid UTF-8 slices.
        let stripped = unsafe { std::str::from_utf8_unchecked(&buf[..needed]) };
        NATIVE_INFO.get(stripped).and_then(pick)
    } else {
        let stripped = format!("{head}::{last}");
        NATIVE_INFO.get(stripped.as_str()).and_then(pick)
    }
}

const ARG_NAMES: [&str; 16] = [
    "arg0", "arg1", "arg2", "arg3", "arg4", "arg5", "arg6", "arg7",
    "arg8", "arg9", "arg10", "arg11", "arg12", "arg13", "arg14", "arg15",
];

fn meta_from_info(meta: Option<&'static NativeMeta>, skip: usize, arity: usize) -> (String, Vec<String>) {
    let names = meta
        .and_then(|m| m.parameters.get(skip..))
        .filter(|names| names.len() == arity);
    let param_names = (0..arity)
        .map(|i| {
            names.map_or_else(
                || {
                    ARG_NAMES
                        .get(i)
                        .map_or_else(|| format!("arg{i}"), |&s| s.to_string())
                },
                |names| names[i].to_string(),
            )
        })
        .collect();
    let doc = meta.map(|m| m.doc.to_string()).unwrap_or_default();
    (doc, param_names)
}

fn grades_from_info(meta: Option<&'static NativeMeta>, skip: usize, arity: usize) -> (Vec<bool>, bool, bool) {
    let Some(meta) = meta else {
        return (vec![false; arity], false, false);
    };
    let mut consumes = vec![false; arity];
    let mut consumes_recv = false;
    for &i in meta.consumes {
        match i.checked_sub(skip) {
            Some(j) => {
                if let Some(slot) = consumes.get_mut(j) {
                    *slot = true;
                }
            }
            None => consumes_recv = true,
        }
    }
    (consumes, consumes_recv, meta.must_use)
}

fn push_native_links_from<C>(
    library: &mut Library<C>,
    links: Option<&'static NativeLinks>,
    target: NameLinkTarget,
) {
    let Some(links) = links else {
        return;
    };
    for &alias in links.aliases {
        library.add_name_link(NameLink {
            spelling: alias.to_string(),
            is_glyph: false,
            target: target.clone(),
        });
    }
    if let Some(glyph) = links.glyph {
        library.add_name_link(NameLink {
            spelling: glyph.to_string(),
            is_glyph: true,
            target,
        });
    }
}

/// Field names of `recv_ty`'s single named-field variant, for the `#[ctor]` contract check
/// (arg names must be the field names, in order — `install_assoc` panics otherwise, at
/// registration time, not at the user's const).
fn ctor_field_names(api: &Api<'_, '_>, recv_ty: &Ty) -> Option<Vec<String>> {
    let Ty::Adt(adt_id, _) = recv_ty else {
        return None;
    };
    let adt = api.library.adts().iter().find(|a| a.adt_id == *adt_id)?;
    let [variant] = adt.variants.as_slice() else {
        return None;
    };
    match &variant.fields {
        api::ApiVariantFields::Named(fields) => {
            Some(fields.iter().map(|(name, _, _)| name.clone()).collect())
        }
        _ => None,
    }
}

impl<'a, 'gc> Api<'a, 'gc> {
    pub fn add<F, Marker>(&mut self, f: F) -> NativeId
    where
        F: IntoFn<'gc, Marker>,
    {
        if self.library.is_callable_only() {
            return f.install(self, String::new(), Vec::new());
        }
        let name = short_name_of_val(&f);
        f.install(self, name, Vec::new())
    }

    pub fn add_named<F, Marker>(&mut self, name: impl Into<String>, f: F)
    where
        F: IntoFn<'gc, Marker>,
    {
        if self.library.is_callable_only() {
            f.install(self, String::new(), Vec::new());
            return;
        }
        f.install(self, name.into(), Vec::new());
    }

    pub fn add_method<F, Marker>(&mut self, f: F) -> NativeId
    where
        F: IntoMethod<'gc, Marker>,
    {
        if self.library.is_callable_only() {
            return f.install_method(self, String::new());
        }
        let name = short_name_of_val(&f);
        f.install_method(self, name)
    }

    pub fn add_method_named<F, Marker>(&mut self, name: impl Into<String>, f: F) -> NativeId
    where
        F: IntoMethod<'gc, Marker>,
    {
        if self.library.is_callable_only() {
            return f.install_method(self, String::new());
        }
        f.install_method(self, name.into())
    }

    /// Associated functions don't carry a `self` arg the macro can introspect, so the receiver
    /// `Ty` (the builtin's namespace -- `Ty::Int`, `Ty::Bool`, etc.) is passed explicitly.
    pub fn add_assoc<F, Marker>(&mut self, recv_ty: Ty, f: F) -> NativeId
    where
        F: IntoFn<'gc, Marker>,
    {
        if self.library.is_callable_only() {
            return f.install_assoc(self, recv_ty, String::new());
        }
        let name = short_name_of_val(&f);
        f.install_assoc(self, recv_ty, name)
    }

    /// The mimas `Ty` of a registered Rust type -- the receiver arg for [`Self::add_assoc`].
    /// Panics if `add_adt::<T>()` hasn't run yet.
    pub fn ty_of<T: LinaType<'gc>>(&self) -> Ty {
        T::lina_ty(self.library.registry()).expect("ty_of requires the type be registered first")
    }

    /// [`Self::add_assoc`] with the receiver resolved from a registered adt -- what `#[lina]
    /// impl` uses for `self`-less fns, whose generated shim name isn't the mimas-facing one.
    pub fn add_assoc_of<T, F, Marker>(&mut self, name: impl Into<String>, f: F) -> NativeId
    where
        T: LinaType<'gc>,
        F: IntoFn<'gc, Marker>,
    {
        if self.library.is_callable_only() {
            return f.install_assoc(self, Ty::Unit, String::new());
        }
        let recv_ty =
            T::lina_ty(self.library.registry()).expect("assoc receiver must be a registered adt");
        f.install_assoc(self, recv_ty, name.into())
    }

    /// `a <op> b` for `T` instances — `f` receives both operands as `Val`s
    /// in source order plus the `op`, and declines shapes/ops it doesn't
    /// handle via `RtErr::invalid_bin`. Dispatch consults the LHS's type
    /// first, then the RHS's, so one impl can cover `v * s` and `s * v`.
    /// `==`/`!=` can't be overridden — instance equality is structural and
    /// is handled before this dispatch.
    ///
    /// Panics if `add_adt::<T>()` hasn't run yet.
    pub fn add_bin_op<T, F>(&mut self, f: F)
    where
        T: LinaType<'gc> + 'static,
        F: for<'g> Fn(Ctx<'g>, Val<'g>, Val<'g>, BinOp) -> RtResult<Val<'g>> + 'static,
    {
        let f = Rc::new(f);
        let ops = &self.ctx.fixture::<InstanceOps>().bin;
        for sid in self.layout_ids::<T>("add_bin_op") {
            ops.borrow_mut().insert(sid, f.clone());
        }
        self.mark_op_overloads::<T>();
    }

    /// `a <op> b` where either operand is a `DataFrame`. `f` declines the
    /// shapes and ops it doesn't handle via `RtErr::invalid_bin`, as with
    /// [`Self::add_bin_op`]. The solver types these operators itself
    /// (`solve/src/frames.rs`), so the adt is not flagged.
    #[cfg(feature = "dataframe")]
    pub fn add_frame_bin_op<F>(&mut self, f: F)
    where
        F: for<'g> Fn(Ctx<'g>, Val<'g>, Val<'g>, BinOp) -> RtResult<Val<'g>> + 'static,
    {
        *self.ctx.fixture::<InstanceOps>().frame.borrow_mut() = Some(Rc::new(f));
    }

    /// `-a`/`+a` where `a` is a `DataFrame`; `f` declines the ops it doesn't
    /// handle via `RtErr::InvalidUnaryOperand`. The solver types these
    /// itself (`solve/src/frames.rs`).
    #[cfg(feature = "dataframe")]
    pub fn add_frame_unary_op<F>(&mut self, f: F)
    where
        F: for<'g> Fn(Ctx<'g>, Val<'g>, UnaryOp) -> RtResult<Val<'g>> + 'static,
    {
        *self.ctx.fixture::<InstanceOps>().frame_unary.borrow_mut() = Some(Rc::new(f));
    }

    /// `-a`/`+a`/`!a`/`~a` for `T` instances — see [`Self::add_bin_op`];
    /// decline via `RtErr::InvalidUnaryOperand`.
    ///
    /// Panics if `add_adt::<T>()` hasn't run yet.
    pub fn add_unary_op<T, F>(&mut self, f: F)
    where
        T: LinaType<'gc> + 'static,
        F: for<'g> Fn(Ctx<'g>, Val<'g>, UnaryOp) -> RtResult<Val<'g>> + 'static,
    {
        let f = Rc::new(f);
        let ops = &self.ctx.fixture::<InstanceOps>().unary;
        for sid in self.layout_ids::<T>("add_unary_op") {
            ops.borrow_mut().insert(sid, f.clone());
        }
        self.mark_op_overloads::<T>();
    }

    /// Flag the adt so the solver accepts infix/unary ops on it — the
    /// operand shapes themselves stay a runtime concern of the impl.
    fn mark_op_overloads<T: LinaType<'gc> + 'static>(&mut self) {
        let adt = self.library.registry().get::<T>().expect("adt").adt_id;
        if let Some(a) = self.library.adt_mut(adt) {
            a.op_overloads = true;
        }
    }

    /// The `struct_id`s an instance of `T` can carry — one for structs, one
    /// per variant for enums.
    fn layout_ids<T: LinaType<'gc> + 'static>(&self, api: &str) -> Vec<u32> {
        self.library
            .registry()
            .get::<T>()
            .unwrap_or_else(|| panic!("{api} requires add_adt::<T>() first"))
            .variant_layout_ids
            .iter()
            .map(|id| u32::from(*id))
            .collect()
    }

    pub fn mark_intrinsic(&mut self, nid: NativeId, i: Intrinsic) {
        self.library.mark_instrinsic(nid, i);
    }

    /// Mark an installed native as a pure leaf that never reads
    /// `DebugInfo::stack` or `DispatchLimits::remaining`, skipping per-call
    /// debug-mirror refreshes in the interpreter and JIT.
    pub fn mark_pure_leaf(&self, nid: NativeId) {
        let mut natives = self.ctx.state().natives.borrow_mut(&self.ctx);
        if let Some(inner) = natives.get(nid.index()).copied().flatten()
            && inner.needs_debug_stack()
        {
            natives[nid.index()] = Some(crate::native::wrap_pure_leaf(&self.ctx, inner));
        }
    }

    // must run before any `add(fn)` whose signature mentions `T`, or any add_adt::<U>
    // whose fields reference `T` -- field types resolve eagerly through the registry.
    //
    // todo, make this order independent
    pub fn add_adt<T: LinaAdt>(&mut self) {
        self.add_adt_in(TypeId::of::<T>(), None, T::descriptor);
    }

    /// Registers a type whose shape is only known at runtime, such as one described through
    /// reflection. `type_id` keys it the way [`Self::add_adt`] keys a Rust type.
    pub fn add_adt_described(
        &mut self,
        type_id: TypeId,
        describe: impl FnOnce(&Registry) -> ApiAdtDescriptor,
    ) -> AdtBinding {
        self.add_adt_in(type_id, None, describe)
    }

    fn add_adt_in(
        &mut self,
        type_id: TypeId,
        module: Option<Vec<String>>,
        describe: impl FnOnce(&Registry) -> ApiAdtDescriptor,
    ) -> AdtBinding {
        // The same Rust type registered twice keeps the first binding —
        // a second `adt_id` would split name resolution from the methods
        // bound to the first (world re-registers game's `Vec3`, and a
        // page's `v.norm()` then found no methods).
        if let Some(binding) = self.library.registry().get_id(type_id).cloned() {
            return binding;
        }
        let adt_id = self.library.registry_mut().alloc();
        // pre-bind so the type can be self-referential
        self.library.registry_mut().bind_id(
            type_id,
            AdtBinding {
                adt_id,
                variant_layout_ids: Vec::new(),
            },
        );
        let desc = describe(self.library.registry());
        let variant_layout_ids: Vec<_> = match desc.kind {
            ApiAdtKind::Enum => desc
                .variants
                .iter()
                .map(|_| self.library.registry_mut().alloc())
                .collect(),
            ApiAdtKind::Struct => vec![adt_id],
        };
        let binding = AdtBinding {
            adt_id,
            variant_layout_ids: variant_layout_ids.clone(),
        };
        self.library
            .registry_mut()
            .bind_id(type_id, binding.clone());

        if self.library.is_callable_only() {
            let mut bindings = self.ctx.state().mimas_bindings.borrow_mut(&self.ctx);
            bindings.0.insert(type_id, binding.clone());
            return binding;
        }
        let variants = desc
            .variants
            .into_iter()
            .zip(variant_layout_ids.iter().copied())
            .map(|(shape, layout_id)| ApiVariant {
                name: shape.name,
                layout_id,
                doc: shape.doc.to_string(),
                fields: shape.fields,
            })
            .collect();

        let module =
            module.unwrap_or_else(|| desc.module.iter().map(|s| (*s).to_string()).collect());
        self.library.push_adt(ApiAdt {
            name: desc.name.to_string(),
            module,
            kind: desc.kind,
            adt_id,
            doc: desc.doc.to_string(),
            variants,
            op_overloads: false,
        });

        let mut bindings = self.ctx.state().mimas_bindings.borrow_mut(&self.ctx);
        bindings.0.insert(type_id, binding.clone());
        binding
    }

    /// An associated fn whose signature is only known at runtime. `call` receives the arguments
    /// in order, and it has to be `'static`, so it can't hold on to anything the Vm collects.
    pub fn add_assoc_described(
        &mut self,
        recv_ty: Ty,
        name: impl Into<String>,
        parameters: Vec<Ty>,
        return_ty: Ty,
        call: impl for<'g> Fn(Ctx<'g>, &[Val<'g>]) -> RtResult<Val<'g>> + 'static,
    ) {
        let native = make_native(&self.ctx, move |ctx, args| call(ctx, args));
        if self.library.is_callable_only() {
            let id = self.library.alloc_callable_slot();
            self.store_native(id, native);
            return;
        }
        let id = self.library.method(ApiMethod {
            recv_ty,
            name: name.into(),
            param_dims: vec![None; parameters.len()],
            param_names: (0..parameters.len()).map(|i| format!("arg{i}")).collect(),
            parameters: parameters.into_iter().map(Some).collect(),
            return_ty: Some(return_ty),
            return_dim: None,
            takes_self: false,
            mutates_recv: false,
            // described fns have no Rust path to join effects metadata on -- unaudited
            effects: None,
            consumes: Vec::new(),
            consumes_recv: false,
            must_use: false,
            ctor: None,
            doc: String::new(),
            validate: None,
            src: None,
            call: (),
        });
        self.store_native(id, native);
    }

    /// Prelude-level constant (no module). The module-scoped counterpart is
    /// [`ModuleApi::constant`].
    pub fn constant(
        &mut self,
        name: impl Into<String>,
        ty: Ty,
        value: Literal,
        doc: impl Into<String>,
    ) {
        if self.library.is_callable_only() {
            self.library.alloc_callable_slot();
            return;
        }
        self.library.constant(ApiConstant {
            name: name.into(),
            module: Vec::new(),
            recv_ty: None,
            ty,
            value,
            dim: None,
            doc: doc.into(),
        });
    }

    /// An associated constant (`Player::MAX_HEALTH`) -- what `#[lina] impl` uses for consts
    /// in the block.
    pub fn assoc_constant(
        &mut self,
        recv_ty: Ty,
        name: impl Into<String>,
        ty: Ty,
        value: Literal,
        doc: impl Into<String>,
    ) {
        if self.library.is_callable_only() {
            self.library.alloc_callable_slot();
            return;
        }
        self.library.constant(ApiConstant {
            name: name.into(),
            module: Vec::new(),
            recv_ty: Some(recv_ty),
            ty,
            value,
            dim: None,
            doc: doc.into(),
        });
    }

    /// Register a weak `@alias("...")` for a prelude/free function or constant in `module`.
    pub fn add_alias_free(
        &mut self,
        module: impl Into<String>,
        canonical: impl Into<String>,
        alias: impl Into<String>,
    ) {
        let m = module.into();
        let module = if m.is_empty() {
            Vec::new()
        } else {
            m.split("::").map(String::from).collect()
        };
        self.library.add_name_link(NameLink {
            spelling: alias.into(),
            is_glyph: false,
            target: NameLinkTarget::Free {
                module,
                name: canonical.into(),
            },
        });
    }

    /// Register a peer `@glyph("...")` for a prelude/free function or constant in `module`.
    pub fn add_glyph_free(
        &mut self,
        module: impl Into<String>,
        canonical: impl Into<String>,
        glyph: impl Into<String>,
    ) {
        let m = module.into();
        let module = if m.is_empty() {
            Vec::new()
        } else {
            m.split("::").map(String::from).collect()
        };
        self.library.add_name_link(NameLink {
            spelling: glyph.into(),
            is_glyph: true,
            target: NameLinkTarget::Free {
                module,
                name: canonical.into(),
            },
        });
    }

    /// Register a weak `@alias("...")` for a method or associated item on `recv_ty`.
    pub fn add_alias_method(
        &mut self,
        recv_ty: Ty,
        canonical: impl Into<String>,
        alias: impl Into<String>,
    ) {
        self.library.add_name_link(NameLink {
            spelling: alias.into(),
            is_glyph: false,
            target: NameLinkTarget::Method {
                recv_ty,
                name: canonical.into(),
            },
        });
    }

    /// Register a peer `@glyph("...")` for a method or associated item on `recv_ty`.
    pub fn add_glyph_method(
        &mut self,
        recv_ty: Ty,
        canonical: impl Into<String>,
        glyph: impl Into<String>,
    ) {
        self.library.add_name_link(NameLink {
            spelling: glyph.into(),
            is_glyph: true,
            target: NameLinkTarget::Method {
                recv_ty,
                name: canonical.into(),
            },
        });
    }

    pub fn module<'b>(&'b mut self, path: impl Into<String>) -> ModuleApi<'b, 'a, 'gc> {
        let path: Vec<String> = path.into().split("::").map(String::from).collect();
        ModuleApi { parent: self, path }
    }

    fn store_native(&self, id: NativeId, native: NativeRef<'gc>) {
        let mut natives = self.ctx.state().natives.borrow_mut(&self.ctx);
        if natives.len() <= id.index() {
            natives.resize(id.index() + 1, None);
        }
        natives[id.index()] = Some(native);
    }
}

pub struct ModuleApi<'b, 'a, 'gc> {
    parent: &'b mut Api<'a, 'gc>,
    path: Vec<String>,
}

impl<'b, 'a, 'gc> ModuleApi<'b, 'a, 'gc> {
    pub fn add<F, Marker>(&mut self, f: F) -> NativeId
    where
        F: IntoFn<'gc, Marker>,
    {
        if self.parent.library.is_callable_only() {
            return f.install(self.parent, String::new(), Vec::new());
        }
        let name = short_name_of_val(&f);
        f.install(self.parent, name, self.path.clone())
    }

    pub fn add_named<F, Marker>(&mut self, name: impl Into<String>, f: F)
    where
        F: IntoFn<'gc, Marker>,
    {
        if self.parent.library.is_callable_only() {
            f.install(self.parent, String::new(), Vec::new());
            return;
        }
        f.install(self.parent, name.into(), self.path.clone());
    }

    pub fn add_adt<T: LinaAdt>(&mut self) {
        self.parent
            .add_adt_in(TypeId::of::<T>(), Some(self.path.clone()), T::descriptor);
    }

    /// A module fn whose signature is only known at runtime, like [`Api::add_assoc_described`].
    /// A `None` parameter takes any value, the way `print` does.
    /// Returns the [`NativeId`] so the caller can `mark_intrinsic` it.
    pub fn add_described(
        &mut self,
        name: impl Into<String>,
        parameters: Vec<Option<Ty>>,
        return_ty: Ty,
        call: impl for<'g> Fn(Ctx<'g>, &[Val<'g>]) -> RtResult<Val<'g>> + 'static,
    ) -> NativeId {
        let native = make_native(&self.parent.ctx, move |ctx, args| call(ctx, args));
        if self.parent.library.is_callable_only() {
            let id = self.parent.library.alloc_callable_slot();
            self.parent.store_native(id, native);
            return id;
        }
        let id = self.parent.library.function(ApiFunction {
            name: name.into(),
            module: self.path.clone(),
            param_dims: vec![None; parameters.len()],
            param_names: (0..parameters.len()).map(|i| format!("arg{i}")).collect(),
            parameters,
            return_ty: Some(return_ty),
            return_dim: None,
            // described fns have no Rust path to join effects metadata on -- unaudited
            effects: None,
            consumes: Vec::new(),
            must_use: false,
            doc: String::new(),
            validate: None,
            src: None,
            call: (),
        });
        self.parent.store_native(id, native);
        id
    }

    pub fn constant(
        &mut self,
        name: impl Into<String>,
        ty: Ty,
        value: Literal,
        doc: impl Into<String>,
    ) {
        self.constant_dim(name, ty, value, None, doc);
    }

    /// [`constant`](Self::constant) whose value measures a `dim` quantity —
    /// `PI` is `rad`. The runtime value stays a bare count; the solver's
    /// dims pass reads the dimension for unit checking.
    pub fn constant_dim(
        &mut self,
        name: impl Into<String>,
        ty: Ty,
        value: Literal,
        dim: Option<Dim>,
        doc: impl Into<String>,
    ) {
        if self.parent.library.is_callable_only() {
            self.parent.library.alloc_callable_slot();
            return;
        }
        self.parent.library.constant(ApiConstant {
            name: name.into(),
            module: self.path.clone(),
            recv_ty: None,
            ty,
            value,
            dim,
            doc: doc.into(),
        });
    }

    /// Register a weak `@alias("...")` for `canonical` in this module.
    pub fn alias(&mut self, canonical: impl Into<String>, alias: impl Into<String>) {
        self.parent.library.add_name_link(NameLink {
            spelling: alias.into(),
            is_glyph: false,
            target: NameLinkTarget::Free {
                module: self.path.clone(),
                name: canonical.into(),
            },
        });
    }

    /// Register a peer `@glyph("...")` for `canonical` in this module.
    pub fn glyph(&mut self, canonical: impl Into<String>, glyph: impl Into<String>) {
        self.parent.library.add_name_link(NameLink {
            spelling: glyph.into(),
            is_glyph: true,
            target: NameLinkTarget::Free {
                module: self.path.clone(),
                name: canonical.into(),
            },
        });
    }
}

// `Marker` is a phantom tuple (e.g. `(A, B)`) that disambiguates which arity-impl matches
// a given fn item. Rust picks the impl whose Fn-signature aligns with F's; without the
// marker type param the per-arity impls would all collide on `impl IntoFn<'gc> for F`.

pub trait IntoFn<'gc, Marker>: Copy + 'static {
    fn install(self, api: &mut Api<'_, 'gc>, name: String, module: Vec<String>) -> NativeId;

    fn install_assoc(self, api: &mut Api<'_, 'gc>, recv_ty: Ty, name: String) -> NativeId;
}

pub trait IntoMethod<'gc, Marker>: Copy + 'static {
    fn install_method(self, api: &mut Api<'_, 'gc>, name: String) -> NativeId;
}

macro_rules! impl_into_fn {
    ($($arg:ident),*) => {
        impl<'gc, F, R $(, $arg)*> IntoFn<'gc, ($($arg,)*)> for F
        where
            F: Fn(Ctx<'gc> $(, $arg)*) -> R + Copy + 'static,
            $($arg: LinaType<'gc>,)*
            R: IntoNativeResult<'gc>,
        {
            #[allow(non_snake_case, unused_variables, unused_mut)]
            fn install(self, api: &mut Api<'_, 'gc>, name: String, module: Vec<String>) -> NativeId {
                if api.library.is_callable_only() {
                    let native = make_native(&api.ctx, move |ctx, args| {
                        let mut it = args.iter().copied();
                        $(let $arg = <$arg as LinaType<'gc>>::from_value(
                            ctx,
                            it.next().expect("native called with too few args"),
                        ).map_err(RtErr::from)?;)*
                        self(ctx $(, $arg)*).into_native_result(ctx)
                    });
                    let id = api.library.alloc_callable_slot();
                    if !NATIVE_VALIDATORS.is_empty() {
                        let path = std::any::type_name_of_val(&self);
                        if let Some(&v) = NATIVE_VALIDATORS.get(path) {
                            api.library.record_callable_validator(id, v);
                        }
                    }
                    api.store_native(id, native);
                    return id;
                }
                let reg = api.library.registry();
                let parameters = vec![$(<$arg as LinaType<'gc>>::lina_ty(reg),)*];
                let param_dims = vec![$(<$arg as LinaType<'gc>>::lina_dim_tree(reg),)*];
                let return_ty = <R as IntoNativeResult<'gc>>::return_ty(reg);
                let return_dim = <R as IntoNativeResult<'gc>>::return_dim(reg);
                let path = std::any::type_name_of_val(&self);
                let info = NATIVE_INFO.get(path);
                let meta = lookup_native_info_with_stripped(path, info, |i| i.meta);
                let (doc, param_names) = meta_from_info(meta, 0, parameters.len());
                let src = info.and_then(|i| i.src);
                let (consumes, _, must_use) = grades_from_info(meta, 0, parameters.len());
                let native = make_native(&api.ctx, move |ctx, args| {
                    let mut it = args.iter().copied();
                    $(let $arg = <$arg as LinaType<'gc>>::from_value(
                        ctx,
                        it.next().expect("native called with too few args"),
                    ).map_err(RtErr::from)?;)*
                    self(ctx $(, $arg)*).into_native_result(ctx)
                });
                let link_target = NameLinkTarget::Free {
                    module: module.clone(),
                    name: name.clone(),
                };
                let id = api.library.function(ApiFunction {
                    name,
                    module,
                    parameters,
                    param_dims,
                    param_names,
                    return_ty,
                    return_dim,
                    effects: info.and_then(|i| i.effects),
                    consumes,
                    must_use,
                    doc,
                    validate: info.and_then(|i| i.validator),
                    src,
                    call: (),
                });
                let links = lookup_native_info_with_stripped(path, info, |i| i.links);
                push_native_links_from(api.library, links, link_target);
                api.store_native(id, native);
                id
            }

            #[allow(non_snake_case, unused_variables, unused_mut)]
            fn install_assoc(self, api: &mut Api<'_, 'gc>, recv_ty: Ty, name: String) -> NativeId {
                if api.library.is_callable_only() {
                    let native = make_native(&api.ctx, move |ctx, args| {
                        let mut it = args.iter().copied();
                        $(let $arg = <$arg as LinaType<'gc>>::from_value(
                            ctx,
                            it.next().expect("native called with too few args"),
                        ).map_err(RtErr::from)?;)*
                        self(ctx $(, $arg)*).into_native_result(ctx)
                    });
                    let id = api.library.alloc_callable_slot();
                    if !NATIVE_VALIDATORS.is_empty() {
                        let path = std::any::type_name_of_val(&self);
                        if let Some(&v) = NATIVE_VALIDATORS.get(path) {
                            api.library.record_callable_validator(id, v);
                        }
                    }
                    api.store_native(id, native);
                    return id;
                }
                let reg = api.library.registry();
                let parameters = vec![$(<$arg as LinaType<'gc>>::lina_ty(reg),)*];
                let param_dims = vec![$(<$arg as LinaType<'gc>>::lina_dim_tree(reg),)*];
                let return_ty = <R as IntoNativeResult<'gc>>::return_ty(reg);
                let return_dim = <R as IntoNativeResult<'gc>>::return_dim(reg);
                let path = std::any::type_name_of_val(&self);
                let info = NATIVE_INFO.get(path);
                let meta = lookup_native_info_with_stripped(path, info, |i| i.meta);
                let (doc, param_names) = meta_from_info(meta, 0, parameters.len());
                let src = info.and_then(|i| i.src);
                let (consumes, consumes_recv, must_use) = grades_from_info(meta, 0, parameters.len());
                let native = make_native(&api.ctx, move |ctx, args| {
                    let mut it = args.iter().copied();
                    $(let $arg = <$arg as LinaType<'gc>>::from_value(
                        ctx,
                        it.next().expect("native called with too few args"),
                    ).map_err(RtErr::from)?;)*
                    self(ctx $(, $arg)*).into_native_result(ctx)
                });
                // r[impl lina.const.ctor]
                // A ctor submission promises each field of the receiver
                // comes verbatim from a parameter — verify that against
                // the adt's declared fields now, at registration: a wrong
                // map would silently build a different struct in a
                // user's `const`.
                let ctor = lookup_native_info_with_stripped(path, info, |i| i.ctor).map(|entry| {
                    let fields = ctor_field_names(api, &recv_ty).unwrap_or_else(|| {
                        panic!("ctor `{name}` needs a named-field adt receiver")
                    });
                    if entry.map.is_empty() {
                        assert_eq!(
                            param_names, fields,
                            "#[ctor] `{name}`: parameters must be the receiver's fields, in order"
                        );
                        return (0..fields.len() as u8).collect::<Vec<u8>>();
                    }
                    for &(field, index) in entry.map {
                        assert!(
                            (index as usize) < param_names.len(),
                            "ctor `{name}`: field `{field}` is supplied by a parameter it doesn't have"
                        );
                        assert!(
                            fields.iter().any(|f| f == field),
                            "ctor `{name}`: `{field}` is not a field of its receiver"
                        );
                    }
                    fields
                        .iter()
                        .map(|f| {
                            entry
                                .map
                                .iter()
                                .find(|(name, _)| name == f)
                                .map(|(_, index)| *index)
                                .unwrap_or_else(|| {
                                    panic!("ctor `{name}` doesn't supply field `{f}`")
                                })
                        })
                        .collect()
                });
                let link_target = NameLinkTarget::Method {
                    recv_ty: recv_ty.clone(),
                    name: name.clone(),
                };
                let id = api.library.method(ApiMethod {
                    recv_ty,
                    name,
                    parameters,
                    param_dims,
                    param_names,
                    return_ty,
                    return_dim,
                    takes_self: false,
                    mutates_recv: false,
                    effects: info.and_then(|i| i.effects),
                    consumes,
                    consumes_recv,
                    must_use,
                    ctor,
                    doc,
                    validate: info.and_then(|i| i.validator),
                    src,
                    call: (),
                });
                let links = lookup_native_info_with_stripped(path, info, |i| i.links);
                push_native_links_from(api.library, links, link_target);
                api.store_native(id, native);
                id
            }
        }
    };
}

// something something more tuples
impl_into_fn!();
impl_into_fn!(A);
impl_into_fn!(A, B);
impl_into_fn!(A, B, C);
impl_into_fn!(A, B, C, D);
impl_into_fn!(A, B, C, D, E);
impl_into_fn!(A, B, C, D, E, F1);
impl_into_fn!(A, B, C, D, E, F1, G);
impl_into_fn!(A, B, C, D, E, F1, G, H);

macro_rules! impl_into_method {
    ($($arg:ident),*) => {
        impl<'gc, F, Recv, R $(, $arg)*> IntoMethod<'gc, (Recv, $($arg,)*)> for F
        where
            F: Fn(Ctx<'gc>, Recv $(, $arg)*) -> R + Copy + 'static,
            Recv: LinaType<'gc>,
            $($arg: LinaType<'gc>,)*
            R: IntoNativeResult<'gc>,
        {
            #[allow(non_snake_case, unused_variables, unused_mut)]
            fn install_method(self, api: &mut Api<'_, 'gc>, name: String) -> NativeId {
                if api.library.is_callable_only() {
                    let native = make_native(&api.ctx, move |ctx, args| {
                        let mut it = args.iter().copied();
                        let recv = <Recv as LinaType<'gc>>::from_value(
                            ctx,
                            it.next().expect("native called without receiver"),
                        ).map_err(RtErr::from)?;
                        $(let $arg = <$arg as LinaType<'gc>>::from_value(
                            ctx,
                            it.next().expect("native called with too few args"),
                        ).map_err(RtErr::from)?;)*
                        self(ctx, recv $(, $arg)*).into_native_result(ctx)
                    });
                    let id = api.library.alloc_callable_slot();
                    if !NATIVE_VALIDATORS.is_empty() {
                        let path = std::any::type_name_of_val(&self);
                        if let Some(&v) = NATIVE_VALIDATORS.get(path) {
                            api.library.record_callable_validator(id, v);
                        }
                    }
                    api.store_native(id, native);
                    return id;
                }
                let reg = api.library.registry();
                let recv_ty = <Recv as LinaType<'gc>>::lina_ty(reg)
                    .expect("native method receiver must have a concrete Ty");
                let parameters = vec![$(<$arg as LinaType<'gc>>::lina_ty(reg),)*];
                let param_dims = vec![$(<$arg as LinaType<'gc>>::lina_dim_tree(reg),)*];
                let return_ty = <R as IntoNativeResult<'gc>>::return_ty(reg);
                let return_dim = <R as IntoNativeResult<'gc>>::return_dim(reg);
                let path = std::any::type_name_of_val(&self);
                let info = NATIVE_INFO.get(path);
                let meta = lookup_native_info_with_stripped(path, info, |i| i.meta);
                let (doc, param_names) = meta_from_info(meta, 1, parameters.len());
                let (consumes, consumes_recv, must_use) = grades_from_info(meta, 1, parameters.len());
                let native = make_native(&api.ctx, move |ctx, args| {
                    let mut it = args.iter().copied();
                    let recv = <Recv as LinaType<'gc>>::from_value(
                        ctx,
                        it.next().expect("native called without receiver"),
                    ).map_err(RtErr::from)?;
                    $(let $arg = <$arg as LinaType<'gc>>::from_value(
                        ctx,
                        it.next().expect("native called with too few args"),
                    ).map_err(RtErr::from)?;)*
                    self(ctx, recv $(, $arg)*).into_native_result(ctx)
                });
                let link_target = NameLinkTarget::Method {
                    recv_ty: recv_ty.clone(),
                    name: name.clone(),
                };
                let id = api.library.method(ApiMethod {
                    recv_ty,
                    name,
                    parameters,
                    param_dims,
                    param_names,
                    return_ty,
                    return_dim,
                    takes_self: true,
                    mutates_recv: info.is_some_and(|i| i.mutates_recv),
                    effects: info.and_then(|i| i.effects),
                    consumes,
                    consumes_recv,
                    must_use,
                    ctor: None,
                    doc,
                    validate: info.and_then(|i| i.validator),
                    src: info.and_then(|i| i.src),
                    call: (),
                });
                let links = lookup_native_info_with_stripped(path, info, |i| i.links);
                push_native_links_from(api.library, links, link_target);
                api.store_native(id, native);
                id
            }
        }
    };
}

impl_into_method!();
impl_into_method!(A);
impl_into_method!(A, B);
impl_into_method!(A, B, C);
impl_into_method!(A, B, C, D);
impl_into_method!(A, B, C, D, E);
impl_into_method!(A, B, C, D, E, F1);
impl_into_method!(A, B, C, D, E, F1, G);

fn short_name_of_val<T: ?Sized>(value: &T) -> String {
    let full = std::any::type_name_of_val(value);
    full.rsplit("::").next().unwrap_or(full).to_string()
}

pub fn install_into<'gc, F>(ctx: Ctx<'gc>, install_fn: F) -> Library<()>
where
    F: FnOnce(&mut Api<'_, 'gc>),
{
    let mut library = Library::<()>::new();
    let mut api = Api {
        ctx,
        library: &mut library,
    };
    for reg in inventory::iter::<LinaReg> {
        if reg.phase == LinaReg::PHASE_ADT {
            (reg.register)(&mut api);
        }
    }
    let (natives_before, adts_before) =
        (api.library.native_count(), api.library.adts().len());
    install_fn(&mut api);
    api.library.mark_install_span(natives_before, adts_before);
    for reg in inventory::iter::<LinaReg> {
        if reg.phase != LinaReg::PHASE_ADT {
            (reg.register)(&mut api);
        }
    }
    library
}

/// Fast-path install for verified build-time stdlib compiler images (no host
/// `#[lina]` registrations). Allocates identical `NativeId` / `AdtId` slots
/// and binds runtime callables and `AdtBinding` type-id mappings without
/// initializing `NATIVE_INFO` or allocating `ApiEntry` metadata strings.
pub fn install_into_callable_only<'gc, F>(ctx: Ctx<'gc>, install_fn: F) -> Library<()>
where
    F: FnOnce(&mut Api<'_, 'gc>),
{
    let mut library = Library::<()>::new();
    library.set_callable_only(true);
    let mut api = Api {
        ctx,
        library: &mut library,
    };
    install_fn(&mut api);
    library
}
