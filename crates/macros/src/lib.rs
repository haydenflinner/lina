//! Proc-macros for authoring mimas natives from Rust: two attribute macros that split along
//! the conversion-vs-registration line, plus the `LinaEnum` / `LinaStruct` derives.
//!
//! Every native fn the VM calls has to be written in a particular shape (a `Ctx<'gc>` first
//! parameter, gc handles instead of borrowed slices -- see [`convert`]), and *separately* has
//! to be registered into a library so mimas code can find it:
//!
//! - [`macro@native`] does **conversion only**. You register the result yourself with an explicit
//!   `api.add_method(..)` / `api.add_assoc(..)` / `api.add(..)` call. This is what the standard
//!   library's builtin methods (e.g. `array.push`, `int.random`) use, because they attach to a
//!   *receiver `Ty`* the macro can't infer from tokens alone.
//!
//! - [`macro@lina`] does **registration** (plus, for fns, the same conversion). Accepts a free fn,
//!   a struct / enum (emits the derive impls too -- don't also `#[derive]`), a const of a primitive
//!   type, or an inherent impl block (see [`methods`]). Bare `#[lina]` targets the prelude,
//!   `#[lina(foo::bar)]` a module path. Registration is deferred through the [`inventory`] crate
//!   -- see [`register`] and `vm::api::LinaReg`.

use proc_macro::TokenStream;
use proc_macro_crate::{FoundCrate, crate_name};
use proc_macro2::TokenStream as TokenStream2;
use quote::quote;
use syn::{
    DeriveInput, FnArg, Ident, Pat, Token, parse_macro_input, parse_quote, punctuated::Punctuated,
};

mod convert;
mod derive;
mod methods;
mod register;

/// Conversion only -- rewrites a `fn(Ctx<'gc>, ..)` into the shape the VM's `IntoFn` /
/// `IntoMethod` machinery accepts; you register it yourself. For a free fn that should just
/// land in the prelude, use [`macro@lina`] instead and skip the manual `api.add`.
#[proc_macro_attribute]
pub fn native(_attr: TokenStream, item: TokenStream) -> TokenStream {
    let mut input = parse_macro_input!(item as syn::ItemFn);
    let src = src_submission(&input.sig.ident, input.sig.ident.span());
    let effects = match effects_submission(&input.sig.ident, &mut input.attrs) {
        Ok(effects) => effects,
        Err(e) => return e.to_compile_error().into(),
    };
    let ctor = match ctor_submission(
        &input.sig.ident,
        &mut input.attrs,
        &input.sig,
        &input.block,
    ) {
        Ok(ctor) => ctor,
        Err(e) => return e.to_compile_error().into(),
    };
    let links = match links_submission(&input.sig.ident, &mut input.attrs) {
        Ok(links) => links,
        Err(e) => return e.to_compile_error().into(),
    };
    match convert::expand_conversion(&mut input) {
        Ok((_, mutating)) => {
            // `submit!` expands to an unnamed const, which an `impl` block rejects -- the meta
            // submission goes inside the fn body instead, so `#[native]` works on impl methods.
            let params = param_names(&input.sig);
            let grades = match grades(&mut input.attrs, &params) {
                Ok(g) => g,
                Err(e) => return e.to_compile_error().into(),
            };
            let meta = meta_submission(
                &input.sig.ident,
                &params,
                &collect_doc(&input.attrs),
                &grades,
            );
            if let Some(meta) = meta {
                input.block.stmts.insert(0, meta);
            }
            if let Some(links) = links {
                input.block.stmts.insert(0, links);
            }
            let mutates = mutates_submissions(&input.sig.ident, &mutating);
            TokenStream::from(quote!(#input #src #mutates #effects #ctor))
        }
        Err(e) => e.to_compile_error().into(),
    }
}

/// Conversion **and** automatic registration -- no manual `api.add*` call.
///
/// ```ignore
/// #[lina]                       // -> registered into the prelude
/// fn greet(ctx: Ctx<'_>, who: &str) -> String { format!("hi {who}") }
///
/// #[lina(std::fs)]              // -> registered into the `std::fs` module
/// fn read(path: &str) -> Raisable<String> { /* .. */ }
///
/// #[lina]                       // -> methods/assoc fns on a #[lina] adt
/// impl Player { fn damage(&mut self, amount: i64) { /* .. */ } }
/// ```
///
/// There's no `Api` in scope at the definition site, so the call is deferred: the macro emits a
/// wrapper fn holding it plus an `inventory::submit!` -- see [`register`] and
/// `vm::api::LinaReg` for how wrappers are collected at install time.
#[proc_macro_attribute]
pub fn lina(attr: TokenStream, item: TokenStream) -> TokenStream {
    match expand_lina(attr, item) {
        Ok(tokens) => tokens.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

#[proc_macro_derive(LinaEnum, attributes(lina_dim))]
pub fn derive_lina_enum(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    match derive::expand_derive(&input, true) {
        Ok(tokens) => tokens.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

#[proc_macro_derive(LinaStruct, attributes(lina_dim))]
pub fn derive_lina_struct(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    match derive::expand_derive(&input, false) {
        Ok(tokens) => tokens.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

fn expand_lina(attr: TokenStream, item: TokenStream) -> Result<TokenStream2, syn::Error> {
    // `#[lina]` registers into the prelude; `#[lina(foo::bar)]` names a module path
    let module: Option<String> = if attr.is_empty() {
        None
    } else {
        let path: syn::Path = syn::parse(attr)?;
        Some(
            path.segments
                .iter()
                .map(|s| s.ident.to_string())
                .collect::<Vec<_>>()
                .join("::"),
        )
    };

    match syn::parse::<syn::Item>(item)? {
        syn::Item::Fn(mut function) => {
            let src = src_submission(&function.sig.ident, function.sig.ident.span());
            let effects = effects_submission(&function.sig.ident, &mut function.attrs)?;
            let ctor = ctor_submission(
                &function.sig.ident,
                &mut function.attrs,
                &function.sig,
                &function.block,
            )?;
            let links = links_submission(&function.sig.ident, &mut function.attrs)?;
            let (_, mutating) = convert::expand_conversion(&mut function)?;
            let params = param_names(&function.sig);
            let grades = grades(&mut function.attrs, &params)?;
            let meta = meta_submission(
                &function.sig.ident,
                &params,
                &collect_doc(&function.attrs),
                &grades,
            );
            if let Some(meta) = meta {
                function.block.stmts.insert(0, meta);
            }
            if let Some(links) = links {
                function.block.stmts.insert(0, links);
            }
            let mutates = mutates_submissions(&function.sig.ident, &mutating);
            let registration = register::fn_registration(&function.sig.ident, module.as_deref());
            Ok(quote!(#function #registration #src #mutates #effects #ctor))
        }
        // struct / enum: emit the same impls the derives would (so don't *also* `#[derive]`
        // them) plus the `add_adt` submission
        syn::Item::Struct(item) => {
            let di = DeriveInput::from(item);
            let impls = derive::expand_derive(&di, false)?;
            let registration = register::adt_registration(&di.ident, module.as_deref());
            Ok(quote!(#di #impls #registration))
        }
        syn::Item::Enum(item) => {
            let di = DeriveInput::from(item);
            let impls = derive::expand_derive(&di, true)?;
            let registration = register::adt_registration(&di.ident, module.as_deref());
            Ok(quote!(#di #impls #registration))
        }
        syn::Item::Const(item) => {
            let registration = register::const_registration(&item, module.as_deref())?;
            Ok(quote!(#item #registration))
        }
        syn::Item::Impl(block) => {
            if module.is_some() {
                return Err(syn::Error::new_spanned(
                    &block.self_ty,
                    "methods attach to their adt, not a module -- drop the path argument",
                ));
            }
            methods::expand_impl(block)
        }
        other => Err(syn::Error::new_spanned(
            other,
            "`#[lina]` supports free fns, structs, enums, consts, and inherent impl blocks.",
        )),
    }
}

// proc_macro_crate v3 ignores [lib.name] in integration tests -- it returns the sanitized
// package name (`lina_vm`) but the only importable name is the lib name (`vm`).
fn vm_path() -> TokenStream2 {
    if let Ok(found) = crate_name("lina-vm") {
        let name = match found {
            FoundCrate::Itself => "vm",
            FoundCrate::Name(n) if n == "lina_vm" => "vm",
            FoundCrate::Name(n) => {
                let ident = Ident::new(&n, proc_macro2::Span::call_site());
                return quote!(::#ident);
            }
        };
        let ident = Ident::new(name, proc_macro2::Span::call_site());
        return quote!(::#ident);
    }
    if let Ok(FoundCrate::Name(name)) = crate_name("lina") {
        let ident = Ident::new(&name, proc_macro2::Span::call_site());
        return quote!(::#ident::vm);
    }
    quote!(::vm)
}

/// Collects an item's leading `///` doc-comment (each line stripped of the one leading space
/// rustdoc adds). `#[doc = "..."]` is how the compiler desugars `///`, so both spellings work.
fn collect_doc(attrs: &[syn::Attribute]) -> String {
    let mut lines: Vec<String> = Vec::new();
    for attr in attrs {
        if !attr.path().is_ident("doc") {
            continue;
        }
        let syn::Meta::NameValue(nv) = &attr.meta else {
            continue;
        };
        let syn::Expr::Lit(syn::ExprLit {
            lit: syn::Lit::Str(s),
            ..
        }) = &nv.value
        else {
            continue;
        };
        lines.push(
            s.value()
                .strip_prefix(' ')
                .map(str::to_string)
                .unwrap_or_else(|| s.value()),
        );
    }
    lines.join("\n")
}

/// Ships a fn's parameter names and doc-comment to install time keyed by the item's full Rust
/// path, so `vm::api::meta_for` can join them onto the registered `ApiFunction`/`ApiMethod`
/// (whose receiver/module are known only at the `api.add_*` call site, not here). Callers
/// insert the returned statement into the fn's body: `inventory::submit!` expands to an
/// unnamed `const`, which an `impl` block rejects but a fn body accepts.
/// `(consumes, must_use)` from `#[consumes(name, ...)]` / `#[must_use]` helper attrs.
/// `consumes` names resolve to indices into `params` (the caller's choice of name list --
/// for an `#[lina]` impl method it's the declared params with the receiver as `"self"`).
/// `#[consumes]` is drained (rustc wouldn't know it); `#[must_use]` is *kept* so rustc
/// lints the Rust side too -- the same spelling means the same thing on both sides.
pub(crate) fn grades(
    attrs: &mut Vec<syn::Attribute>,
    params: &[String],
) -> Result<(Vec<usize>, bool), syn::Error> {
    let mut consumes = Vec::new();
    let mut must_use = false;
    let mut kept = Vec::with_capacity(attrs.len());
    for attr in std::mem::take(attrs) {
        if attr.path().is_ident("consumes") {
            let names = attr.parse_args_with(Punctuated::<Ident, Token![,]>::parse_terminated)?;
            for name in names {
                let wanted = name.to_string();
                match params.iter().position(|p| p == &wanted) {
                    Some(i) => consumes.push(i),
                    None => {
                        return Err(syn::Error::new_spanned(
                            name,
                            "unknown parameter -- `#[consumes]` names the fn's own params",
                        ));
                    }
                }
            }
        } else {
            if attr.path().is_ident("must_use") {
                must_use = true;
            }
            kept.push(attr);
        }
    }
    *attrs = kept;
    Ok((consumes, must_use))
}

/// Drain `#[alias("...")]` and `#[glyph("...")]` helper attributes and emit
/// a `vm::api::NativeLinks` submission statement suitable for insertion inside
/// the fn body (works in both free fns and `impl` blocks).
pub(crate) fn links_submission(
    fn_ident: &Ident,
    attrs: &mut Vec<syn::Attribute>,
) -> Result<Option<syn::Stmt>, syn::Error> {
    let mut aliases: Vec<String> = Vec::new();
    let mut glyph: Option<String> = None;
    let mut kept = Vec::with_capacity(attrs.len());
    for attr in std::mem::take(attrs) {
        if attr.path().is_ident("alias") {
            let lit: syn::LitStr = attr.parse_args()?;
            let val = lit.value();
            if val.trim().is_empty() {
                return Err(syn::Error::new_spanned(
                    lit,
                    "`#[alias]` takes a non-empty name string",
                ));
            }
            aliases.push(val);
        } else if attr.path().is_ident("glyph") {
            let lit: syn::LitStr = attr.parse_args()?;
            let val = lit.value();
            if glyph.is_some() {
                return Err(syn::Error::new_spanned(
                    lit,
                    "duplicate `#[glyph]` -- each item allows at most one peer glyph",
                ));
            }
            let norm: String = val.chars().filter(|&c| c != '\u{FE0F}').collect();
            if norm.is_empty() || norm.chars().any(char::is_whitespace) || norm.is_ascii() {
                return Err(syn::Error::new_spanned(
                    lit,
                    "`#[glyph]` rejects plain ASCII spellings -- use `#[alias(\"...\")]` instead",
                ));
            }
            glyph = Some(val);
        } else {
            kept.push(attr);
        }
    }
    *attrs = kept;
    if aliases.is_empty() && glyph.is_none() {
        return Ok(None);
    }
    let vm = vm_path();
    let name = fn_ident.to_string();
    let glyph_tok = match glyph {
        Some(g) => quote!(::std::option::Option::Some(#g)),
        None => quote!(::std::option::Option::None),
    };
    Ok(Some(parse_quote! {
        #vm::inventory::submit! {
            #vm::api::NativeLinks {
                path: ::std::concat!(::std::module_path!(), "::", #name),
                aliases: &[#(#aliases),*],
                glyph: #glyph_tok,
            }
        }
    }))
}

fn meta_submission(
    fn_ident: &Ident,
    params: &[String],
    doc: &str,
    (consumes, must_use): &(Vec<usize>, bool),
) -> Option<syn::Stmt> {
    if doc.is_empty() && params.is_empty() && consumes.is_empty() && !must_use {
        return None;
    }
    let vm = vm_path();
    let name = fn_ident.to_string();
    Some(parse_quote! {
        #vm::inventory::submit! {
            #vm::api::NativeMeta {
                path: ::std::concat!(::std::module_path!(), "::", #name),
                parameters: &[#(#params),*],
                doc: #doc,
                consumes: &[#(#consumes),*],
                must_use: #must_use,
            }
        }
    })
}

/// Collects the identifiers used in a function signature's parameters, skipping `ctx`.
fn param_names(sig: &syn::Signature) -> Vec<String> {
    sig.inputs
        .iter()
        .skip(1)
        .map(|arg| match arg {
            FnArg::Typed(t) => match &*t.pat {
                Pat::Ident(i) => i.ident.to_string(),
                _ => "_".to_string(),
            },
            FnArg::Receiver(_) => "self".to_string(),
        })
        .collect()
}

/// Ships the definition site's `file!()`/`line!()` to install time, keyed by `key_ident`'s full
/// Rust path exactly like [`doc_submission`]. `span` locates the recorded line -- a method
/// passes its own ident's span so the link lands on the method, not the generated shim (which
/// `key_ident` names, since install-time lookup happens by `type_name_of_val(&shim)`).
pub(crate) fn src_submission(key_ident: &Ident, span: proc_macro2::Span) -> TokenStream2 {
    let vm = vm_path();
    let name = key_ident.to_string();
    // `submit!` expands to an anonymous `const _` which impl bodies reject -- a named const
    // wrapper keeps it legal there (in-impl `#[native]` methods) without changing behavior.
    let holder = quote::format_ident!("__lina_src_{name}");
    let file = quote::quote_spanned!(span => ::std::file!());
    let line = quote::quote_spanned!(span => ::std::line!());
    quote! {
        #[allow(non_upper_case_globals)]
        const #holder: () = {
            #vm::inventory::submit! {
                #vm::api::NativeSrc {
                    path: ::std::concat!(::std::module_path!(), "::", #name),
                    file: #file,
                    manifest: ::std::env!("CARGO_MANIFEST_DIR"),
                    line: #line,
                }
            }
        };
    }
}

/// Ships a fn's declared effect set to install time keyed by the item's full Rust path, for
/// `vm::api::effects_for` to join onto the registered `ApiFunction`/`ApiMethod` (see
/// `vm::api::NativeEffects`). The `#[effects(...)]` helper attribute is drained from `attrs`
/// so it never reaches rustc. Effect names mirror `shared::Fx`: `doc`, `net`, `rng`,
/// `yield`, `io`, `time`.
///
/// `#[effects]` with no list declares the pure set -- an explicit audit of "does nothing".
pub(crate) fn effects_submission(
    fn_ident: &Ident,
    attrs: &mut Vec<syn::Attribute>,
) -> Result<Option<TokenStream2>, syn::Error> {
    // `yield` is an effect name but a Rust keyword, so effect lists parse with
    // `Ident::parse_any` and compare the unraw text.
    struct EffectIdent(Ident);
    impl syn::parse::Parse for EffectIdent {
        fn parse(input: syn::parse::ParseStream) -> syn::Result<Self> {
            use syn::ext::IdentExt;
            Ok(Self(input.call(Ident::parse_any)?.unraw()))
        }
    }
    let Some(pos) = attrs.iter().position(|a| a.path().is_ident("effects")) else {
        return Ok(None);
    };
    let attr = attrs.remove(pos);
    let names = attr.parse_args_with(Punctuated::<EffectIdent, Token![,]>::parse_terminated)?;
    let names = names.into_iter().map(|n| n.0);
    let mut bits: u8 = 0;
    for name in names {
        bits |= match name.to_string().as_str() {
            "doc" => 1 << 0,
            "net" => 1 << 1,
            "rng" => 1 << 2,
            "yield" => 1 << 3,
            "io" => 1 << 4,
            "time" => 1 << 5,
            "inference" => 1 << 6,
            _ => {
                return Err(syn::Error::new_spanned(
                    name,
                    "unknown effect -- expected one of `doc`, `net`, `rng`, `yield`, `io`, `time`, `inference`",
                ));
            }
        };
    }
    let vm = vm_path();
    let name = fn_ident.to_string();
    Ok(Some(quote! {
        #vm::inventory::submit! {
            #vm::api::NativeEffects {
                path: ::std::concat!(::std::module_path!(), "::", #name),
                effects: #bits,
            }
        }
    }))
}

/// Infers a field constructor from a body that is one struct literal over its parameters —
/// `fn new(x, y) -> Self { Self { x, y } }` — returning each field's supplying parameter in
/// user-facing order (the head `Ctx`/`self` slot excluded, matching `param_names`). A field
/// fed by anything but a bare parameter — a computation, a member access, a `..` rest — is
/// not field packing, so `None`, and the fn stays a runtime call.
fn infer_ctor_map(
    sig: &syn::Signature,
    block: &syn::Block,
) -> Option<Vec<(String, u8)>> {
    let tail = match block.stmts.as_slice() {
        [syn::Stmt::Expr(expr, None)] => Some(expr),
        [syn::Stmt::Expr(syn::Expr::Return(ret), Some(_))] => ret.expr.as_deref(),
        _ => None,
    }?;
    let syn::Expr::Struct(lit) = tail else {
        return None;
    };
    if lit.rest.is_some() {
        return None;
    }
    // user-facing params, in order: a head `Ctx` or `self` slot isn't one
    // (`#[native]` fns may omit `Ctx` — `convert` inserts it — so detect it
    // by type, not position, or the indices shift)
    let params: Vec<String> = sig
        .inputs
        .iter()
        .skip_while(|arg| match arg {
            syn::FnArg::Receiver(_) => true,
            syn::FnArg::Typed(t) => match &*t.ty {
                syn::Type::Path(tp) => tp
                    .path
                    .segments
                    .last()
                    .is_some_and(|s| s.ident == "Ctx"),
                _ => false,
            },
        })
        .filter_map(|arg| match arg {
            syn::FnArg::Typed(t) => match &*t.pat {
                syn::Pat::Ident(i) => Some(i.ident.to_string()),
                _ => None,
            },
            syn::FnArg::Receiver(_) => None,
        })
        .collect();
    lit.fields
        .iter()
        .map(|fv| {
            let syn::Member::Named(field) = &fv.member else {
                return None;
            };
            let syn::Expr::Path(path) = &fv.expr else {
                return None;
            };
            let name = path.path.get_ident()?.to_string();
            let index = params.iter().position(|p| *p == name)? as u8;
            Some((field.to_string(), index))
        })
        .collect()
}

/// Ships a field-constructor declaration to install time keyed by the item's full Rust path,
/// for `vm::api::ctor_entry` to join onto the registered `ApiMethod` (see
/// `vm::api::NativeCtor`). Usually the fn needs no marker: `infer_ctor_map` reads a body that
/// only packs its params into a struct literal and submits the field→param map it found.
/// The explicit `#[ctor]` helper attribute — drained from `attrs` so it never reaches rustc —
/// declares the positional contract (field `i` is arg `i`) for a fn whose body the macro
/// can't see; install verifies names and arity either way, so a `T::f(const…)` call reduces
/// to the struct literal and a `const` may hold one (`mimas.const.ctor`).
pub(crate) fn ctor_submission(
    fn_ident: &Ident,
    attrs: &mut Vec<syn::Attribute>,
    sig: &syn::Signature,
    block: &syn::Block,
) -> Result<Option<TokenStream2>, syn::Error> {
    let map = if let Some(pos) = attrs.iter().position(|a| a.path().is_ident("ctor")) {
        let attr = attrs.remove(pos);
        attr.meta.require_path_only().map_err(|_| {
            syn::Error::new_spanned(&attr, "`#[ctor]` takes no arguments")
        })?;
        Some(Vec::new())
    } else {
        infer_ctor_map(sig, block)
    };
    let Some(map) = map else {
        return Ok(None);
    };
    let vm = vm_path();
    let name = fn_ident.to_string();
    let fields = map.iter().map(|(field, index)| quote!((#field, #index)));
    Ok(Some(quote! {
        #vm::inventory::submit! {
            #vm::api::NativeCtor {
                path: ::std::concat!(::std::module_path!(), "::", #name),
                map: &[#(#fields),*],
            }
        }
    }))
}

/// Ships the indices of `&mut` params to install time keyed by the item's full Rust path, for
/// `vm::api::mutates_recv` to join onto the registered `ApiMethod` (see `vm::api::NativeMutates`).
pub(crate) fn mutates_submissions(fn_ident: &Ident, indices: &[usize]) -> TokenStream2 {
    let vm = vm_path();
    let name = fn_ident.to_string();
    let submissions = indices.iter().map(|index| {
        quote! {
            #vm::inventory::submit! {
                #vm::api::NativeMutates {
                    path: ::std::concat!(::std::module_path!(), "::", #name),
                    index: #index,
                }
            }
        }
    });
    quote!(#(#submissions)*)
}
