use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

use api::Library;
use indexmap::IndexMap;
use lsp_types::{
    CodeAction, CodeActionKind, CodeActionResponse, CompletionItem, CompletionResponse, Contents,
    Diagnostic, DocumentHighlight, DocumentSymbol, Hover, InlayHint, InlayHintKind, Label,
    Location, MarkupContent, MarkupKind, Position, Range, TextEdit, Uri, WorkspaceEdit,
};
use parse::{
    NodeId, Stmt, StmtKind, Visitor,
    lex::{Lexer, TokKind},
    walk_stmts,
};
use shared::{FileId, Span, Ty};
use solve::{Resolutions, ResolvedDeclKind, components::DecId};

use crate::source_file::SourceFile;

/// A set of files solved together, the same way `mimas check` treats a directory. A file with no
/// `main.mim` above it is a project of one.
pub struct Project {
    /// In file id order.
    pub files: IndexMap<PathBuf, SourceFile>,
    /// The errors when any file failed to parse or the solve failed.
    pub analysis: Result<Resolutions, Vec<shared::Error>>,
}

impl Project {
    pub fn load(files: Vec<(PathBuf, String)>, library: &Library<()>) -> Self {
        // the full path, like the cli (`file_of` finds an error's file by it)
        let names: Vec<String> = files
            .iter()
            .map(|(path, _)| path.to_string_lossy().into_owned())
            .collect();
        let texts = files.iter().map(|(_, text)| text.as_str());
        let loaded = solve::load_files(names.iter().map(String::as_str).zip(texts), library);
        let files = files
            .into_iter()
            .zip(loaded.asts)
            .map(|((path, text), ast)| (path, SourceFile::new(text, ast)))
            .collect();
        let analysis = if loaded.errors.is_empty() {
            Ok(Resolutions::from(loaded.solver))
        } else {
            Err(loaded.errors)
        };
        Self { files, analysis }
    }

    pub fn hover(&self, path: &Path, position: Position) -> Option<Hover> {
        let resolutions = self.analysis.as_ref().ok()?;
        let file = self.files.get(path)?;
        let offset = file.offset(position)?;
        let (id, span) = file.ast.node_at(offset)?;
        let dec_id = resolutions.node_decs.get(&id).copied();
        let ty = resolutions
            .node_tys
            .get(&id)
            .or_else(|| dec_id.map(|dec| &resolutions.decs[dec].ty))?;

        let text = match dec_id {
            // a type named in a path or literal has no dec of its own, just the adt
            None => match ty {
                Ty::Adt(aid, _) => resolutions.adt_path(*aid),
                ty => ty.display(resolutions),
            },
            Some(dec_id) => {
                let dec = &resolutions.decs[dec_id];
                let (owner, decl) = match (&dec.kind, ty) {
                    (ResolvedDeclKind::Item { takes_self, .. }, Ty::Fn(header)) => {
                        let mut decl =
                            header.signature(&dec.name, *takes_self, resolutions);
                        // the derived write set reads as part of the
                        // signature: `fn tick(t) // writes t.flash`
                        if let Some(ws) = resolutions.fn_writes.get(&dec_id) {
                            let mut parts: Vec<String> = ws
                                .iter()
                                .map(|(pos, path)| {
                                    let name = header
                                        .parameters
                                        .get(*pos as usize)
                                        .and_then(|p| p.name.clone())
                                        .unwrap_or_else(|| format!("arg{pos}"));
                                    if path.is_empty() {
                                        name
                                    } else {
                                        format!("{name}.{}", path.join("."))
                                    }
                                })
                                .collect();
                            parts.sort();
                            parts.dedup();
                            if !parts.is_empty() {
                                decl.push_str(&format!("  // writes {}", parts.join(", ")));
                            }
                        }
                        (resolutions.owner_path(dec_id), decl)
                    }
                    (ResolvedDeclKind::Adt(aid), _) => (String::new(), resolutions.adt_path(*aid)),
                    (ResolvedDeclKind::Constant(_), _) => (
                        resolutions.owner_path(dec_id),
                        format!("const {}: {}", dec.name, ty.display(resolutions)),
                    ),
                    _ => (
                        String::new(),
                        format!("{}: {}", dec.name, ty.display(resolutions)),
                    ),
                };
                if owner.is_empty() {
                    decl
                } else {
                    format!("{owner}\n{decl}")
                }
            }
        };
        let twin_note = dec_id.and_then(|dec| {
            let mut parts = Vec::new();
            if let Some(glyph) = resolutions.dec_glyphs.get(&dec) {
                parts.push(format!("{} ↔ {}", resolutions.decs[dec].name, glyph));
            }
            if let Some(aliases) = resolutions.dec_aliases.get(&dec)
                && !aliases.is_empty()
            {
                let canon = &resolutions.decs[dec].name;
                parts.push(
                    aliases
                        .iter()
                        .map(|a| format!("{a} -> {canon}"))
                        .collect::<Vec<_>>()
                        .join(", "),
                );
            }
            (!parts.is_empty()).then(|| parts.join(" · "))
        });
        let docs = dec_id.and_then(|dec| {
            let declared = resolutions.decs[dec].location;
            let (_, declaring) = self.files.get_index(declared.file_id)?;
            declaring.docs(declared.span)
        });
        let value = match (docs, twin_note) {
            (Some(docs), Some(twin)) => format!("```mimas\n{text}\n```\n\n*{twin}*\n\n---\n\n{docs}"),
            (Some(docs), None) => format!("```mimas\n{text}\n```\n\n---\n\n{docs}"),
            (None, Some(twin)) => format!("```mimas\n{text}\n```\n\n*{twin}*"),
            (None, None) => format!("```mimas\n{text}\n```"),
        };

        Some(Hover {
            contents: Contents::MarkupContent(MarkupContent {
                kind: MarkupKind::Markdown,
                value,
            }),
            range: file.range(span),
        })
    }

    /// Quick-fixes for weak `@alias` references overlapping `range` (replaces
    /// each alias with its canonical spelling). Peer `@glyph` references never
    /// produce quick-fixes.
    pub fn code_actions(&self, path: &Path, range: Range) -> Option<Vec<CodeActionResponse>> {
        let resolutions = self.analysis.as_ref().ok()?;
        let (file_idx, _, file) = self.files.get_full(path)?;
        let req_start = file.offset(range.start)?;
        let req_end = file.offset(range.end)?;
        let uri = Uri::from_file_path(path).ok()?;
        let mut actions = Vec::new();
        for use_site in &resolutions.alias_uses {
            if use_site.location.file_id() != file_idx || use_site.location.span().is_synthetic() {
                continue;
            }
            let span = use_site.location.span();
            if span.end() < req_start || span.start() > req_end {
                continue;
            }
            let Some(edit_range) = file.range(span) else {
                continue;
            };
            let mut changes = HashMap::new();
            changes.insert(
                uri.clone(),
                vec![TextEdit {
                    range: edit_range,
                    new_text: use_site.canonical.clone(),
                }],
            );
            actions.push(CodeActionResponse::CodeAction(CodeAction {
                title: format!(
                    "Replace alias `{}` with `{}`",
                    use_site.alias, use_site.canonical
                ),
                kind: Some(CodeActionKind::QuickFix),
                diagnostics: None,
                is_preferred: Some(true),
                disabled: None,
                edit: Some(WorkspaceEdit {
                    changes: Some(changes),
                    ..Default::default()
                }),
                command: None,
                data: None,
                tags: None,
            }));
        }
        Some(actions)
    }

    /// Completion items at `position`. Weak `@alias` names stay hidden unless
    /// the typed prefix matches them (then rendered as `alias -> canonical`);
    /// peer `@glyph` spellings are surfaced alongside canonical items.
    pub fn completions(&self, path: &Path, position: Position) -> Option<CompletionResponse> {
        let resolutions = self.analysis.as_ref().ok()?;
        let file = self.files.get(path)?;
        let offset = file.offset(position)?;
        let prefix = file.text[..offset]
            .rsplit(|c: char| !c.is_alphanumeric() && c != '_' && !parse::lex::is_symbol_ident(c))
            .next()
            .unwrap_or("");
        let mut items = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for (_, dec) in resolutions.decs.iter() {
            if matches!(dec.kind, ResolvedDeclKind::Item { .. } | ResolvedDeclKind::Constant(_))
                && !dec.name.starts_with("__")
                && seen.insert(dec.name.clone())
                && (prefix.is_empty() || dec.name.starts_with(prefix))
            {
                items.push(CompletionItem {
                    label: dec.name.clone(),
                    ..Default::default()
                });
            }
        }
        for link in resolutions.name_links.values() {
            if link.is_glyph {
                let label = link.spelling.clone();
                if seen.insert(label.clone()) && (prefix.is_empty() || label.starts_with(prefix)) {
                    items.push(CompletionItem {
                        label,
                        detail: Some(format!("{} ↔ {}", link.canonical, link.spelling)),
                        ..Default::default()
                    });
                }
            } else if !prefix.is_empty() && link.spelling.starts_with(prefix) {
                let label = link.spelling.clone();
                if seen.insert(label.clone()) {
                    items.push(CompletionItem {
                        label,
                        detail: Some(format!("{} -> {}", link.spelling, link.canonical)),
                        ..Default::default()
                    });
                }
            }
        }
        Some(CompletionResponse::CompletionItemList(items))
    }

    /// Where the name at `position` was declared.
    pub fn definition(&self, path: &Path, position: Position) -> Option<Location> {
        let (resolutions, dec) = self.dec_at(path, position)?;
        let dec = &resolutions.decs[dec];
        let span = dec.location.span;
        // natives, builtins, and module segments are declared with no source behind them
        if span.is_empty() {
            return None;
        }
        let (target_path, target) = self.files.get_index(dec.location.file_id)?;
        Some(Location {
            uri: Uri::from_file_path(target_path).ok()?,
            range: target.range(span)?,
        })
    }

    /// Every ident in the project that resolves to the same declaration as the one at
    /// `position`, the declaration itself included when `with_declaration`.
    pub fn references(
        &self,
        path: &Path,
        position: Position,
        with_declaration: bool,
    ) -> Option<Vec<Location>> {
        let (resolutions, target) = self.dec_at(path, position)?;
        let declared_at = resolutions.decs[target].location;

        let mut locations = Vec::new();
        for (file_id, (path, file)) in self.files.iter().enumerate() {
            let Ok(uri) = Uri::from_file_path(path) else {
                continue;
            };
            for (id, span) in file.idents() {
                if resolutions.node_decs.get(&id) != Some(&target) {
                    continue;
                }
                let is_declaration = file_id == declared_at.file_id && span == declared_at.span;
                if is_declaration && !with_declaration {
                    continue;
                }
                if let Some(range) = file.range(span) {
                    locations.push(Location {
                        uri: uri.clone(),
                        range,
                    });
                }
            }
        }
        Some(locations)
    }

    /// Every use of the name at `position` within its own file.
    pub fn highlights(&self, path: &Path, position: Position) -> Option<Vec<DocumentHighlight>> {
        let (resolutions, target) = self.dec_at(path, position)?;
        let file = self.files.get(path)?;
        let highlights = file
            .idents()
            .into_iter()
            .filter(|(id, _)| resolutions.node_decs.get(id) == Some(&target))
            .filter_map(|(_, span)| {
                Some(DocumentHighlight {
                    range: file.range(span)?,
                    kind: None,
                })
            })
            .collect();
        Some(highlights)
    }

    /// The range F2 should offer to edit, or nothing when the name can't be renamed.
    pub fn prepare_rename(&self, path: &Path, position: Position) -> Option<Range> {
        let (resolutions, target) = self.dec_at(path, position)?;
        self.family(resolutions, target).ok()?;
        let file = self.files.get(path)?;
        let (_, span) = file.ast.node_at(file.offset(position)?)?;
        file.range(span)
    }

    /// Renames the name at `position` everywhere it appears, or says why it can't.
    pub fn rename(
        &self,
        path: &Path,
        position: Position,
        new_name: &str,
        library: &Library<()>,
    ) -> Result<WorkspaceEdit, String> {
        if !is_identifier(new_name) {
            return Err(format!("`{new_name}` isn't a valid mimas name"));
        }
        let (resolutions, target) = self
            .dec_at(path, position)
            .ok_or("there is nothing to rename here")?;
        let family = self.family(resolutions, target)?;

        // every written occurrence of anything in the family, per file
        let mut spans: Vec<Vec<Span>> = self.files.iter().map(|_| Vec::new()).collect();
        for (file_id, (_, file)) in self.files.iter().enumerate() {
            for (id, span) in file.idents() {
                if resolutions
                    .node_decs
                    .get(&id)
                    .is_some_and(|dec| family.contains(dec))
                {
                    spans[file_id].push(span);
                }
            }
        }

        // the scopes are gone by now, so the check for a name that captures something else is to
        // make the edit and see whether the project still solves
        let probe = self
            .files
            .iter()
            .zip(&spans)
            .map(|((path, file), spans)| (path.clone(), renamed(&file.text, spans, new_name)))
            .collect();
        let probe = Project::load(probe, library);
        let Ok(probed) = probe.analysis.as_ref() else {
            return Err(format!("renaming to `{new_name}` would not compile"));
        };
        if shape(&self.files, resolutions) != shape(&probe.files, probed) {
            return Err(format!(
                "renaming to `{new_name}` would change what another name refers to"
            ));
        }

        let changes = self
            .files
            .iter()
            .zip(&spans)
            .filter(|(_, spans)| !spans.is_empty())
            .filter_map(|((path, file), spans)| {
                let edits = spans
                    .iter()
                    .filter_map(|span| {
                        Some(TextEdit {
                            range: file.range(*span)?,
                            new_text: new_name.to_owned(),
                        })
                    })
                    .collect();
                Some((Uri::from_file_path(path).ok()?, edits))
            })
            .collect();

        return Ok(WorkspaceEdit {
            changes: Some(changes),
            ..Default::default()
        });

        /// Whether the lexer reads this as one plain name.
        fn is_identifier(name: &str) -> bool {
            let mut lexer = Lexer::new(name, 0, "<rename>".to_owned());
            let first = matches!(
                lexer.next().map(|tok| tok.kind),
                Some(TokKind::Ident(lexeme)) if lexeme == name
            );
            first && lexer.next().is_none()
        }

        /// How a project's idents group by what they resolve to, in walk order. Two of these
        /// differ when an edit quietly rebinds a name it didn't touch.
        fn shape(
            files: &IndexMap<PathBuf, SourceFile>,
            resolutions: &Resolutions,
        ) -> Vec<Vec<usize>> {
            files
                .values()
                .map(|file| {
                    let mut seen: HashMap<DecId, usize> = HashMap::new();
                    file.idents()
                        .into_iter()
                        .map(|(id, _)| match resolutions.node_decs.get(&id) {
                            Some(dec) => {
                                let next = seen.len() + 1;
                                *seen.entry(*dec).or_insert(next)
                            }
                            None => 0,
                        })
                        .collect()
                })
                .collect()
        }

        /// `text` with every span replaced. Back to front, so the earlier spans keep their offsets.
        fn renamed(text: &str, spans: &[Span], new_name: &str) -> String {
            let mut spans = spans.to_vec();
            spans.sort_by_key(|span| std::cmp::Reverse(span.start));
            let mut text = text.to_owned();
            for span in spans {
                text.replace_range(span.start..span.end, new_name);
            }
            text
        }
    }

    /// Every dec that has to move with `target`. A pact member brings its whole family: the
    /// pact's own declaration and the matching method on each implementor.
    fn family(&self, resolutions: &Resolutions, target: DecId) -> Result<Vec<DecId>, String> {
        let declared = |dec: &DecId| !resolutions.decs[*dec].location.span.is_empty();
        if !declared(&target) {
            return Err("that name is built in, so there is no mimas source to rename".to_owned());
        }

        let root = resolutions.decs[target].implements.unwrap_or(target);
        let family: Vec<DecId> = resolutions
            .decs
            .iter()
            .filter(|(dec_id, dec)| *dec_id == root || dec.implements == Some(root))
            .map(|(dec_id, _)| dec_id)
            .collect();
        if !family.iter().all(declared) {
            return Err("part of this pact has no mimas source to rename".to_owned());
        }
        Ok(family)
    }

    /// The declaration the name at `position` resolves to.
    fn dec_at(&self, path: &Path, position: Position) -> Option<(&Resolutions, DecId)> {
        let resolutions = self.analysis.as_ref().ok()?;
        let file = self.files.get(path)?;
        let (id, _) = file.ast.node_at(file.offset(position)?)?;
        Some((resolutions, *resolutions.node_decs.get(&id)?))
    }

    /// A `: type` after every `let` in `range` that was written without an annotation.
    pub fn inlay_hints(&self, path: &Path, range: Range) -> Option<Vec<InlayHint>> {
        #[derive(Default)]
        struct Bindings(Vec<(NodeId, Span)>);

        impl Visitor for Bindings {
            fn stmt(&mut self, stmt: &Stmt) {
                let StmtKind::Let(binding) = stmt.kind() else {
                    return;
                };
                if binding.annotation.is_some() {
                    return;
                }
                if let Some(name) = binding.left.as_ident() {
                    self.0.push((name.id, name.location.span));
                }
            }
        }

        let resolutions = self.analysis.as_ref().ok()?;
        let file = self.files.get(path)?;
        let mut bindings = Bindings::default();
        walk_stmts(file.ast.stmts(), &mut bindings);

        let hints = bindings
            .0
            .into_iter()
            .filter_map(|(id, span)| {
                let dec = *resolutions.node_decs.get(&id)?;
                let position = file.range(span)?.end;
                if !(range.start..=range.end).contains(&position) {
                    return None;
                }
                Some(InlayHint {
                    position,
                    label: Label::String(format!(
                        ": {}",
                        resolutions.decs[dec].ty.display(resolutions)
                    )),
                    kind: Some(InlayHintKind::Type),
                    text_edits: None,
                    tooltip: None,
                    padding_left: None,
                    padding_right: None,
                    data: None,
                })
            })
            .collect();
        Some(hints)
    }

    /// The outline of one file, which needs no analysis.
    pub fn symbols(&self, path: &Path) -> Option<Vec<DocumentSymbol>> {
        Some(self.files.get(path)?.symbols())
    }

    /// Every file's diagnostics (an empty list clears what the editor last showed).
    pub fn diagnostics(&self) -> Vec<(Uri, Vec<Diagnostic>)> {
        let errors = self
            .analysis
            .as_ref()
            .err()
            .map(Vec::as_slice)
            .unwrap_or_default();
        self.files
            .iter()
            .enumerate()
            .filter_map(|(file_id, (path, file))| {
                let diagnostics = errors
                    .iter()
                    .filter(|error| self.file_of(error).unwrap_or(0) == file_id)
                    .map(|error| file.diagnostic(error))
                    .collect();
                Some((Uri::from_file_path(path).ok()?, diagnostics))
            })
            .collect()
    }

    /// Which file an error points into, by the name its source was registered under.
    fn file_of(&self, error: &shared::Error) -> Option<FileId> {
        let label = error.labels()?.next()?;
        let contents = error.source_code()?.read_span(label.inner(), 0, 0).ok()?;
        self.files.get_index_of(Path::new(contents.name()?))
    }
}
