//! The editor side of the persistent Capillary cache.
//!
//! A project root whose folder has a `.lina-cache` folder keeps one warm
//! query session. The command line made that folder, so the editor never
//! adds files to a project on its own. Each analysis runs the session over
//! the editor's text and logs which definitions and checks the edit
//! reached. The session loads from `.lina-cache/capillary.lsp.v1` on first
//! use and saves there on shutdown. The editor and the command line use the
//! same store format but separate files: each file is valid only for the
//! binary that wrote it.

use api::Library;
use solve::query::QueryDb;
use std::{
    collections::{BTreeMap, HashMap},
    path::{Path, PathBuf},
};

const STORE: &str = ".lina-cache/capillary.lsp.v1";

fn tool() -> String {
    let stamp = std::env::current_exe()
        .and_then(std::fs::metadata)
        .map(|m| {
            let built = m
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_secs());
            format!("{}:{built}", m.len())
        })
        .unwrap_or_default();
    format!("lina-lsp {} {stamp}", env!("CARGO_PKG_VERSION"))
}

#[derive(Default)]
pub struct Sessions {
    warm: HashMap<PathBuf, (PathBuf, QueryDb)>,
}

impl Sessions {
    /// Run the warm session of `root` over `files`. Returns a log line, or
    /// `None` when the root has no `.lina-cache` folder.
    pub fn refresh(
        &mut self,
        root: &Path,
        files: &[(PathBuf, String)],
        library: &Library<()>,
    ) -> Option<String> {
        if !self.warm.contains_key(root) {
            let folder = if root.is_dir() { root } else { root.parent()? };
            if !folder.join(".lina-cache").is_dir() {
                return None;
            }
            let store = folder.join(STORE);
            let (db, _) = QueryDb::load(&store, &tool());
            self.warm.insert(root.to_path_buf(), (store, db));
        }
        let (_, db) = self.warm.get_mut(root)?;
        let pages: BTreeMap<String, String> = files
            .iter()
            .map(|(path, text)| (path.to_string_lossy().into_owned(), text.clone()))
            .collect();
        let roots: Vec<String> = pages.keys().cloned().collect();
        let report = db.pages(&roots, &pages, library, 1);
        Some(format!("lina-lsp: capillary {}", report.stats))
    }

    /// Write every warm session to its store.
    pub fn save_all(&self) {
        for (store, db) in self.warm.values() {
            if let Err(e) = db.save(store, &tool()) {
                eprintln!("lina-lsp: capillary store not written: {e}");
            }
        }
    }
}
