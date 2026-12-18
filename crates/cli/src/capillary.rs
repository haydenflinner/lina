//! The persistent Capillary cache on the command line.
//!
//! `lina check --files` reads and writes the store by default. `lina run
//! --affected` uses the same store to skip checks whose cached pass is still
//! valid. `--cache <path>` moves the store and `--no-cache` turns it off.

use serde_json::{Value, json};
use solve::query::{CacheState, DEFAULT_CACHE, QueryDb, Report};
use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
    time::Instant,
};

/// Where the store lives, or nowhere.
pub struct Cache {
    path: Option<PathBuf>,
}

impl Cache {
    pub fn new(path: Option<PathBuf>, off: bool) -> Self {
        let path = if off {
            None
        } else {
            Some(path.unwrap_or_else(|| PathBuf::from(DEFAULT_CACHE)))
        };
        Self { path }
    }

    pub fn load(&self) -> (QueryDb, CacheState) {
        match &self.path {
            Some(path) => QueryDb::load(path, &tool()),
            None => (QueryDb::default(), CacheState::default()),
        }
    }

    /// Write the store. Returns a note when the write failed.
    pub fn save(&self, db: &QueryDb) -> Option<String> {
        let path = self.path.as_ref()?;
        db.save(path, &tool())
            .err()
            .map(|e| format!("{}: {e}", path.display()))
    }

    fn describe(&self, state: &CacheState, error: Option<&String>) -> Value {
        json!({
            "enabled": self.path.is_some(),
            "path": self.path.as_ref().map(|p| p.display().to_string()),
            "cache_hit": state.hit,
            "reset": state.reset,
            "write_error": error,
        })
    }
}

/// The store is valid only for the binary that wrote it. A different
/// version, size or build time starts the session cold.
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
    format!("lina {} {stamp}", env!("CARGO_PKG_VERSION"))
}

/// `lina check --files`: one query session over the entry files.
pub fn check_files(files: &[PathBuf], stats: bool, cache: &Cache, json: bool) -> i32 {
    let timer = Instant::now();
    let lib = vm::Vm::new().install_library(library::std);
    let workers = std::thread::available_parallelism().map_or(1, usize::from);
    let (mut db, state) = cache.load();
    let report = db.files(files, &lib, workers);
    let error = cache.save(&db);
    let elapsed_ms = timer.elapsed().as_millis();
    if json {
        let mut value: Value =
            serde_json::from_str(&report.json(stats)).unwrap_or_else(|_| json!({}));
        if let Some(object) = value.as_object_mut() {
            object.insert("cache".into(), cache.describe(&state, error.as_ref()));
            object.insert("cache_hit".into(), json!(state.hit));
            object.insert("elapsed_ms".into(), json!(elapsed_ms));
        }
        if let Some(object) = value.get_mut("stats").and_then(Value::as_object_mut) {
            object.insert("cache_hit".into(), json!(state.hit));
            object.insert("elapsed_ms".into(), json!(elapsed_ms));
        }
        println!("{value}");
    } else {
        for diag in &report.diagnostics {
            eprintln!("{}: {}", diag.code, diag.message);
        }
        if let Some(reason) = &state.reset {
            eprintln!("capillary: cache reset ({reason})");
        }
        if let Some(error) = &error {
            eprintln!("capillary: cache not written: {error}");
        }
        if stats {
            println!(
                "{} cache_hit={} elapsed_ms={elapsed_ms}",
                report.stats, state.hit
            );
        }
    }
    i32::from(report.artifact.is_none())
}

/// `lina run --affected`: plan the checks of one script before it runs.
pub struct Affected {
    cache: Cache,
    db: QueryDb,
    state: CacheState,
    report: Report,
}

impl Affected {
    /// `None` when the script is not one file or does not check. The run
    /// then runs every check and reports errors as usual.
    pub fn plan(script: &Path, cache: Cache) -> Option<Self> {
        if !script.is_file() {
            return None;
        }
        let lib = vm::Vm::new().install_library(library::std);
        let workers = std::thread::available_parallelism().map_or(1, usize::from);
        let (mut db, state) = cache.load();
        let report = db.files(&[script.to_path_buf()], &lib, workers);
        report.artifact.as_ref()?;
        Some(Self {
            cache,
            db,
            state,
            report,
        })
    }

    /// The checks whose cached pass the run reuses.
    pub fn reused(&self) -> BTreeSet<String> {
        self.report.stats.reused_checks.iter().cloned().collect()
    }

    /// Keep the passes of this run and write the store.
    pub fn finish(mut self, checks: &[vm::TestResult]) -> Value {
        self.db.record_checks(
            checks
                .iter()
                .map(|c| (c.name.as_str(), !c.failed() && !c.not_reached)),
        );
        let error = self.cache.save(&self.db);
        let stats = &self.report.stats;
        json!({
            "cache": self.cache.describe(&self.state, error.as_ref()),
            "reused_defs": stats.reused_defs,
            "rechecked_defs": stats.checked.len(),
            "cutoff_hits": stats.cutoffs,
            "reused_checks": stats.reused_checks,
            "rerun_checks": stats.rerun_checks,
        })
    }
}
