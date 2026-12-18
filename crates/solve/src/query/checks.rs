//! Affected checks. Each `check`, `@tests` case and `@test` function gets a
//! fingerprint over its own text, the resolved scope and every definition
//! it can reach. A check whose fingerprint did not change since its last
//! pass can reuse that pass. A failed check always runs again.
//!
//! A check that reaches a host effect (files, network, clocks, randomness,
//! the document, inference or an unaudited native) always runs again. So
//! does a check whose name is not unique in the program, because the runner
//! reports results by name.

// r[impl lina.capillary.affected-checks]
use super::{Fingerprint, Item, Key, QueryDb, Stats};
use std::collections::{BTreeMap as Map, BTreeSet as Set};

/// A check as the index found it.
#[derive(Clone, Debug)]
pub(super) struct Source {
    pub name: String,
    pub text: Fingerprint,
    pub mentions: Set<String>,
}

/// A planned check: its fingerprint for this revision.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Row {
    pub name: String,
    pub fingerprint: Fingerprint,
    pub volatile: bool,
    pub unique: bool,
}

/// True when an effect set can change a check result between two runs of
/// the same code. Suspension alone cannot.
pub(super) fn volatile(fx: shared::Fx) -> bool {
    !fx.difference(shared::Fx::YIELD).is_empty()
}

/// Plan every check of the revision. `top` holds the names that top-level
/// statements mention: checks run after the top level, so they read it.
pub(super) fn plan(
    db: &QueryDb,
    items: &Map<String, Item>,
    sources: &[Source],
    top: &Set<String>,
) -> Vec<Row> {
    let mut by_short: Map<&str, Vec<&str>> = Map::new();
    for (key, item) in items {
        by_short
            .entry(item.short.as_str())
            .or_default()
            .push(key.as_str());
    }
    let named = |names: &Set<String>, work: &mut Vec<String>| {
        for name in names {
            if let Some(keys) = by_short.get(name.as_str()) {
                work.extend(keys.iter().map(|k| (*k).to_owned()));
            }
        }
    };
    let mut counts: Map<&str, usize> = Map::new();
    for source in sources {
        *counts.entry(source.name.as_str()).or_default() += 1;
    }
    let scope = db
        .memo
        .get(&Key::ResolvedScope)
        .map_or([0; 32], |m| m.output);
    let mut rows = Vec::new();
    for source in sources {
        let mut reach = Set::new();
        let mut work = Vec::new();
        named(&source.mentions, &mut work);
        named(top, &mut work);
        while let Some(key) = work.pop() {
            if !reach.insert(key.clone()) {
                continue;
            }
            if let Some(callees) = db.calls.get(&key) {
                work.extend(callees.iter().cloned());
            }
            if let Some(item) = items.get(&key) {
                named(&item.mentions, &mut work);
            }
        }
        let mut hash = blake3::Hasher::new();
        hash.update(b"capillary-check-v1\0");
        hash.update(&source.text);
        hash.update(&scope);
        let mut volatile = db.script_volatile;
        for key in &reach {
            hash.update(key.as_bytes());
            hash.update(b"\0");
            for query in [
                Key::Body(key.clone()),
                Key::ItemSig(key.clone()),
                Key::TypedItem(key.clone()),
            ] {
                hash.update(&db.memo.get(&query).map_or([0; 32], |m| m.output));
            }
            volatile |= db.effects.get(key).copied().unwrap_or(true);
        }
        rows.push(Row {
            name: source.name.clone(),
            fingerprint: *hash.finalize().as_bytes(),
            volatile,
            unique: counts.get(source.name.as_str()) == Some(&1),
        });
    }
    rows
}

/// Sort the planned checks into reused and rerun lists.
pub(super) fn report(db: &QueryDb, stats: &mut Stats) {
    for row in &db.checks {
        let reused =
            row.unique && !row.volatile && db.verdicts.get(&row.name) == Some(&row.fingerprint);
        if reused {
            stats.reused_checks.push(row.name.clone());
        } else {
            stats.rerun_checks.push(row.name.clone());
        }
    }
    stats.reused_checks.sort();
    stats.rerun_checks.sort();
}

impl QueryDb {
    /// Record the results of the checks of the last checked revision. Only a
    /// pass is kept. A failure or a check the run did not reach removes the
    /// cached pass, so that check runs again next time.
    pub fn record_checks<'a>(&mut self, results: impl IntoIterator<Item = (&'a str, bool)>) {
        for (name, passed) in results {
            let row = self.checks.iter().find(|row| row.name == name);
            match row {
                Some(row) if passed && row.unique && !row.volatile => {
                    self.verdicts.insert(name.to_owned(), row.fingerprint);
                }
                _ => {
                    self.verdicts.remove(name);
                }
            }
        }
    }
}
