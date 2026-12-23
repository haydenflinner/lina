//! The persistent definition-addressed store.
//!
//! One file holds the memo table of one session: query outputs and their
//! reads, the call graph of the last successful revision, the effect flag
//! of each definition, the planned checks and the cached check passes.
//! Parsed modules and indexes are not stored: the next session parses the
//! files again and the outputs cut off.
//!
//! The file is text, one record per line, with a schema line at the start
//! and a blake3 sum at the end. A write goes to a temporary file first and
//! then renames it, so a reader never sees half a file. A file with another
//! schema, another tool, a bad sum or a bad record is removed, and the
//! session starts cold.

// r[impl lina.capillary.persist]
use super::{Fingerprint, Key, MemoEntry, QueryDb, Revision, checks::Row, meta::MemberFacts};
use std::{
    collections::{BTreeMap as Map, BTreeSet as Set},
    io::Write,
    path::Path,
};

/// The first line of every store file. Change it when the format or the
/// meaning of a fingerprint changes.
pub const SCHEMA: &str = "capillary.v1";

/// Where the command line keeps the store, relative to the working folder.
pub const DEFAULT_CACHE: &str = ".lina-cache/capillary.v1";

/// What a load found.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CacheState {
    /// True when a valid store was read.
    pub hit: bool,
    /// Why the session started cold, when a store was there but unusable.
    pub reset: Option<String>,
}

fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c => out.push(c),
        }
    }
    out
}

fn unescape(text: &str) -> Result<String, String> {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('\\') => out.push('\\'),
            Some('t') => out.push('\t'),
            Some('n') => out.push('\n'),
            Some('r') => out.push('\r'),
            _ => return Err("bad escape".into()),
        }
    }
    Ok(out)
}

fn hex(bytes: &Fingerprint) -> String {
    blake3::Hash::from(*bytes).to_hex().to_string()
}

fn unhex(text: &str) -> Result<Fingerprint, String> {
    blake3::Hash::from_hex(text)
        .map(|h| *h.as_bytes())
        .map_err(|_| "bad fingerprint".to_owned())
}

fn flag(text: &str) -> Result<bool, String> {
    match text {
        "0" => Ok(false),
        "1" => Ok(true),
        _ => Err("bad flag".into()),
    }
}

fn number(text: &str) -> Result<u64, String> {
    text.parse().map_err(|_| "bad number".to_owned())
}

fn key_fields(key: &Key) -> Option<(&'static str, &str)> {
    Some(match key {
        Key::Source(name) => ("s", name.as_str()),
        Key::ResolvedScope => ("r", ""),
        Key::ItemSig(name) => ("g", name.as_str()),
        Key::Body(name) => ("b", name.as_str()),
        Key::TypedItem(name) => ("y", name.as_str()),
        Key::EmittedArtifact => ("e", ""),
        Key::Names(name) => ("n", name.as_str()),
        Key::ParsedModule(name) => ("p", name.as_str()),
        Key::Transclusions(_) => return None,
    })
}

fn parse_key(tag: &str, name: &str) -> Result<Key, String> {
    let name = unescape(name)?;
    Ok(match tag {
        "s" => Key::Source(name),
        "r" => Key::ResolvedScope,
        "g" => Key::ItemSig(name),
        "b" => Key::Body(name),
        "y" => Key::TypedItem(name),
        "e" => Key::EmittedArtifact,
        "n" => Key::Names(name),
        "p" => Key::ParsedModule(name),
        _ => return Err("bad key".into()),
    })
}

fn item_name(key: &Key) -> Option<&str> {
    match key {
        Key::ItemSig(name) | Key::Body(name) | Key::TypedItem(name) | Key::Names(name) => {
            Some(name.as_str())
        }
        _ => None,
    }
}

impl QueryDb {
    /// The store text. Only definitions of the last successful revision
    /// are kept, so a long-lived file does not grow without bound.
    pub(super) fn encode(&self, tool: &str) -> String {
        let live: Set<&str> = self.calls.keys().map(String::as_str).collect();
        let mut out = format!("{SCHEMA}\ntool\t{}\n", escape(tool));
        out.push_str(&format!("revision\t{}\n", self.revision.0));
        out.push_str(&format!("script\t{}\n", u8::from(self.script_volatile)));
        for (key, entry) in &self.memo {
            // A parsed module also needs its text, which is not stored.
            if matches!(key, Key::ParsedModule(_)) {
                continue;
            }
            if item_name(key).is_some_and(|name| !live.contains(name)) {
                continue;
            }
            let Some((tag, name)) = key_fields(key) else {
                continue;
            };
            let reads: Vec<_> = entry
                .reads
                .iter()
                .filter_map(|(k, v)| key_fields(k).map(|(t, n)| (t, n, v)))
                .collect();
            out.push_str(&format!(
                "memo\t{tag}\t{}\t{}\t{}\t{}\n",
                escape(name),
                hex(&entry.output),
                entry.changed.0,
                reads.len()
            ));
            for (t, n, v) in reads {
                out.push_str(&format!("read\t{t}\t{}\t{}\n", escape(n), hex(v)));
            }
        }
        for (name, callees) in &self.calls {
            out.push_str("calls\t");
            out.push_str(&escape(name));
            for callee in callees {
                out.push('\t');
                out.push_str(&escape(callee));
            }
            out.push('\n');
        }
        for (name, volatile) in &self.effects {
            if live.contains(name.as_str()) {
                out.push_str(&format!(
                    "effect\t{}\t{}\n",
                    escape(name),
                    u8::from(*volatile)
                ));
            }
        }
        // The effect bits, for the `effects` table of a warm session.
        for (name, fx) in &self.fx {
            if live.contains(name.as_str()) {
                out.push_str(&format!("fx\t{}\t{}\n", escape(name), fx.bits()));
            }
        }
        // The reads of each machine member, for the `machines` tables of a
        // warm session. A call site is two fields: the module and the key
        // of its definition, or `-` and nothing for a site with none.
        for ((module, member), facts) in &self.machines {
            out.push_str(&format!(
                "machine\t{}\t{}\t{}",
                escape(module),
                escape(member),
                u8::from(facts.reads_state)
            ));
            for callee in &facts.callees {
                match callee {
                    Some((module, key)) => {
                        out.push_str(&format!("\t+{}\t{}", escape(module), escape(key)));
                    }
                    None => out.push_str("\t-\t"),
                }
            }
            out.push('\n');
        }
        for row in &self.checks {
            out.push_str(&format!(
                "check\t{}\t{}\t{}\t{}\n",
                escape(&row.name),
                hex(&row.fingerprint),
                u8::from(row.volatile),
                u8::from(row.unique)
            ));
        }
        for (name, fingerprint) in &self.verdicts {
            if self.checks.iter().any(|row| row.name == *name) {
                out.push_str(&format!(
                    "verdict\t{}\t{}\n",
                    escape(name),
                    hex(fingerprint)
                ));
            }
        }
        let sum = hex(blake3::hash(out.as_bytes()).as_bytes());
        out.push_str(&format!("sum\t{sum}\n"));
        out
    }

    /// Read a store text. Any defect is an error: the caller starts cold.
    pub(super) fn decode(text: &str, tool: &str) -> Result<Self, String> {
        let body = text
            .strip_suffix('\n')
            .ok_or_else(|| "truncated".to_owned())?;
        let (body, last) = match body.rfind('\n') {
            Some(at) => (&text[..=at], &body[at + 1..]),
            None => return Err("truncated".into()),
        };
        let sum = last
            .strip_prefix("sum\t")
            .ok_or_else(|| "truncated".to_owned())?;
        if unhex(sum)? != *blake3::hash(body.as_bytes()).as_bytes() {
            return Err("checksum mismatch".into());
        }
        let mut lines = body.lines();
        if lines.next() != Some(SCHEMA) {
            return Err("schema mismatch".into());
        }
        let mut db = QueryDb::default();
        let mut pending: Option<(Key, MemoEntry, usize)> = None;
        let flush = |db: &mut QueryDb, pending: &mut Option<(Key, MemoEntry, usize)>| match pending
            .take()
        {
            Some((key, entry, 0)) => {
                db.memo.insert(key, entry);
                Ok(())
            }
            Some(_) => Err("missing reads".to_owned()),
            None => Ok(()),
        };
        let mut seen_tool = false;
        for line in lines {
            let fields: Vec<&str> = line.split('\t').collect();
            match fields.as_slice() {
                ["tool", name] => {
                    if unescape(name)? != tool {
                        return Err("tool mismatch".into());
                    }
                    seen_tool = true;
                }
                ["revision", n] => db.revision = Revision(number(n)?),
                ["script", v] => db.script_volatile = flag(v)?,
                ["memo", tag, name, output, changed, count] => {
                    flush(&mut db, &mut pending)?;
                    let entry = MemoEntry {
                        reads: Map::new(),
                        output: unhex(output)?,
                        changed: Revision(number(changed)?),
                    };
                    let count = usize::try_from(number(count)?).map_err(|e| e.to_string())?;
                    pending = Some((parse_key(tag, name)?, entry, count));
                }
                ["read", tag, name, value] => match &mut pending {
                    Some((_, entry, left)) if *left > 0 => {
                        entry.reads.insert(parse_key(tag, name)?, unhex(value)?);
                        *left -= 1;
                    }
                    _ => return Err("stray read".into()),
                },
                ["calls", name, callees @ ..] => {
                    flush(&mut db, &mut pending)?;
                    let callees = callees
                        .iter()
                        .map(|c| unescape(c))
                        .collect::<Result<Set<_>, _>>()?;
                    db.calls.insert(unescape(name)?, callees);
                }
                ["effect", name, v] => {
                    flush(&mut db, &mut pending)?;
                    db.effects.insert(unescape(name)?, flag(v)?);
                }
                ["fx", name, bits] => {
                    flush(&mut db, &mut pending)?;
                    let bits = u8::try_from(number(bits)?).map_err(|e| e.to_string())?;
                    db.fx
                        .insert(unescape(name)?, shared::Fx::from_bits_truncate(bits));
                }
                ["machine", module, member, reads, sites @ ..] => {
                    flush(&mut db, &mut pending)?;
                    let mut callees = Vec::new();
                    for site in sites.chunks(2) {
                        callees.push(match site {
                            ["-", ""] => None,
                            [module, key] => {
                                let module = module
                                    .strip_prefix('+')
                                    .ok_or_else(|| "bad machine site".to_owned())?;
                                Some((unescape(module)?, unescape(key)?))
                            }
                            _ => return Err("bad machine site".into()),
                        });
                    }
                    db.machines.insert(
                        (unescape(module)?, unescape(member)?),
                        MemberFacts {
                            reads_state: flag(reads)?,
                            callees,
                        },
                    );
                }
                ["check", name, fingerprint, volatile, unique] => {
                    flush(&mut db, &mut pending)?;
                    db.checks.push(Row {
                        name: unescape(name)?,
                        fingerprint: unhex(fingerprint)?,
                        volatile: flag(volatile)?,
                        unique: flag(unique)?,
                    });
                }
                ["verdict", name, fingerprint] => {
                    flush(&mut db, &mut pending)?;
                    db.verdicts.insert(unescape(name)?, unhex(fingerprint)?);
                }
                _ => return Err("bad record".into()),
            }
        }
        flush(&mut db, &mut pending)?;
        if !seen_tool {
            return Err("missing tool".into());
        }
        Ok(db)
    }

    /// Open the store at `path`. A missing file is a cold start. An unusable
    /// file is removed and the session starts cold. This never panics.
    pub fn load(path: &Path, tool: &str) -> (Self, CacheState) {
        let text = match std::fs::read(path) {
            Ok(bytes) => bytes,
            Err(_) => return (Self::default(), CacheState::default()),
        };
        let decoded = String::from_utf8(text)
            .map_err(|_| "not utf-8".to_owned())
            .and_then(|text| Self::decode(&text, tool));
        match decoded {
            Ok(db) => (
                db,
                CacheState {
                    hit: true,
                    reset: None,
                },
            ),
            Err(reason) => {
                let _ = std::fs::remove_file(path);
                (
                    Self::default(),
                    CacheState {
                        hit: false,
                        reset: Some(reason),
                    },
                )
            }
        }
    }

    /// Write the store to `path` through a temporary file and a rename.
    pub fn save(&self, path: &Path, tool: &str) -> std::io::Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let name = path
            .file_name()
            .map_or_else(|| "capillary".into(), |n| n.to_string_lossy().into_owned());
        let temp = path.with_file_name(format!(".{name}.{}.tmp", std::process::id()));
        let result = (|| {
            let mut file = std::fs::File::create(&temp)?;
            file.write_all(self.encode(tool).as_bytes())?;
            file.sync_all()?;
            std::fs::rename(&temp, path)
        })();
        if result.is_err() {
            let _ = std::fs::remove_file(&temp);
        }
        result
    }
}
