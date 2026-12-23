//! The compiler tables on the command line.
//!
//! `lina iface` prints the contract of each module. `lina meta tables`
//! prints the nine tables, `lina meta query` prints the rows of one table,
//! and `lina meta lint` runs architecture rules over them. The rules are
//! Lina: `std::meta` holds the rule kinds, and a rules file gives the list.

use serde_json::{Value, json};
use solve::query::{
    QueryDb,
    meta::{Cell, Filter, Row, Tables},
};
use std::{
    cell::RefCell,
    path::{Path, PathBuf},
    rc::Rc,
};

/// The exit code of a command that could not read its input.
const USAGE: i32 = 2;

/// How the tables of a set of paths are read.
#[derive(Clone, Copy, Debug, Default)]
pub struct Gather {
    /// Read `.memex` pages of a folder too.
    pub pages: bool,
    /// Parse only. Calls resolve by name and no effect is inferred.
    pub no_solve: bool,
}

/// The tables with the notes of the modules that did not check.
pub struct Gathered {
    pub tables: Tables,
    pub notes: Vec<String>,
}

fn skipped(entry: &walkdir::DirEntry) -> bool {
    let name = entry.file_name().to_string_lossy();
    entry.depth() > 0
        && entry.file_type().is_dir()
        && (name.starts_with('.') || name == "target" || name == "node_modules")
}

/// The source files of the paths, in a stable order. A folder gives its
/// `.lina` files, and its `.memex` pages when `pages` is set.
pub fn sources(paths: &[PathBuf], pages: bool) -> Result<Vec<PathBuf>, String> {
    let mut out = Vec::new();
    for path in paths {
        if path.is_file() {
            out.push(path.clone());
            continue;
        }
        if !path.is_dir() {
            return Err(format!("{}: no such file or folder", path.display()));
        }
        let walk = walkdir::WalkDir::new(path)
            .sort_by_file_name()
            .into_iter()
            .filter_entry(|entry| !skipped(entry));
        for entry in walk {
            let entry = entry.map_err(|e| e.to_string())?;
            let wanted = match entry.path().extension().and_then(|e| e.to_str()) {
                Some("lina") => true,
                Some("memex") => pages,
                _ => false,
            };
            if wanted && entry.file_type().is_file() {
                out.push(entry.into_path());
            }
        }
    }
    let mut canonical = Vec::new();
    for path in out {
        canonical.push(
            path.canonicalize()
                .map_err(|e| format!("{}: {e}", path.display()))?,
        );
    }
    canonical.sort();
    canonical.dedup();
    Ok(canonical)
}

/// A path below the working folder loses that prefix, so the text is the
/// same on each machine.
fn relative(name: &str, base: &str) -> String {
    name.strip_prefix(base)
        .map_or_else(|| name.to_owned(), str::to_owned)
}

/// Read the tables of the paths. With a solve, each file is the root of
/// its own session: its rows are kept and the rows of its imports are not.
// r[impl lina.meta.tables]
pub fn gather(paths: &[PathBuf], how: Gather) -> Result<Gathered, String> {
    let paths = if paths.is_empty() {
        vec![PathBuf::from(".")]
    } else {
        paths.to_vec()
    };
    let files = sources(&paths, how.pages)?;
    let mut tables = Tables {
        solved: true,
        ..Tables::default()
    };
    let mut notes = Vec::new();
    if how.no_solve {
        let mut db = QueryDb::default();
        let report = db.scan(&files);
        if let Some(diag) = report.diagnostics.first() {
            return Err(format!("{}: {}", diag.code, diag.message));
        }
        tables = db.meta(false);
        // The scan also read the imports. Keep the rows of the paths.
        let wanted: Vec<String> = files
            .iter()
            .map(|file| file.to_string_lossy().into_owned())
            .collect();
        tables.retain_files(|name| wanted.iter().any(|file| file == name));
    } else {
        let lib = vm::Vm::new().install_library(library::std);
        let workers = std::thread::available_parallelism().map_or(1, usize::from);
        for file in &files {
            let root = file.to_string_lossy().into_owned();
            let mut db = QueryDb::default();
            let report = db.files(std::slice::from_ref(file), &lib, workers);
            // A function that calls itself gives no artifact and a solve
            // that passed: the tables read that solve.
            let passed = db.solve_passed();
            if !passed {
                let first = report
                    .diagnostics
                    .first()
                    .map_or_else(String::new, |d| format!(": {}", d.code));
                notes.push(format!("{root}: not checked{first}"));
            }
            let mut rows = db.meta(passed);
            rows.retain_files(|name| name == root);
            if rows.modules.is_empty() {
                // The session stopped before it listed the module.
                let mut db = QueryDb::default();
                db.scan(std::slice::from_ref(file));
                rows = db.meta(false);
            }
            tables.merge(rows);
        }
    }
    let base = std::env::current_dir()
        .ok()
        .and_then(|dir| dir.canonicalize().ok())
        .map(|dir| format!("{}/", dir.to_string_lossy()))
        .unwrap_or_default();
    if !base.is_empty() {
        tables.rename_files(|name| relative(name, &base));
        for note in &mut notes {
            *note = relative(note, &base);
        }
    }
    tables.sort();
    Ok(Gathered { tables, notes })
}

fn fail(json: bool, message: &str) -> i32 {
    if json {
        println!("{}", json!({"ok": false, "error": message}));
    } else {
        eprintln!("{message}");
    }
    USAGE
}

/// `lina iface <file|dir>`: the contract archive of each module.
// r[impl lina.meta.iface]
pub fn iface(paths: &[PathBuf], how: Gather, json: bool) -> i32 {
    let gathered = match gather(paths, how) {
        Ok(gathered) => gathered,
        Err(message) => return fail(json, &message),
    };
    let tables = &gathered.tables;
    if json {
        println!("{}", tables.iface_json());
        return 0;
    }
    for module in &tables.modules {
        println!(
            "module {}  {}",
            module.file,
            &module.hash[..12.min(module.hash.len())]
        );
        for row in tables.fns.iter().filter(|f| f.file == module.file) {
            if row.kind == "check" {
                continue;
            }
            let short = &row.alpha[..12.min(row.alpha.len())];
            println!("  {short}  {}", row.sig);
        }
        for row in tables.structs.iter().filter(|t| t.file == module.file) {
            let public = if row.public { "pub " } else { "" };
            println!("  {:12}  {public}{} {}", "", row.kind, row.name);
        }
    }
    for note in &gathered.notes {
        eprintln!("{note}");
    }
    0
}

/// `lina meta tables`: every table as one JSON object.
pub fn tables(paths: &[PathBuf], how: Gather, json: bool) -> i32 {
    match gather(paths, how) {
        Ok(gathered) => {
            println!("{}", gathered.tables.json());
            0
        }
        Err(message) => fail(json, &message),
    }
}

fn cell_value(cell: &Cell) -> Value {
    match cell {
        Cell::Text(text) => json!(text),
        Cell::Int(n) => json!(n),
        Cell::Flag(flag) => json!(flag),
    }
}

fn row_value(row: &Row) -> Value {
    Value::Object(
        row.iter()
            .map(|(name, cell)| ((*name).to_owned(), cell_value(cell)))
            .collect(),
    )
}

/// `lina meta query <table>`: the rows that every `--where` clause accepts.
pub fn query(
    table: &str,
    filters: &[String],
    select: Option<&str>,
    paths: &[PathBuf],
    how: Gather,
    json: bool,
) -> i32 {
    let mut parsed = Vec::new();
    for clause in filters {
        match Filter::parse(clause) {
            Ok(filter) => parsed.push(filter),
            Err(message) => return fail(json, &message),
        }
    }
    let select: Vec<String> = select
        .unwrap_or("")
        .split(',')
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .map(str::to_owned)
        .collect();
    let gathered = match gather(paths, how) {
        Ok(gathered) => gathered,
        Err(message) => return fail(json, &message),
    };
    let rows = match gathered.tables.query(table, &parsed, &select) {
        Ok(rows) => rows,
        Err(message) => return fail(json, &message),
    };
    if json {
        let rows: Vec<Value> = rows.iter().map(row_value).collect();
        println!(
            "{}",
            json!({
                "ok": true,
                "table": table,
                "solved": gathered.tables.solved,
                "count": rows.len(),
                "rows": rows,
            })
        );
        return 0;
    }
    if let Some(first) = rows.first() {
        let names: Vec<&str> = first.iter().map(|(name, _)| *name).collect();
        println!("{}", names.join("\t"));
    }
    for row in &rows {
        let cells: Vec<String> = row.iter().map(|(_, cell)| cell.text()).collect();
        println!("{}", cells.join("\t"));
    }
    0
}

/// The Lina program that applies the rules. It prints three lines: every
/// finding, the findings above the baseline, and the new baseline text.
fn driver(rules: Option<&str>) -> String {
    let (import, list) = match rules {
        Some(stem) => (
            format!("use \"./{stem}\" as project;\n"),
            "project::rules()",
        ),
        None => (String::new(), "meta::default_rules()"),
    };
    format!(
        "use std::meta;\nuse std::json;\nuse std::sys;\n{import}\
         let m = meta::load(sys::arg(1) ?? \"\")!\n\
         let found = meta::lint(m, {list})\n\
         print(json::encode(found))\n\
         print(json::encode(meta::above_baseline(found, sys::arg(2) ?? \"\")))\n\
         print(json::encode(meta::baseline(found)))\n"
    )
}

/// Run a Lina program from memory and give back the lines it prints.
fn run_lina(entry: &Path, source: String, args: Vec<String>) -> Result<Vec<String>, String> {
    let (mut vm, summary) = crate::build::solve_input(entry, Some(Ok(source)), false, true);
    if summary.had_errors() {
        let mut lines: Vec<String> = summary.errors.iter().map(|e| format!("{e:?}")).collect();
        lines.extend(summary.io_errors.iter().map(ToString::to_string));
        return Err(lines.join("\n"));
    }
    let (stmts, solver, sources, intrinsics) = summary.into_compilation();
    let resolutions = solve::Resolutions::from(solver);
    let mut ir = compile::Ir::new(resolutions, intrinsics);
    ir.lower(&stmts);
    let program = compile::Compiler::new().compile(&mut ir);
    let lines = Rc::new(RefCell::new(Vec::new()));
    let sink = Rc::clone(&lines);
    vm.fixture::<vm::fixtures::Out>()
        .set(move |line| sink.borrow_mut().push(line.to_owned()));
    let mut all = vec![entry.to_string_lossy().into_owned()];
    all.extend(args);
    vm.fixture::<library::ScriptArgs>().set(all);
    vm.load_program(program);
    vm.set_sources(sources);
    vm.run().map_err(|report| format!("{report:?}"))?;
    Ok(lines.take())
}

/// What `lina meta lint` found.
pub struct Linted {
    /// Every finding, as the rules gave it.
    pub all: Vec<Value>,
    /// The findings in files that are above their baseline count.
    pub new: Vec<Value>,
    /// The baseline text of this run: one `file<TAB>count` line per file.
    pub baseline: String,
}

/// Apply the rules to the table text. `rules` is a Lina file with a
/// `pub fn rules() -> [meta::Rule]`. Without it the default rules apply.
// r[impl lina.meta.lint]
pub fn lint_tables(tables: &str, rules: Option<&Path>, kept: &str) -> Result<Linted, String> {
    let (entry, source) = match rules {
        Some(path) => {
            let path = path
                .canonicalize()
                .map_err(|e| format!("{}: {e}", path.display()))?;
            let stem = path
                .file_stem()
                .and_then(|stem| stem.to_str())
                .ok_or_else(|| format!("{}: not a rules file", path.display()))?;
            let folder = path.parent().unwrap_or_else(|| Path::new("."));
            (folder.join("lina-meta-lint.lina"), driver(Some(stem)))
        }
        None => (PathBuf::from("<meta-lint>"), driver(None)),
    };
    let lines = run_lina(&entry, source, vec![tables.to_owned(), kept.to_owned()])?;
    let [all, new, baseline] = lines.as_slice() else {
        return Err(format!(
            "the rules printed {} lines, not 3: do not print in a rules file",
            lines.len()
        ));
    };
    let list = |text: &str| -> Result<Vec<Value>, String> {
        serde_json::from_str(text).map_err(|e| format!("the findings are not JSON: {e}"))
    };
    Ok(Linted {
        all: list(all.as_str())?,
        new: list(new.as_str())?,
        baseline: serde_json::from_str(baseline)
            .map_err(|e| format!("the baseline is not JSON: {e}"))?,
    })
}

fn field<'a>(finding: &'a Value, name: &str) -> &'a str {
    finding.get(name).and_then(Value::as_str).unwrap_or("")
}

fn number(finding: &Value, name: &str) -> u64 {
    finding.get(name).and_then(Value::as_u64).unwrap_or(0)
}

/// `lina meta lint`: exit 1 when a file has more findings than its
/// baseline count. A file that the baseline does not name has the count 0.
pub fn lint(
    paths: &[PathBuf],
    rules: Option<&Path>,
    baseline: Option<&Path>,
    write_baseline: bool,
    how: Gather,
    json: bool,
) -> i32 {
    if write_baseline && baseline.is_none() {
        return fail(json, "--write-baseline needs --baseline <file>");
    }
    let gathered = match gather(paths, how) {
        Ok(gathered) => gathered,
        Err(message) => return fail(json, &message),
    };
    let kept = match baseline {
        Some(path) if !write_baseline => match std::fs::read_to_string(path) {
            Ok(text) => text,
            Err(e) => return fail(json, &format!("{}: {e}", path.display())),
        },
        _ => String::new(),
    };
    let linted = match lint_tables(&gathered.tables.json(), rules, &kept) {
        Ok(linted) => linted,
        Err(message) => return fail(json, &message),
    };
    if let (true, Some(path)) = (write_baseline, baseline) {
        let mut text = linted.baseline.clone();
        if !text.is_empty() {
            text.push('\n');
        }
        if let Err(e) = std::fs::write(path, text) {
            return fail(json, &format!("{}: {e}", path.display()));
        }
    }
    let failing: &[Value] = if write_baseline {
        &[]
    } else {
        linted.new.as_slice()
    };
    if json {
        println!(
            "{}",
            json!({
                "ok": failing.is_empty(),
                "solved": gathered.tables.solved,
                "modules": gathered.tables.modules.len(),
                "count": linted.all.len(),
                "new_count": failing.len(),
                "findings": failing,
                "not_checked": gathered.notes,
                "baseline_written": write_baseline,
            })
        );
        return i32::from(!failing.is_empty());
    }
    for finding in failing {
        println!(
            "{}:{}:{}: [{}] {}",
            field(finding, "file"),
            number(finding, "line"),
            number(finding, "col"),
            field(finding, "rule"),
            field(finding, "message"),
        );
    }
    for note in &gathered.notes {
        eprintln!("{note}");
    }
    let kept_count = linted.all.len() - failing.len();
    eprintln!(
        "{} findings in {} modules: {} new, {} in the baseline",
        linted.all.len(),
        gathered.tables.modules.len(),
        failing.len(),
        kept_count
    );
    i32::from(!failing.is_empty())
}
