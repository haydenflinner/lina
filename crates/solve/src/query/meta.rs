//! Read-only relational tables over a checked workspace.
//!
//! [`QueryDb::meta`] reads the modules of the last revision and gives nine
//! tables: `modules`, `fns`, `structs`, `fields`, `calls`, `effects`,
//! `attrs`, `machines` and `machine_members`. The names, signatures, fields
//! and tags come from the parser. The structural hashes are the alpha
//! fingerprints of the session. The resolved call edges and the inferred
//! effects come from the last solve that passed.
//!
//! A `machine` is one row of `machines`, and each `init`, `step`,
//! `invariant` and `eventually` of it is one row of `machine_members`. A
//! call in the body of a member is a row of `calls` with the ID of the
//! member as its caller. The rows come from the syntax tree, so a machine
//! in a comment, a string or a prose island gives no row.
//!
//! A row holds only text, integers and flags, so a table is a JSON array of
//! flat objects. `std::meta` reads the same text as typed rows, and a
//! dataframe reader takes one table by its name.
//!
//! [`Tables::iface_json`] groups the same rows by module: the contract of a
//! module, for a tool that compares two versions of it.

// r[impl lina.meta.tables]
use super::{Fingerprint, QueryDb, Report, alpha, hex, parse_input, tokens};
use crate::file_uses;
use parse::{
    Access, EqualityOp, Expr, ExprKind, FStringPart, FnRole, Function, Item, ItemKind, Literal,
    LogicalOp, Machine, Member, NodeId, PactItem, StmtKind, UnaryOp, Use, Visitor,
    components::{Binding, PatKind},
    lex::Lexer,
    walk_expr, walk_stmt,
};
use shared::{Fx, Located, json_string as quote};
use std::collections::{BTreeMap as Map, BTreeSet as Set};
use std::path::{Path, PathBuf};

/// The schema name in the first field of the table text.
pub const META_SCHEMA: &str = "lina.meta.v1";

/// The schema name in the first field of a module contract archive.
pub const IFACE_SCHEMA: &str = "lina.iface.v1";

/// The calls that mark code that is not written yet.
pub const HOLES: [&str; 2] = ["todo", "unimplemented"];

/// The table names, in the order of the output.
pub const TABLES: [&str; 9] = [
    "modules",
    "fns",
    "structs",
    "fields",
    "calls",
    "effects",
    "attrs",
    "machines",
    "machine_members",
];

/// The kinds of a definition that carries a tag, as the `def_kind` column
/// of `attrs` has them: the `kind` of a `fns` row (`fn`, `multi`, `method`,
/// `impl`), the `kind` of a `structs` row (`struct`, `enum`, `pact`),
/// `field` for a field of a struct, `machine`, and `module` for a tag
/// that is on no definition.
pub const DEF_KINDS: [&str; 10] = [
    "fn", "multi", "method", "impl", "struct", "enum", "pact", "field", "machine", "module",
];

/// The kinds of the members of a machine, as the `kind` column has them.
pub const MEMBER_KINDS: [&str; 4] = ["init", "step", "invariant", "eventually"];

/// One value of a row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Cell {
    Text(String),
    Int(usize),
    Flag(bool),
}

impl Cell {
    /// The value as a filter compares it: text as written, a number in
    /// decimal, a flag as `true` or `false`.
    pub fn text(&self) -> String {
        match self {
            Cell::Text(s) => s.clone(),
            Cell::Int(n) => n.to_string(),
            Cell::Flag(b) => b.to_string(),
        }
    }

    fn json(&self) -> String {
        match self {
            Cell::Text(s) => quote(s),
            Cell::Int(n) => n.to_string(),
            Cell::Flag(b) => b.to_string(),
        }
    }
}

/// One row as its columns in order.
pub type Row = Vec<(&'static str, Cell)>;

fn text(s: &str) -> Cell {
    Cell::Text(s.to_owned())
}

fn id(file: &str, key: &str) -> String {
    format!("{file}::{key}")
}

/// One module: a file or a page.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct ModuleRow {
    pub file: String,
    /// The content hash: comments and blank space do not change it.
    pub hash: String,
    /// False when the parser reported an error in the module.
    pub solved: bool,
    /// The files of the workspace and the library modules it imports.
    pub imports: Vec<String>,
    /// String literals of the top level that look like JavaScript.
    pub js_strings: usize,
}

/// One function, method or check.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct FnRow {
    pub file: String,
    /// The name inside the module: `step`, `Type::method` or `check@4:7`.
    pub key: String,
    pub name: String,
    /// The type of an `impl` block, or nothing.
    pub owner: String,
    /// `fn`, `multi`, `method`, `impl` or `check`.
    pub kind: &'static str,
    pub public: bool,
    pub sig: String,
    pub params: String,
    pub ret: String,
    pub line: usize,
    pub col: usize,
    /// The line of the last token. It is not a column of the table.
    pub end_line: usize,
    /// The structural ID: the signature and body hashes together.
    pub alpha: String,
    pub sig_hash: String,
    pub body_hash: String,
    pub test: bool,
    /// String literals of the body that look like JavaScript.
    pub js_strings: usize,
}

/// One struct, enum or pact.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct TypeRow {
    pub file: String,
    pub name: String,
    /// `struct`, `enum` or `pact`.
    pub kind: &'static str,
    pub public: bool,
    pub params: String,
    pub line: usize,
    pub col: usize,
}

/// One field of a struct, variant of an enum or member of a pact.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct FieldRow {
    pub file: String,
    pub owner: String,
    pub index: usize,
    pub name: String,
    pub ty: String,
    /// `field`, `variant`, `fn`, `const`, `type` or `law`.
    pub kind: &'static str,
    pub public: bool,
}

/// One call. `resolved` is true when the callee is a definition of the
/// workspace.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct CallRow {
    pub file: String,
    pub caller: String,
    pub line: usize,
    pub col: usize,
    /// The callee as written: `step`, `kit::step`, or a method name.
    pub callee: String,
    pub callee_file: String,
    pub callee_key: String,
    pub resolved: bool,
    /// Arguments that are string literals.
    pub str_args: usize,
}

/// One effect of a definition.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct EffectRow {
    pub file: String,
    pub def: String,
    /// `declared` for a name in `needs`, `inferred` for a bit of the solve.
    pub kind: &'static str,
    pub effect: String,
}

/// One tag on a definition. A spec link in a comment is the tag `r.impl`
/// or `r.verify`. A tag on the module itself has an empty `def`.
///
/// `def` alone does not name one definition: a function, a type and a
/// machine of one file can share a name, and then they share the ID
/// `FILE::NAME`. `def_kind` says which of them carries the tag.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct AttrRow {
    pub file: String,
    pub def: String,
    /// What the definition is: one of [`DEF_KINDS`].
    pub def_kind: &'static str,
    pub index: usize,
    pub name: String,
    pub args: String,
    pub line: usize,
}

/// One `machine` declaration.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct MachineRow {
    pub file: String,
    pub line: usize,
    pub col: usize,
    pub name: String,
    /// The state type as written.
    pub state: String,
    /// The bound of the search on distinct states: the declared one, or
    /// the default of Lina when the machine declares none.
    pub max_states: usize,
    /// The bound of the search on depth, declared or default.
    pub max_depth: usize,
    /// True when the machine has a `max_states:` clause.
    pub max_states_declared: bool,
    /// True when the machine has a `max_depth:` clause.
    pub max_depth_declared: bool,
    /// True when the solver passed this revision and read each member: the
    /// call edges and `reads_state` of the members are then the names that
    /// the solver resolved. False when they are a reading of the syntax
    /// alone.
    pub solved: bool,
}

/// One member of a machine: an `init`, a `step`, an `invariant` or an
/// `eventually`.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct MemberRow {
    pub file: String,
    /// The name of the machine.
    pub machine: String,
    pub line: usize,
    pub col: usize,
    /// One of [`MEMBER_KINDS`].
    pub kind: &'static str,
    /// The name of the member. An `init` with no label has the name that
    /// Lina gives it: `init`, then `init_1`, `init_2`.
    pub name: String,
    /// True when the body reads the state parameter of the member. A local
    /// that has the name of the parameter is not the parameter. An `init`
    /// has no parameter, so it is false.
    pub reads_state: bool,
    /// True when the syntax of an `invariant` or an `eventually` shows that
    /// its result is `true` on every state. See [`constant_result`].
    pub constant_true: bool,
}

/// The nine tables.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Tables {
    /// False when the last solve failed: the syntactic columns are whole,
    /// and the resolved calls and inferred effects are from an older solve
    /// or absent.
    pub solved: bool,
    pub modules: Vec<ModuleRow>,
    pub fns: Vec<FnRow>,
    pub structs: Vec<TypeRow>,
    pub fields: Vec<FieldRow>,
    pub calls: Vec<CallRow>,
    pub effects: Vec<EffectRow>,
    pub attrs: Vec<AttrRow>,
    pub machines: Vec<MachineRow>,
    pub machine_members: Vec<MemberRow>,
}

impl ModuleRow {
    fn cells(&self) -> Row {
        vec![
            ("file", text(&self.file)),
            ("hash", text(&self.hash)),
            ("solved", Cell::Flag(self.solved)),
            ("imports", Cell::Text(self.imports.join(","))),
            ("js_strings", Cell::Int(self.js_strings)),
        ]
    }
}

impl FnRow {
    /// The definition ID: the module and the name inside it.
    pub fn id(&self) -> String {
        id(&self.file, &self.key)
    }

    fn cells(&self) -> Row {
        vec![
            ("id", Cell::Text(self.id())),
            ("file", text(&self.file)),
            ("name", text(&self.name)),
            ("owner", text(&self.owner)),
            ("kind", text(self.kind)),
            ("public", Cell::Flag(self.public)),
            ("sig", text(&self.sig)),
            ("params", text(&self.params)),
            ("ret", text(&self.ret)),
            ("line", Cell::Int(self.line)),
            ("col", Cell::Int(self.col)),
            ("alpha", text(&self.alpha)),
            ("sig_hash", text(&self.sig_hash)),
            ("body_hash", text(&self.body_hash)),
            ("test", Cell::Flag(self.test)),
            ("js_strings", Cell::Int(self.js_strings)),
        ]
    }
}

impl TypeRow {
    fn cells(&self) -> Row {
        vec![
            ("id", Cell::Text(id(&self.file, &self.name))),
            ("file", text(&self.file)),
            ("name", text(&self.name)),
            ("kind", text(self.kind)),
            ("public", Cell::Flag(self.public)),
            ("params", text(&self.params)),
            ("line", Cell::Int(self.line)),
            ("col", Cell::Int(self.col)),
        ]
    }
}

impl FieldRow {
    fn cells(&self) -> Row {
        vec![
            ("owner", Cell::Text(id(&self.file, &self.owner))),
            ("name", text(&self.name)),
            ("type", text(&self.ty)),
            ("kind", text(self.kind)),
            ("public", Cell::Flag(self.public)),
            ("index", Cell::Int(self.index)),
        ]
    }
}

impl CallRow {
    /// The ID of the callee, or nothing when the call is not resolved.
    pub fn callee_id(&self) -> String {
        if self.resolved {
            id(&self.callee_file, &self.callee_key)
        } else {
            String::new()
        }
    }

    fn cells(&self) -> Row {
        vec![
            ("caller", Cell::Text(id(&self.file, &self.caller))),
            ("file", text(&self.file)),
            ("callee", text(&self.callee)),
            ("callee_id", Cell::Text(self.callee_id())),
            ("resolved", Cell::Flag(self.resolved)),
            ("line", Cell::Int(self.line)),
            ("col", Cell::Int(self.col)),
            ("str_args", Cell::Int(self.str_args)),
        ]
    }
}

impl EffectRow {
    fn cells(&self) -> Row {
        vec![
            ("def", Cell::Text(id(&self.file, &self.def))),
            ("effect", text(&self.effect)),
            ("kind", text(self.kind)),
        ]
    }
}

impl AttrRow {
    fn def_id(&self) -> String {
        if self.def.is_empty() {
            String::new()
        } else {
            id(&self.file, &self.def)
        }
    }

    fn cells(&self) -> Row {
        vec![
            ("def", Cell::Text(self.def_id())),
            ("def_kind", text(self.def_kind)),
            ("name", text(&self.name)),
            ("args", text(&self.args)),
            ("index", Cell::Int(self.index)),
            ("file", text(&self.file)),
            ("line", Cell::Int(self.line)),
        ]
    }
}

impl MachineRow {
    /// The machine ID: the module and the name of the machine.
    pub fn id(&self) -> String {
        id(&self.file, &self.name)
    }

    fn cells(&self) -> Row {
        vec![
            ("id", Cell::Text(self.id())),
            ("file", text(&self.file)),
            ("name", text(&self.name)),
            ("line", Cell::Int(self.line)),
            ("col", Cell::Int(self.col)),
            ("state", text(&self.state)),
            ("max_states", Cell::Int(self.max_states)),
            ("max_depth", Cell::Int(self.max_depth)),
            ("max_states_declared", Cell::Flag(self.max_states_declared)),
            ("max_depth_declared", Cell::Flag(self.max_depth_declared)),
            ("solved", Cell::Flag(self.solved)),
        ]
    }
}

/// The name of a member inside its module: `Machine::kind::name`. The kind
/// is part of it because a step and a property can have one name.
pub fn member_key(machine: &str, kind: &str, name: &str) -> String {
    format!("{machine}::{kind}::{name}")
}

impl MemberRow {
    /// The name inside the module, which is the `caller` of its call rows.
    pub fn key(&self) -> String {
        member_key(&self.machine, self.kind, &self.name)
    }

    /// The member ID: the module, the machine, the kind and the name.
    pub fn id(&self) -> String {
        id(&self.file, &self.key())
    }

    fn cells(&self) -> Row {
        vec![
            ("machine", Cell::Text(id(&self.file, &self.machine))),
            ("id", Cell::Text(self.id())),
            ("kind", text(self.kind)),
            ("name", text(&self.name)),
            ("file", text(&self.file)),
            ("line", Cell::Int(self.line)),
            ("col", Cell::Int(self.col)),
            ("reads_state", Cell::Flag(self.reads_state)),
            ("constant_true", Cell::Flag(self.constant_true)),
        ]
    }
}

/// One comparison of a filter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Test {
    Equal,
    NotEqual,
    Contains,
}

/// One `--where` clause: `col=value`, `col!=value` or `col~part`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Filter {
    column: String,
    test: Test,
    value: String,
}

impl Filter {
    /// Read `col=value`, `col!=value` (not equal) or `col~part` (contains).
    pub fn parse(clause: &str) -> Result<Self, String> {
        let found = [
            ("!=", Test::NotEqual),
            ("~", Test::Contains),
            ("=", Test::Equal),
        ]
        .into_iter()
        .filter_map(|(mark, test)| clause.find(mark).map(|at| (at, mark, test)))
        .min_by_key(|(at, mark, _)| (*at, std::cmp::Reverse(mark.len())));
        let Some((at, mark, test)) = found else {
            return Err(format!(
                "`{clause}` is not a filter: write col=value, col!=value or col~part"
            ));
        };
        let column = clause[..at].trim();
        if column.is_empty() {
            return Err(format!("`{clause}` names no column"));
        }
        Ok(Self {
            column: column.to_owned(),
            test,
            value: clause[at + mark.len()..].trim().to_owned(),
        })
    }

    fn accepts(&self, row: &Row) -> Result<bool, String> {
        let Some((_, cell)) = row.iter().find(|(name, _)| *name == self.column) else {
            let names: Vec<_> = row.iter().map(|(name, _)| *name).collect();
            return Err(format!(
                "no column `{}`: the columns are {}",
                self.column,
                names.join(", ")
            ));
        };
        let have = cell.text();
        Ok(match self.test {
            Test::Equal => have == self.value,
            Test::NotEqual => have != self.value,
            Test::Contains => have.contains(&self.value),
        })
    }
}

fn row_json(row: &Row) -> String {
    let fields: Vec<_> = row
        .iter()
        .map(|(name, cell)| format!("{}:{}", quote(name), cell.json()))
        .collect();
    format!("{{{}}}", fields.join(","))
}

/// The rows as one JSON array.
pub fn rows_json(rows: &[Row]) -> String {
    let rows: Vec<_> = rows.iter().map(row_json).collect();
    format!("[{}]", rows.join(","))
}

fn strings(items: &[String]) -> String {
    let items: Vec<_> = items.iter().map(|s| quote(s)).collect();
    format!("[{}]", items.join(","))
}

fn object(fields: &[(&str, String)]) -> String {
    let fields: Vec<_> = fields
        .iter()
        .map(|(name, value)| format!("{}:{value}", quote(name)))
        .collect();
    format!("{{{}}}", fields.join(","))
}

fn array(items: Vec<String>) -> String {
    format!("[{}]", items.join(","))
}

impl Tables {
    /// The rows of one table, or `None` for an unknown name.
    pub fn rows(&self, table: &str) -> Option<Vec<Row>> {
        Some(match table {
            "modules" => self.modules.iter().map(ModuleRow::cells).collect(),
            "fns" => self.fns.iter().map(FnRow::cells).collect(),
            "structs" => self.structs.iter().map(TypeRow::cells).collect(),
            "fields" => self.fields.iter().map(FieldRow::cells).collect(),
            "calls" => self.calls.iter().map(CallRow::cells).collect(),
            "effects" => self.effects.iter().map(EffectRow::cells).collect(),
            "attrs" => self.attrs.iter().map(AttrRow::cells).collect(),
            "machines" => self.machines.iter().map(MachineRow::cells).collect(),
            "machine_members" => self.machine_members.iter().map(MemberRow::cells).collect(),
            _ => return None,
        })
    }

    /// The rows of `table` that every filter accepts, with the `select`
    /// columns in the order given, or every column when `select` is empty.
    pub fn query(
        &self,
        table: &str,
        filters: &[Filter],
        select: &[String],
    ) -> Result<Vec<Row>, String> {
        let rows = self
            .rows(table)
            .ok_or_else(|| format!("no table `{table}`: the tables are {}", TABLES.join(", ")))?;
        let mut out = Vec::new();
        for row in rows {
            let mut keep = true;
            for filter in filters {
                keep &= filter.accepts(&row)?;
            }
            if !keep {
                continue;
            }
            if select.is_empty() {
                out.push(row);
                continue;
            }
            let mut picked = Row::new();
            for name in select {
                let Some(cell) = row.iter().find(|(column, _)| *column == name.as_str()) else {
                    let names: Vec<_> = row.iter().map(|(column, _)| *column).collect();
                    return Err(format!(
                        "no column `{name}`: the columns are {}",
                        names.join(", ")
                    ));
                };
                picked.push(cell.clone());
            }
            out.push(picked);
        }
        Ok(out)
    }

    /// Every table as one JSON object. The text is the same for the same
    /// sources: the rows are sorted and no time or path of the machine is in
    /// it.
    pub fn json(&self) -> String {
        let mut fields = vec![
            ("schema", quote(META_SCHEMA)),
            ("solved", self.solved.to_string()),
        ];
        for table in TABLES {
            fields.push((table, rows_json(&self.rows(table).unwrap_or_default())));
        }
        object(&fields)
    }

    /// The calls of `todo` and `unimplemented` that no definition of the
    /// workspace resolves: the holes that `--deny-todo` refuses.
    // r[impl lina.test.deny-todo]
    pub fn holes(&self) -> Vec<&CallRow> {
        self.calls
            .iter()
            .filter(|call| !call.resolved && HOLES.contains(&call.callee.as_str()))
            .collect()
    }

    /// The functions with this name, `Type::name` key or ID.
    pub fn named(&self, name: &str) -> Vec<&FnRow> {
        self.fns
            .iter()
            .filter(|f| f.kind != "check" && (f.name == name || f.key == name || f.id() == name))
            .collect()
    }

    /// The names of the checks and tests that can reach the function
    /// `name` through the call table, or `None` when no function has that
    /// name. A call that is not resolved counts when it has the name of a
    /// reached function: a check too many is safe, and a check too few is
    /// not.
    // r[impl lina.test.only]
    pub fn checks_reaching(&self, name: &str) -> Option<Set<String>> {
        let targets = self.named(name);
        if targets.is_empty() {
            return None;
        }
        let mut reached: Set<(&str, &str)> = targets
            .iter()
            .map(|f| (f.file.as_str(), f.key.as_str()))
            .collect();
        let mut names: Set<&str> = targets.iter().map(|f| f.name.as_str()).collect();
        loop {
            let before = reached.len();
            for call in &self.calls {
                let hit = if call.resolved {
                    reached.contains(&(call.callee_file.as_str(), call.callee_key.as_str()))
                } else {
                    let short = call.callee.rsplit("::").next().unwrap_or(&call.callee);
                    names.contains(short)
                };
                if hit && reached.insert((call.file.as_str(), call.caller.as_str())) {
                    let short = call.caller.rsplit("::").next().unwrap_or(&call.caller);
                    names.insert(short);
                }
            }
            if reached.len() == before {
                break;
            }
        }
        Some(
            self.fns
                .iter()
                .filter(|f| f.kind == "check" || f.test)
                .filter(|f| reached.contains(&(f.file.as_str(), f.key.as_str())))
                .map(|f| f.name.clone())
                .collect(),
        )
    }

    /// Put the rows in their stable order and drop repeated rows.
    pub fn sort(&mut self) {
        self.modules.sort();
        self.modules.dedup_by(|a, b| a.file == b.file);
        self.fns.sort();
        self.fns.dedup_by(|a, b| a.file == b.file && a.key == b.key);
        self.structs.sort();
        self.structs.dedup();
        self.fields.sort();
        self.fields.dedup();
        self.calls.sort();
        self.calls.dedup();
        self.effects.sort();
        self.effects.dedup();
        self.attrs.sort();
        self.attrs.dedup();
        // Two machines of one name in a file stay two rows: a reader counts
        // them.
        self.machines.sort();
        self.machines.dedup();
        self.machine_members.sort();
        self.machine_members.dedup();
    }

    /// Add the rows of another session.
    pub fn merge(&mut self, other: Tables) {
        self.solved &= other.solved;
        self.modules.extend(other.modules);
        self.fns.extend(other.fns);
        self.structs.extend(other.structs);
        self.fields.extend(other.fields);
        self.calls.extend(other.calls);
        self.effects.extend(other.effects);
        self.attrs.extend(other.attrs);
        self.machines.extend(other.machines);
        self.machine_members.extend(other.machine_members);
    }

    /// Keep only the rows of the modules that `keep` accepts.
    pub fn retain_files(&mut self, keep: impl Fn(&str) -> bool) {
        self.modules.retain(|row| keep(&row.file));
        self.fns.retain(|row| keep(&row.file));
        self.structs.retain(|row| keep(&row.file));
        self.fields.retain(|row| keep(&row.file));
        self.calls.retain(|row| keep(&row.file));
        self.effects.retain(|row| keep(&row.file));
        self.attrs.retain(|row| keep(&row.file));
        self.machines.retain(|row| keep(&row.file));
        self.machine_members.retain(|row| keep(&row.file));
    }

    /// Give each module another name, for example a path relative to a
    /// folder in place of an absolute path.
    pub fn rename_files(&mut self, name: impl Fn(&str) -> String) {
        for row in &mut self.modules {
            row.file = name(&row.file);
            for import in &mut row.imports {
                *import = name(import);
            }
        }
        for row in &mut self.fns {
            row.file = name(&row.file);
        }
        for row in &mut self.structs {
            row.file = name(&row.file);
        }
        for row in &mut self.fields {
            row.file = name(&row.file);
        }
        for row in &mut self.calls {
            row.file = name(&row.file);
            if row.resolved {
                row.callee_file = name(&row.callee_file);
            }
        }
        for row in &mut self.effects {
            row.file = name(&row.file);
        }
        for row in &mut self.attrs {
            row.file = name(&row.file);
        }
        for row in &mut self.machines {
            row.file = name(&row.file);
        }
        for row in &mut self.machine_members {
            row.file = name(&row.file);
        }
    }

    fn fn_json(&self, row: &FnRow) -> String {
        let of = |kind: &str| -> Vec<String> {
            self.effects
                .iter()
                .filter(|e| e.file == row.file && e.def == row.key && e.kind == kind)
                .map(|e| e.effect.clone())
                .collect()
        };
        let mut calls: Vec<String> = self
            .calls
            .iter()
            .filter(|c| c.file == row.file && c.caller == row.key && c.resolved)
            .map(CallRow::callee_id)
            .collect();
        calls.sort();
        calls.dedup();
        object(&[
            ("id", quote(&row.id())),
            ("name", quote(&row.name)),
            ("owner", quote(&row.owner)),
            ("kind", quote(row.kind)),
            ("public", row.public.to_string()),
            ("sig", quote(&row.sig)),
            ("params", quote(&row.params)),
            ("ret", quote(&row.ret)),
            ("needs", strings(&of("declared"))),
            ("effects", strings(&of("inferred"))),
            ("alpha", quote(&row.alpha)),
            ("sig_hash", quote(&row.sig_hash)),
            ("body_hash", quote(&row.body_hash)),
            ("attrs", self.attrs_json(&row.file, &row.key, row.kind)),
            ("calls", strings(&calls)),
            ("test", row.test.to_string()),
            ("line", row.line.to_string()),
            ("col", row.col.to_string()),
        ])
    }

    /// The tags of one definition. The kind parts a function, a type and a
    /// machine that share a name.
    fn attrs_json(&self, file: &str, def: &str, def_kind: &str) -> String {
        array(
            self.attrs
                .iter()
                .filter(|a| a.file == file && a.def == def && a.def_kind == def_kind)
                .map(|a| object(&[("name", quote(&a.name)), ("args", quote(&a.args))]))
                .collect(),
        )
    }

    fn type_json(&self, row: &TypeRow) -> String {
        let fields = self
            .fields
            .iter()
            .filter(|f| f.file == row.file && f.owner == row.name)
            .map(|f| {
                object(&[
                    ("name", quote(&f.name)),
                    ("type", quote(&f.ty)),
                    ("kind", quote(f.kind)),
                    ("public", f.public.to_string()),
                    (
                        "attrs",
                        self.attrs_json(&row.file, &format!("{}.{}", row.name, f.name), "field"),
                    ),
                ])
            })
            .collect();
        object(&[
            ("id", quote(&id(&row.file, &row.name))),
            ("name", quote(&row.name)),
            ("kind", quote(row.kind)),
            ("public", row.public.to_string()),
            ("params", quote(&row.params)),
            ("fields", array(fields)),
            ("attrs", self.attrs_json(&row.file, &row.name, row.kind)),
            ("line", row.line.to_string()),
            ("col", row.col.to_string()),
        ])
    }

    /// The contract of each module as one JSON object: its definitions with
    /// their IDs, hashes, signatures, effects, fields, tags and call edges.
    // r[impl lina.meta.iface]
    pub fn iface_json(&self) -> String {
        let modules = self
            .modules
            .iter()
            .map(|module| {
                let fns = self
                    .fns
                    .iter()
                    .filter(|f| f.file == module.file && f.kind != "check")
                    .map(|f| self.fn_json(f))
                    .collect();
                let checks = self
                    .fns
                    .iter()
                    .filter(|f| f.file == module.file && f.kind == "check")
                    .map(|f| self.fn_json(f))
                    .collect();
                let types = self
                    .structs
                    .iter()
                    .filter(|t| t.file == module.file)
                    .map(|t| self.type_json(t))
                    .collect();
                object(&[
                    ("module", quote(&module.file)),
                    ("hash", quote(&module.hash)),
                    ("solved", module.solved.to_string()),
                    ("imports", strings(&module.imports)),
                    ("attrs", self.attrs_json(&module.file, "", "module")),
                    ("fns", array(fns)),
                    ("types", array(types)),
                    ("checks", array(checks)),
                ])
            })
            .collect();
        object(&[
            ("schema", quote(IFACE_SCHEMA)),
            ("solved", self.solved.to_string()),
            ("modules", array(modules)),
        ])
    }
}

/// The names of the effect bits of a set, in the order of the bits.
pub fn effect_names(fx: Fx) -> Vec<&'static str> {
    [
        (Fx::DOC, "doc"),
        (Fx::NET, "net"),
        (Fx::RNG, "rng"),
        (Fx::YIELD, "yield"),
        (Fx::IO, "io"),
        (Fx::TIME, "time"),
        (Fx::INFERENCE, "inference"),
        (Fx::UNAUDITED, "unaudited"),
    ]
    .into_iter()
    .filter(|(bit, _)| fx.contains(*bit))
    .map(|(_, name)| name)
    .collect()
}

/// True when a string literal reads as JavaScript: it names the page, the
/// window or the app hook, or it is an arrow function with statements.
pub fn looks_like_js(text: &str) -> bool {
    const MARKS: [&str; 8] = [
        "document.",
        "window.",
        "querySelector",
        "__lit.",
        ".innerText",
        ".textContent",
        "getBoundingClientRect",
        "dispatchEvent",
    ];
    if MARKS.iter().any(|mark| text.contains(mark)) {
        return true;
    }
    text.contains("=>")
        && text.contains('(')
        && ["return ", "const ", "await "]
            .iter()
            .any(|word| text.contains(word))
}

/// The structural ID from its two hashes, as [`QueryDb::structural_id`]
/// gives it.
fn structural(sig: &Fingerprint, body: &Fingerprint) -> String {
    let mut hash = blake3::Hasher::new();
    hash.update(b"capillary-id-v1\0");
    hash.update(sig);
    hash.update(body);
    hash.finalize().to_hex().to_string()
}

struct Site {
    name: String,
    at: usize,
    strings: usize,
    /// The node of the name: the solver records its declaration by it.
    node: NodeId,
}

/// The call sites and the JavaScript strings of one body.
#[derive(Default)]
struct Sites {
    calls: Vec<Site>,
    js: usize,
}

fn callee(left: &Expr) -> Option<(String, usize, NodeId)> {
    match left.kind() {
        ExprKind::Ident(ident) => Some((
            ident.lexeme.clone(),
            ident.location.span.start,
            ident.id,
        )),
        ExprKind::Access(Access::DoubleColon { left, right }) => {
            let (path, _, _) = callee(left)?;
            Some((
                format!("{path}::{}", right.lexeme),
                right.location.span.start,
                right.id,
            ))
        }
        ExprKind::Access(Access::Dot { right, .. }) => {
            let ident = right.as_ident()?;
            Some((ident.lexeme.clone(), ident.location.span.start, ident.id))
        }
        ExprKind::Grouping(group) => callee(&group.inner),
        _ => None,
    }
}

/// True for a string literal, an f-string, or a `+` chain that holds one.
fn textual(expr: &Expr) -> bool {
    match expr.kind() {
        ExprKind::Literal(Literal::String(_)) | ExprKind::FString(_) => true,
        ExprKind::Grouping(group) => textual(&group.inner),
        ExprKind::Evaluation(sum) => textual(&sum.left) || textual(&sum.right),
        _ => false,
    }
}

impl Visitor for Sites {
    fn expr(&mut self, expr: &Expr) {
        match expr.kind() {
            ExprKind::Call(call) => {
                let Some((name, at, node)) = callee(&call.left) else {
                    return;
                };
                let strings = call
                    .arguments
                    .iter()
                    .filter(|argument| textual(&argument.value))
                    .count();
                self.calls.push(Site {
                    name,
                    at,
                    strings,
                    node,
                });
            }
            ExprKind::Literal(Literal::String(text)) => {
                if looks_like_js(text) {
                    self.js += 1;
                }
            }
            ExprKind::FString(template) => {
                let text: String = template
                    .parts
                    .iter()
                    .map(|part| match part {
                        FStringPart::Literal(text) => text.as_str(),
                        FStringPart::Expr(_) => "",
                    })
                    .collect();
                if looks_like_js(&text) {
                    self.js += 1;
                }
            }
            _ => {}
        }
    }
}

/// One member of a machine as the tables read it.
struct Part<'m> {
    kind: &'static str,
    name: &'m parse::Ident,
    /// The state parameter. An `init` has none.
    param: Option<&'m Binding>,
    body: &'m Expr,
    /// True for an `invariant` and an `eventually`.
    property: bool,
}

/// The members of a machine: the inits, the steps and the properties, each
/// kind in the order of the text.
fn members(machine: &Machine) -> Vec<Part<'_>> {
    let mut out = Vec::new();
    for init in &machine.inits {
        out.push(Part {
            kind: "init",
            name: &init.name,
            param: None,
            body: &init.body,
            property: false,
        });
    }
    for step in &machine.steps {
        out.push(Part {
            kind: "step",
            name: &step.name,
            param: Some(&step.param),
            body: &step.body,
            property: false,
        });
    }
    for prop in &machine.properties {
        out.push(Part {
            kind: match prop.kind {
                parse::MachinePropertyKind::Invariant => "invariant",
                parse::MachinePropertyKind::Eventually => "eventually",
            },
            name: &prop.name,
            param: Some(&prop.param),
            body: &prop.body,
            property: true,
        });
    }
    out
}

/// The node and the name of each identifier of an expression.
#[derive(Default)]
struct Idents(Vec<(NodeId, String)>);

impl Visitor for Idents {
    fn ident(&mut self, ident: &parse::Ident) {
        self.0.push((ident.id, ident.lexeme.clone()));
    }
}

/// True when an identifier of the body has the name of the parameter. This
/// is the reading of the syntax: a local of that name counts too. A solve
/// that passed gives the exact answer in its place.
fn mentions(body: &Expr, param: &Binding) -> bool {
    let Some(name) = param.left.as_ident() else {
        return false;
    };
    let mut idents = Idents::default();
    walk_expr(body, &mut idents);
    idents.0.iter().any(|(_, lexeme)| *lexeme == name.lexeme)
}

/// What a solve that passed read in one member of a machine.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct MemberFacts {
    /// True when a name of the body is the state parameter.
    pub(super) reads_state: bool,
    /// The definition that each call site of the body names, in the order
    /// of the text: the session ID of its module and its key in the module.
    /// Nothing for a local, a method of a value and a name of the library.
    pub(super) callees: Vec<Option<(String, String)>>,
}

/// The place of each function of a module that a call can name: the offset
/// of its name and its key. A method of an `impl` block has the key
/// `Type::method`.
pub(super) fn definitions(ast: &parse::Ast) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    for stmt in ast.own_stmts() {
        let StmtKind::Item(item) = stmt.kind() else {
            continue;
        };
        match item.kind() {
            ItemKind::Function(f) => {
                out.push((f.name.location.span.start, f.name.lexeme.clone()));
            }
            ItemKind::Impl(block) => {
                for inner in &block.items {
                    if let ItemKind::Function(f) = inner.kind() {
                        let key = format!("{}::{}", block.target.lexeme, f.name.lexeme);
                        out.push((f.name.location.span.start, key));
                    }
                }
            }
            _ => {}
        }
    }
    out
}

/// The facts of each member of each machine of a module, by the key of the
/// member. `defs` gives the module and the key of the definition at a file
/// index and an offset.
// r[impl lina.meta.machines]
pub(super) fn machine_facts(
    solver: &crate::Solver,
    ast: &parse::Ast,
    defs: &Map<(usize, usize), (String, String)>,
) -> Vec<(String, MemberFacts)> {
    let mut out = Vec::new();
    for stmt in ast.own_stmts() {
        let StmtKind::Item(item) = stmt.kind() else {
            continue;
        };
        let ItemKind::Machine(machine) = item.kind() else {
            continue;
        };
        for part in members(machine) {
            let mut sites = Sites::default();
            walk_expr(part.body, &mut sites);
            let callees = sites
                .calls
                .iter()
                .map(|site| {
                    let dec = solver.node_decs.get(&site.node)?;
                    let at = solver.decs.get(*dec)?.location;
                    defs.get(&(at.file_id, at.span.start)).cloned()
                })
                .collect();
            // The parameter is one declaration. A local of the same name is
            // another one, so a read of the local is not a read of the state.
            let state = part
                .param
                .and_then(|param| solver.node_decs.get(&param.left.id()));
            let reads_state = state.is_some_and(|state| {
                let mut idents = Idents::default();
                walk_expr(part.body, &mut idents);
                idents
                    .0
                    .iter()
                    .any(|(node, _)| solver.node_decs.get(node) == Some(state))
            });
            out.push((
                member_key(&machine.name.lexeme, part.kind, &part.name.lexeme),
                MemberFacts {
                    reads_state,
                    callees,
                },
            ));
        }
    }
    out
}

/// The text of an operand that two places can compare: a name, a field of
/// one, an element of one, or a literal. Nothing for an operand with a
/// call, an operator or a float: a call can change the state or give
/// another value the next time, and a float can be not-a-number.
fn operand(expr: &Expr) -> Option<String> {
    match expr.kind() {
        ExprKind::Ident(ident) => Some(ident.lexeme.clone()),
        ExprKind::Grouping(group) => operand(&group.inner),
        ExprKind::Literal(Literal::True) => Some("true".into()),
        ExprKind::Literal(Literal::False) => Some("false".into()),
        ExprKind::Literal(Literal::Int(n)) => Some(n.to_string()),
        ExprKind::Literal(Literal::String(text)) => Some(quote(text)),
        ExprKind::Access(Access::Dot { left, right, .. }) => {
            let field = match right.kind() {
                ExprKind::Ident(ident) => ident.lexeme.clone(),
                ExprKind::Literal(Literal::Int(n)) => n.to_string(),
                _ => return None,
            };
            Some(format!("{}.{field}", operand(left)?))
        }
        ExprKind::Access(Access::Square { left, key, .. }) => {
            Some(format!("{}[{}]", operand(left)?, operand(key)?))
        }
        _ => None,
    }
}

fn ungrouped(expr: &Expr) -> &Expr {
    match expr.kind() {
        ExprKind::Grouping(group) => ungrouped(&group.inner),
        _ => expr,
    }
}

/// True when `a` is `!b` and `b` is an operand that two places can compare.
fn negates(a: &Expr, b: &Expr) -> bool {
    let ExprKind::Unary(unary) = ungrouped(a).kind() else {
        return false;
    };
    unary.op == UnaryOp::Not && operand(&unary.right).is_some_and(|x| Some(x) == operand(b))
}

/// The parts that one operator joins: `a || b || c` gives `a`, `b`, `c`.
fn joined<'e>(expr: &'e Expr, op: LogicalOp, out: &mut Vec<&'e Expr>) {
    match ungrouped(expr).kind() {
        ExprKind::Logical(logical) if logical.op == op => {
            joined(&logical.left, op, out);
            joined(&logical.right, op, out);
        }
        _ => out.push(expr),
    }
}

/// The constant that the syntax of an expression shows, or nothing when it
/// shows none. The forms are:
///
/// - `true` and `false`, and a constant in brackets;
/// - `!` of a constant;
/// - `a || b` with a part that is constant true or with a part and its `!`,
///   and `a && b` with a part that is constant false or with a part and its
///   `!`;
/// - a comparison of an operand with itself, and of two integer literals;
/// - an `if` whose condition is constant, or whose branches all give one
///   constant;
/// - a block that gives a constant, and `return` of a constant.
///
/// The parser gives the tree, so `!` binds to the operand after it and
/// `&&` binds before `||`: `(!s.x && s.y) || (s.x && s.y)` shows no
/// constant, and no more does `!s.a == s.b || s.a == s.b`. This is not a
/// proof search. It follows no binding and no call, so `let t = true; t`
/// shows no constant.
pub fn constant_of(expr: &Expr) -> Option<bool> {
    match expr.kind() {
        ExprKind::Literal(Literal::True) => Some(true),
        ExprKind::Literal(Literal::False) => Some(false),
        ExprKind::Grouping(group) => constant_of(&group.inner),
        ExprKind::Unary(unary) if unary.op == UnaryOp::Not => constant_of(&unary.right).map(|v| !v),
        ExprKind::Logical(logical) => {
            let mut parts = Vec::new();
            joined(expr, logical.op, &mut parts);
            // `||` is true with one true part, `&&` is false with one false
            // part: `decides` is that value.
            let decides = logical.op == LogicalOp::Or;
            let values: Vec<_> = parts.iter().map(|part| constant_of(part)).collect();
            if values.contains(&Some(decides)) {
                return Some(decides);
            }
            let opposed = parts
                .iter()
                .any(|a| parts.iter().any(|b| negates(a, b)));
            if opposed {
                return Some(decides);
            }
            values
                .iter()
                .all(|value| *value == Some(!decides))
                .then_some(!decides)
        }
        ExprKind::Equality(equality) => {
            let holds_when_equal = matches!(
                equality.op,
                EqualityOp::Equal | EqualityOp::GreaterOrEqual | EqualityOp::LessOrEqual
            );
            if let (ExprKind::Literal(Literal::Int(a)), ExprKind::Literal(Literal::Int(b))) = (
                ungrouped(&equality.left).kind(),
                ungrouped(&equality.right).kind(),
            ) {
                return Some(match equality.op {
                    EqualityOp::Equal => a == b,
                    EqualityOp::NotEqual => a != b,
                    EqualityOp::Greater => a > b,
                    EqualityOp::GreaterOrEqual => a >= b,
                    EqualityOp::Less => a < b,
                    EqualityOp::LessOrEqual => a <= b,
                });
            }
            let left = operand(&equality.left)?;
            (Some(left) == operand(&equality.right)).then_some(holds_when_equal)
        }
        ExprKind::If(branch) if branch.binding.is_none() => {
            let then = constant_of(&branch.main_body);
            let other = branch.else_expr.as_ref().and_then(constant_of);
            match constant_of(&branch.condition) {
                Some(true) => then,
                Some(false) => other,
                None => then.filter(|_| then == other),
            }
        }
        ExprKind::Block(block) => match (&block.yielded_expr, block.body.last()) {
            (Some(yielded), _) => constant_of(yielded),
            // `{ ...; return true; }` gives no value at its end: the
            // `return` is its result.
            (None, Some(last)) => match last.kind() {
                StmtKind::Expr(expr) if matches!(expr.kind(), ExprKind::Return(_)) => {
                    constant_of(expr)
                }
                _ => None,
            },
            (None, None) => None,
        },
        ExprKind::Return(ret) => ret.value.as_ref().and_then(constant_of),
        _ => None,
    }
}

/// The values of each `return` of an expression.
#[derive(Default)]
struct Returns(Vec<Option<bool>>);

impl Visitor for Returns {
    fn expr(&mut self, expr: &Expr) {
        if let ExprKind::Return(ret) = expr.kind() {
            self.0.push(ret.value.as_ref().and_then(constant_of));
        }
    }
}

/// The constant that the body of a property gives on every state, or
/// nothing. The end of the body and each `return` in it must show the same
/// constant. A `return` in a closure of the body counts as one of the body:
/// that can hide a constant and cannot invent one.
// r[impl lina.meta.machines]
pub fn constant_result(body: &Expr) -> Option<bool> {
    let end = constant_of(body)?;
    let mut returns = Returns::default();
    walk_expr(body, &mut returns);
    returns
        .0
        .iter()
        .all(|value| *value == Some(end))
        .then_some(end)
}

/// The spec links of a source: where each stands, its tag name and its ID.
fn markers(src: &str) -> Vec<(usize, &'static str, String)> {
    let mut out = Vec::new();
    let mut lexer = Lexer::new(src, 0, "meta".into());
    for token in &mut lexer {
        if !token.kind.is_comment() {
            continue;
        }
        let span = token.location.span();
        let Some(comment) = src.get(span.start()..span.end()) else {
            continue;
        };
        for (open, name) in [("r[impl ", "r.impl"), ("r[verify ", "r.verify")] {
            let mut rest = comment;
            while let Some(at) = rest.find(open) {
                let tail = &rest[at + open.len()..];
                let Some(end) = tail.find(']') else {
                    break;
                };
                out.push((span.start(), name, tail[..end].trim().to_owned()));
                rest = &tail[end..];
            }
        }
    }
    out
}

/// One module while its rows are read.
struct Reader<'a> {
    db: &'a QueryDb,
    /// The module ID of the session: the file, with `as alias` if it has one.
    ident: &'a str,
    file: &'a str,
    src: &'a str,
    starts: Vec<usize>,
    /// Module ID of the session -> file.
    files: &'a Map<&'a str, &'a str>,
    /// Short name -> the top-level functions of the workspace with it.
    by_short: &'a Map<String, Vec<(String, String)>>,
    /// The byte range, the key and the kind of each definition, for the
    /// spec links.
    spans: Vec<(usize, usize, String, &'static str)>,
    /// The library modules that `use` lines name.
    uses: Vec<String>,
    top: Sites,
}

impl<'a> Reader<'a> {
    /// The 1-based line and column of a byte offset, or `(0, 0)` for a
    /// place that is not in the source.
    fn at(&self, offset: usize) -> (usize, usize) {
        if offset > self.src.len() {
            return (0, 0);
        }
        let line = self.starts.partition_point(|start| *start <= offset);
        let start = self.starts[line.saturating_sub(1)];
        let col = self.src.get(start..offset).map_or(0, |t| t.chars().count()) + 1;
        (line.max(1), col)
    }

    fn text(&self, start: usize, end: usize) -> &'a str {
        let src: &'a str = self.src;
        src.get(start..end).unwrap_or("")
    }

    fn tags(&self, item: &Item, def: &str, def_kind: &'static str, out: &mut Tables) {
        let (line, _) = self.at(item.location().span.start);
        // The names of a `needs` clause are rows of the `effects` table.
        let tags = item.attrs().iter().filter(|a| a.name.lexeme != "needs");
        for (index, attr) in tags.enumerate() {
            out.attrs.push(AttrRow {
                file: self.file.to_owned(),
                def: def.to_owned(),
                def_kind,
                index,
                name: attr.name.lexeme.clone(),
                args: attr.args.join(","),
                line,
            });
        }
    }

    /// The call rows of one body. `solved` holds the callees that the
    /// solver recorded for it, when it is a top-level function.
    fn calls(&self, caller: &str, sites: &[Site], solved: Option<&Set<String>>, out: &mut Tables) {
        let row = |site: &Site, target: Option<(&str, &str)>| {
            self.call_row(caller, &site.name, site.at, site.strings, target)
        };
        let Some(solved) = solved else {
            // A method, a check or the top level: the session keeps no edge
            // for it. A name that one function of the workspace has is that
            // function.
            for site in sites {
                out.calls.push(row(site, self.by_name(&site.name)));
            }
            return;
        };
        let mut targets = Map::new();
        for callee in solved {
            let Some((ident, name)) = callee.rsplit_once("::") else {
                continue;
            };
            let Some(file) = self.files.get(ident) else {
                continue;
            };
            targets.insert(name, (*file, false));
        }
        for site in sites {
            let short = site.name.rsplit("::").next().unwrap_or(&site.name);
            let target = targets.get_mut(short).map(|(file, used)| {
                *used = true;
                (*file, short)
            });
            out.calls.push(row(site, target));
        }
        // A read the solver recorded with no call in the text: a function
        // passed as a value.
        let Some(start) = sites.first().map(|site| site.at).or_else(|| {
            // The caller is the function that was read last: a type or a
            // machine of its name can stand before it in the file.
            self.spans
                .iter()
                .rev()
                .find(|(_, _, key, _)| key == caller)
                .map(|(start, _, _, _)| *start)
        }) else {
            return;
        };
        for (name, (file, used)) in targets {
            if !used {
                out.calls
                    .push(self.call_row(caller, name, start, 0, Some((file, name))));
            }
        }
    }

    fn call_row(
        &self,
        caller: &str,
        callee: &str,
        at: usize,
        str_args: usize,
        target: Option<(&str, &str)>,
    ) -> CallRow {
        let (line, col) = self.at(at);
        CallRow {
            file: self.file.to_owned(),
            caller: caller.to_owned(),
            line,
            col,
            callee: callee.to_owned(),
            callee_file: target.map_or_else(String::new, |(file, _)| file.to_owned()),
            callee_key: target.map_or_else(String::new, |(_, key)| key.to_owned()),
            resolved: target.is_some(),
            str_args,
        }
    }

    /// The one top-level function of the workspace that has the last name
    /// of a path, or nothing when no function or more than one has it.
    fn by_name(&self, path: &str) -> Option<(&'a str, &'a str)> {
        let short = path.rsplit("::").next().unwrap_or(path);
        let by_short: &'a Map<String, Vec<(String, String)>> = self.by_short;
        match by_short.get(short).map(Vec::as_slice) {
            Some([(file, key)]) => Some((file.as_str(), key.as_str())),
            _ => None,
        }
    }

    /// The rows of one machine: the machine, its members and the calls of
    /// each member.
    // r[impl lina.meta.machines]
    fn machine(&mut self, item: &Item, machine: &Machine, out: &mut Tables) {
        let span = item.location().span;
        let name = &machine.name.lexeme;
        let (line, col) = self.at(machine.name.location.span.start);
        self.spans.push((span.start, span.end, name.clone(), "machine"));
        self.tags(item, name, "machine", out);
        let db: &'a QueryDb = self.db;
        let passed = db.solve_passed();
        let mut solved = passed;
        for part in members(machine) {
            let key = member_key(name, part.kind, &part.name.lexeme);
            let mut sites = Sites::default();
            walk_expr(part.body, &mut sites);
            // The facts of the solve count when it passed in this revision
            // and read the same call sites as this text has.
            let facts = db
                .machines
                .get(&(self.ident.to_owned(), key.clone()))
                .filter(|facts| passed && facts.callees.len() == sites.calls.len());
            solved &= facts.is_some();
            for (index, site) in sites.calls.iter().enumerate() {
                let target = match facts {
                    Some(facts) => facts.callees[index].as_ref().and_then(|(ident, key)| {
                        let file = self.files.get(ident.as_str())?;
                        Some((*file, key.as_str()))
                    }),
                    None => self.by_name(&site.name),
                };
                out.calls
                    .push(self.call_row(&key, &site.name, site.at, site.strings, target));
            }
            let reads_state = match facts {
                Some(facts) => facts.reads_state,
                None => part.param.is_some_and(|param| mentions(part.body, param)),
            };
            let (line, col) = self.at(part.name.location.span.start);
            out.machine_members.push(MemberRow {
                file: self.file.to_owned(),
                machine: name.clone(),
                line,
                col,
                kind: part.kind,
                name: part.name.lexeme.clone(),
                reads_state,
                constant_true: part.property && constant_result(part.body) == Some(true),
            });
        }
        let limit = |n: u64| usize::try_from(n).unwrap_or(usize::MAX);
        out.machines.push(MachineRow {
            file: self.file.to_owned(),
            line,
            col,
            name: name.clone(),
            state: machine.state_ty.to_string(),
            max_states: limit(machine.state_limit()),
            max_depth: limit(machine.depth_limit()),
            max_states_declared: machine.max_states.is_some(),
            max_depth_declared: machine.max_depth.is_some(),
            solved,
        });
    }

    fn function(&mut self, item: &Item, f: &Function, owner: &str, out: &mut Tables) {
        let span = item.location().span;
        let body = f.body.location().span.start;
        let (line, col) = self.at(f.name.location.span.start);
        let top = owner.is_empty();
        let key = if top {
            f.name.lexeme.clone()
        } else {
            format!("{owner}::{}", f.name.lexeme)
        };
        let header = self.text(span.start, body);
        let code = self.text(body, span.end);
        let names: Set<String> = f
            .parameters
            .iter()
            .filter_map(|p| match p.left.kind() {
                PatKind::Ident(ident) => Some(ident.lexeme.clone()),
                _ => None,
            })
            .collect();
        let sig = alpha::signature(header);
        let body_hash = alpha::body(code, body, &f.body, &names).unwrap_or_else(|| tokens(code));
        // A handler parameter of a pact effect is not in the text.
        let params: Vec<String> = f
            .parameters
            .iter()
            .filter_map(|p| {
                let name = p.left.as_ident()?.lexeme.clone();
                if name.starts_with("__fx_") {
                    return None;
                }
                Some(match &p.annotation {
                    Some(annotation) => format!("{name}: {annotation}"),
                    None => name,
                })
            })
            .collect();
        let kind = match (top, f.role) {
            (false, _) => "impl",
            (true, FnRole::Fn) => "fn",
            (true, FnRole::Multi) => "multi",
            (true, FnRole::Method) => "method",
        };
        let mut sites = Sites::default();
        walk_expr(&f.body, &mut sites);
        let session = format!("{}::{}", self.ident, f.name.lexeme);
        let db: &'a QueryDb = self.db;
        let solved = if top {
            db.table_calls().get(&session)
        } else {
            None
        };
        self.spans.push((span.start, span.end, key.clone(), kind));
        self.calls(&key, &sites.calls, solved, out);
        if let Some(attr) = item.attrs().iter().find(|a| a.name.lexeme == "needs") {
            for name in &attr.args {
                out.effects.push(EffectRow {
                    file: self.file.to_owned(),
                    def: key.clone(),
                    kind: "declared",
                    effect: name.clone(),
                });
            }
        }
        if top && let Some(fx) = db.table_fx().get(&session) {
            for name in effect_names(*fx) {
                out.effects.push(EffectRow {
                    file: self.file.to_owned(),
                    def: key.clone(),
                    kind: "inferred",
                    effect: name.to_owned(),
                });
            }
        }
        self.tags(item, &key, kind, out);
        out.fns.push(FnRow {
            file: self.file.to_owned(),
            key,
            name: f.name.lexeme.clone(),
            owner: owner.to_owned(),
            kind,
            public: item.public(),
            sig: header.split_whitespace().collect::<Vec<_>>().join(" "),
            params: params.join(", "),
            ret: f
                .return_type
                .as_ref()
                .map_or_else(String::new, |ret| ret.to_string()),
            line,
            col,
            end_line: self.at(span.end.saturating_sub(1)).0,
            alpha: structural(&sig, &body_hash),
            sig_hash: hex(sig),
            body_hash: hex(body_hash),
            test: item.is_test(),
            js_strings: sites.js,
        });
    }

    fn field(
        &self,
        owner: &str,
        index: usize,
        name: String,
        ty: String,
        kind: &'static str,
    ) -> FieldRow {
        FieldRow {
            file: self.file.to_owned(),
            owner: owner.to_owned(),
            index,
            name,
            ty,
            kind,
            public: false,
        }
    }

    fn declared(
        &mut self,
        item: &Item,
        name: &parse::Ident,
        kind: &'static str,
        params: String,
        out: &mut Tables,
    ) {
        let span = item.location().span;
        let (line, col) = self.at(name.location.span.start);
        self.spans.push((span.start, span.end, name.lexeme.clone(), kind));
        self.tags(item, &name.lexeme, kind, out);
        out.structs.push(TypeRow {
            file: self.file.to_owned(),
            name: name.lexeme.clone(),
            kind,
            public: item.public(),
            params,
            line,
            col,
        });
    }

    fn item(&mut self, item: &Item, out: &mut Tables) {
        match item.kind() {
            ItemKind::Function(f) => self.function(item, f, "", out),
            ItemKind::Impl(block) => {
                let owner = block.target.lexeme.clone();
                for inner in &block.items {
                    if let ItemKind::Function(f) = inner.kind() {
                        self.function(inner, f, &owner, out);
                    }
                }
            }
            ItemKind::Struct(s) => {
                let params: Vec<_> = s.type_params.iter().map(|p| p.to_string()).collect();
                self.declared(item, &s.name, "struct", params.join(", "), out);
                if parse::linear::has_linear_attr(item.attrs()) {
                    let (line, _) = self.at(s.name.location.span.start);
                    out.attrs.push(AttrRow {
                        file: self.file.to_owned(),
                        def: s.name.lexeme.clone(),
                        def_kind: "struct",
                        index: 0,
                        name: parse::linear::LINEAR_ATTR.to_owned(),
                        args: String::new(),
                        line,
                    });
                }
                for (index, field) in s.fields.iter().enumerate() {
                    let name = field.name.to_string();
                    let def = format!("{}.{name}", s.name.lexeme);
                    let flags = [
                        ("pk", field.attrs.pk),
                        ("auto", field.attrs.auto),
                        ("unique", field.attrs.unique),
                        ("index", field.attrs.index),
                    ];
                    let (line, _) = self.at(field.location.span.start);
                    let named = flags
                        .into_iter()
                        .filter(|(_, on)| *on)
                        .map(|(tag, _)| (tag.to_owned(), String::new()))
                        .chain(
                            field
                                .attrs
                                .keys
                                .iter()
                                .map(|(tag, args)| (tag.clone(), args.join(","))),
                        );
                    for (at, (tag, args)) in named.enumerate() {
                        out.attrs.push(AttrRow {
                            file: self.file.to_owned(),
                            def: def.clone(),
                            def_kind: "field",
                            index: at,
                            name: tag,
                            args,
                            line,
                        });
                    }
                    let mut row = self.field(
                        &s.name.lexeme,
                        index,
                        name,
                        field.annotation.to_string(),
                        "field",
                    );
                    row.public = field.public;
                    out.fields.push(row);
                }
            }
            ItemKind::Enum(e) => {
                let params: Vec<_> = e.type_params.iter().map(|p| p.to_string()).collect();
                self.declared(item, &e.head, "enum", params.join(", "), out);
                if parse::linear::has_linear_attr(item.attrs()) {
                    let (line, _) = self.at(e.head.location.span.start);
                    out.attrs.push(AttrRow {
                        file: self.file.to_owned(),
                        def: e.head.lexeme.clone(),
                        def_kind: "enum",
                        index: 0,
                        name: parse::linear::LINEAR_ATTR.to_owned(),
                        args: String::new(),
                        line,
                    });
                }
                for (index, (name, member)) in e.members.iter().enumerate() {
                    let ty = match member {
                        Member::Tuple(types) => {
                            let types: Vec<_> = types.iter().map(|t| t.to_string()).collect();
                            types.join(", ")
                        }
                        Member::Struct(fields) => {
                            let fields: Vec<_> = fields
                                .iter()
                                .map(|f| format!("{}: {}", f.name, f.annotation))
                                .collect();
                            format!("{{ {} }}", fields.join(", "))
                        }
                    };
                    out.fields.push(self.field(
                        &e.head.lexeme,
                        index,
                        name.lexeme.clone(),
                        ty,
                        "variant",
                    ));
                }
            }
            ItemKind::Pact(p) => {
                let requires: Vec<_> = p.requires.iter().map(|r| r.to_string()).collect();
                self.declared(item, &p.name, "pact", requires.join(" + "), out);
                let mut index = 0;
                for member in &p.items {
                    let (name, ty, kind) = match member {
                        PactItem::Type { name, .. } => (name, String::new(), "type"),
                        PactItem::Const {
                            name, annotation, ..
                        } => (name, annotation.to_string(), "const"),
                        PactItem::Fn {
                            name,
                            parameters,
                            return_type,
                            ..
                        } => {
                            let params: Vec<_> = parameters.iter().map(|p| p.to_string()).collect();
                            let ret = return_type
                                .as_ref()
                                .map_or_else(String::new, |ret| format!(" -> {ret}"));
                            (name, format!("fn({}){ret}", params.join(", ")), "fn")
                        }
                    };
                    out.fields.push(self.field(
                        &p.name.lexeme,
                        index,
                        name.lexeme.clone(),
                        ty,
                        kind,
                    ));
                    index += 1;
                }
                for law in &p.laws {
                    let name = law.name.clone().unwrap_or_default();
                    out.fields.push(self.field(
                        &p.name.lexeme,
                        index,
                        name,
                        law.text.clone(),
                        "law",
                    ));
                    index += 1;
                }
            }
            ItemKind::Tests(tests) => {
                for case in &tests.cases {
                    let span = case.expr.location().span;
                    let (line, col) = self.at(span.start);
                    let key = format!("check@{line}:{col}");
                    let code = self.text(span.start, span.end);
                    let mut sites = Sites::default();
                    walk_expr(&case.expr, &mut sites);
                    self.calls(&key, &sites.calls, None, out);
                    out.fns.push(FnRow {
                        file: self.file.to_owned(),
                        key,
                        name: case.name.lexeme.clone(),
                        kind: "check",
                        sig: code.split_whitespace().collect::<Vec<_>>().join(" "),
                        line,
                        col,
                        end_line: self.at(span.end.saturating_sub(1)).0,
                        body_hash: hex(tokens(code)),
                        js_strings: sites.js,
                        ..FnRow::default()
                    });
                }
            }
            ItemKind::Const(c) => walk_expr(&c.right, &mut self.top),
            ItemKind::Use(Use::Singular(path, last)) => {
                let mut names: Vec<&str> = path.iter().map(|part| part.lexeme.as_str()).collect();
                names.push(&last.lexeme);
                self.uses.push(names.join("::"));
            }
            ItemKind::Use(Use::Multi(path, _) | Use::All(path)) => {
                let names: Vec<&str> = path.iter().map(|part| part.lexeme.as_str()).collect();
                self.uses.push(names.join("::"));
            }
            ItemKind::Machine(machine) => self.machine(item, machine, out),
            ItemKind::Use(Use::Host(_))
            | ItemKind::TypeAlias(_)
            | ItemKind::Refines(_)
            | ItemKind::Poison(_) => {}
        }
    }
}

impl QueryDb {
    /// True when the solver passed the modules of the last revision. A
    /// session gives no artifact for a function that calls itself, and the
    /// solve of such a program still passes: the tables read that solve.
    // r[impl lina.meta.tables]
    pub fn solve_passed(&self) -> bool {
        self.passed == Some(self.revision)
    }

    /// The call graph that the tables read: the one of the last artifact,
    /// or the one of a solve that passed in this revision with no artifact.
    fn table_calls(&self) -> &Map<String, Set<String>> {
        match &self.cyclic {
            Some(solve) if self.solve_passed() => &solve.calls,
            _ => &self.calls,
        }
    }

    /// The inferred effects that the tables read, as [`Self::table_calls`].
    fn table_fx(&self) -> &Map<String, Fx> {
        match &self.cyclic {
            Some(solve) if self.solve_passed() => &solve.fx,
            _ => &self.fx,
        }
    }

    /// Read these files and the files they import as the modules of a
    /// revision, without a solve. The tables then hold what the parser
    /// sees. A call resolves when one function of the scanned files has
    /// its name. No effect is inferred.
    pub fn scan(&mut self, paths: &[PathBuf]) -> Report {
        self.revision.0 += 1;
        self.modules.clear();
        self.imports.clear();
        let mut report = Report::default();
        let mut pending = Vec::new();
        for path in paths.iter().rev() {
            match path.canonicalize() {
                Ok(path) => pending.push(path.to_string_lossy().into_owned()),
                Err(e) => report.error("io", format!("{}: {e}", path.display())),
            }
        }
        let mut seen = Set::new();
        while let Some(name) = pending.pop() {
            if !seen.insert(name.clone()) {
                continue;
            }
            let text = match self.overlay.get(&name) {
                Some(text) => text.clone(),
                None => match std::fs::read_to_string(&name) {
                    Ok(text) => text,
                    Err(e) => {
                        report.error("io", format!("{name}: {e}"));
                        continue;
                    }
                },
            };
            let input = parse_input(&name, &text);
            let mut children = Vec::new();
            for (spec, _) in &input.imports {
                // An import that names no file is a host page or an error
                // of the solve. A scan does not judge it.
                if let Ok(Some(path)) = file_uses::resolve(Path::new(&name), spec)
                    && let Ok(path) = path.canonicalize()
                {
                    children.push(path.to_string_lossy().into_owned());
                }
            }
            pending.extend(children.iter().rev().cloned());
            self.imports.insert(name.clone(), children);
            self.parsed.insert(name.clone(), input);
            self.modules.push((name.clone(), name));
        }
        report.finish()
    }

    /// Read one source text as the only module of a revision, without a
    /// solve: a snippet that has no file.
    pub fn scan_source(&mut self, name: &str, text: &str) {
        self.revision.0 += 1;
        self.modules.clear();
        self.imports.clear();
        self.parsed.insert(name.to_owned(), parse_input(name, text));
        self.modules.push((name.to_owned(), name.to_owned()));
    }

    /// The tables of the modules of the last revision. `solved` says if
    /// the solve of that revision passed: pass [`Self::solve_passed`].
    ///
    /// The session keeps the resolved calls and the inferred effects of the
    /// last solve that passed. After a failed revision they can be old. The
    /// rows of a machine never read an old solve: `MachineRow::solved` says
    /// if the solve of this revision gave them.
    pub fn meta(&self, solved: bool) -> Tables {
        let mut out = Tables {
            solved,
            ..Tables::default()
        };
        let files: Map<&str, &str> = self
            .modules
            .iter()
            .map(|(ident, file)| (ident.as_str(), file.as_str()))
            .collect();
        let mut seen = Set::new();
        let mut parsed = Vec::new();
        for (ident, file) in &self.modules {
            let Some(input) = self.parsed.get(file) else {
                continue;
            };
            if seen.insert(file.as_str()) {
                let (ast, errors) = parse::inspect_module(file, &input.code);
                parsed.push((ident.as_str(), file.as_str(), input, ast, errors.is_empty()));
            }
        }
        let mut by_short = Map::<String, Vec<(String, String)>>::new();
        for (_, file, _, ast, _) in &parsed {
            for stmt in ast.own_stmts() {
                if let StmtKind::Item(item) = stmt.kind()
                    && let ItemKind::Function(f) = item.kind()
                {
                    by_short
                        .entry(f.name.lexeme.clone())
                        .or_default()
                        .push(((*file).to_owned(), f.name.lexeme.clone()));
                }
            }
        }
        for (ident, file, input, ast, clean) in &parsed {
            let src = input.code.as_str();
            let mut reader = Reader {
                db: self,
                ident: *ident,
                file: *file,
                src,
                starts: std::iter::once(0)
                    .chain(src.match_indices('\n').map(|(at, _)| at + 1))
                    .collect(),
                files: &files,
                by_short: &by_short,
                spans: Vec::new(),
                uses: Vec::new(),
                top: Sites::default(),
            };
            for stmt in ast.own_stmts() {
                match stmt.kind() {
                    StmtKind::Item(item) => reader.item(item, &mut out),
                    _ => walk_stmt(stmt, &mut reader.top),
                }
            }
            let top = std::mem::take(&mut reader.top);
            reader.calls("", &top.calls, None, &mut out);
            for (index, (at, name, spec)) in markers(src).into_iter().enumerate() {
                let inside = reader
                    .spans
                    .iter()
                    .filter(|(start, end, _, _)| *start <= at && at < *end)
                    .min_by_key(|(start, end, _, _)| end - start);
                let after = reader
                    .spans
                    .iter()
                    .filter(|(start, _, _, _)| *start > at)
                    .min_by_key(|(start, _, _, _)| *start);
                let (def, def_kind) = inside
                    .or(after)
                    .map_or_else(|| (String::new(), "module"), |(_, _, key, kind)| (key.clone(), *kind));
                out.attrs.push(AttrRow {
                    file: (*file).to_owned(),
                    def,
                    def_kind,
                    // Spec links sort after the tags of the definition.
                    index: 1000 + index,
                    name: name.to_owned(),
                    args: spec,
                    line: reader.at(at).0,
                });
            }
            // An import that is a file of the workspace has the name of that
            // file. A library module keeps its path, such as `std::json`.
            let mut imports: Vec<String> = self
                .imports
                .get(*ident)
                .into_iter()
                .flatten()
                .filter_map(|target| files.get(target.as_str()))
                .map(|name| (*name).to_owned())
                .collect();
            imports.append(&mut reader.uses);
            imports.sort();
            imports.dedup();
            out.modules.push(ModuleRow {
                file: (*file).to_owned(),
                hash: hex(input.content),
                solved: *clean,
                imports,
                js_strings: top.js,
            });
        }
        out.sort();
        out
    }
}
