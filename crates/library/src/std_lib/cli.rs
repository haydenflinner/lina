//! Typed command lines. The compiler supplies a shape, field marks and default values.
//! Parsing, spelling and both help formats walk the same declaration-order tree.
use super::json::{self, Def, Shape, Ty};
use heck::ToKebabCase;
use macros::native;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use vm::{Ctx, Fields, RtErr, Val, anon, api::Api, conversion::Raisable};

type Checked<T> = Result<T, String>;

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    use api::Intrinsic::*;
    let mut m = api.module("std::cli");
    let entries = [
        (m.add(parse), CliParse(1)),
        (m.add(parse_with), CliParse(2)),
        (m.add(parse_or_exit), CliParse(3)),
        (m.add(to_args), CliArgs),
        (m.add(help), CliDescribe),
        (m.add(schema), CliDescribe),
    ];
    drop(m);
    for (id, op) in entries {
        api.mark_intrinsic(id, op);
    }
}

fn parts<'gc>(v: Val<'gc>) -> Option<(u32, Vec<Val<'gc>>)> {
    match v {
        Val::Instance(i) => {
            let b = i.0.borrow();
            Some((b.struct_id, b.fields.as_slice().to_vec()))
        }
        Val::InlineStruct(s) => Some((s.struct_id(), s.to_vals())),
        _ => None,
    }
}

fn sequence<'gc>(v: Val<'gc>) -> impl Iterator<Item = Val<'gc>> {
    (0..v.seq_len().unwrap_or(0)).filter_map(move |i| v.seq_get(i))
}

#[derive(Default)]
struct Marks<'gc> {
    tags: HashMap<String, String>,
    default: Option<Val<'gc>>,
}
impl Marks<'_> {
    fn has(&self, key: &str) -> bool {
        self.tags.contains_key(key)
    }
    fn get(&self, key: &str) -> Option<&str> {
        self.tags.get(key).map(String::as_str)
    }
}

struct Spec<'gc> {
    ctx: Ctx<'gc>,
    shape: Shape,
    layouts: HashMap<u32, Vec<Marks<'gc>>>,
}

enum Kind<'gc> {
    Record(u32, Vec<Node<'gc>>),
    Commands(Vec<Node<'gc>>),
    Leaf(Ty),
}

struct Node<'gc> {
    id: usize,
    name: String,
    marks: Marks<'gc>,
    kind: Kind<'gc>,
}

impl<'gc> Spec<'gc> {
    fn read(ctx: Ctx<'gc>, meta: Option<anon::U<'gc>>) -> Checked<Self> {
        let mut items = sequence(meta.ok_or("cli needs a typed call")?.0);
        let text = items
            .next()
            .and_then(|v| v.as_str())
            .ok_or("missing CLI shape")?;
        let shape = Shape::parse(text.as_str())?;
        let mut layouts = HashMap::new();
        for row in items {
            let mut fields = sequence(row);
            let Some(Val::Int(sid)) = fields.next() else {
                return Err("bad CLI layout".into());
            };
            let mut marks = vec![];
            for field in fields {
                let mut m = Marks::default();
                let mut entries = sequence(field);
                while let Some(v) = entries.next() {
                    if let Val::Str(s) = v {
                        if let Some((k, v)) = s.as_str().split_once('=') {
                            m.tags.insert(k.into(), v.into());
                        }
                    } else {
                        m.default = entries.next();
                        break;
                    }
                }
                marks.push(m);
            }
            layouts.insert(sid as u32, marks);
        }
        Ok(Self {
            ctx,
            shape,
            layouts,
        })
    }

    fn tree(&self) -> Checked<Node<'gc>> {
        let mut id = 0;
        let root = self.node(
            &self.shape.top,
            "",
            "",
            Marks::default(),
            &mut id,
            &mut vec![],
        )?;
        if !matches!(root.kind, Kind::Record(..) | Kind::Commands(_)) {
            return Err(
                "expected a CLI struct or command enum (declare Args or pass a config witness)"
                    .into(),
            );
        }
        validate(
            &root,
            HashSet::from(["--help".into(), "-h".into(), "--help-json".into()]),
            false,
        )?;
        Ok(root)
    }

    fn variants(&self, ty: &Ty) -> Option<&[(u32, Vec<Ty>)]> {
        if let Ty::Def(i) = ty {
            if let Def::Enum(v) = self.shape.defs.get(*i)? {
                return Some(v);
            }
        }
        None
    }

    fn node(
        &self,
        ty: &Ty,
        prefix: &str,
        raw: &str,
        mut marks: Marks<'gc>,
        next: &mut usize,
        stack: &mut Vec<usize>,
    ) -> Checked<Node<'gc>> {
        let id = *next;
        *next += 1;
        let local = marks
            .get("name")
            .map(str::to_owned)
            .unwrap_or_else(|| raw.replace('_', "-"));
        let name = format!("{prefix}{local}");
        let mut kind = Kind::Leaf(ty.clone());
        if let Ty::Def(i) = ty {
            if stack.contains(i) {
                return Err(format!("recursive CLI field {name}"));
            }
            stack.push(*i);
            match self.shape.defs.get(*i).ok_or("invalid CLI type index")? {
                Def::Struct(sid, tys) => {
                    let path = if raw.is_empty() || marks.has("flatten") {
                        prefix.into()
                    } else {
                        format!("{name}.")
                    };
                    kind = self.record(*sid, tys, &path, &marks, next, stack)?;
                }
                Def::Enum(v) if v.iter().any(|(_, ts)| !ts.is_empty()) => {
                    let mut choices = vec![];
                    for (sid, tys) in v {
                        let mut m = Marks::default();
                        m.default = marks
                            .default
                            .filter(|v| parts(*v).is_some_and(|(s, _)| s == *sid));
                        if marks.has("hidden") {
                            m.tags.insert("hidden".into(), String::new());
                        }
                        let child = self.record(*sid, tys, prefix, &m, next, stack)?;
                        choices.push(Node {
                            id: *next,
                            name: json::variant_name(self.ctx, *sid).to_kebab_case(),
                            marks: m,
                            kind: child,
                        });
                        *next += 1;
                    }
                    kind = Kind::Commands(choices);
                }
                _ => (),
            }
            stack.pop();
        }
        if matches!(ty, Ty::Opt(_)) && marks.default.is_none() {
            marks.default = Some(Val::Null);
        }
        if marks.has("flatten") && !matches!(kind, Kind::Record(..)) {
            return Err(format!("@flatten requires a struct at {name}"));
        }
        Ok(Node {
            id,
            name,
            marks,
            kind,
        })
    }

    fn record(
        &self,
        sid: u32,
        tys: &[Ty],
        prefix: &str,
        parent: &Marks<'gc>,
        next: &mut usize,
        stack: &mut Vec<usize>,
    ) -> Checked<Kind<'gc>> {
        let names = json::field_names(self.ctx, sid);
        let defaults = parent
            .default
            .and_then(parts)
            .map(|(_, v)| v)
            .unwrap_or_default();
        let mut fields = vec![];
        for (i, ty) in tys.iter().enumerate() {
            let declared = self
                .layouts
                .get(&sid)
                .and_then(|v| v.get(i))
                .ok_or("missing field metadata")?;
            let mut marks = Marks {
                tags: declared.tags.clone(),
                default: defaults.get(i).copied().or(declared.default),
            };
            if parent.has("hidden") {
                marks.tags.insert("hidden".into(), String::new());
            }
            let raw = names.get(i).map(String::as_str).unwrap_or("");
            let tuple = raw.is_empty() || raw.parse::<usize>().is_ok();
            let child_name = format!("arg{}", i + 1);
            let mut key = raw;
            if tuple {
                if matches!(ty,Ty::Def(j) if matches!(self.shape.defs.get(*j),Some(Def::Struct(..))))
                {
                    marks.tags.insert("flatten".into(), String::new());
                } else {
                    marks.tags.insert("positional".into(), String::new());
                }
                key = &child_name;
            }
            fields.push(self.node(ty, prefix, key, marks, next, stack)?);
        }
        Ok(Kind::Record(sid, fields))
    }
}

impl<'gc> Node<'gc> {
    fn positional(&self) -> bool {
        self.marks.has("positional")
    }
    fn list(&self) -> bool {
        matches!(self.kind, Kind::Leaf(Ty::List(_)))
    }
    fn boolean(&self) -> bool {
        matches!(self.kind, Kind::Leaf(Ty::Bool))
    }
    fn optional(&self) -> bool {
        matches!(self.kind, Kind::Leaf(Ty::Opt(_)))
    }
    fn reset(&self) -> bool {
        self.list() || self.optional() || self.boolean() && !self.positional()
    }
    fn leaves<'a>(&'a self, out: &mut Vec<&'a Self>) {
        match &self.kind {
            Kind::Record(_, fields) => {
                for f in fields {
                    f.leaves(out)
                }
            }
            _ => out.push(self),
        }
    }
    fn flags(&self) -> Vec<(String, bool)> {
        let mut flags = vec![];
        if !self.positional() {
            flags.push((format!("--{}", self.name), false));
            if let Some(s) = self.marks.get("short") {
                flags.push((format!("-{s}"), false));
            }
        }
        if self.reset() {
            flags.push((format!("--no-{}", self.name), true));
        }
        flags
    }
}

fn validate(root: &Node, mut seen: HashSet<String>, mut tail: bool) -> Checked<()> {
    let mut flat = vec![];
    root.leaves(&mut flat);
    let mut commands = None;
    for n in flat {
        if let Kind::Commands(v) = &n.kind {
            if commands.replace(v).is_some() {
                return Err("multiple subcommands at one level".into());
            }
            continue;
        }
        if n.name.is_empty()
            || n.name.starts_with('-')
            || n.name.contains('=')
            || n.name.contains(char::is_whitespace)
        {
            return Err(format!("invalid flag name {:?}", n.name));
        }
        if let Some(s) = n.marks.get("short") {
            if n.positional() || s.chars().count() != 1 || !s.chars().all(char::is_alphanumeric) {
                return Err(format!("invalid short flag -{s}"));
            }
        }
        if n.positional() {
            if tail {
                return Err("positional list must be last".into());
            }
            tail = n.list();
        }
        for (flag, _) in n.flags() {
            if !seen.insert(flag.clone()) {
                return Err(format!("duplicate flag {flag}"));
            }
        }
    }
    if let Some(v) = commands {
        let mut names = HashSet::new();
        for c in v {
            if !names.insert(&c.name) {
                return Err(format!("duplicate command {}", c.name));
            }
            validate(c, seen.clone(), tail)?;
        }
    }
    Ok(())
}

struct Options {
    prog: String,
    about: String,
    version: String,
    allow_env: bool,
    json_errors: bool,
}
impl Options {
    fn new(prog: &str, about: &str) -> Self {
        Self {
            prog: prog.into(),
            about: about.into(),
            version: String::new(),
            allow_env: true,
            json_errors: false,
        }
    }
    fn read(ctx: Ctx, v: Val) -> Checked<Self> {
        let (sid, fields) = parts(v).ok_or("cli::parse_with expects an options struct")?;
        let mut opts = Self::new("", "");
        for (key, val) in json::field_names(ctx, sid).iter().zip(fields) {
            match (key.as_str(), val) {
                ("prog", Val::Str(s)) => opts.prog = s.as_str().into(),
                ("about", Val::Str(s)) => opts.about = s.as_str().into(),
                ("version", Val::Str(s)) => opts.version = s.as_str().into(),
                ("allow_env", Val::Bool(b)) => opts.allow_env = b,
                ("json_errors", Val::Bool(b)) => opts.json_errors = b,
                _ => return Err(format!("invalid cli option {key}")),
            }
        }
        Ok(opts)
    }
    fn error(&self, msg: String) -> String {
        if self.json_errors {
            json!({"error":msg,"prog":self.prog}).to_string()
        } else if self.prog.is_empty() {
            msg
        } else {
            format!("{}: {msg}", self.prog)
        }
    }
}

#[derive(Default)]
struct Input {
    values: HashMap<usize, Vec<String>>,
    choices: HashMap<usize, usize>,
}
enum Outcome<'gc> {
    Value(Val<'gc>),
    Print(String),
}

fn env(name: &str) -> Option<String> {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = name;
        None
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        if name.is_empty() || name.contains(['=', '\0']) {
            None
        } else {
            std::env::var(name).ok()
        }
    }
}

impl<'gc> Spec<'gc> {
    fn scalar(&self, t: &Ty, s: &str) -> Checked<Val<'gc>> {
        let bad = || format!("expected {}, got {s:?}", self.label(t));
        Ok(match t {
            Ty::Str => Val::Str(self.ctx.intern(s)),
            Ty::Int => Val::Int(s.parse().map_err(|_| bad())?),
            Ty::Float => Val::Float(s.parse().map_err(|_| bad())?),
            Ty::Bool => Val::Bool(match s.to_ascii_lowercase().as_str() {
                "true" | "yes" | "1" => true,
                "false" | "no" | "0" => false,
                _ => return Err(bad()),
            }),
            _ if self.unit(t) => {
                let sid = self
                    .variants(t)
                    .unwrap()
                    .iter()
                    .find(|(id, _)| json::variant_name(self.ctx, *id).to_kebab_case() == s)
                    .ok_or_else(bad)?
                    .0;
                Val::Instance(self.ctx.new_instance(sid, Fields::new(vec![])))
            }
            _ => self.shape.build(
                self.ctx,
                t,
                &serde_json::from_str(s).map_err(|_| bad())?,
                &mut vec![],
            )?,
        })
    }

    fn build(&self, n: &Node<'gc>, input: &Input, opts: &Options) -> Checked<Val<'gc>> {
        match &n.kind {
            Kind::Record(sid, fields) => {
                let values = fields
                    .iter()
                    .map(|f| self.build(f, input, opts))
                    .collect::<Checked<Vec<_>>>()?;
                Ok(Val::Instance(
                    self.ctx.new_instance(*sid, Fields::new(values)),
                ))
            }
            Kind::Commands(choices) => {
                if let Some(&i) = input.choices.get(&n.id) {
                    self.build(&choices[i], input, opts)
                } else {
                    n.marks
                        .default
                        .ok_or_else(|| format!("missing command ({})", names(choices)))
                }
            }
            Kind::Leaf(t) => {
                let label = if n.positional() {
                    n.name.clone()
                } else {
                    format!("--{}", n.name)
                };
                let inherited;
                let raw = if let Some(v) = input.values.get(&n.id) {
                    v
                } else if let Some(v) = n.marks.get("env").filter(|_| opts.allow_env).and_then(env)
                {
                    inherited = vec![v];
                    &inherited
                } else {
                    return n
                        .marks
                        .default
                        .ok_or_else(|| format!("missing required {label}"));
                };
                let read =
                    |t: &Ty, s: &String| self.scalar(t, s).map_err(|e| format!("{label}: {e}"));
                match t {
                    Ty::List(item) => Ok(Val::Array(
                        self.ctx.new_array(
                            raw.iter()
                                .map(|s| read(item, s))
                                .collect::<Checked<Vec<_>>>()?,
                        ),
                    )),
                    Ty::Opt(item) => raw.last().map_or(Ok(Val::Null), |s| read(item, s)),
                    Ty::Bool if raw.is_empty() => Ok(Val::Bool(false)),
                    _ => read(
                        t,
                        raw.last()
                            .ok_or_else(|| format!("missing value for {label}"))?,
                    ),
                }
            }
        }
    }

    // r[impl lina.std.cli.parse]
    fn run(&self, opts: &mut Options, args: Vec<String>, exit: bool) -> Checked<Outcome<'gc>> {
        let root = self.tree()?;
        let mut active = vec![];
        root.leaves(&mut active);
        let mut input = Input::default();
        let mut words = vec![];
        let mut args = args.into_iter();
        let mut literal = false;
        while let Some(token) = args.next() {
            if !literal && token == "--" {
                literal = true;
                continue;
            }
            if !literal && token.starts_with('-') && token != "-" && token.parse::<f64>().is_err() {
                match token.as_str() {
                    "-h" | "--help" => return Ok(Outcome::Print(self.usage(&root, opts))),
                    "--help-json" => {
                        return Ok(Outcome::Print(self.document(&root, opts)?.to_string()));
                    }
                    "--version" if !opts.version.is_empty() => {
                        return Ok(Outcome::Print(opts.version.clone()));
                    }
                    "--json" if exit => opts.json_errors = true,
                    _ => (),
                }
                let (flag, attached) = token
                    .split_once('=')
                    .map_or((token.as_str(), None), |(k, v)| (k, Some(v)));
                let found = active.iter().find_map(|n| {
                    if !matches!(n.kind, Kind::Leaf(_)) {
                        return None;
                    }
                    n.flags()
                        .into_iter()
                        .find(|(s, _)| s == flag)
                        .map(|(_, reset)| (*n, reset))
                });
                let Some((n, reset)) = found else {
                    if exit && token == "--json" {
                        continue;
                    }
                    let suggestion = active
                        .iter()
                        .filter(|n| !n.marks.has("hidden"))
                        .flat_map(|n| n.flags())
                        .find(|(s, _)| close(flag, s));
                    let hint =
                        suggestion.map_or(String::new(), |(s, _)| format!("; did you mean {s}?"));
                    return Err(format!("unknown flag {flag}{hint}"));
                };
                let dest = input.values.entry(n.id).or_default();
                if reset {
                    if attached.is_some() {
                        return Err(format!("{flag} takes no value"));
                    }
                    dest.clear();
                } else {
                    let value = match attached {
                        Some(s) => s.to_owned(),
                        None if n.boolean() => "true".into(),
                        None => args
                            .next()
                            .ok_or_else(|| format!("missing value for {flag}"))?,
                    };
                    dest.push(value);
                }
                continue;
            }
            let command = active.iter().copied().find(|n| {
                matches!(n.kind, Kind::Commands(_)) && !input.choices.contains_key(&n.id)
            });
            if let Some(n) = command {
                if let Kind::Commands(v) = &n.kind {
                    let i = v.iter().position(|c| c.name == token).ok_or_else(|| {
                        format!("unknown command {token:?} (expected {})", names(v))
                    })?;
                    input.choices.insert(n.id, i);
                    v[i].leaves(&mut active);
                }
            } else {
                words.push(token);
            }
        }
        let mut words = words.into_iter();
        for n in active
            .iter()
            .filter(|n| n.positional() && matches!(n.kind, Kind::Leaf(_)))
        {
            if input.values.contains_key(&n.id) {
                continue;
            }
            if n.list() {
                let rest = words.by_ref().collect::<Vec<_>>();
                if !rest.is_empty() {
                    input.values.insert(n.id, rest);
                }
            } else if let Some(v) = words.next() {
                input.values.insert(n.id, vec![v]);
            }
        }
        if let Some(extra) = words.next() {
            return Err(format!("unexpected positional {extra:?}"));
        }
        self.build(&root, &input, opts).map(Outcome::Value)
    }

    fn unit(&self, t: &Ty) -> bool {
        self.variants(t)
            .is_some_and(|v| v.iter().all(|(_, ts)| ts.is_empty()))
    }

    fn label(&self, t: &Ty) -> String {
        match t {
            Ty::Int => "int".into(),
            Ty::Float => "float".into(),
            Ty::Str => "str".into(),
            Ty::Bool => "bool".into(),
            Ty::Opt(i) => format!("{}?", self.label(i)),
            Ty::List(i) => format!("[{}]", self.label(i)),
            _ if self.unit(t) => self
                .variants(t)
                .unwrap()
                .iter()
                .map(|(id, _)| json::variant_name(self.ctx, *id).to_kebab_case())
                .collect::<Vec<_>>()
                .join("|"),
            _ => "json".into(),
        }
    }

    fn encoded(&self, v: Val<'gc>) -> Checked<String> {
        let mut out = String::new();
        json::encode_into(self.ctx, v, &mut out, 0, usize::MAX)?;
        Ok(out)
    }

    fn spelling(&self, t: &Ty, v: Val<'gc>) -> Checked<String> {
        // A nullable list element needs to distinguish null from the word "null".
        if matches!(t, Ty::Opt(_)) {
            return self.encoded(v);
        }
        Ok(match v {
            Val::Str(s) => s.as_str().into(),
            Val::Int(i) => i.to_string(),
            Val::Float(f) => f.to_string(),
            Val::Bool(b) => b.to_string(),
            _ if self.unit(t) => {
                json::variant_name(self.ctx, parts(v).ok_or("expected variant")?.0).to_kebab_case()
            }
            _ => self.encoded(v)?,
        })
    }

    // r[impl lina.std.cli.to-args]
    fn emit(&self, n: &Node<'gc>, v: Val<'gc>, out: &mut Arguments) -> Checked<()> {
        match &n.kind {
            Kind::Record(_, fields) => {
                let (_, values) = parts(v).ok_or("expected struct")?;
                for (child, val) in fields.iter().zip(values) {
                    self.emit(child, val, out)?;
                }
            }
            Kind::Commands(choices) => {
                let (sid, _) = parts(v).ok_or("expected command")?;
                let choice = choices
                    .iter()
                    .find(|c| matches!(c.kind,Kind::Record(id,_) if id==sid))
                    .ok_or("unknown command")?;
                out.commands.push(choice.name.clone());
                self.emit(choice, v, out)?;
            }
            Kind::Leaf(t) => {
                let negative = format!("--no-{}", n.name);
                let positive = format!("--{}", n.name);
                if n.boolean() && !n.positional() {
                    out.flags.push(if matches!(v, Val::Bool(true)) {
                        positive
                    } else {
                        negative
                    });
                } else if matches!(v, Val::Null) || n.list() && v.seq_len() == Some(0) {
                    out.flags.push(negative);
                } else {
                    let mut add = |item: &Ty, val| -> Checked<()> {
                        let s = self.spelling(item, val)?;
                        if n.positional() {
                            out.words.push(s)
                        } else {
                            out.flags.push(format!("{positive}={s}"))
                        }
                        Ok(())
                    };
                    match t {
                        Ty::List(item) => {
                            for val in sequence(v) {
                                add(item, val)?
                            }
                        }
                        Ty::Opt(item) => add(item, v)?,
                        _ => add(t, v)?,
                    }
                }
            }
        }
        Ok(())
    }

    fn document(&self, root: &Node<'gc>, opts: &Options) -> Checked<Value> {
        Ok(
            json!({"prog":opts.prog,"about":opts.about,"version":opts.version,"fields":self.describe(root)?}),
        )
    }
    fn describe(&self, n: &Node<'gc>) -> Checked<Vec<Value>> {
        let mut nodes = vec![];
        n.leaves(&mut nodes);
        let mut fields = vec![];
        for f in nodes {
            let m = &f.marks;
            let mut row = json!({"name":f.name,"short":m.get("short"),"help":m.get("help").unwrap_or(""),
            "hidden":m.has("hidden"),"positional":f.positional(),"env":m.get("env"),"required":m.default.is_none()});
            if let Some(v) = m.default {
                row["default"] =
                    serde_json::from_str(&self.encoded(v)?).map_err(|e| e.to_string())?;
            }
            match &f.kind {
                Kind::Leaf(t) => {
                    row["type"] = json!(self.label(t));
                    row["flags"] = json!(f.flags().into_iter().map(|(s, _)| s).collect::<Vec<_>>());
                }
                Kind::Commands(v) => {
                    row["type"] = json!("command");
                    let mut commands = vec![];
                    for c in v {
                        commands.push(json!({"name":c.name,"fields":self.describe(c)?}));
                    }
                    row["commands"] = Value::Array(commands);
                }
                _ => unreachable!(),
            }
            fields.push(row);
        }
        Ok(fields)
    }
    fn usage(&self, root: &Node<'gc>, opts: &Options) -> String {
        let mut rows = vec![];
        self.rows(root, "", &mut rows);
        rows.push(("-h, --help".into(), "Show this help".into()));
        rows.push(("--help-json".into(), "Print the command schema".into()));
        if !opts.version.is_empty() {
            rows.push(("--version".into(), opts.version.clone()));
        }
        let width = rows
            .iter()
            .map(|(s, _)| s.chars().count())
            .max()
            .unwrap_or(0);
        let mut usage = format!("Usage: {} [options]", opts.prog);
        let mut fields = vec![];
        root.leaves(&mut fields);
        for f in fields.iter().filter(|f| !f.marks.has("hidden")) {
            if let Kind::Commands(v) = &f.kind {
                usage.push_str(&format!(" <{}>", names(v)));
            }
        }
        for f in fields
            .iter()
            .filter(|f| f.positional() && !f.marks.has("hidden"))
        {
            let s = if f.list() {
                format!("{}...", f.name)
            } else {
                f.name.clone()
            };
            usage.push_str(&if f.marks.default.is_some() {
                format!(" [{s}]")
            } else {
                format!(" <{s}>")
            });
        }
        usage.push_str(&format!("\n{}\n", opts.about));
        for (flag, desc) in rows {
            usage.push_str(&format!("\n  {flag:width$}  {desc}"));
        }
        usage
    }
    fn rows(&self, n: &Node<'gc>, indent: &str, out: &mut Vec<(String, String)>) {
        let mut flat = vec![];
        n.leaves(&mut flat);
        for f in flat {
            let m = &f.marks;
            if m.has("hidden") {
                continue;
            }
            let mut desc = m.get("help").unwrap_or("").to_owned();
            if let Some(v) = m.default {
                if let Ok(s) = self.encoded(v) {
                    desc.push_str(&format!(" [default: {s}]"));
                }
            } else {
                desc.push_str(" [required]");
            }
            if let Some(s) = m.get("env") {
                desc.push_str(&format!(" [env: {s}]"));
            }
            match &f.kind {
                Kind::Commands(v) => {
                    for c in v {
                        out.push((format!("{indent}{}", c.name), desc.clone()));
                        self.rows(c, &format!("{indent}  "), out);
                    }
                }
                Kind::Leaf(t) => {
                    let label = if f.positional() {
                        f.name.clone()
                    } else {
                        f.flags()
                            .into_iter()
                            .map(|(s, _)| s)
                            .collect::<Vec<_>>()
                            .join(", ")
                    };
                    out.push((format!("{indent}{label} <{}>", self.label(t)), desc));
                }
                _ => unreachable!(),
            }
        }
    }
}

fn names(v: &[Node]) -> String {
    v.iter()
        .map(|n| n.name.as_str())
        .collect::<Vec<_>>()
        .join("|")
}
fn close(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let i = a.iter().zip(b).take_while(|(x, y)| x == y).count();
    let (a, b) = (&a[i..], &b[i..]);
    a.get(1..) == Some(b)
        || b.get(1..) == Some(a)
        || a.get(1..) == b.get(1..)
        || (a.len() >= 2 && b.len() >= 2 && a[0] == b[1] && a[1] == b[0] && a[2..] == b[2..])
}

#[derive(Default)]
struct Arguments {
    commands: Vec<String>,
    flags: Vec<String>,
    words: Vec<String>,
}
impl Arguments {
    fn finish(mut self) -> Vec<String> {
        self.commands.append(&mut self.flags);
        if self.words.iter().any(|s| s.starts_with('-')) {
            self.commands.push("--".into());
        }
        self.commands.append(&mut self.words);
        self.commands
    }
}

fn checked<'gc>(
    ctx: Ctx<'gc>,
    meta: Option<anon::U<'gc>>,
    opts: Options,
    argv: Vec<String>,
) -> Checked<anon::T<'gc>> {
    let mut opts = opts;
    match Spec::read(ctx, meta).and_then(|s| s.run(&mut opts, argv, false)) {
        Ok(Outcome::Value(v)) => Ok(anon::Anon(v)),
        Ok(Outcome::Print(s)) => Err(s),
        Err(e) => Err(opts.error(e)),
    }
}

/// Read arguments into the expected struct. Help requests raise the help text.
#[native]
#[effects(io)]
fn parse<'gc>(
    ctx: Ctx<'gc>,
    argv: Vec<String>,
    meta: Option<anon::U<'gc>>,
) -> Raisable<anon::T<'gc>> {
    checked(ctx, meta, Options::new("", ""), argv).into()
}

/// Read arguments with a struct of prog, about, version, allow_env and json_errors options.
#[native]
#[effects(io)]
fn parse_with<'gc>(
    ctx: Ctx<'gc>,
    opts: anon::V<'gc>,
    argv: Vec<String>,
    meta: Option<anon::U<'gc>>,
) -> Raisable<anon::T<'gc>> {
    Options::read(ctx, opts.0)
        .and_then(|o| checked(ctx, meta, o, argv))
        .into()
}

/// Print requested help and exit 0, or report a usage error and exit 2.
#[native]
#[effects(io)]
fn parse_or_exit<'gc>(
    ctx: Ctx<'gc>,
    prog: &str,
    about: &str,
    argv: Vec<String>,
    meta: Option<anon::U<'gc>>,
) -> Result<anon::T<'gc>, RtErr> {
    let mut opts = Options::new(prog, about);
    // An earlier unknown flag can stop the scanner before it reaches --json.
    let json_requested = argv
        .iter()
        .take_while(|s| s.as_str() != "--")
        .any(|s| s == "--json");
    let (status, text) = match Spec::read(ctx, meta).and_then(|s| s.run(&mut opts, argv, true)) {
        Ok(Outcome::Value(v)) => return Ok(anon::Anon(v)),
        Ok(Outcome::Print(s)) => (0, s),
        Err(e) => {
            if e.starts_with("unknown flag ") {
                opts.json_errors |= json_requested;
            }
            (2, opts.error(e))
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        if ctx.fixture::<super::sys::ExitTrap>().enabled() {
            return Err(RtErr::Custom(format!("cli::parse_or_exit({status}): {text}")));
        }
        if status == 0 {
            println!("{text}");
        } else {
            eprintln!("{text}");
        }
        std::process::exit(status)
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = status;
        Err(RtErr::Custom(text))
    }
}

/// Generate argv in declaration order, including explicit resets and hidden fields.
#[native]
fn to_args<'gc>(
    ctx: Ctx<'gc>,
    cfg: anon::T<'gc>,
    meta: Option<anon::U<'gc>>,
) -> Result<Vec<String>, RtErr> {
    let generate = || -> Checked<Vec<String>> {
        let spec = Spec::read(ctx, meta)?;
        let mut out = Arguments::default();
        spec.emit(&spec.tree()?, cfg.0, &mut out)?;
        Ok(out.finish())
    };
    generate().map_err(RtErr::Custom)
}

/// Format usage for Args, or supply a config value as the third argument.
#[native]
fn help<'gc>(
    ctx: Ctx<'gc>,
    prog: &str,
    about: &str,
    _cfg: Option<anon::T<'gc>>,
    meta: Option<anon::U<'gc>>,
) -> Result<String, RtErr> {
    Spec::read(ctx, meta)
        .and_then(|s| Ok(s.usage(&s.tree()?, &Options::new(prog, about))))
        .map_err(RtErr::Custom)
}

/// Describe Args or a supplied config type in the same format as --help-json.
#[native]
fn schema<'gc>(
    ctx: Ctx<'gc>,
    prog: &str,
    about: &str,
    _cfg: Option<anon::T<'gc>>,
    meta: Option<anon::U<'gc>>,
) -> Result<String, RtErr> {
    Spec::read(ctx, meta)
        .and_then(|s| {
            Ok(s.document(&s.tree()?, &Options::new(prog, about))?
                .to_string())
        })
        .map_err(RtErr::Custom)
}
