use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[clap(
    author,
    version,
    about = "Check, build, and run Lina. Use lina -e 'print(2 + 3)' or pipe source to lina -."
)]
#[clap(setting(clap::AppSettings::ArgRequiredElseHelp))]
pub struct Cli {
    /// Force color output instead of deferring.
    #[clap(long, global = true)]
    pub color: bool,
    /// If provided the total duration lina ran for will be printed at the end.
    #[clap(long, global = true)]
    pub time: bool,
    /// Dump the compiled bytecode per body (op count, register count, move count, disassembly).
    #[clap(long, global = true)]
    pub dump_bytes: bool,
    /// Dump the SSA IR (blocks, phis, instructions) before codegen.
    #[clap(long = "dump-ir", global = true)]
    pub dump_ir: bool,
    /// Emit JSON on every command. Run streams JSONL with print templates, typed values, checks and a final result.
    #[clap(long, global = true)]
    pub json: bool,
    /// Output format for all commands, text (default) or json (same as --json).
    #[clap(long, global = true, value_name = "FORMAT")]
    pub format: Option<String>,
    #[clap(subcommand)]
    pub command: Option<Commands>,
}

impl Cli {
    pub fn is_json(&self) -> bool {
        self.json || matches!(self.format.as_deref(), Some("json"))
    }
}

#[derive(Subcommand, Debug)]
pub enum Commands {
    /// Checks the validity of the provided directory of lina code.
    Check {
        /// Check a flat set of entry files in one query session.
        #[clap(long, multiple_values = true, min_values = 1, conflicts_with = "path", parse(from_os_str))]
        files: Vec<PathBuf>,
        /// Include query counters for --files.
        #[clap(long, requires = "files")]
        stats: bool,
        /// Store the --files query cache here (default .lina-cache/capillary.v1).
        #[clap(long, requires = "files", parse(from_os_str))]
        cache: Option<PathBuf>,
        /// Start --files cold and do not write the query cache.
        #[clap(long, requires = "files")]
        no_cache: bool,
        /// Report only the diagnostics inside this function.
        #[clap(long, value_name = "FN", conflicts_with = "files")]
        only: Option<String>,
        /// Refuse a call of todo() or unimplemented().
        #[clap(long)]
        deny_todo: bool,
        /// Refuse leftover pipeline `|> echo` trace expressions.
        #[clap(long)]
        deny_echo: bool,
        /// The path to the project directory to run on. Uses the current directory if not
        /// provided.
        #[clap(parse(from_os_str))]
        path: Option<PathBuf>,
    },
    /// Runs a lina script, or a project directory containing a main.lina.
    Run {
        /// Evaluate source directly. Use print(...) for output.
        #[clap(short = 'e', value_name = "CODE", conflicts_with = "path", allow_hyphen_values = true)]
        eval: Option<String>,
        /// Script, project directory (default current directory), or - for stdin.
        #[clap(parse(from_os_str))]
        path: Option<PathBuf>,

        /// Reuse cached passes of checks that no edit can reach. Runs the rest.
        #[clap(long)]
        affected: bool,
        /// Store the --affected query cache here (default .lina-cache/capillary.v1).
        #[clap(long, requires = "affected", parse(from_os_str))]
        cache: Option<PathBuf>,
        /// With --affected, plan from a cold cache and do not write it.
        #[clap(long, requires = "affected")]
        no_cache: bool,
        /// Run only the checks that can reach this function.
        #[clap(long, value_name = "FN")]
        only: Option<String>,
        /// Refuse a call of todo() or unimplemented().
        #[clap(long)]
        deny_todo: bool,
        /// Write an opt-in Chrome Trace Event JSON file (loadable by Perfetto).
        #[clap(long, value_name = "FILE", parse(from_os_str))]
        trace: Option<PathBuf>,

        /// Inject a validated typed build-time artifact as a read-only top-level
        /// binding (`NAME=PATH`, repeatable). Reads no original source assets.
        #[clap(
            long = "embed",
            multiple_occurrences = true,
            number_of_values = 1,
            value_name = "NAME=PATH"
        )]
        embed: Vec<String>,

        /// Arguments forwarded to the script, accessible as `std::sys::arg(1..)`.
        /// `std::sys::arg(0)` is always the script path.
        /// Pass these after a `--` separator: `lina run script.lina -- foo bar`.
        #[clap(last = true)]
        script_args: Vec<String>,
    },
    /// Runs a script and its checks. With --mutate, puts one small bug at a
    /// time in the script and runs the checks that can reach it.
    Test {
        /// Script or project directory (default current directory).
        #[clap(parse(from_os_str))]
        path: Option<PathBuf>,
        /// Mutation testing: report each mutant as killed, survived, timeout
        /// or invalid. Exits 1 when a mutant survived.
        #[clap(long)]
        mutate: bool,
        /// Run only the checks that can reach this function. With --mutate,
        /// make only the mutants inside it.
        #[clap(long, value_name = "FN")]
        only: Option<String>,
        /// The op budget of one mutant run. The default is 10 times the ops
        /// of the run with no mutant, and at least 2,000,000.
        #[clap(long, requires = "mutate", value_name = "OPS")]
        budget: Option<u64>,
        /// The mutant classes, with commas between them: arith, cmp, const,
        /// sign, minmax, range, logic, cond, branch, guard, return.
        #[clap(long, requires = "mutate", value_name = "CLASSES")]
        classes: Option<String>,
        /// Refuse a call of todo() or unimplemented().
        #[clap(long)]
        deny_todo: bool,
        /// Run with no host access. A call that starts a process, writes a
        /// file, opens a socket, reads a clock or the environment, or ends
        /// the process fails the run, also in a file that the script
        /// imports. The script can read a file and its arguments.
        #[clap(long, conflicts_with = "mutate")]
        sealed: bool,
        /// Write the result of a sealed run to this new file as one JSON
        /// object: the checks, each machine that Lina searched, and each
        /// refused call. The command refuses a file that exists.
        #[clap(long, requires = "sealed", value_name = "PATH", parse(from_os_str))]
        report: Option<PathBuf>,
        /// Arguments forwarded to the script, after a `--` separator.
        #[clap(last = true)]
        script_args: Vec<String>,
    },
    /// Prints the content hash of every top-level fn in a lina file.
    Hash {
        /// The .lina file to hash. Hashes every `.lina` under a directory if one
        /// is provided; uses the current directory if not provided.
        #[clap(parse(from_os_str))]
        path: Option<PathBuf>,

        /// Print the scoped hash instead: locals alpha-renamed, same-source
        /// callee references replaced by the callee's content hash.
        #[clap(long)]
        scoped: bool,

        /// Print each fn's dependency edges beneath it — the `@dep:` reloc
        /// sites (written name → callee content hash) and `@self` recursion
        /// points, in canonical order. Implies scoped hashes.
        #[clap(long)]
        deps: bool,
    },
    /// Prints the contract of each module: definition IDs, structural hashes,
    /// signatures, effects, fields, tags and call edges. Use --json for the
    /// archive. The text is the same for the same sources.
    Iface {
        /// Read the `.memex` pages of a folder too.
        #[clap(long)]
        pages: bool,
        /// Parse only: calls resolve by name and no effect is inferred.
        #[clap(long)]
        no_solve: bool,
        /// Files or folders. Uses the current directory if not provided.
        #[clap(parse(from_os_str))]
        paths: Vec<PathBuf>,
    },
    /// Reads the compiler tables: modules, fns, structs, fields, calls,
    /// effects and attrs.
    Meta {
        #[clap(subcommand)]
        command: MetaCommands,
    },
    /// Builds but does not run; with `--bin` or `--eject-rust`, emits a standalone artifact
    Build {
        /// Emit a standalone multi-file `LINABDL2` executable backed by `lina-rt`.
        #[clap(long = "bin", value_name = "OUT", conflicts_with = "eject-rust", parse(from_os_str))]
        bin_out: Option<PathBuf>,
        /// Emit a standalone zero-Memex Cargo project with `bcgen`-specialized native Rust bodies.
        #[clap(long = "eject-rust", value_name = "DIR", conflicts_with = "bin-out", parse(from_os_str))]
        eject_rust: Option<PathBuf>,
        /// Optional path to a prebuilt `lina-rt` runner binary for `--bin`.
        #[clap(long = "rt", value_name = "PATH", requires = "bin-out", parse(from_os_str))]
        rt_bin: Option<PathBuf>,
        /// Optional path to `lina/crates` for `--eject-rust`.
        #[clap(long = "lina-crates", value_name = "DIR", requires = "eject-rust", parse(from_os_str))]
        lina_crates: Option<PathBuf>,
        /// The path to the entry file or project directory to build. Uses the current directory if not
        /// provided.
        #[clap(parse(from_os_str))]
        path: Option<PathBuf>,
    },
    /// Transpiles a C++ file to lina source and prints it, along with any
    /// diagnostics. The result is what `lina run file.cpp` would execute.
    Cpp {
        /// The .cpp file to transpile.
        #[clap(parse(from_os_str))]
        path: PathBuf,
    },
    /// Canonicalizes lina source formatting: indentation, spacing,
    /// comments preserved. Rewrites each `.lina` file in place;
    /// reads stdin and writes stdout when given no paths (or `-`).
    Fmt {
        /// List files that would change without writing them; exit 1
        /// when any do (for CI).
        #[clap(long)]
        check: bool,

        /// Rewrite weak `@alias` spellings to their canonical names.
        /// Peer `@glyph` spellings are never rewritten.
        #[clap(long)]
        fix: bool,

        /// Files or directories to format. Directories walk recursively
        /// for `.lina`. No paths (or `-`) reads stdin.
        #[clap(parse(from_os_str))]
        paths: Vec<PathBuf>,
    },
    /// Audit transitive trust escape hatches (JsAny, unsafe, @external/FFI).
    Audit {
        /// Report direct and transitive escape hatches across the call graph.
        #[clap(long)]
        trust: bool,
        /// Read `.memex` pages of a folder too.
        #[clap(long)]
        pages: bool,
        /// Files or folders. Uses the current directory if not provided.
        #[clap(parse(from_os_str))]
        paths: Vec<PathBuf>,
    },
    /// Assemble a fn by scoped content address from a blob dir: fetch the
    /// blob, follow its `@dep:` edges, rename markers, print the linked
    /// module source. The read half of `host::publish`'s blob store.
    Link {
        /// The scoped address — a lone `S`, or `G:i` for a member of a
        /// dependency cycle's group blob.
        addr: String,

        /// The blob dir — `blobs/` (its `blobs-scoped/` sibling is read)
        /// or a `blobs-scoped/` dir directly. Defaults to `./blobs-scoped`.
        #[clap(long, parse(from_os_str))]
        blobs: Option<PathBuf>,
    },
    /// Build, check, inspect, or bundle typed build-time embedded artifacts (`LINAEAV1`).
    Embed {
        #[clap(subcommand)]
        command: EmbedCommands,
    },
    /// Start an interactive REPL session backed by Capillary incremental state.
    Repl {
        /// Optional script or file to evaluate before entering the REPL loop.
        #[clap(parse(from_os_str))]
        load: Option<PathBuf>,
        /// Path to load and save REPL input history.
        #[clap(long, parse(from_os_str))]
        history: Option<PathBuf>,
        /// Disable loading and saving REPL history.
        #[clap(long)]
        no_history: bool,
    },
}

#[derive(Subcommand, Debug)]
pub enum MetaCommands {
    /// Prints every table as one JSON object, for `std::meta::load`.
    Tables {
        /// Read the `.memex` pages of a folder too.
        #[clap(long)]
        pages: bool,
        /// Parse only: calls resolve by name and no effect is inferred.
        #[clap(long)]
        no_solve: bool,
        /// Files or folders. Uses the current directory if not provided.
        #[clap(parse(from_os_str))]
        paths: Vec<PathBuf>,
    },
    /// Prints the rows of one table.
    Query {
        /// modules, fns, structs, fields, calls, effects or attrs.
        table: String,
        /// Keep a row when col=value, col!=value or col~part holds. Repeat
        /// the flag to add a clause.
        #[clap(
            long = "where",
            multiple_occurrences = true,
            number_of_values = 1,
            value_name = "CLAUSE"
        )]
        filters: Vec<String>,
        /// The columns to print, with commas between them.
        #[clap(long, value_name = "COLUMNS")]
        select: Option<String>,
        /// Read the `.memex` pages of a folder too.
        #[clap(long)]
        pages: bool,
        /// Parse only: calls resolve by name and no effect is inferred.
        #[clap(long)]
        no_solve: bool,
        /// Files or folders. Uses the current directory if not provided.
        #[clap(parse(from_os_str))]
        paths: Vec<PathBuf>,
    },
    /// Applies architecture rules to the tables. Exits 1 on a finding that
    /// the baseline does not allow.
    Lint {
        /// A Lina file with `pub fn rules() -> [meta::Rule]`. The default is
        /// `std::meta::default_rules()`.
        #[clap(long, parse(from_os_str))]
        rules: Option<PathBuf>,
        /// One `file<TAB>count` line per file: the findings each file may keep.
        #[clap(long, parse(from_os_str))]
        baseline: Option<PathBuf>,
        /// Write the counts of this run to --baseline and exit 0.
        #[clap(long, requires = "baseline")]
        write_baseline: bool,
        /// Read the `.memex` pages of a folder too.
        #[clap(long)]
        pages: bool,
        /// Parse only: calls resolve by name and no effect is inferred.
        #[clap(long)]
        no_solve: bool,
        /// Files or folders. Uses the current directory if not provided.
        #[clap(parse(from_os_str))]
        paths: Vec<PathBuf>,
    },
}

#[derive(Subcommand, Debug)]
pub enum EmbedCommands {
    /// Run a pure `pub fn build(inputs: {str}) -> T` transform on declared inputs
    /// and write a deterministic `LINAEAV1` artifact.
    Build {
        /// Transform `.lina` file declaring `pub fn build(inputs: {str}) -> T`.
        #[clap(parse(from_os_str))]
        transform: PathBuf,
        /// Declared input asset (`NAME=PATH`, repeatable).
        #[clap(
            long = "input",
            multiple_occurrences = true,
            number_of_values = 1,
            value_name = "NAME=PATH"
        )]
        inputs: Vec<String>,
        /// Output `.lna` artifact path.
        #[clap(long, value_name = "PATH", parse(from_os_str))]
        out: PathBuf,
        /// Maximum VM operations allowed for the build-time transform.
        #[clap(long, default_value_t = 10_000_000, value_name = "OPS")]
        max_ops: u64,
        /// Maximum total declared input bytes allowed.
        #[clap(long, default_value_t = 16 * 1024 * 1024, value_name = "BYTES")]
        max_input_bytes: u64,
        /// Maximum encoded output payload bytes allowed.
        #[clap(long, default_value_t = 16 * 1024 * 1024, value_name = "BYTES")]
        max_output_bytes: u64,
    },
    /// Verify whether an existing artifact matches current code, transitive `use`
    /// dependencies, inputs, compiler fingerprint, and feature mask.
    Check {
        /// Transform `.lina` file.
        #[clap(parse(from_os_str))]
        transform: PathBuf,
        /// Declared input asset (`NAME=PATH`, repeatable).
        #[clap(
            long = "input",
            multiple_occurrences = true,
            number_of_values = 1,
            value_name = "NAME=PATH"
        )]
        inputs: Vec<String>,
        /// Existing `.lna` artifact to validate.
        #[clap(long, value_name = "PATH", parse(from_os_str))]
        artifact: PathBuf,
        /// Maximum total declared input bytes allowed.
        #[clap(long, default_value_t = 16 * 1024 * 1024, value_name = "BYTES")]
        max_input_bytes: u64,
    },
    /// Inspect and integrity-check any `LINAEAV1` artifact (including stdlib images).
    Inspect {
        /// Path to a `LINAEAV1` artifact file.
        #[clap(parse(from_os_str))]
        artifact: PathBuf,
    },
    /// Build a standalone single-file executable bundling the Lina runtime,
    /// computed artifact, and runtime script (`LINABDL1` footer).
    Bundle {
        /// Transform `.lina` file declaring `pub fn build(inputs: {str}) -> T`.
        #[clap(parse(from_os_str))]
        transform: PathBuf,
        /// Declared input asset (`NAME=PATH`, repeatable).
        #[clap(
            long = "input",
            multiple_occurrences = true,
            number_of_values = 1,
            value_name = "NAME=PATH"
        )]
        inputs: Vec<String>,
        /// Logical binding name injected into the runtime script.
        #[clap(long, value_name = "NAME")]
        name: String,
        /// Runtime `.lina` script to bundle with the artifact.
        #[clap(long, value_name = "PATH", parse(from_os_str))]
        runtime: PathBuf,
        /// Output standalone executable path.
        #[clap(long, value_name = "PATH", parse(from_os_str))]
        out: PathBuf,
        /// Maximum VM operations allowed for the build-time transform.
        #[clap(long, default_value_t = 10_000_000, value_name = "OPS")]
        max_ops: u64,
        /// Maximum total declared input bytes allowed.
        #[clap(long, default_value_t = 16 * 1024 * 1024, value_name = "BYTES")]
        max_input_bytes: u64,
        /// Maximum encoded output payload bytes allowed.
        #[clap(long, default_value_t = 16 * 1024 * 1024, value_name = "BYTES")]
        max_output_bytes: u64,
    },
}
