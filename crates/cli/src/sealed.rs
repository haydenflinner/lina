//! `lina test --sealed`: a run that has no host access, and the report of
//! what it reached.
//!
//! A program can print any text, and a program with host access can start
//! a process that prints to the same output or can end the process before
//! a machine search starts. So the output of `lina test` does not show
//! that Lina searched a machine. A sealed run closes both ways:
//!
//! - The Vm has the whole library, so the program and each file that it
//!   imports compile as they do for `lina test`. Each native that reaches
//!   the host is a refusal ([`library::SealAllow`]): a process, a write of
//!   a file, a socket, a clock, the environment, the end of the process.
//!   A call of one fails the run. The program can catch the error, and
//!   the run still fails, because the name is on the list of the seal.
//! - With `--report PATH` the command writes one JSON object to PATH when
//!   the run ends. The program writes no file, and the command refuses a
//!   PATH that exists. So a reader of PATH reads what this command wrote
//!   in this run, or finds no file.
//!
//! The report says `completed` only when the program, each check, each
//! machine search and each refinement check ran to its end. A run that
//! stops before that, for an error or a refusal, says `completed: false`.
//! A process that dies writes no report.

use serde_json::{Value, json};
use std::{cell::RefCell, path::PathBuf, rc::Rc};

/// The version covers the seal policy as well as the report fields.
/// V2 refuses host entropy and ECS time, including in imports and child VMs.
/// V1 had the same fields but did not guarantee those refusals.
pub const REPORT_SCHEMA: &str = "lina.test.sealed.v2";

/// What a sealed run reached. `build` fills it in.
#[derive(Default)]
pub struct Verdict {
    /// The names of the natives that the seal refused, in call order. The
    /// Vm holds the same list.
    pub denied: Rc<RefCell<Vec<String>>>,
    /// True when the program, the checks and the searches ran to the end.
    pub completed: bool,
    /// Why the run stopped before its end.
    pub error: Option<String>,
    /// The checks that passed, failed and were not reached.
    pub checks: (usize, usize, usize),
    /// One record for each machine that Lina searched, in file order.
    pub machines: Vec<Value>,
    /// The machine searches that did not pass.
    pub machines_failed: usize,
    /// The refinement checks that did not pass.
    pub refines_failed: usize,
}

impl Verdict {
    /// The names that the seal refused.
    pub fn denied(&self) -> Vec<String> {
        self.denied.borrow().clone()
    }

    /// The report as one JSON object.
    pub fn report(&self, file: &str, only: Option<&str>, exit_code: i32) -> Value {
        let denied = self.denied();
        json!({
            "schema": REPORT_SCHEMA,
            "file": file,
            "only": only,
            "sealed": true,
            "completed": self.completed,
            "ok": self.completed && exit_code == 0 && denied.is_empty(),
            "exit_code": exit_code,
            "error": self.error,
            "denied": denied,
            "checks": {
                "passed": self.checks.0,
                "failed": self.checks.1,
                "unreached": self.checks.2,
            },
            "machines": self.machines,
            "machines_failed": self.machines_failed,
            "refines_failed": self.refines_failed,
        })
    }
}

/// Why `--report PATH` cannot be the report of this run, before the run.
pub fn report_fault(path: &std::path::Path) -> Option<String> {
    // `symlink_metadata` also finds a link that points nowhere.
    if path.symlink_metadata().is_ok() {
        return Some(format!(
            "{} exists: a report is a new file, so that its reader does not read an older one",
            path.display()
        ));
    }
    None
}

/// Write the report: whole, or not at all. The text goes to a new file
/// beside PATH and then gets the name PATH.
pub fn write_report(path: &std::path::Path, report: &Value) -> std::io::Result<()> {
    use std::io::Write;
    let mut part = path.as_os_str().to_os_string();
    part.push(format!(".part-{}", std::process::id()));
    let part = PathBuf::from(part);
    let written = (|| {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&part)?;
        file.write_all(report.to_string().as_bytes())?;
        file.write_all(b"\n")?;
        file.sync_all()?;
        std::fs::hard_link(&part, path)
    })();
    let _ = std::fs::remove_file(&part);
    written
}
