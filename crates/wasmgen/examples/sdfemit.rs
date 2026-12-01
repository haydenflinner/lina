//! `sdfemit <src.mim> <out.wasm>`. Emit a program through the IR lane with
//! the float natives that map onto wasm ops inlined (as `wgbench` does), and
//! print a JSON manifest a browser harness needs: each export's function
//! name, and each `env` import's native name, so JS can bind real bodies.

use std::collections::HashMap;

use mimas::Vm;
use mimas_wasmgen::{MathNatives, MathOp, Opts, wfull::emit_waffle_ir};

fn main() {
    let mut a = std::env::args().skip(1);
    let src_path = a.next().expect("usage: sdfemit <src.mim> <out.wasm>");
    let out = a.next().expect("usage: sdfemit <src.mim> <out.wasm>");
    let src = std::fs::read_to_string(&src_path).expect("read src");
    let t0 = std::time::Instant::now();
    let (program, ir, _s) =
        Vm::compile_parts_ir(&[("main", src.as_str())], mimas::library::std).expect("compile");
    let t1 = std::time::Instant::now();
    let lib = Vm::new().install_library(mimas::library::std);
    let mut natives: HashMap<u32, String> = HashMap::new();
    let mut math = MathNatives::new();
    for (id, e) in lib.natives() {
        let name = match e {
            api::ApiEntry::Function(f) => format!("{}::{}", f.module.join("::"), f.name),
            api::ApiEntry::Method(m) => format!("{}::{}", m.recv_ty, m.name),
            _ => format!("native {id:?}"),
        };
        let k = id.index() as u32;
        let op = match name.as_str() {
            "float::abs" => Some(MathOp::Abs),
            "float::min" => Some(MathOp::Min),
            "float::max" => Some(MathOp::Max),
            "float::floor" => Some(MathOp::Floor),
            "float::to" => Some(MathOp::Identity),
            _ => None,
        };
        if let Some(op) = op {
            math.insert(k, op);
        }
        natives.insert(k, name);
    }
    let t2 = std::time::Instant::now();
    let w = emit_waffle_ir(
        &ir,
        &program.strs,
        &Opts::default(),
        None,
        Some(&math),
        0,
        0,
    )
    .expect("emit_waffle_ir");
    let t3 = std::time::Instant::now();
    eprintln!(
        "compile {:?}  emit {:?}  bytes {}",
        t1 - t0,
        t3 - t2,
        w.bytes.len()
    );
    std::fs::write(&out, &w.bytes).expect("write wasm");

    let mut fnames = HashMap::new();
    fn walk(m: &mimas::vm::Module, prefix: &str, names: &mut HashMap<usize, String>) {
        for (n, f) in &m.functions {
            names.insert(f.body.index(), format!("{prefix}{n}"));
        }
        for (n, sub) in &m.modules {
            walk(sub, &format!("{prefix}{n}::"), names);
        }
    }
    walk(&program.root, "", &mut fnames);
    fnames.insert(program.entry.index(), "<top>".into());
    let exports: Vec<String> = w
        .bodies
        .iter()
        .map(|b| {
            format!(
                "\"{}\":\"{}\"",
                fnames.get(&b.body).cloned().unwrap_or_default(),
                b.name
            )
        })
        .collect();
    let skipped: Vec<String> = w
        .skipped
        .iter()
        .map(|s| format!("\"b{}: {}\"", s.body, s.reason.replace('"', "'")))
        .collect();
    // import names are `n{id}_{sig}_{ret}`; hand JS the native name per id
    let nat: Vec<String> = natives
        .iter()
        .map(|(k, v)| format!("\"{k}\":\"{v}\""))
        .collect();
    println!(
        "{{\"exports\":{{{}}},\"skipped\":[{}],\"natives\":{{{}}}}}",
        exports.join(","),
        skipped.join(","),
        nat.join(",")
    );
}
