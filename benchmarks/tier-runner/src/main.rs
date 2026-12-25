use std::{fs, time::Instant};

use lina::vm::{ExecuteError, Vm, tier};

fn run_vm(mut vm: Vm) -> Result<Vm, ExecuteError> {
    vm.run().map_err(ExecuteError::from)?;
    Ok(vm)
}

fn usage() -> ! {
    eprintln!("usage: lina-tier-runner [--without-ecs] [--mode async|sync|upfront|off] [--report] <script.mim>");
    std::process::exit(2)
}

fn usize_env(name: &str) -> Option<usize> {
    std::env::var(name).ok().and_then(|v| match v.as_str() {
        "" | "0" | "off" | "none" => None,
        _ => Some(v.parse().unwrap_or_else(|_| panic!("invalid {name}={v}"))),
    })
}

fn config() -> tier::Config {
    let mut config = tier::Config::default();
    if let Ok(v) = std::env::var("LINA_TIER_OPT_LEVEL").or_else(|_| std::env::var("MIMAS_TIER_OPT_LEVEL")) {
        config.knobs.opt_level = v;
    }
    if let Ok(v) = std::env::var("LINA_TIER_THRESHOLD").or_else(|_| std::env::var("MIMAS_TIER_THRESHOLD")) {
        config.threshold = v
            .parse()
            .unwrap_or_else(|_| panic!("invalid MIMAS_TIER_THRESHOLD={v}"));
    }
    if let Some(v) = usize_env("MIMAS_TIER_SHADOW_CAP") {
        config.knobs.shadow_cap = Some(v);
    } else if std::env::var("LINA_TIER_SHADOW_CAP").or_else(|_| std::env::var("MIMAS_TIER_SHADOW_CAP")).is_ok() {
        config.knobs.shadow_cap = None;
    }
    if let Some(v) = usize_env("MIMAS_TIER_MAX_CHUNK_OPS") {
        config.admission.max_chunk_ops = Some(v);
    } else if std::env::var("LINA_TIER_MAX_CHUNK_OPS").or_else(|_| std::env::var("MIMAS_TIER_MAX_CHUNK_OPS")).is_ok() {
        config.admission.max_chunk_ops = None;
    }
    if let Some(v) = usize_env("MIMAS_TIER_MAX_REGISTERS") {
        config.admission.max_registers = Some(
            u16::try_from(v).unwrap_or_else(|_| panic!("MIMAS_TIER_MAX_REGISTERS={v} does not fit u16")),
        );
    } else if std::env::var("LINA_TIER_MAX_REGISTERS").or_else(|_| std::env::var("MIMAS_TIER_MAX_REGISTERS")).is_ok() {
        config.admission.max_registers = None;
    }
    config
}

fn print_report(vm: &Vm) {
    let Some(report) = vm.tier_report() else {
        eprintln!("tier-report mode=off");
        return;
    };
    let bodies = report
        .compiled
        .iter()
        .map(|r| {
            format!(
                "b{}(name={:?},compile_ms={:.3},code={},ops={},native_ops={},install_ms={:.3})",
                r.body.index(),
                r.name.as_deref(),
                r.compile_time.as_secs_f64() * 1000.0,
                r.code_size,
                r.chunk_ops,
                report
                    .native_counts
                    .get(r.body.index())
                    .copied()
                    .unwrap_or(0),
                r.install_elapsed.as_secs_f64() * 1000.0,
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    let inert_bodies = report
        .inert_bodies
        .iter()
        .map(|b| format!("b{}", b.index()))
        .collect::<Vec<_>>()
        .join(",");
    eprintln!(
        "tier-report compiled={} failed={} requests={} inflight={} compile_ms={:.3} interpreted_ops={} native_ops={} total_ops={} bodies=[{}] failures={:?} inert={} inert_bodies=[{}]",
        report.compiled.len(),
        report.failed.len(),
        report.requests,
        report.inflight_bodies,
        report.compile_time_total.as_secs_f64() * 1000.0,
        report.interpreted_ops,
        report.native_ops,
        report.total_ops,
        bodies,
        report.failed,
        report.inert,
        inert_bodies,
    );
}

fn main() {
    let mut mode = "async".to_string();
    let mut report = std::env::var("LINA_TIER_REPORT").or_else(|_| std::env::var("MIMAS_TIER_REPORT")).is_ok();
    let mut path = None;
    let mut without_ecs = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--mode" => mode = args.next().unwrap_or_else(|| usage()),
            "--without-ecs" => without_ecs = true,
            "--report" => report = true,
            _ if arg.starts_with("--mode=") => mode = arg["--mode=".len()..].to_string(),
            _ if path.is_none() && !arg.starts_with("--") => path = Some(arg),
            _ => usage(),
        }
    }
    let path = path.unwrap_or_else(|| usage());
    let source = fs::read_to_string(&path).expect("failed to read script");
    let library = if without_ecs {
        lina::library::std_without_ecs
    } else {
        lina::library::std
    };
    let result = match mode.as_str() {
        "off" => Vm::compile(&source, library).and_then(run_vm),
        "async" | "sync" => Vm::compile(&source, library).and_then(|mut vm| {
            let config = config();
            if mode == "sync" {
                vm.enable_tiering(Box::new(lina_jit::Compiler::new()), config);
            } else {
                vm.enable_tiering_sink(Box::new(lina_jit::CompileThread::new()), config);
            }
            run_vm(vm)
        }),
        "upfront" => {
            let (program, sources) = match Vm::compile_parts(&[("<bench>", &source)], library) {
                Ok(parts) => parts,
                Err(e) => {
                    eprintln!("mimas error: {e}");
                    std::process::exit(1);
                }
            };
            let chunk_count = program.chunks.len();
            let t = Instant::now();
            let jitted = match lina_jit::compile(&program) {
                Ok(j) => j,
                Err(e) => {
                    eprintln!("mimas jit error: {e}");
                    std::process::exit(1);
                }
            };
            let compile_ms = t.elapsed().as_secs_f64() * 1000.0;
            let mut vm = Vm::new();
            vm.load_prebuilt(program, sources, library);
            vm.install_bc(jitted.bodies());
            let out = run_vm(vm);
            if report {
                eprintln!("tier-report upfront_compile_ms={compile_ms:.3} chunks={}", chunk_count);
            }
            out
        }
        _ => usage(),
    };
    match result {
        Ok(vm) => {
            if report && mode != "upfront" {
                print_report(&vm);
            }
        }
        Err(e) => {
            eprintln!("mimas error: {e}");
            std::process::exit(1);
        }
    }
}
