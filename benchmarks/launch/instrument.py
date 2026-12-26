"""Generate an instrumented CLI copy from the baseline without changing its source."""
from pathlib import Path
import sys

out = Path(sys.argv[1])
p = out/'main.rs'
s = p.read_text()
def replace(anchor, replacement):
    global s
    assert s.count(anchor) == 1, anchor
    s = s.replace(anchor, replacement)
replace('fn main() {', '''
unsafe extern "C" { fn clock_gettime_nsec_np(clock: u32) -> u64; }
fn stamp() -> u64 { unsafe { clock_gettime_nsec_np(8) } } // CLOCK_UPTIME_RAW
static INIT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[used]
#[unsafe(link_section = "__DATA,__mod_init_func")]
static START: extern "C" fn() = launch_start;
#[unsafe(no_mangle)]
extern "C" fn launch_start() {
    INIT.store(stamp(), std::sync::atomic::Ordering::Relaxed);
}
fn main() {
    let entry = stamp();
''')
replace('    let input = match Cli::try_parse_from(&args)', '    let parse_start = stamp();\n    let input = match Cli::try_parse_from(&args)')
replace('    let status_code = if json {','    let dispatch_start = stamp();\n    let status_code = if json {')
replace('    std::process::exit(status_code);','''    let finish = stamp();
    let init = INIT.load(std::sync::atomic::Ordering::Relaxed);
    eprintln!("LAUNCH {init} {entry} {parse_start} {dispatch_start} {finish}");
    std::process::exit(status_code);''')
p.write_text(s)
