//! A compiled program kept and loaded again (`Vm::compile_files_kept`,
//! `Vm::from_kept`): the Vm a kept program gives is the Vm a compile
//! gives, any number of times, and each one runs on its own.

use vm::{Captured, Ctx, Vm};

const PROGRAM: &str = "
struct Acc { total: int }
fn add(a: Acc, n: int) { a.total = a.total + n; }
fn tri(n: int) -> int { if n == 0 { 0 } else { n + tri(n - 1) } }
fn waste(n: int) -> int { let dead = n * 2; n }
let acc = Acc { total = waste(0) };
add(acc, tri(4));
add(acc, 5);
let TEST_VALUE = acc.total;
";

fn nothing<'gc>(_api: &mut vm::api::Api<'_, 'gc>) {}

#[vm::native]
fn seven<'gc>(_ctx: Ctx<'gc>) -> i64 {
    7
}

fn with_seven<'gc>(api: &mut vm::api::Api<'_, 'gc>) {
    api.add_named("seven", seven);
}

fn test_value(vm: &mut Vm) -> Captured {
    vm.resolve_name("TEST_VALUE").expect("TEST_VALUE bound")
}

fn warnings(vm: &Vm) -> Vec<String> {
    vm.warnings().iter().map(|w| format!("{w:?}")).collect()
}

// r[verify mimas.kept]
#[test]
fn a_kept_program_loads_as_a_compile_does() {
    let files = [("<compile>", PROGRAM)];
    let mut fresh = Vm::compile_files_opts(&files, nothing, None, false).expect("compiles");
    let (mut first, kept) = Vm::compile_files_kept(&files, nothing, None, false).expect("compiles");
    let mut again = Vm::from_kept(&kept, nothing).expect("the same library");
    let mut third = Vm::from_kept(&kept, nothing).expect("the same library");
    // what a host reads off a Vm before it runs
    assert!(!warnings(&fresh).is_empty(), "the test program should warn (`dead` is never read)");
    for vm in [&first, &again, &third] {
        assert_eq!(warnings(vm), warnings(&fresh));
        assert_eq!(vm.script_fx(), fresh.script_fx());
        assert_eq!(vm.script_segments().len(), fresh.script_segments().len());
        assert_eq!(vm.field_hints(), fresh.field_hints());
    }
    // and each runs the program, on a heap of its own
    for vm in [&mut fresh, &mut first, &mut again, &mut third] {
        vm.run().expect("runs");
        assert_eq!(test_value(vm), Captured::Int(15));
    }
    // a Vm that ran leaves the kept program as it was
    let mut late = Vm::from_kept(&kept, nothing).expect("the same library");
    late.run().expect("runs");
    assert_eq!(test_value(&mut late), Captured::Int(15));
}

// r[verify mimas.kept]
#[test]
fn a_kept_program_refuses_another_library() {
    // the program's native ids name the natives of the library it was
    // compiled against
    let (_, kept) = Vm::compile_files_kept(&[("<compile>", PROGRAM)], nothing, None, false).expect("compiles");
    assert!(Vm::from_kept(&kept, with_seven).is_none(), "a kept program loaded under a library with one more native");
    let calls = "let TEST_VALUE = seven() + 1;";
    let (mut vm, kept) = Vm::compile_files_kept(&[("<compile>", calls)], with_seven, None, false).expect("compiles");
    vm.run().expect("runs");
    assert_eq!(test_value(&mut vm), Captured::Int(8));
    assert!(Vm::from_kept(&kept, nothing).is_none());
    let mut again = Vm::from_kept(&kept, with_seven).expect("the same library");
    again.run().expect("runs");
    assert_eq!(test_value(&mut again), Captured::Int(8));
}

// r[verify mimas.kept]
#[test]
fn a_compile_error_keeps_nothing() {
    assert!(Vm::compile_files_kept(&[("<compile>", "let TEST_VALUE = nope(1);")], nothing, None, false).is_err());
}
