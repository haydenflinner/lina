use lina::{lina, vm::conversion::Raisable};

#[lina]
fn greet(name: String) -> String {
    format!("hello, {name}!")
}

#[lina]
struct Player {
    name: String,
    health: i64,
}

#[lina]
impl Player {
    fn damage(&mut self, amount: i64) {
        self.health -= amount;
    }
}

#[lina]
enum Element {
    Fire,
    Water,
    Earth,
}

#[lina(game)]
const MAX_HEALTH: i64 = 100;

#[lina(game)]
fn weakness(element: Element) -> Element {
    match element {
        Element::Fire => Element::Water,
        Element::Water => Element::Earth,
        Element::Earth => Element::Fire,
    }
}

#[lina]
fn foo() -> Raisable<()> {
    Raisable::Raised("uh oh!".into())
}

fn main() {
    let mut vm = lina::compile_source(include_str!("../scripts/extension.lina")).unwrap();
    vm.run().unwrap();
}
