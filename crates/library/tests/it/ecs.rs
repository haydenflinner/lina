//! Exercise the same source path as a page, including typed lookups and
//! function references passed through a schedule built at runtime.

// r[verify lina.std.ecs.pure-system]
test_run!(
    typed_returns,
    r#"
    use std::ecs::*;
    struct P { x: int }
    struct V { dx: int }
    struct Frozen { on: bool }
    struct Scale { n: int }
    fn move_one(p: P, v: V?, scale: Res<Scale>) -> P @without(Frozen) {
        let speed = v ?? V { dx = 1 }
        P { x = p.x + speed.dx * scale.value.n }
    }
    fn pair(p: P, v: V) -> (P, V) { (P { x = p.x + 1 }, V { dx = -v.dx }) }
    fn leave(p: P) -> P? { if p.x > 20 { P { x = 0 } } else { null } }
    fn count_all(ps: View<(P, V)>) -> Scale { Scale { n = ps.rows.len() } }
    let w = World::new().spawn((P { x = 1 }, V { dx = 3 })).spawn(P { x = 5 })
        .spawn((P { x = 7 }, Frozen { on = true })).with_res(Scale { n = 2 })
    let plan = Schedule::new().add(move_one).add(pair).after(move_one).add(leave).after("pair").compile()!
    let step = plan.step(w)
    "#,
    "step.world.table<P>().map(|p| p.x)" => "[8, 7, 7]",
    "step.world.query<P,V>().rows[0].1.dx" => "-3",
    "step.report.map(|r| r.entities_matched)" => "[2, 1, 3]",
    "w.table<P>()[0].x" => "1",
    "plan.step(w).world == step.world" => "true",
    "Schedule::new().add(count_all).compile()!.step(w).world.res<Scale>().n" => "1",
);

// r[verify lina.std.ecs.world-change]
test_run!(
    change_cursors_and_commands,
    r#"
    use std::ecs::*;
    struct Hp { n: int }
    struct Tag { n: int }
    struct Hit { n: int }
    fn watch(h: Hp) -> Cmd? @added(Hp) @with(Tag) {
        if h.n > 0 { Cmd::send_event(Hit { n = h.n }) } else { null }
    }
    fn changed(h: Hp) -> [Cmd] @changed(Hp) { [] }
    fn consume(hits: Events<Hit>) -> Tag { Tag { n = hits.items.len() } }
    fn damage(e: Entity, h: Hp) -> (Hp?, [Cmd]) {
        (null, [Cmd::remove<Tag>(e), Cmd::set_res(Hit { n = h.n })])
    }
    fn kill(e: Entity, h: Hp) -> Cmd { Cmd::despawn(e) }
    let w = World::new().spawn((Hp { n = 3 }, Tag { n = 1 })).send_event(Hit { n = 1 })
    let id = w.order[0]
    let p = Schedule::new().add(watch).add(changed).add(consume).compile()!
    let a = p.step(w)
    let b = p.step(a.world)
    let c = p.step(b.world.apply(Cmd::insert(id, Hp { n = 2 })))
    let d = Schedule::new().add(damage).compile()!.step(c.world).world
    let fresh = Schedule::new().add(kill).compile()!.step(d).world.apply(Cmd::spawn(Hp { n = 9 }))
    "#,
    "a.world.res<Tag>().n" => "2",
    "a.world.events<Hit>().len()" => "0",
    "b.world.res<Tag>().n" => "0",
    "a.report[1].entities_matched" => "1",
    "b.report[1].entities_matched" => "0",
    "c.report[0].entities_matched" => "0",
    "c.report[1].entities_matched" => "1",
    "p.step(c.world.apply(Cmd::insert(id, Hp { n = 2 }))).report[1].entities_matched" => "0",
    "d.res<Hit>().n == 2 && d.table<Tag>().len() == 0 && d.table<Hp>()[0].n == 2" => "true",
    "fresh.order[0].slot == id.slot && fresh.order[0].generation != id.generation" => "true",
    "fresh.apply(Cmd::despawn(id)).table<Hp>()[0].n" => "9",
    "fresh.tick()" => "5",
);

test_run!(
    skipped_cursors_and_same_step_revisions,
    r#"
    use std::ecs::*;
    struct Gate { open: bool }
    struct Point { y: int, x: int }
    fn allowed(v: WorldView) -> bool { v.res<Gate>().open }
    fn scan_points(p: Point) -> Point @changed(Point) { p }
    fn shift(p: Point) -> Point { Point { y = p.y + 1, x = p.x } }
    let w = World::new().spawn((Point { y = 2, x = 4 }, Gate { open = true })).with_res(Gate { open = false })
    let p = Schedule::new().add(scan_points).run_if(allowed).compile()!
    let skipped = p.step(w)
    let seen = p.step(skipped.world.with_res(Gate { open = true }))
    let updated = Schedule::new().add(scan_points).add(shift).after(scan_points).compile()!.step(seen.world)
    "#,
    "skipped.report[0].skipped && seen.report[0].entities_matched == 1" => "true",
    "updated.report[0].entities_matched == 0" => "true",
    "p.step(updated.world).report[0].entities_matched == 1" => "true",
);

// r[verify lina.std.ecs.schedule]
test_run!(
    pipeline,
    r#"
    use std::ecs::*;
    struct A { n: int }
    struct B { n: int }
    struct C { n: int }
    fn seed() -> A { A { n = 4 } }
    fn again() -> A { A { n = 8 } }
    fn left(a: Res<A>) -> B { B { n = a.value.n + 1 } }
    fn right(a: Res<A>) -> C? { C { n = a.value.n + 2 } }
    fn enabled(v: WorldView) -> bool { v.res<A>().n > 5 }
    fn fault(s: Schedule) -> str {
        let msg = ""
        let _plan = s.compile() absolve |e: str| { msg = e; Schedule::new().compile()! }
        msg
    }
    let s = Schedule::new().add(left).merge(Schedule::new().add(seed))
        .when(true, |q| q.add(right).run_if(enabled)).when(false, |q| q.add(again))
    let p = s.compile()!
    let step = p.step(World::new())
    "#,
    "p.waves() == [[1], [0, 2]]" => "true",
    "p.nodes().len() == 3 && p.edges().len() == 2" => "true",
    "step.world.res<B>().n == 5 && step.report[2].skipped" => "true",
    "p.to_json().contains(\"groups\") && p.draw().children.len() > 5" => "true",
    "p.draw_with(step.report).children.any(|m| m.text == \"Skipped\")" => "true",
    "fault(Schedule::new().add(seed).add(again)).contains(\"seed and again\")" => "true",
    "fault(Schedule::new().add(seed).before(left).add(left).before(right).add(right).before(seed))" => r#""cycle: seed -> left -> right -> seed""#,
    r#"Schedule::stages(["one","two"]).in_stage("one",seed).in_stage("two",again).compile()!.step(World::new()).world.res<A>().n"# => "8",
);
