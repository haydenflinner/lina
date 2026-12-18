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

// Components and resources keep native values: units, enums, closures and
// nested lists cross a system call with no codec, and the old world keeps
// its own values.
// r[verify lina.std.ecs.native-values]
test_run!(
    native_values,
    r#"
    use std::ecs::*;
    enum Mode { Idle, Walk(int) }
    struct Pos { x: px }
    struct Vel { dx: px/s }
    struct Clock { dt: s }
    struct Brain { pick: (int) -> int, path: [[int]], mode: Mode }
    fn integrate(p: Pos, v: Vel, c: Res<Clock>) -> Pos { Pos { x = p.x + v.dx * c.value.dt } }
    fn think(b: Brain) -> Brain {
        let next = match b.mode { Idle => Mode::Walk(b.pick(1)), Walk(n) => Mode::Walk(b.pick(n)) }
        Brain { pick = b.pick, path = [b.path, [[1, 2]]].flatten(), mode = next }
    }
    fn speed(b: Brain) -> int { match b.mode { Idle => 0, Walk(n) => n } }
    let w = World::new().with_res(Clock { dt = 0.5s })
        .spawn((Pos { x = 1.0px }, Vel { dx = 4.0px/s }))
        .spawn(Brain { pick = |n| n * 10, path = [], mode = Mode::Idle })
    let plan = Schedule::new().add(integrate).add(think).compile()!
    let after = plan.step(w).world
    let twice = plan.step(after).world
    "#,
    "after.table<Pos>()[0].x == 3.0px" => "true",
    "w.table<Pos>()[0].x == 1.0px" => "true",
    "speed(after.table<Brain>()[0])" => "10",
    "speed(twice.table<Brain>()[0])" => "100",
    "twice.table<Brain>()[0].path" => "[[1, 2], [1, 2]]",
    "after.table<Brain>()[0].pick(4)" => "40",
    "after.res<Clock>().dt == 0.5s" => "true",
);

// A kept value is read-only: a system that edits its by-value argument in
// place fails instead of changing a value an older world shares.
// r[verify lina.std.ecs.native-values]
test_fail!(
    stored_values_are_read_only,
    "use std::ecs::*;
     struct P { x: int }
     fn sneaky(p: P) -> P { p.x = 5; p }
     let w = World::new().spawn(P { x = 1 })
     let s = Schedule::new().add(sneaky).compile()!.step(w)",
);

// `inout` parameters lend a component per entity or one resource per run.
// A lent resource folds every entity call, and an unchanged loan writes
// nothing and moves no change tick.
// r[verify lina.std.ecs.inout-system]
test_run!(
    inout_systems,
    r#"
    use std::ecs::*;
    struct Pos { x: int }
    struct Vel { dx: int }
    struct Hit { n: int }
    struct Score { total: int }
    fn nudge(p: inout Pos, v: Vel) { p.x += v.dx }
    fn tally(hits: Events<Hit>, score: inout Res<Score>) {
        for h in hits.items { score.value.total += h.n }
    }
    fn sum(p: Pos, total: inout Res<Score>) { total.value.total += p.x }
    fn hold(p: inout Pos) { }
    fn watch(p: Pos) -> [Cmd] @changed(Pos) { [] }
    let w = World::new().spawn((Pos { x = 1 }, Vel { dx = 2 })).spawn(Pos { x = 10 })
        .with_res(Score { total = 0 }).send_event(Hit { n = 3 }).send_event(Hit { n = 4 })
    let a = Schedule::new().add(nudge).add(tally).compile()!.step(w)
    let b = Schedule::new().add(sum).compile()!.step(w)
    let quiet = Schedule::new().add(hold).add(watch).after(hold).compile()!
    let q1 = quiet.step(w)
    let q2 = quiet.step(q1.world)
    let busy = Schedule::new().add(nudge).add(watch).after(nudge).compile()!
    let b2 = busy.step(busy.step(w).world)
    "#,
    "a.world.table<Pos>().map(|p| p.x)" => "[3, 10]",
    "a.world.res<Score>().total" => "7",
    "b.world.res<Score>().total" => "11",
    "w.table<Pos>().map(|p| p.x)" => "[1, 10]",
    "a.report[0].entities_matched == 1 && a.report[0].writes == 1" => "true",
    "q1.report[0].entities_matched == 2 && q1.report[0].writes == 0" => "true",
    "q1.report[1].entities_matched" => "2",
    "q2.report[1].entities_matched" => "0",
    "b2.report[1].entities_matched" => "1",
    r#"quiet.nodes()[0].writes == ["component:Pos"] && quiet.nodes()[0].reads == ["component:Pos"]"# => "true",
    r#"Schedule::new().add(tally).compile()!.nodes()[0].writes == ["res:Score"]"# => "true",
    r#"quiet.draw().children.any(|m| m.text == "&Pos")"# => "true",
);

// An `inout` writer and a returning writer of one type are unordered
// writers until the schedule orders them. One system may not lend a value
// twice, read what it lends, or write one type twice.
// r[verify lina.std.ecs.inout-system]
// r[verify lina.std.ecs.schedule]
test_run!(
    inout_conflicts,
    r#"
    use std::ecs::*;
    struct Pos { x: int }
    struct Vel { dx: int }
    struct Hit { n: int }
    fn nudge(p: inout Pos, v: Vel) { p.x += v.dx }
    fn step_pos(p: Pos) -> Pos { Pos { x = p.x + 1 } }
    fn read_back(p: Pos) -> Hit { Hit { n = p.x } }
    fn both(p: inout Pos, q: inout Pos) { }
    fn peek(p: inout Pos, q: Pos) { }
    fn twice(p: inout Pos) -> Pos { Pos { x = p.x } }
    fn evt(h: inout Events<Hit>) { }
    fn two_spawns() -> [Cmd] { [Cmd::spawn((Pos { x = 1 }, Vel { dx = 1 })), Cmd::spawn(Pos { x = 2 })] }
    fn fault(s: Schedule) -> str {
        let msg = ""
        let _plan = s.compile() absolve |e: str| { msg = e; Schedule::new().compile()! }
        msg
    }
    "#,
    "fault(Schedule::new().add(nudge).add(step_pos)).contains(\"nudge and step_pos\")" => "true",
    "Schedule::new().add(nudge).add(step_pos).after(nudge).compile()!.waves() == [[0], [1]]" => "true",
    "Schedule::new().add(read_back).add(nudge).compile()!.waves() == [[1], [0]]" => "true",
    "fault(Schedule::new().add(both))" => r#""system both lends Pos twice""#,
    "fault(Schedule::new().add(peek))" => r#""system peek reads Pos while it lends it""#,
    "fault(Schedule::new().add(twice))" => r#""system twice writes Pos twice""#,
    "fault(Schedule::new().add(evt))" => r#""system evt: inout lends a component or a Res<T>, not event Hit""#,
    "Schedule::new().add(two_spawns).compile()!.waves() == [[0]]" => "true",
);

// `inout self` edits replace the caller's binding and leave other bindings
// of the old world alone.
// r[verify lina.std.ecs.inout-world]
test_run!(
    inout_world_edits,
    r#"
    use std::ecs::*;
    struct P { x: int }
    struct Gold { n: int }
    fn grow(p: P) -> P { P { x = p.x + 1 } }
    let w = World::new()
    let a = w.create(P { x = 1 })
    let b = w.create(P { x = 5 })
    let kept = w
    w.despawn(a)
    w.put_res(Gold { n = 3 })
    let report = w.run(Schedule::new().add(grow).compile()!)
    "#,
    "w.table<P>().map(|p| p.x)" => "[6]",
    "kept.table<P>().map(|p| p.x)" => "[1, 5]",
    "w.res<Gold>().n" => "3",
    "report[0].entities_matched" => "1",
    "w.contains(b) && !w.contains(a) && kept.contains(a)" => "true",
    "w.tick()" => "1",
);

// a call result has no slot for `inout self` to write back to.
// r[verify lina.std.ecs.inout-world]
test_fail!(
    inout_world_edit_needs_a_binding,
    "use std::ecs::*;
     struct P { x: int }
     let e = World::new().create(P { x = 1 })",
);

// `col[e]` reads, writes and removes one component; `col.live` walks its
// places. Writes reach the caller's world, never an older version, and only
// a real change moves the change tick.
// r[verify lina.std.ecs.column]
// r[verify lina.generator.place]
test_run!(
    column_subscripts,
    r#"
    use std::ecs::*;
    struct P { x: int }
    struct V { dx: int }
    fn seen(p: P) -> [Cmd] @changed(P) { [] }
    let w = World::new().spawn((P { x = 1 }, V { dx = 2 })).spawn(P { x = 5 }).spawn(V { dx = 9 })
    let old = w
    let ids = w.order
    let ps = w.column<P>()
    ps[ids[0]] = P { x = 10 }
    ps[ids[1]].x += 1
    let total = 0
    for p in ps.live { total += p.x }
    for p in ps.live { p.x *= 2 }
    ps[ids[1]].remove()
    let vs = w.column<V>()
    let watch = Schedule::new().add(seen).compile()!
    let w2 = watch.step(w).world
    let ps2 = w2.column<P>()
    for p in ps2.live { let _seen = p.x }
    let quiet = watch.step(w2).report[0].entities_matched
    ps2[ids[0]] = P { x = 20 }
    let same = watch.step(w2).report[0].entities_matched
    ps2[ids[0]].x += 1
    let moved = watch.step(w2).report[0].entities_matched
    "#,
    "total" => "16",
    "w.table<P>().map(|p| p.x)" => "[20]",
    "old.table<P>().map(|p| p.x)" => "[1, 5]",
    "ps.len() == 1 && !ps.has(ids[1]) && ps.has(ids[0])" => "true",
    "vs[ids[2]].dx" => "9",
    "w.query<P, V>().rows.len()" => "1",
    "quiet == 0 && same == 0 && moved == 1" => "true",
);

// a column walk hands out places without `remove`.
// r[verify lina.std.ecs.column]
test_fail!(
    column_walk_cannot_remove,
    "use std::ecs::*;
     struct P { x: int }
     let w = World::new().spawn(P { x = 1 })
     let ps = w.column<P>()
     for p in ps.live { p.remove() }",
);
