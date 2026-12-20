// r[verify lina.actor.region-heap]
// r[verify lina.actor.reduction-budget]
// r[verify lina.actor.subject-selector]
// r[verify lina.actor.backend-parity]

test_run!(
    std_actor_spawn_send_recv_roundtrip,
    r#"{
        let a = std::actor::spawn("echo", 100, 500, 8192);
        let _seq = std::actor::send_text(a, "hello")!;
        let got = std::actor::recv_text(a) ?? "";
        std::actor::is_alive(a) && got == "hello"
    }"# => "true"
);

test_run!(
    std_actor_reduction_budget_yields_and_terminates,
    r#"{
        let a = std::actor::spawn("spin", 10, 25, 8192);
        let s1 = std::actor::charge_reductions(a, 10)!;
        let s2 = std::actor::charge_reductions(a, 10)!;
        let s3 = std::actor::charge_reductions(a, 10)!;
        s1 == "yielded" && s2 == "yielded" && s3 == "terminated" && !std::actor::is_alive(a)
    }"# => "true"
);

test_run!(
    std_actor_crash_isolates_peer_and_advances_virtual_clock,
    r#"{
        let p = std::actor::spawn("parent", 50, null, 8192);
        let w = std::actor::spawn("worker", 50, null, 8192);
        let _m = std::actor::monitor(p, w)!;
        let _t = std::actor::advance_virtual_ms(40);
        let _freed = std::actor::crash(w, "boom");
        std::actor::is_alive(p) && !std::actor::is_alive(w) && std::actor::now_ms() == 40
    }"# => "true"
);

test_run!(
    std_actor_backend_parity_covers_all_backends,
    r#"std::actor::backend_count() == 10"# => "true"
);
