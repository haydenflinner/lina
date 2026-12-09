//! End-to-end tests for the first-class `Inference` effect (`Fx::INFERENCE`) and
//! deterministic offline replay handler (`std::inference` + `with inference = ...`).
//! Inspired by Vera (Alasdair Allan, https://veralang.dev/).

// r[verify mimas.fx.inference]
test_run!(
    inference_with_queue_replay_and_transcript,
    r#"
needs { inference };
use std::inference;

fn summarize(topic: str) -> str {
    inference::complete(f"summarize: {topic}")
}

let out = with inference = ["concise summary", "second reply"] {
    let a = summarize("contracts");
    let b = inference::complete("next");
    let prompts = inference::recorded_prompts();
    let count = 0;
    for _p in prompts { count += 1; }
    f"{a}|{b}|{count}|{prompts[0]}"
};
"#,
    "out" => "\"concise summary|second reply|2|summarize: contracts\""
);

// r[verify mimas.fx.inference]
test_run!(
    inference_with_map_replay_and_wildcard,
    r#"
needs { inference };
use std::inference;

let out = with inference = {
    "ping": "pong",
    "*": "fallback",
} {
    let r1 = inference::complete("ping");
    let r2 = inference::complete("unseen");
    f"{r1}/{r2}"
};
"#,
    "out" => "\"pong/fallback\""
);

// r[verify mimas.fx.inference]
test_run!(
    inference_complete_with_and_complete_json,
    r#"
needs { inference };
use std::inference;

let out = with inference = ["hello world", "{\"ok\":true}"] {
    let resp = inference::complete_with("mock-1", "say hi", "be brief");
    let js = inference::complete_json("status?", "{ok: bool}");
    f"{resp.text}|{resp.model}|{resp.from_replay}|{resp.completion_tokens}|{js}"
};
"#,
    "out" => "\"hello world|mock-1|true|2|{\\\"ok\\\":true}\""
);

// r[verify mimas.fx.inference]
test_run!(
    inference_nested_with_restores_lifo,
    r#"
needs { inference };
use std::inference;

let out = with inference = ["outer-1", "outer-2"] {
    let a = inference::complete("p1");
    let b = with inference = ["inner-1"] {
        inference::complete("p2")
    };
    let c = inference::complete("p3");
    f"{a}|{b}|{c}"
};
"#,
    "out" => "\"outer-1|inner-1|outer-2\""
);

// r[verify mimas.fx.inference]
test_fail!(
    inference_pure_needs_rejected,
    r#"
needs {};
use std::inference;
fn forbidden() -> str { inference::complete("nope") }
forbidden();
"#
);

// r[verify mimas.fx.inference]
test_fail!(
    inference_const_rejected,
    r#"
use std::inference;
fn ask() -> str { inference::complete("nope") }
const X: str = ask();
"#
);

// r[verify mimas.fx.inference]
#[test]
fn inference_fails_closed_offline_without_handler() {
    let src = r#"
needs { inference };
use std::inference;
inference::complete("no handler installed");
"#;
    let Err(err) = vm::Vm::execute(src, library::std) else {
        panic!("expected offline fail-closed error when no inference handler is installed");
    };
    let rendered = format!("{err:?}");
    assert!(
        rendered.contains("no `inference` handler installed"),
        "{rendered}"
    );
}

// r[verify mimas.fx.inference]
#[test]
fn inference_complete_json_rejects_non_json_reply() {
    let src = r#"
needs { inference };
use std::inference;
with inference = ["not json at all"] {
    inference::complete_json("status?", "{ok: bool}")
};
"#;
    let Err(err) = vm::Vm::execute(src, library::std) else {
        panic!("expected contract error on non-JSON inference reply");
    };
    let rendered = format!("{err:?}");
    assert!(
        rendered.contains("complete_json expected JSON output"),
        "{rendered}"
    );
}
