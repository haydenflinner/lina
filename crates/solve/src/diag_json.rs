//! Agent-first structured JSON diagnostic translation for parse and solve diagnostics.
//!
//! Inspired by Vera (Alasdair Allan, https://veralang.dev/), every compiler error and
//! warning maps to `{ code, severity, span, message, rationale, spec_ref, suggested_fix }`,
//! where `spec_ref` cites a real `#r(...)` requirement ID in `spec/chapters/*.lit` and
//! `suggested_fix` carries a concrete, machine-applicable edit whenever one can be derived.

use miette::Diagnostic;
use shared::{AgentDiagnostic, DiagnosticReport, SpanJson, SuggestedFix, severity_str, span_from_miette};

use crate::errors as se;
use parse::errors as pe;

fn insert_at_end(span: Option<&SpanJson>) -> Option<SpanJson> {
    span.map(|s| SpanJson {
        file: s.file.clone(),
        offset: s.offset + s.len,
        len: 0,
        line: s.end_line,
        col: s.end_col,
        end_line: s.end_line,
        end_col: s.end_col,
    })
}

/// Convert any parse or solve [`miette::Report`] into a structured [`AgentDiagnostic`].
// r[impl lina.diag.json]
pub fn report_to_agent_diagnostic(report: &miette::Report) -> AgentDiagnostic {
    let diag: &dyn Diagnostic = report.as_ref();
    let span = span_from_miette(diag);
    let severity = severity_str(diag.severity()).to_string();
    let message = diag.to_string();

    // ---- Parse diagnostics (E01xx) ----
    if let Some(e) = report.downcast_ref::<se::ContractViolation>() {
        return AgentDiagnostic {
            code: "E0501".into(),
            severity,
            span: span.clone(),
            message,
            rationale: e.reason.clone(),
            spec_ref: Some("lina.contracts.ladder".into()),
            suggested_fix: Some(SuggestedFix {
                description: e.help.clone(),
                replacement: String::new(),
                span,
            }),
        };
    }
    if let Some(_e) = report.downcast_ref::<pe::MissingSemiColon>() {
        return AgentDiagnostic {
            code: "E0101".into(),
            severity,
            span: span.clone(),
            message,
            rationale: "Statements in Mimas terminate with `;` so a block's final yielded expression remains unambiguous.".into(),
            spec_ref: Some("lina.block.semicolon".into()),
            suggested_fix: Some(SuggestedFix {
                description: "insert `;` to terminate the statement".into(),
                replacement: ";".into(),
                span: insert_at_end(span.as_ref()),
            }),
        };
    }
    if let Some(_e) = report.downcast_ref::<pe::UnterminatedFStringExpr>() {
        return AgentDiagnostic {
            code: "E0102".into(),
            severity,
            span: span.clone(),
            message,
            rationale: "Every `{` interpolation hole inside an f-string must be closed with `}`.".into(),
            spec_ref: Some("lina.str.fstring".into()),
            suggested_fix: Some(SuggestedFix {
                description: "close the interpolation expression with `}`".into(),
                replacement: "}".into(),
                span: insert_at_end(span.as_ref()),
            }),
        };
    }
    if let Some(_e) = report.downcast_ref::<pe::SingleTypeParens>() {
        return AgentDiagnostic {
            code: "E0103".into(),
            severity,
            span: span.clone(),
            message,
            rationale: "A one-element tuple type requires a trailing comma `(T,)` to distinguish it from grouping.".into(),
            spec_ref: Some("lina.unit.tuple".into()),
            suggested_fix: Some(SuggestedFix {
                description: "add a trailing comma for a 1-tuple or remove the redundant parentheses".into(),
                replacement: ",)".into(),
                span: span.clone(),
            }),
        };
    }
    if let Some(_e) = report.downcast_ref::<pe::DoubledOption>() {
        return AgentDiagnostic {
            code: "E0104".into(),
            severity,
            span: span.clone(),
            message,
            rationale: "Optional types `T?` collapse nullability into a single layer (`T | null`); `T??` is disallowed.".into(),
            spec_ref: Some("lina.union.option".into()),
            suggested_fix: Some(SuggestedFix {
                description: "collapse `??` into a single `?`".into(),
                replacement: "?".into(),
                span: span.clone(),
            }),
        };
    }
    if let Some(_e) = report.downcast_ref::<pe::MissingFunctionBody>() {
        return AgentDiagnostic {
            code: "E0105".into(),
            severity,
            span: span.clone(),
            message,
            rationale: "Every non-pact function declaration must supply a `{ ... }` block body.".into(),
            spec_ref: Some("lina.fn.inferred".into()),
            suggested_fix: Some(SuggestedFix {
                description: "add an empty function body `{}`".into(),
                replacement: " {}".into(),
                span: insert_at_end(span.as_ref()),
            }),
        };
    }
    if let Some(e) = report.downcast_ref::<pe::Expected>() {
        let spec_ref = if e.what.contains("effect name") {
            "lina.fx.needs"
        } else if e.what.contains("ensures") {
            "lina.contract.ensures"
        } else if e.what.contains("where") {
            "lina.contract.where"
        } else {
            "lina.decl.source-order"
        };
        return AgentDiagnostic {
            code: "E0106".into(),
            severity,
            span: span.clone(),
            message,
            rationale: format!("The parser expected {} at this grammar position.", e.what),
            spec_ref: Some(spec_ref.into()),
            suggested_fix: None,
        };
    }
    if let Some(e) = report.downcast_ref::<pe::Misdirection>() {
        let spec_ref = if e.msg.contains("`with`") {
            if e.msg.contains("leave a `with` region") {
                "lina.fx.with.exits"
            } else {
                "lina.fx.with"
            }
        } else if e.msg.contains("law") {
            "lina.pact.law"
        } else {
            "lina.decl.source-order"
        };
        return AgentDiagnostic {
            code: "E0107".into(),
            severity,
            span: span.clone(),
            message,
            rationale: e.label.clone(),
            spec_ref: Some(spec_ref.into()),
            suggested_fix: Some(SuggestedFix {
                description: e.label.clone(),
                replacement: String::new(),
                span: span.clone(),
            }),
        };
    }

    // ---- Contract & Effect diagnostics (E03xx) ----
    if let Some(e) = report.downcast_ref::<se::WhereViolation>() {
        return AgentDiagnostic {
            code: "E0301".into(),
            severity,
            span: span.clone(),
            message,
            rationale: format!(
                "Call arguments to `{}` statically falsify its `where` precondition `{}`; the compiler rejects provably failing contracts before execution.",
                e.fn_name, e.predicate
            ),
            spec_ref: Some("lina.contract.where".into()),
            suggested_fix: Some(SuggestedFix {
                description: format!("pass arguments satisfying `{}` to `{}`", e.predicate, e.fn_name),
                replacement: String::new(),
                span: span.clone(),
            }),
        };
    }
    if let Some(e) = report.downcast_ref::<se::EnsuresViolation>() {
        return AgentDiagnostic {
            code: "E0302".into(),
            severity,
            span: span.clone(),
            message,
            rationale: format!(
                "Static const-folding / linear-interval analysis proved that `{}` cannot satisfy its `ensures` postcondition `{}` ({}).",
                e.fn_name, e.predicate, e.detail
            ),
            spec_ref: Some("lina.contract.ensures".into()),
            suggested_fix: Some(SuggestedFix {
                description: format!(
                    "update `{}`'s return expression or strengthen its `where` precondition so `{}` holds",
                    e.fn_name, e.predicate
                ),
                replacement: String::new(),
                span: span.clone(),
            }),
        };
    }
    if let Some(e) = report.downcast_ref::<se::ArrayLenMismatch>() {
        return AgentDiagnostic {
            code: "E0303".into(),
            severity,
            span: span.clone(),
            message,
            rationale: format!(
                "Fixed-size array types `[T; n]` enforce exact dimension lengths: expected {}, found {}.",
                e.expected, e.found
            ),
            spec_ref: Some("grade.shape.runtime".into()),
            suggested_fix: Some(SuggestedFix {
                description: format!("supply an array matching length `{}`", e.expected),
                replacement: String::new(),
                span: span.clone(),
            }),
        };
    }
    if let Some(e) = report.downcast_ref::<se::SizedArrayMutation>() {
        return AgentDiagnostic {
            code: "E0304".into(),
            severity,
            span: span.clone(),
            message,
            rationale: format!(
                "A fixed-size array `{}` pins its length in the type, so length-changing method `{}` is forbidden.",
                e.ty, e.method
            ),
            spec_ref: Some("grade.indexed.type".into()),
            suggested_fix: Some(SuggestedFix {
                description: "bind the value as a growable `[T]` slice or use a length-preserving operation".into(),
                replacement: String::new(),
                span: span.clone(),
            }),
        };
    }
    if let Some(e) = report.downcast_ref::<se::NeedsExceeded>() {
        let spec_ref = if e.missing.contains("inference") {
            "lina.fx.inference"
        } else {
            "lina.fx.needs"
        };
        let inner_miss = e.missing.trim_matches(|c| c == '{' || c == '}').trim();
        let combined = if e.declared == "{}" {
            format!("needs {{ {inner_miss} }};")
        } else {
            let inner_decl = e.declared.trim_matches(|c| c == '{' || c == '}').trim();
            format!("needs {{ {inner_decl}, {inner_miss} }};")
        };
        return AgentDiagnostic {
            code: "E0305".into(),
            severity,
            span: span.clone(),
            message,
            rationale: format!(
                "This page declared `needs {}` but its inferred effect footprint requires additional effect(s) {}.",
                e.declared, e.missing
            ),
            spec_ref: Some(spec_ref.into()),
            suggested_fix: Some(SuggestedFix {
                description: format!("expand the page's `needs` declaration to include {}", e.missing),
                replacement: combined,
                span: span.clone(),
            }),
        };
    }
    if let Some(e) = report.downcast_ref::<se::ImpureConst>() {
        let spec_ref = if e.effects.contains("INFERENCE") || e.effects.contains("inference") {
            "lina.fx.inference"
        } else {
            "lina.const.computed"
        };
        return AgentDiagnostic {
            code: "E0306".into(),
            severity,
            span: span.clone(),
            message,
            rationale: format!(
                "`const` items evaluate deterministically at compile time and cannot invoke effectful operations ({}).",
                e.effects
            ),
            spec_ref: Some(spec_ref.into()),
            suggested_fix: Some(SuggestedFix {
                description: "change `const` to `let` so the effectful call runs at runtime".into(),
                replacement: "let".into(),
                span: span.clone(),
            }),
        };
    }
    if let Some(e) = report.downcast_ref::<se::ExactUseMismatch>() {
        return AgentDiagnostic {
            code: "E0307".into(),
            severity,
            span: span.clone(),
            message,
            rationale: format!(
                "Graded binding `{}` declared exact-use budget `{}` but was used `{}` times.",
                e.name, e.budget, e.observed
            ),
            spec_ref: Some("grade.usage.exact".into()),
            suggested_fix: Some(SuggestedFix {
                description: format!("adjust uses of `{}` or update its grade budget to `{}`", e.name, e.observed),
                replacement: e.observed.clone(),
                span: span.clone(),
            }),
        };
    }
    if let Some(e) = report.downcast_ref::<se::UseAfterConsume>() {
        return AgentDiagnostic {
            code: "E0308".into(),
            severity,
            span: span.clone(),
            message,
            rationale: format!(
                "Binding `{}` was already consumed by `{}` under a `@consumes` resource contract and cannot be read again.",
                e.name, e.by
            ),
            spec_ref: Some("lina.consumes.user-fn".into()),
            suggested_fix: Some(SuggestedFix {
                description: format!("avoid using `{}` after `{}` consumes it, or pass a fresh copy", e.name, e.by),
                replacement: String::new(),
                span: span.clone(),
            }),
        };
    }

    // ---- Type, Unit, and Binding diagnostics (E02xx) ----
    if let Some(e) = report.downcast_ref::<se::TypeMismatch>() {
        return AgentDiagnostic {
            code: "E0201".into(),
            severity,
            span: span.clone(),
            message,
            rationale: format!(
                "Mimas is statically typed and does not silently coerce `{}` to `{}`.",
                e.found, e.expected
            ),
            spec_ref: Some("lina.let.type-fixed".into()),
            suggested_fix: if e.expected == "float" && e.found == "int" {
                Some(SuggestedFix {
                    description: "convert the integer explicitly with `.to_float()`".into(),
                    replacement: ".to_float()".into(),
                    span: insert_at_end(span.as_ref()),
                })
            } else if e.expected == "int" && e.found == "float" {
                Some(SuggestedFix {
                    description: "convert the float explicitly with `.to_int()`".into(),
                    replacement: ".to_int()".into(),
                    span: insert_at_end(span.as_ref()),
                })
            } else {
                None
            },
        };
    }
    if let Some(e) = report.downcast_ref::<se::FloatDivForInt>() {
        return AgentDiagnostic {
            code: "E0202".into(),
            severity,
            span: span.clone(),
            message,
            rationale: format!(
                "`/` always performs exact float division (found `{}`); integer floor division uses `div` or `÷`.",
                e.found
            ),
            spec_ref: Some("lina.num.div".into()),
            suggested_fix: Some(SuggestedFix {
                description: "use integer division `div` (or `÷`) instead of `/`".into(),
                replacement: "div".into(),
                span: span.clone(),
            }),
        };
    }
    if let Some(e) = report.downcast_ref::<se::DimensionMismatch>() {
        return AgentDiagnostic {
            code: "E0203".into(),
            severity,
            span: span.clone(),
            message,
            rationale: format!("Dimensional analysis rejected incompatible physical units: {}. {}", e.label, e.help),
            spec_ref: Some("lina.unit.dimension".into()),
            suggested_fix: Some(SuggestedFix {
                description: e.help.clone(),
                replacement: String::new(),
                span: span.clone(),
            }),
        };
    }
    if let Some(_e) = report.downcast_ref::<se::BareNullBinding>() {
        return AgentDiagnostic {
            code: "E0204".into(),
            severity,
            span: span.clone(),
            message,
            rationale: "A binding initialized to `null` without a type annotation has no payload type and can never hold a non-null value.".into(),
            spec_ref: Some("lina.union.option".into()),
            suggested_fix: Some(SuggestedFix {
                description: "annotate the binding with an optional type, e.g. `: int?`".into(),
                replacement: ": T?".into(),
                span: span.clone(),
            }),
        };
    }
    if let Some(e) = report.downcast_ref::<se::NotFound>() {
        return AgentDiagnostic {
            code: "E0205".into(),
            severity,
            span: span.clone(),
            message,
            rationale: format!(
                "No binding, function, or module item named `{}` exists in the active lexical scope.",
                e.name
            ),
            spec_ref: Some("lina.decl.source-order".into()),
            suggested_fix: e.help.as_ref().map(|h| SuggestedFix {
                description: h.clone(),
                replacement: String::new(),
                span: span.clone(),
            }),
        };
    }
    if let Some(e) = report.downcast_ref::<se::AssignToConst>() {
        return AgentDiagnostic {
            code: "E0206".into(),
            severity,
            span: span.clone(),
            message,
            rationale: format!("`{}` was declared `const` and is deeply frozen at compile time.", e.name),
            spec_ref: Some("lina.const.frozen".into()),
            suggested_fix: Some(SuggestedFix {
                description: format!("declare `{}` with `let` or clone it with `.deep_clone()` before mutating", e.name),
                replacement: String::new(),
                span: span.clone(),
            }),
        };
    }

    // ---- Pact, Union, and Exhaustiveness diagnostics (E04xx) ----
    if let Some(e) = report.downcast_ref::<se::BoundNotSatisfied>() {
        return AgentDiagnostic {
            code: "E0401".into(),
            severity,
            span: span.clone(),
            message,
            rationale: format!("Type `{}` does not implement required pact `{}`.", e.ty, e.pact),
            spec_ref: Some("lina.pact.requires".into()),
            suggested_fix: Some(SuggestedFix {
                description: format!("implement `impl {} for {} {{ ... }}`", e.pact, e.ty),
                replacement: format!("impl {} for {} {{\n    // ...\n}}", e.pact, e.ty),
                span: None,
            }),
        };
    }
    if let Some(e) = report.downcast_ref::<se::NonExhaustiveMatch>() {
        return AgentDiagnostic {
            code: "E0402".into(),
            severity,
            span: span.clone(),
            message,
            rationale: format!("Match expressions must cover every possible variant or value ({}).", e.summary),
            spec_ref: Some("lina.union.exhaustive".into()),
            suggested_fix: Some(SuggestedFix {
                description: e
                    .help
                    .clone()
                    .unwrap_or_else(|| "add arms for the uncovered variants or a `_ => ...` fallback".into()),
                replacement: "_ => todo(),".into(),
                span: None,
            }),
        };
    }

    // ---- Grade Lint Warnings (W01xx) ----
    if let Some(w) = report.downcast_ref::<se::UnusedBinding>() {
        return AgentDiagnostic {
            code: "W0101".into(),
            severity: "warning".into(),
            span: span.clone(),
            message,
            rationale: format!("Local binding `{}` has usage grade 0 (never read).", w.name),
            spec_ref: Some("grade.usage.exact".into()),
            suggested_fix: Some(SuggestedFix {
                description: format!("prefix `{}` with `_` to mark it intentionally unused", w.name),
                replacement: format!("_{}", w.name),
                span: span.clone(),
            }),
        };
    }
    if let Some(w) = report.downcast_ref::<se::UnusedParam>() {
        return AgentDiagnostic {
            code: "W0102".into(),
            severity: "warning".into(),
            span: span.clone(),
            message,
            rationale: format!("Function parameter `{}` has usage grade 0 (never read in body).", w.name),
            spec_ref: Some("grade.usage.exact".into()),
            suggested_fix: Some(SuggestedFix {
                description: format!("prefix parameter `{}` with `_`", w.name),
                replacement: format!("_{}", w.name),
                span: span.clone(),
            }),
        };
    }
    if let Some(w) = report.downcast_ref::<se::DeadStore>() {
        return AgentDiagnostic {
            code: "W0103".into(),
            severity: "warning".into(),
            span: span.clone(),
            message,
            rationale: format!("Value assigned to `{}` is overwritten or dropped before any read.", w.name),
            spec_ref: Some("grade.mutation.writegrade".into()),
            suggested_fix: Some(SuggestedFix {
                description: format!("remove the unread assignment to `{}`", w.name),
                replacement: String::new(),
                span: span.clone(),
            }),
        };
    }

    // ---- Generic fallback for every other miette diagnostic ----
    let code = diag
        .code()
        .map(|c| c.to_string())
        .unwrap_or_else(|| if severity == "warning" { "W0000".into() } else { "E0000".into() });
    let help = diag.help().map(|h| h.to_string());
    let rationale = help
        .clone()
        .or_else(|| {
            diag.labels()
                .and_then(|mut ls| ls.next().and_then(|l| l.label().map(str::to_string)))
        })
        .unwrap_or_else(|| message.clone());
    let suggested_fix = help.map(|h| SuggestedFix {
        description: h,
        replacement: String::new(),
        span: span.clone(),
    });
    AgentDiagnostic {
        code,
        severity,
        span,
        message,
        rationale,
        spec_ref: Some("lina.decl.source-order".into()),
        suggested_fix,
    }
}

/// Build a full [`DiagnosticReport`] JSON payload from solve errors, warnings, and I/O errors.
pub fn reports_to_json(
    errors: &[miette::Report],
    warnings: &[miette::Report],
    io_errors: &[std::io::Error],
    lines_parsed: usize,
) -> String {
    let mut diagnostics: Vec<AgentDiagnostic> = Vec::with_capacity(
        errors.len() + warnings.len() + io_errors.len(),
    );
    for e in errors {
        diagnostics.push(report_to_agent_diagnostic(e));
    }
    for io in io_errors {
        diagnostics.push(AgentDiagnostic {
            code: "E0001".into(),
            severity: "error".into(),
            span: None,
            message: io.to_string(),
            rationale: "The compiler could not read one or more input files from disk.".into(),
            spec_ref: None,
            suggested_fix: None,
        });
    }
    for w in warnings {
        diagnostics.push(report_to_agent_diagnostic(w));
    }
    let error_count = errors.len() + io_errors.len();
    let report = DiagnosticReport {
        ok: error_count == 0,
        error_count,
        warning_count: warnings.len(),
        lines_parsed,
        diagnostics,
    };
    report.to_json()
}
