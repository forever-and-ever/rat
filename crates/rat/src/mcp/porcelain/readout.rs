use std::fmt::Write as _;

use libmcp::collapse_inline_whitespace;
use rat_engine::syntax::{Query, Statistic, parse_query};
use serde_json::{Map, Value};

use crate::presentation::figure;

use super::{cell, record};

pub(super) fn belief(out: &mut String, report: &Map<String, Value>, label: &str) {
    match report.get("status").and_then(Value::as_str) {
        Some("pending") => {
            let _ = writeln!(out, "route {} · pending", cell(report.get("route")));
        }
        Some("unavailable") => {
            let _ = writeln!(
                out,
                "belief unavailable · {} · {}",
                cell(report.get("code")),
                cell(report.get("message"))
            );
        }
        Some("ready") if let Some(belief) = report.get("belief").and_then(Value::as_object) => {
            route(out, belief);
            if let Some(answers) = belief.get("answers").and_then(Value::as_array) {
                let mut tabulating = false;
                for answer in answers {
                    if kind(answer) == Some("summary") {
                        if !tabulating {
                            let _ = writeln!(
                                out,
                                "{label} | mean | sd | p5 | p25 | p50 | p75 | p95 | unit | draws"
                            );
                        }
                        tabulating = true;
                        let row = [
                            "query", "mean", "sd", "p5", "p25", "p50", "p75", "p95", "unit",
                            "draws",
                        ]
                        .map(|key| cell(answer.get(key)))
                        .join(" | ");
                        let _ = writeln!(out, "{row}");
                    } else {
                        tabulating = false;
                        answer_line(out, answer);
                    }
                }
            }
            reweight(out, belief);
        }
        _ => record(out, report, ""),
    }
}

fn answer_line(out: &mut String, answer: &Value) {
    let query = answer
        .get("query")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let unit = answer
        .get("unit")
        .map_or_else(String::new, |unit| format!(" {}", cell(Some(unit))));
    let draws = cell(answer.get("draws"));
    match kind(answer) {
        Some("scalar") => {
            let _ = writeln!(
                out,
                "{} = {}{unit} · {draws} draws",
                collapse_inline_whitespace(query),
                cell(answer.get("value"))
            );
        }
        Some("quantiles") => {
            let quantiles = answer
                .get("quantiles")
                .and_then(Value::as_array)
                .into_iter()
                .flatten();
            let estimates = quantiles
                .map(|value| format!("p{} {}", percentile(value), cell(value.get("value"))))
                .collect::<Vec<_>>()
                .join(" · ");
            let _ = writeln!(
                out,
                "{}: {estimates}{unit} · {draws} draws",
                quantile_label(query)
            );
        }
        Some("no_estimate") => {
            let _ = writeln!(
                out,
                "{}: {} · {draws} draws",
                collapse_inline_whitespace(query),
                cell(answer.get("reason"))
            );
        }
        _ if let Some(fields) = answer.as_object() => record(out, fields, ""),
        _ => {}
    }
}

fn quantile_label(query: &str) -> String {
    if let Ok(Query::Statistic {
        statistic,
        condition,
    }) = parse_query(query)
        && let Statistic::Quantile(expression, _) = *statistic
    {
        return if let Some(condition) = condition {
            format!("quantile({expression} | {condition})")
        } else {
            format!("quantile({expression})")
        };
    }
    collapse_inline_whitespace(query)
}

fn percentile(value: &Value) -> String {
    let Some(probability) = value.get("probability").and_then(Value::as_f64) else {
        return "–".into();
    };
    let percent = figure(probability * 100.0);
    if percent.contains('.') && !percent.contains('e') {
        percent
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_owned()
    } else {
        percent
    }
}

pub(super) fn drivers(out: &mut String, report: &Map<String, Value>) {
    route(out, report);
    let _ = writeln!(out, "target {}", cell(report.get("target")));
    if let Some(rows) = report.get("drivers").and_then(Value::as_array) {
        let unavailable = rows.iter().any(|row| row.get("unavailable").is_some());
        let _ = writeln!(
            out,
            "node | share{}",
            if unavailable { " | unavailable" } else { "" }
        );
        for row in rows {
            let node = cell(row.get("node"));
            let share = cell(row.get("share"));
            if unavailable {
                let _ = writeln!(out, "{node} | {share} | {}", cell(row.get("unavailable")));
            } else {
                let _ = writeln!(out, "{node} | {share}");
            }
        }
    }
    sensitivity(out, "prior", report.get("prior_sensitivity"));
    sensitivity(out, "likelihood", report.get("likelihood_sensitivity"));
    reweight(out, report);
}

fn kind(value: &Value) -> Option<&str> {
    value.get("kind").and_then(Value::as_str)
}

fn route(out: &mut String, report: &Map<String, Value>) {
    let route = cell(report.get("route"));
    let suspect = report
        .get("suspect")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect::<Vec<_>>()
        .join("; ");
    if suspect.is_empty() {
        let _ = writeln!(out, "route {route} · not suspect");
    } else {
        let _ = writeln!(out, "route {route} · suspect: {suspect}");
    }
}

fn sensitivity(out: &mut String, name: &str, value: Option<&Value>) {
    if let Some(value) = value {
        let status = if value.get("sensitive").and_then(Value::as_bool) == Some(true) {
            "sensitive"
        } else {
            "not sensitive"
        };
        let _ = writeln!(
            out,
            "{name} sensitivity {} · {status} · lower {} · upper {}",
            cell(value.get("derivative")),
            tail(value.get("lower_tail")),
            tail(value.get("upper_tail"))
        );
    }
}

fn reweight(out: &mut String, report: &Map<String, Value>) {
    if let Some(value) = report.get("reweight") {
        let _ = writeln!(out, "reweighting: PSIS · {}", tail(Some(value)));
    }
}

fn tail(value: Option<&Value>) -> String {
    match value.and_then(kind) {
        Some("estimated") => format!(
            "Pareto k {}",
            cell(value.and_then(|tail| tail.get("pareto_k")))
        ),
        Some("uniform") => "uniform weights".into(),
        Some("unavailable") => "Pareto k unavailable".into(),
        _ => "–".into(),
    }
}
