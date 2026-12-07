use std::fmt::Write as _;

use serde::Serialize;
use serde_json::{Map, Value};

use crate::{Fault, Result};

/// A selected tool result; neither renderer selects or truncates content.
pub(super) struct Projection {
    value: Value,
    outline: Option<&'static str>,
}

impl Projection {
    pub(super) fn new(value: impl Serialize) -> Result<Self> {
        let value = serde_json::to_value(value).map_err(anyhow::Error::from)?;
        if !value.is_object() {
            return Err(Fault::Platform(anyhow::anyhow!(
                "Rat tool projection must be an object"
            )));
        }
        Ok(Self::from_object(value))
    }

    pub(super) const fn from_object(value: Value) -> Self {
        Self {
            value,
            outline: None,
        }
    }

    pub(super) const fn with_outline(mut self, field: &'static str) -> Self {
        self.outline = Some(field);
        self
    }

    pub(super) fn into_object(self) -> Value {
        self.value
    }

    pub(super) fn porcelain(&self) -> String {
        let mut out = String::new();
        let Value::Object(fields) = &self.value else {
            return out;
        };
        if let Some(key) = self.outline
            && let Some(outline) = fields.get(key).and_then(Value::as_object)
        {
            let name = cell(fields.get("sandtable"));
            let revision = cell(fields.get("revision"));
            let question = cell(outline.get("question"));
            let _ = writeln!(out, "{name} r{revision} · {question}");
            let units = list(outline.get("units"), ", ");
            let plates = list(outline.get("plates"), ", ");
            if !units.is_empty() && !plates.is_empty() {
                let _ = writeln!(out, "units {units} · plates {plates}");
            } else if !units.is_empty() {
                let _ = writeln!(out, "units {units}");
            } else if !plates.is_empty() {
                let _ = writeln!(out, "plates {plates}");
            }
            if let Some(nodes) = outline.get("nodes").and_then(Value::as_array) {
                let _ = writeln!(out, "node | kind | plates | basis | family | gloss");
                for node in nodes {
                    let plates = list(node.get("plates"), ", ");
                    let plates = if plates.is_empty() { "–" } else { &plates };
                    let _ = writeln!(
                        out,
                        "{} | {} | {plates} | {} | {} | {}",
                        cell(node.get("node")),
                        cell(node.get("kind")),
                        cell(node.get("basis")),
                        cell(node.get("family")),
                        cell(node.get("gloss"))
                    );
                }
            }
            let targets = list(outline.get("targets"), ", ");
            let _ = writeln!(out, "targets {targets}");
            if let Some(omissions) = outline.get("omissions").and_then(Value::as_array) {
                for omission in omissions {
                    let _ = writeln!(out, "omit {}", scalar(omission));
                }
            }
            for (field, value) in fields {
                if field != key && field != "sandtable" && field != "revision" {
                    field_line(&mut out, field, value, "");
                }
            }
        } else {
            record(&mut out, fields, "");
        }
        out
    }
}

fn cell(value: Option<&Value>) -> String {
    match value {
        None | Some(Value::Null) => "–".into(),
        Some(value) => scalar(value),
    }
}

fn list(value: Option<&Value>, separator: &str) -> String {
    value
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(scalar)
        .collect::<Vec<_>>()
        .join(separator)
}

fn record(out: &mut String, fields: &Map<String, Value>, indent: &str) {
    for (key, value) in fields {
        field_line(out, key, value, indent);
    }
}

fn field_line(out: &mut String, key: &str, value: &Value, indent: &str) {
    let key = spelling(key);
    match value {
        Value::Object(fields) if !fields.is_empty() => {
            let _ = writeln!(out, "{indent}{key}:");
            record(out, fields, &format!("{indent}  "));
        }
        Value::Array(items) if !items.is_empty() => {
            let _ = writeln!(out, "{indent}{key}:");
            rows(out, items, &format!("{indent}  "));
        }
        Value::String(text) if text.contains('\n') => {
            let _ = writeln!(out, "{indent}{key}:");
            for line in text.split('\n') {
                let _ = writeln!(out, "{indent}  {line}");
            }
        }
        _ => {
            let _ = writeln!(out, "{indent}{key}: {}", scalar(value));
        }
    }
}

fn rows(out: &mut String, items: &[Value], indent: &str) {
    if let Some(Value::Object(first)) = items.first()
        && !first.is_empty()
        && items.iter().all(|row| {
            row.as_object().is_some_and(|row| {
                row.keys().eq(first.keys())
                    && row.values().all(|cell| match cell {
                        Value::Object(_) => false,
                        Value::Array(values) => values
                            .iter()
                            .all(|value| !value.is_object() && !value.is_array()),
                        _ => true,
                    })
            })
        })
    {
        let header = first
            .keys()
            .map(|key| spelling(key))
            .collect::<Vec<_>>()
            .join(" | ");
        let _ = writeln!(out, "{indent}{header}");
        for row in items.iter().filter_map(Value::as_object) {
            let row = row.values().map(scalar).collect::<Vec<_>>().join(" | ");
            let _ = writeln!(out, "{indent}{row}");
        }
        return;
    }
    for item in items {
        match item {
            Value::Object(fields) => {
                let _ = writeln!(out, "{indent}-");
                record(out, fields, &format!("{indent}  "));
            }
            Value::Array(items) if !items.is_empty() => {
                let _ = writeln!(out, "{indent}-");
                rows(out, items, &format!("{indent}  "));
            }
            _ => {
                let _ = writeln!(out, "{indent}- {}", scalar(item));
            }
        }
    }
}

fn scalar(value: &Value) -> String {
    match value {
        Value::String(text) => spelling(text),
        Value::Array(values) => {
            let entries = values
                .iter()
                .map(|value| match value {
                    Value::String(text) if text.contains([',', '[', ']']) => value.to_string(),
                    _ => scalar(value),
                })
                .collect::<Vec<_>>();
            format!("[{}]", entries.join(", "))
        }
        scalar => scalar.to_string(),
    }
}

fn spelling(text: &str) -> String {
    if text.is_empty()
        || text.trim() != text
        || text.contains(['|', '"', ':'])
        || text.chars().any(char::is_control)
        || matches!(text, "null" | "true" | "false" | "[]" | "{}")
        || text.parse::<f64>().is_ok()
    {
        Value::String(text.to_owned()).to_string()
    } else {
        text.to_owned()
    }
}
