use std::fmt::Write as _;

use serde::Serialize;
use serde_json::{Map, Value};

use crate::{Fault, Result};

/// A selected tool result; neither renderer selects or truncates content.
pub(super) struct Projection(Value);

impl Projection {
    pub(super) fn new(value: impl Serialize) -> Result<Self> {
        let value = serde_json::to_value(value).map_err(anyhow::Error::from)?;
        if !value.is_object() {
            return Err(Fault::Platform(anyhow::anyhow!(
                "Rat tool projection must be an object"
            )));
        }
        Ok(Self(value))
    }

    pub(super) const fn from_object(value: Value) -> Self {
        Self(value)
    }

    pub(super) fn into_object(self) -> Value {
        self.0
    }

    pub(super) fn porcelain(&self) -> String {
        let mut out = String::new();
        let Value::Object(fields) = &self.0 else {
            return out;
        };
        record(&mut out, fields, "");
        out
    }
}

fn record(out: &mut String, fields: &Map<String, Value>, indent: &str) {
    for (key, value) in fields {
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
}

fn rows(out: &mut String, items: &[Value], indent: &str) {
    if let Some(Value::Object(first)) = items.first()
        && !first.is_empty()
        && items.iter().all(|row| {
            row.as_object().is_some_and(|row| {
                row.keys().eq(first.keys())
                    && row
                        .values()
                        .all(|cell| !cell.is_object() && !cell.is_array())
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
