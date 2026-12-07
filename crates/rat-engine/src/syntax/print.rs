use std::fmt::{self, Display, Formatter, Write};

use super::{
    Asserter, At, Basis, Binary, Data, DataValues, Definition, Distribution, Expr, Expression,
    Index, Item, Literal, Model, Node, Operation, Plate, PlateDomain, Reference, Unary,
};

pub fn print(model: &Model) -> String {
    let mut out = String::new();
    let mut previous = None;
    for kind in 0..6 {
        for item in &model.items {
            let rank = item.value.rank();
            if rank != kind {
                continue;
            }
            if previous.is_some_and(|p| p != kind || kind == 3) {
                out.push('\n');
            }
            previous = Some(kind);
            let _ = match &item.value {
                Item::Question(text) => writeln!(out, "question {}", Quote(&text.value)),
                Item::Unit(name) => writeln!(out, "unit {}", name.value),
                Item::Plate(plate) => writeln!(out, "{plate}"),
                Item::Node(node) => writeln!(out, "{node}"),
                Item::Target(target) => writeln!(out, "target {target}"),
                Item::Omit(text) => writeln!(out, "omit {}", Quote(&text.value)),
            };
        }
    }
    out
}

impl Display for Node {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(&self.name.value)?;
        if !self.plates.is_empty() {
            f.write_char('[')?;
            separated(f, &self.plates, |f, plate| f.write_str(&plate.value))?;
            f.write_char(']')?;
        }
        let initial = match &self.definition {
            Definition::Computed {
                expression,
                initial,
            } => {
                write!(f, " = {expression}")?;
                initial.as_ref()
            }
            Definition::Constant(data) => {
                write!(f, " = {}", Datum(data))?;
                None
            }
            Definition::Random {
                family,
                centred,
                initial,
            } => {
                write!(f, " ~ {family}")?;
                if *centred {
                    f.write_str(" centred")?;
                }
                initial.as_ref()
            }
            Definition::Observed { family, data } => {
                write!(f, " ~ {family} = {}", Datum(data))?;
                None
            }
        };
        if let Some(initial) = initial {
            write!(f, " from {initial}")?;
        }
        if let Some(gloss) = &self.annotations.gloss {
            write!(f, "\n  gloss {}", Quote(&gloss.value))?;
        }
        if let Some(because) = &self.annotations.because {
            let basis = match because.basis {
                Basis::Data => "data",
                Basis::Reference => "reference",
                Basis::Judgment => "judgment",
            };
            let author = match because.author {
                Asserter::Owner => "owner",
                Asserter::Agent => "agent",
            };
            write!(
                f,
                "\n  because {} {basis} by {author}",
                Quote(&because.text.value)
            )?;
        }
        for source in &self.annotations.sources {
            write!(f, "\n  source {}", Quote(&source.label.value))?;
            if let Some(url) = &source.url {
                write!(f, " {}", Quote(&url.value))?;
            }
        }
        Ok(())
    }
}

impl Display for Plate {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "plate {} = ", self.name.value)?;
        match &self.domain {
            PlateDomain::Range { first, last } => {
                write!(
                    f,
                    "{} ..= {}",
                    grouped(&first.to_string()),
                    grouped(&last.to_string())
                )
            }
            PlateDomain::Rows(attachment) => write!(f, "rows({})", Quote(&attachment.value)),
        }
    }
}

impl Display for Distribution {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{}(", self.family.value)?;
        separated(f, &self.parameters, |f, p| {
            write!(f, "{}: {}", p.name.value, p.expression)
        })?;
        f.write_char(')')
    }
}

impl Display for Reference {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(&self.name.value)?;
        if !self.indices.is_empty() {
            f.write_char('[')?;
            separated(f, &self.indices, |f, i| match &i.value {
                Index::At(n) => f.write_str(&grouped(&n.to_string())),
                Index::Plate(plate) => f.write_str(plate),
                Index::Previous(plate) => write!(f, "{plate} - 1"),
            })?;
            f.write_char(']')?;
        }
        Ok(())
    }
}

impl Display for Operation {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Set(target, expression) => write!(f, "set {target} = {expression}"),
            Self::Prior(name, family) => write!(f, "prior {} ~ {family}", name.value),
            Self::Observe(target, data) => write!(f, "observe {target} = {}", Datum(data)),
        }
    }
}

impl Display for At<Expression> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        expression(f, self, 0)
    }
}

fn expression(f: &mut Formatter<'_>, expr: &Expr, minimum: u8) -> fmt::Result {
    let precedence = match expr.value {
        Expression::Binary(operator, ..) => operator.precedence(),
        Expression::Unary(..) => 7,
        _ => 9,
    };
    let wrap = precedence < minimum;
    if wrap {
        f.write_char('(')?;
    }
    match &expr.value {
        Expression::Literal(literal) => write!(f, "{literal}")?,
        Expression::Reference(reference) => write!(f, "{reference}")?,
        Expression::Unary(operator, child) => {
            f.write_char(match operator {
                Unary::Negate => '-',
                Unary::Not => '!',
            })?;
            expression(f, child, 7)?;
        }
        Expression::Binary(operator, left, right) => {
            expression(
                f,
                left,
                precedence + u8::from(*operator == Binary::Power || operator.comparison()),
            )?;
            write!(f, " {} ", symbol(*operator))?;
            expression(
                f,
                right,
                if *operator == Binary::Power && matches!(right.value, Expression::Unary(..)) {
                    7
                } else {
                    precedence + u8::from(*operator != Binary::Power)
                },
            )?;
        }
        Expression::Call(function, args) => {
            write!(f, "{}(", function.value)?;
            separated(f, args, |f, argument| write!(f, "{argument}"))?;
            f.write_char(')')?;
        }
        Expression::Reduce(function, plate, value) => {
            write!(f, "{}({}: {value})", function.value, plate.value)?;
        }
        Expression::If(condition, yes, no) => {
            write!(f, "if {condition} {{ {yes} }} else ")?;
            if matches!(no.value, Expression::If(..)) {
                write!(f, "{no}")?;
            } else {
                write!(f, "{{ {no} }}")?;
            }
        }
        Expression::Match(subject, arms) => {
            write!(f, "match {subject} {{ ")?;
            separated(f, arms, |f, (level, arm)| {
                write!(f, "{} => {arm}", level.value)
            })?;
            f.write_str(" }")?;
        }
    }
    if wrap {
        f.write_char(')')?;
    }
    Ok(())
}

const fn symbol(op: Binary) -> &'static str {
    match op {
        Binary::Power => "^",
        Binary::Multiply => "*",
        Binary::Divide => "/",
        Binary::Add => "+",
        Binary::Subtract => "-",
        Binary::Less => "<",
        Binary::LessEqual => "<=",
        Binary::Greater => ">",
        Binary::GreaterEqual => ">=",
        Binary::Equal => "==",
        Binary::NotEqual => "!=",
        Binary::And => "&&",
        Binary::Or => "||",
    }
}

impl Display for Literal {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Number(n) => {
                let magnitude = n.abs();
                if n.fract() == 0.0 && magnitude >= 10_000.0 {
                    f.write_str(&grouped(&format!("{n:.0}")))
                } else if magnitude != 0.0 && !(0.0001..1e15).contains(&magnitude) {
                    write!(f, "{n:e}")
                } else {
                    write!(f, "{n}")
                }
            }
            Self::Bool(value) => write!(f, "{value}"),
            Self::Level(value) => f.write_str(value),
        }
    }
}

fn grouped(decimal: &str) -> String {
    let digits = decimal.strip_prefix('-').unwrap_or(decimal);
    if digits.len() < 5 {
        return decimal.to_owned();
    }
    let mut result = String::new();
    if digits.len() != decimal.len() {
        result.push('-');
    }
    for (i, digit) in digits.bytes().enumerate() {
        if i != 0 && (digits.len() - i).is_multiple_of(3) {
            result.push('_');
        }
        result.push(char::from(digit));
    }
    result
}

struct Datum<'a>(&'a Data);

impl Display for Datum<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match &self.0.value.values {
            DataValues::Scalar(value) => write!(f, "{}", value.value)?,
            DataValues::List(values) => {
                f.write_char('[')?;
                separated(f, values, |f, value| write!(f, "{}", value.value))?;
                f.write_char(']')?;
            }
            DataValues::Column { attachment, column } => {
                write!(
                    f,
                    "column({}, {})",
                    Quote(&attachment.value),
                    Quote(&column.value)
                )?;
            }
            DataValues::Elements(values) => {
                f.write_str("{ ")?;
                separated(f, values, |f, (indices, value)| {
                    f.write_char('[')?;
                    separated(f, indices, |f, i| {
                        f.write_str(&grouped(&i.value.to_string()))
                    })?;
                    write!(f, "]: {}", value.value)
                })?;
                f.write_str(" }")?;
            }
        }
        if let Some(unit) = &self.0.value.unit {
            write!(f, " * {unit}")?;
        }
        Ok(())
    }
}

struct Quote<'a>(&'a str);

impl Display for Quote<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_char('"')?;
        for c in self.0.chars() {
            if matches!(c, '"' | '\\') {
                f.write_char('\\')?;
            }
            f.write_char(c)?;
        }
        f.write_char('"')
    }
}

fn separated<T>(
    f: &mut Formatter<'_>,
    values: &[T],
    mut display: impl FnMut(&mut Formatter<'_>, &T) -> fmt::Result,
) -> fmt::Result {
    for (index, value) in values.iter().enumerate() {
        if index != 0 {
            f.write_str(", ")?;
        }
        display(f, value)?;
    }
    Ok(())
}
