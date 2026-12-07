use std::collections::BTreeMap;

use super::constant::real;
use super::expression::{compatible, level_set};
use super::family::CheckedFamily;
use super::{
    Checker, Code, Dimension, Distribution, Expr, Name, Observations, PlateDomain, PlateId, Scope,
    Support, Type, Value,
};
use crate::syntax::{
    self, At, Binary, Data, DataValues, Definition, Expression, Literal,
    PlateDomain as SyntaxDomain, Span, Unary,
};

pub(super) struct Csv {
    header: csv::StringRecord,
    records: Vec<csv::StringRecord>,
}

impl Csv {
    fn parse(bytes: &[u8]) -> Result<Self, String> {
        let mut reader = csv::Reader::from_reader(bytes);
        let header = reader.headers().map_err(|error| error.to_string())?.clone();
        if header.is_empty() || header.iter().any(str::is_empty) {
            return Err("CSV requires a non-empty header for each column".to_owned());
        }
        let unique = header.iter().collect::<std::collections::BTreeSet<_>>();
        if unique.len() != header.len() {
            return Err("CSV column names must be unique".to_owned());
        }
        let records = reader
            .records()
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| error.to_string())?;
        Ok(Self { header, records })
    }
}

pub(super) struct Dataset {
    pub(super) values: Observations,
    pub(super) value_type: Type,
    pub(super) dimension: Dimension,
}

impl<'a> Checker<'a> {
    pub(super) fn plate_domain(
        &mut self,
        plate: &'a SyntaxDomain,
        span: Span,
    ) -> (PlateDomain, usize) {
        match plate {
            SyntaxDomain::Range { first, last } => {
                const EXACT: i64 = 9_007_199_254_740_992;
                let extent = if (-EXACT..=EXACT).contains(first)
                    && (-EXACT..=EXACT).contains(last)
                    && first <= last
                {
                    usize::try_from(i128::from(*last) - i128::from(*first) + 1).ok()
                } else {
                    None
                };
                if extent.is_none() {
                    self.error(span, Code::Shape, "range must ascend and have exactly representable integer indices and extent");
                }
                (
                    PlateDomain::Range {
                        first: *first,
                        last: *last,
                    },
                    extent.unwrap_or(0),
                )
            }
            SyntaxDomain::Rows(name) => {
                let extent = self
                    .load_csv(&name.value, name.span)
                    .map_or(0, |csv| csv.records.len());
                (
                    PlateDomain::Rows {
                        attachment: name.value.clone(),
                    },
                    extent,
                )
            }
        }
    }

    fn load_csv(&mut self, name: &'a str, span: Span) -> Option<&Csv> {
        let result = self.csv.entry(name).or_insert_with(|| {
            self.attachments
                .get(name)
                .ok_or_else(|| format!("missing attachment: {name}"))
                .and_then(|bytes| Csv::parse(bytes))
        });
        match result {
            Ok(csv) => Some(csv),
            Err(error) => {
                self.errors.push(super::Diagnostic::new(
                    span,
                    Code::Attachment,
                    format!("{name}: {error}"),
                ));
                None
            }
        }
    }

    pub(super) fn coordinates(
        &mut self,
        axes: &[PlateId],
        indices: &[At<i64>],
        span: Span,
    ) -> Option<Vec<usize>> {
        if axes.len() != indices.len() {
            return self.refuse(
                span,
                Code::Shape,
                format!("expected {} coordinates", axes.len()),
            );
        }
        let mut offsets = Vec::new();
        for (axis, index) in axes.iter().zip(indices) {
            let plate = &self.plates[axis.0];
            if let Some(offset) = plate.offset(index.value) {
                offsets.push(offset);
            } else {
                self.error(
                    index.span,
                    Code::Shape,
                    format!("{} is outside plate {}", index.value, plate.name),
                );
            }
        }
        (offsets.len() == axes.len()).then_some(offsets)
    }

    pub(super) fn dataset(
        &mut self,
        axes: &[PlateId],
        data: &'a Data,
        family: Option<&CheckedFamily>,
    ) -> Option<Dataset> {
        let dimension = match &data.value.unit {
            Some(unit) => self.data_dimension(unit),
            None => Some(Dimension::default()),
        };
        let expected = family.map(|family| &family.value_type);
        let span = data.span;
        let mut level_ids = Vec::new();
        let mut inferred = None;
        let dimension = dimension?;
        if let Some(family) = family
            && family.dimension != dimension
        {
            self.error(
                span,
                Code::Dimension,
                "data dimension does not match its likelihood",
            );
        }
        let mut value = |checker: &mut Self, literal: &At<Literal>| {
            let expr = checker.literal(&literal.value, literal.span, &dimension, expected)?;
            let super::Expression::Value(value) = expr.kind else {
                return None;
            };
            if let Value::Level(id) = value {
                level_ids.push(id);
            }
            if let Some(existing) = &inferred {
                if !compatible(&expr.value_type, existing)
                    && !matches!(
                        (&expr.value_type, existing),
                        (Type::Level(_), Type::Level(_))
                    )
                {
                    return checker.refuse(
                        literal.span,
                        Code::Type,
                        "data literals must have one type",
                    );
                }
            } else {
                inferred = Some(expr.value_type);
            }
            Some(value)
        };
        let values = match &data.value.values {
            DataValues::Scalar(literal) => {
                if !axes.is_empty() {
                    self.error(
                        span,
                        Code::Shape,
                        "a scalar datum requires an unplated node",
                    );
                }
                Observations::Dense(vec![value(self, literal)?])
            }
            DataValues::List(literals) => {
                if axes.len() != 1 || self.plates[axes[0].0].extent != literals.len() {
                    self.error(span, Code::Shape, "data list must fill a single plate");
                }
                let values: Vec<_> = literals
                    .iter()
                    .map(|literal| value(self, literal))
                    .collect();
                Observations::Dense(values.into_iter().collect::<Option<_>>()?)
            }
            DataValues::Column { attachment, column } => {
                if !matches!(axes, [axis] if matches!(&self.plates[axis.0].domain, PlateDomain::Rows { attachment: name } if *name == attachment.value))
                {
                    self.error(
                        span,
                        Code::Shape,
                        "CSV data must fill the attachment's rows plate",
                    );
                }
                let csv = self.load_csv(&attachment.value, attachment.span)?;
                let Some(index) = csv.header.iter().position(|name| name == column.value) else {
                    return self.refuse(
                        column.span,
                        Code::Attachment,
                        format!("unknown CSV column: {}", column.value),
                    );
                };
                let cells: Vec<_> = csv
                    .records
                    .iter()
                    .map(|record| record.get(index).map(str::to_owned))
                    .collect();
                let mut values = Vec::new();
                for (row, cell) in cells.iter().enumerate() {
                    match cell.as_deref().and_then(csv_literal) {
                        Some(literal) => {
                            let before = self.errors.len();
                            if let Some(datum) = value(self, &At::new(column.span, literal)) {
                                values.push(datum);
                            }
                            for error in &mut self.errors[before..] {
                                error.message = format!(
                                    "CSV column {}, row {}: {}",
                                    column.value,
                                    row + 1,
                                    error.message
                                );
                            }
                        }
                        None => self.error(
                            column.span,
                            Code::Attachment,
                            format!("invalid CSV value in {}, row {}", column.value, row + 1),
                        ),
                    }
                }
                if values.len() != cells.len() {
                    return None;
                }
                Observations::Dense(values)
            }
            DataValues::Elements(elements) => {
                if axes.is_empty() {
                    self.error(
                        span,
                        Code::Shape,
                        "element observations require a plated node",
                    );
                }
                let mut values = BTreeMap::new();
                for (indices, literal) in elements {
                    let coordinate = self.coordinates(axes, indices, literal.span);
                    let datum = value(self, literal);
                    if let (Some(coordinate), Some(datum)) = (coordinate, datum)
                        && values.insert(coordinate, datum).is_some()
                    {
                        self.error(
                            literal.span,
                            Code::Duplicate,
                            "duplicate element observation",
                        );
                    }
                }
                if values.len() != elements.len() {
                    return None;
                }
                Observations::Sparse(values)
            }
        };
        let value_type = if let Some(expected) = expected {
            expected.clone()
        } else if matches!(inferred, Some(Type::Level(_))) {
            level_set(level_ids)
        } else if let Some(inferred) = inferred {
            inferred
        } else {
            return self.refuse(
                span,
                Code::Type,
                "no data values from which to infer a type",
            );
        };
        Some(Dataset {
            values,
            value_type,
            dimension,
        })
    }

    fn data_dimension(&mut self, unit: &syntax::Expr) -> Option<Dimension> {
        if !self.unit_expression(unit) {
            return self.refuse(unit.span, Code::Dimension, "expected a unit expression");
        }
        self.expr(
            Scope {
                node: None,
                plates: &[],
                recurrence: None,
            },
            unit,
        )
        .map(|expr| expr.dimension)
    }

    fn unit_expression(&self, unit: &syntax::Expr) -> bool {
        match &unit.value {
            Expression::Reference(r) => {
                r.indices.is_empty()
                    && matches!(self.names.get(r.name.value.as_str()), Some(Name::Unit(_)))
            }
            Expression::Literal(Literal::Number(n)) => n.to_bits() == 1.0f64.to_bits(),
            Expression::Binary(Binary::Multiply | Binary::Divide, a, b) => {
                self.unit_expression(a) && self.unit_expression(b)
            }
            Expression::Binary(Binary::Power, base, _) => self.unit_expression(base),
            _ => false,
        }
    }

    pub(super) fn observed(&mut self, node: &syntax::Node, family: &CheckedFamily, data: &Dataset) {
        let Definition::Observed { data: ast, .. } = &node.definition else {
            return;
        };
        let span = ast.span;
        if matches!(family.distribution, Distribution::Quantiles(_)) {
            self.error(span, Code::Family, "Quantiles is not a likelihood");
        }
        if matches!(family.support, Support::Correlation(_)) {
            self.error(span, Code::Family, "LKJ cannot be observed");
        }
        if matches!(data.values, Observations::Sparse(_)) && family.support.event_plate().is_some()
        {
            self.error(
                span,
                Code::Shape,
                "a joint event must be observed as a whole",
            );
        }
        let axes: Vec<_> = node
            .plates
            .iter()
            .filter_map(|axis| match self.names.get(&axis.value.as_str()) {
                Some(Name::Plate(id)) => Some(*id),
                _ => None,
            })
            .collect();
        match &data.values {
            Observations::Dense(values) => {
                if let Support::Simplex(plate) = family.support {
                    let extent = self.plates[plate.0].extent;
                    if extent > 0 {
                        for chunk in values.chunks(extent) {
                            let sum: f64 = chunk.iter().copied().filter_map(real).sum();
                            if chunk.len() != extent || (sum - 1.0).abs() > 1e-12 {
                                self.error(
                                    span,
                                    Code::Support,
                                    "a Dirichlet observation must sum to 1 over the event plate",
                                );
                            }
                        }
                    }
                }
                for (flat, &value) in values.iter().enumerate() {
                    let mut offset = flat;
                    let coordinate: BTreeMap<_, _> = axes
                        .iter()
                        .rev()
                        .filter_map(|&axis| {
                            let extent = self.plates[axis.0].extent;
                            if extent == 0 {
                                return None;
                            }
                            let index = offset % extent;
                            offset /= extent;
                            Some((axis, index))
                        })
                        .collect();
                    self.observed_value(value, &family.support, &coordinate, span);
                }
            }
            Observations::Sparse(values) => {
                for (coordinate, &value) in values {
                    self.observed_value(
                        value,
                        &family.support,
                        &axes
                            .iter()
                            .copied()
                            .zip(coordinate.iter().copied())
                            .collect(),
                        span,
                    );
                }
            }
        }
    }

    fn observed_value(
        &mut self,
        value: Value,
        support: &Support,
        coordinate: &BTreeMap<PlateId, usize>,
        span: Span,
    ) {
        let Some(value) = real(value) else { return };
        let bound = |expr: &Expr| self.constant_at(expr, coordinate.clone()).and_then(real);
        let inside = match support {
            Support::Positive | Support::Simplex(_) => value > 0.0,
            Support::NonNegative => value >= 0.0,
            Support::Interval { low, high } => {
                low.as_ref().and_then(bound).is_none_or(|low| low < value)
                    && high
                        .as_ref()
                        .and_then(bound)
                        .is_none_or(|high| value < high)
            }
            Support::Count { upper } => {
                value >= 0.0
                    && upper
                        .as_ref()
                        .and_then(bound)
                        .is_none_or(|high| value <= high)
            }
            _ => true,
        };
        if !inside {
            self.error(
                span,
                Code::Support,
                "observation lies outside its likelihood's support",
            );
        }
    }
}

fn csv_literal(cell: &str) -> Option<Literal> {
    let parsed = syntax::parse_expression(cell.trim()).ok()?;
    match parsed.value {
        Expression::Literal(literal) => Some(literal),
        Expression::Reference(reference) if reference.indices.is_empty() => {
            Some(Literal::Level(reference.name.value))
        }
        Expression::Unary(Unary::Negate, child) => match child.value {
            Expression::Literal(Literal::Number(n)) => Some(Literal::Number(-n)),
            _ => None,
        },
        _ => None,
    }
}
