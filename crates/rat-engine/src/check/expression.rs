use std::collections::BTreeSet;

use super::{
    Checker, Code, Dimension, Expr, Expression, Function, Index, LevelId, Name, NodeId,
    PlateDomain, PlateId, Rational, Reduction, Reference, Scope, Type, Value,
};
use crate::syntax::{self, At, Binary, Literal, Span, Unary};

impl Expr {
    pub(super) fn value(span: Span, value: Value, dimension: Dimension) -> Self {
        let value_type = match value {
            Value::Real(_) => Type::Real,
            Value::Count(_) => Type::Count,
            Value::Bool(_) => Type::Bool,
            Value::Level(id) => Type::Level(BTreeSet::from([id])),
        };
        Self {
            kind: Expression::Value(value),
            value_type,
            dimension,
            span,
        }
    }

    pub(super) fn real(span: Span, number: f64) -> Self {
        Self::value(span, Value::Real(number), Dimension::default())
    }
}

impl Checker<'_> {
    pub(super) fn expr(&mut self, scope: Scope<'_>, ast: &syntax::Expr) -> Option<Expr> {
        use syntax::Expression as E;
        let span = ast.span;
        let (kind, value_type, dimension) = match &ast.value {
            E::Literal(literal) => return self.literal(literal, span, &Dimension::default(), None),
            E::Reference(reference) => return self.reference(scope, reference, span),
            E::Unary(operator, child) => {
                let child = self.expr(scope, child)?;
                let value_type = match operator {
                    Unary::Not => {
                        self.boolean(&child)?;
                        Type::Bool
                    }
                    Unary::Negate => {
                        self.numeric(&child)?;
                        Type::Real
                    }
                };
                let dimension = child.dimension.clone();
                (
                    Expression::Unary(*operator, Box::new(child)),
                    value_type,
                    dimension,
                )
            }
            E::Binary(operator, lhs, rhs) => {
                let (left, right) = (self.expr(scope, lhs), self.expr(scope, rhs));
                let (left, right) = (left?, right?);
                return self.binary(span, *operator, left, right);
            }
            E::Call(name, arguments) => {
                let function = self.function(name);
                let arguments = self.expressions(scope, arguments);
                return self.call(span, function?, arguments?);
            }
            E::Reduce(name, plate, body) => return self.reduce(scope, span, name, plate, body),
            E::If(condition, yes, no) => {
                let condition = self.expr(scope, condition);
                let yes = self.expr(scope, yes);
                let no = self.expr(scope, no);
                let condition = condition?;
                self.boolean(&condition)?;
                let (yes, no) = (yes?, no?);
                let (value_type, dimension) = self.branch_types(span, &yes, &no)?;
                (
                    Expression::If(Box::new(condition), Box::new(yes), Box::new(no)),
                    value_type,
                    dimension,
                )
            }
            E::Match(subject, branches) => return self.match_expr(scope, span, subject, branches),
        };
        Some(Expr {
            kind,
            value_type,
            dimension,
            span,
        })
    }

    fn expressions(&mut self, scope: Scope<'_>, expressions: &[syntax::Expr]) -> Option<Vec<Expr>> {
        expressions
            .iter()
            .map(|expr| self.expr(scope, expr))
            .collect::<Vec<_>>()
            .into_iter()
            .collect()
    }

    pub(super) fn literal(
        &mut self,
        literal: &Literal,
        span: Span,
        dimension: &Dimension,
        target: Option<&Type>,
    ) -> Option<Expr> {
        let value = match literal {
            Literal::Number(number) if target == Some(&Type::Count) => {
                if let Some(count) = count(*number) {
                    Value::Count(count)
                } else {
                    return self.refuse(
                        span,
                        Code::Type,
                        "expected an exactly representable integer count",
                    );
                }
            }
            Literal::Number(number) => Value::Real(*number),
            Literal::Bool(value) => Value::Bool(*value),
            Literal::Level(name) => match self.names.get(name.as_str()) {
                Some(Name::Level(level)) => Value::Level(*level),
                _ => return self.refuse(span, Code::Unknown, format!("unknown level: {name}")),
            },
        };
        let expr = Expr::value(span, value, dimension.clone());
        if let Some(target) = target
            && !compatible(&expr.value_type, target)
        {
            return self.refuse(
                span,
                Code::Type,
                "literal does not have the required type or level",
            );
        }
        if !dimension.dimensionless() && !expr.value_type.numeric() {
            return self.refuse(span, Code::Dimension, "only numeric data may carry units");
        }
        Some(expr)
    }

    fn reference(
        &mut self,
        scope: Scope<'_>,
        reference: &syntax::Reference,
        span: Span,
    ) -> Option<Expr> {
        let name = &reference.name.value;
        let Some(identity) = self.names.get(name.as_str()).copied() else {
            return self.refuse(
                reference.name.span,
                Code::Unknown,
                format!("unknown name: {name}"),
            );
        };
        if let Name::Node(id) = identity {
            return self.node_reference(scope, id, reference, span);
        }
        if !reference.indices.is_empty() {
            return self.refuse(span, Code::Shape, format!("{name} is not an indexed node"));
        }
        match identity {
            Name::Unit(id) => Some(Expr::value(span, Value::Real(1.0), Dimension::base(id))),
            Name::Level(id) => Some(Expr::value(span, Value::Level(id), Dimension::default())),
            Name::Plate(id) => {
                if !scope.plates.contains(&id) {
                    return self.refuse(span, Code::Scope, format!("plate not in scope: {name}"));
                }
                if !matches!(self.plates[id.0].domain, PlateDomain::Range { .. }) {
                    return self.refuse(span, Code::Type, "rows-plate indices are not values");
                }
                Some(Expr {
                    kind: Expression::PlateIndex(id),
                    value_type: Type::Count,
                    dimension: Dimension::default(),
                    span,
                })
            }
            Name::Node(_) => None,
        }
    }

    fn node_reference(
        &mut self,
        scope: Scope<'_>,
        id: NodeId,
        reference: &syntax::Reference,
        span: Span,
    ) -> Option<Expr> {
        let (axes, value_type, dimension) = if scope.node == Some(id) {
            let Some((_, initial)) = scope.recurrence else {
                return self.refuse(
                    span,
                    Code::Recurrence,
                    "self-reference is not available here",
                );
            };
            (
                self.shells[id.0].plates.clone(),
                initial.value_type.clone(),
                initial.dimension.clone(),
            )
        } else {
            let node = self.nodes[id.0].as_ref()?;
            if matches!(node.value_type, Type::Correlation(_)) {
                return self.refuse(
                    span,
                    Code::Type,
                    "an LKJ node is only an MvNormal corr argument",
                );
            }
            (
                node.plates.clone(),
                node.value_type.clone(),
                node.dimension.clone(),
            )
        };
        let lag = (scope.node == Some(id))
            .then_some(scope.recurrence)
            .flatten()
            .map(|(p, _)| p);
        let reference = self.resolve_reference(scope, id, &axes, reference, lag)?;
        Some(Expr {
            kind: Expression::Reference(reference),
            value_type,
            dimension,
            span,
        })
    }

    pub(super) fn correlation(
        &mut self,
        scope: Scope<'_>,
        event: PlateId,
        expr: &syntax::Expr,
    ) -> Option<Expr> {
        if let syntax::Expression::Reference(reference) = &expr.value
            && let Some(Name::Node(id)) = self.names.get(reference.name.value.as_str()).copied()
            && let Some(node) = &self.nodes[id.0]
            && node.value_type == Type::Correlation(event)
        {
            let axes = node.plates[..node.plates.len() - 1].to_vec();
            let resolved = self.resolve_reference(scope, id, &axes, reference, None)?;
            return Some(Expr {
                kind: Expression::Correlation(resolved),
                value_type: Type::Correlation(event),
                dimension: Dimension::default(),
                span: expr.span,
            });
        }
        self.refuse(
            expr.span,
            Code::Type,
            "corr must reference an LKJ node with the same event plate",
        )
    }

    fn resolve_reference(
        &mut self,
        scope: Scope<'_>,
        node: NodeId,
        axes: &[PlateId],
        reference: &syntax::Reference,
        lag: Option<PlateId>,
    ) -> Option<Reference> {
        if axes.len() != reference.indices.len() {
            return self.refuse(
                reference.name.span,
                Code::Shape,
                format!("{} needs {} indices", reference.name.value, axes.len()),
            );
        }
        let mut indices = Vec::new();
        for (&axis, index) in axes.iter().zip(&reference.indices) {
            let plate = &self.plates[axis.0];
            let resolved = match &index.value {
                syntax::Index::At(n) => plate.offset(*n).map(Index::Offset).or_else(|| {
                    self.refuse(
                        index.span,
                        Code::Shape,
                        format!("index {n} outside plate {}", self.plates[axis.0].name),
                    )
                }),
                syntax::Index::Plate(name)
                    if *name == plate.name && scope.plates.contains(&axis) =>
                {
                    Some(Index::Plate(axis))
                }
                syntax::Index::Previous(name)
                    if *name == plate.name && lag == Some(axis) && scope.plates.contains(&axis) =>
                {
                    Some(Index::Previous(axis))
                }
                syntax::Index::Previous(_) => self.refuse(
                    index.span,
                    Code::Recurrence,
                    "lag is only valid on the recurrent self-reference",
                ),
                syntax::Index::Plate(_) => self.refuse(
                    index.span,
                    Code::Scope,
                    format!("expected in-scope index of {}", self.plates[axis.0].name),
                ),
            };
            if let Some(resolved) = resolved {
                indices.push(resolved);
            }
        }
        (indices.len() == axes.len()).then_some(Reference { node, indices })
    }

    pub(super) fn numeric(&mut self, expr: &Expr) -> Option<()> {
        if expr.value_type.numeric() {
            Some(())
        } else {
            self.refuse(expr.span, Code::Type, "expected a numeric value")
        }
    }

    pub(super) fn boolean(&mut self, expr: &Expr) -> Option<()> {
        if expr.value_type == Type::Bool {
            Some(())
        } else {
            self.refuse(expr.span, Code::Type, "expected Bool")
        }
    }

    pub(super) fn dimensionless(&mut self, expr: &Expr) -> Option<()> {
        if expr.dimension.dimensionless() {
            Some(())
        } else {
            self.refuse(expr.span, Code::Dimension, "expected a dimensionless value")
        }
    }

    pub(super) fn same_dimension(&mut self, expr: &Expr, expected: &Dimension) -> Option<()> {
        if expr.dimension == *expected {
            Some(())
        } else {
            self.refuse(expr.span, Code::Dimension, "dimensions differ")
        }
    }

    pub(super) fn checked_count(&mut self, expr: &Expr) -> Option<Expr> {
        self.dimensionless(expr)?;
        if expr.value_type == Type::Count {
            return Some(expr.clone());
        }
        let literal = match &expr.kind {
            Expression::Value(Value::Real(n)) => Some(*n),
            Expression::Unary(Unary::Negate, child) => match child.kind {
                Expression::Value(Value::Real(n)) => Some(-n),
                _ => None,
            },
            _ => None,
        };
        if let Some(count) = literal.and_then(count) {
            return Some(Expr::value(
                expr.span,
                Value::Count(count),
                Dimension::default(),
            ));
        }
        self.refuse(
            expr.span,
            Code::Type,
            "expected Count or an integer literal",
        )
    }

    fn binary(&mut self, span: Span, op: Binary, left: Expr, right: Expr) -> Option<Expr> {
        use Binary::{Add, And, Divide, Equal, Multiply, NotEqual, Or, Power, Subtract};
        let (value_type, dimension) = match op {
            And | Or => {
                let (left, right) = (self.boolean(&left), self.boolean(&right));
                left?;
                right?;
                (Type::Bool, Dimension::default())
            }
            Equal | NotEqual if !left.value_type.numeric() || !right.value_type.numeric() => {
                let common = comparable_levels(&left.value_type, &right.value_type)
                    || (left.value_type == Type::Bool && right.value_type == Type::Bool);
                if !common {
                    return self.refuse(span, Code::Type, "comparison requires two Bools, two numbers or a categorical value and one of its levels");
                }
                (Type::Bool, Dimension::default())
            }
            _ => {
                let (lhs, rhs) = (self.numeric(&left), self.numeric(&right));
                lhs?;
                rhs?;
                match op {
                    Add | Subtract => {
                        self.same_dimension(&right, &left.dimension)?;
                        (Type::Real, left.dimension.clone())
                    }
                    Multiply | Divide => {
                        let power = Rational::integer(if op == Divide { -1 } else { 1 });
                        let dimension = right
                            .dimension
                            .power(power)
                            .and_then(|r| left.dimension.product(&r));
                        (Type::Real, self.dimension_result(span, dimension)?)
                    }
                    Power => {
                        self.dimensionless(&right)?;
                        let dimension =
                            if left.dimension.dimensionless() {
                                Dimension::default()
                            } else {
                                let exp =
                                    self.rational(&right).or_else(|| {
                                        self.refuse(right.span, Code::Dimension,
                                "a dimensional base requires a constant rational exponent")
                                    })?;
                                self.dimension_result(span, left.dimension.power(exp))?
                            };
                        (Type::Real, dimension)
                    }
                    _ => {
                        self.same_dimension(&right, &left.dimension)?;
                        (Type::Bool, Dimension::default())
                    }
                }
            }
        };
        Some(Expr {
            kind: Expression::Binary(op, left.into(), right.into()),
            value_type,
            dimension,
            span,
        })
    }

    fn dimension_result(&mut self, span: Span, dimension: Option<Dimension>) -> Option<Dimension> {
        dimension.or_else(|| {
            self.refuse(
                span,
                Code::Dimension,
                "unit exponent exceeds the rational representation",
            )
        })
    }

    fn function(&mut self, name: &At<String>) -> Option<Function> {
        Some(match name.value.as_str() {
            "exp" => Function::Exp,
            "log" => Function::Log,
            "log1p" => Function::Log1p,
            "expm1" => Function::Expm1,
            "sqrt" => Function::Sqrt,
            "abs" => Function::Abs,
            "floor" => Function::Floor,
            "ceil" => Function::Ceil,
            "logit" => Function::Logit,
            "inv_logit" => Function::InvLogit,
            "min" => Function::Min,
            "max" => Function::Max,
            "clamp" => Function::Clamp,
            _ => {
                return self.refuse(
                    name.span,
                    Code::Unknown,
                    format!("unknown function: {}", name.value),
                );
            }
        })
    }

    fn call(&mut self, span: Span, function: Function, args: Vec<Expr>) -> Option<Expr> {
        use Function::{Abs, Ceil, Clamp, Floor, Max, Min, Sqrt};
        let arity = match function {
            Clamp => 3,
            Min | Max => 2,
            _ => 1,
        };
        if args.len() != arity {
            return self.refuse(
                span,
                Code::Type,
                format!("function expects {arity} arguments"),
            );
        }
        let mut valid = true;
        for arg in &args {
            valid &= self.numeric(arg).is_some();
        }
        if !valid {
            return None;
        }
        let dimension = match function {
            Sqrt => self.dimension_result(
                span,
                Rational::new(1, 2).and_then(|half| args[0].dimension.power(half)),
            )?,
            Abs | Ceil | Floor => args[0].dimension.clone(),
            Min | Max | Clamp => {
                for arg in &args[1..] {
                    valid &= self.same_dimension(arg, &args[0].dimension).is_some();
                }
                if !valid {
                    return None;
                }
                args[0].dimension.clone()
            }
            _ => {
                self.dimensionless(&args[0])?;
                Dimension::default()
            }
        };
        Some(Expr {
            kind: Expression::Call(function, args),
            value_type: Type::Real,
            dimension,
            span,
        })
    }

    fn reduce(
        &mut self,
        scope: Scope<'_>,
        span: Span,
        name: &At<String>,
        plate: &At<String>,
        body: &syntax::Expr,
    ) -> Option<Expr> {
        let reduction = match name.value.as_str() {
            "sum" => Reduction::Sum,
            "prod" => Reduction::Prod,
            "mean" => Reduction::Mean,
            "min" => Reduction::Min,
            "max" => Reduction::Max,
            _ => {
                return self.refuse(
                    name.span,
                    Code::Unknown,
                    format!("unknown reduction: {}", name.value),
                );
            }
        };
        let Some(Name::Plate(id)) = self.names.get(plate.value.as_str()).copied() else {
            return self.refuse(
                plate.span,
                Code::Unknown,
                format!("unknown plate: {}", plate.value),
            );
        };
        if scope.plates.contains(&id)
            || scope
                .node
                .is_some_and(|node| self.shells[node.0].plates.contains(&id))
        {
            return self.refuse(
                plate.span,
                Code::Scope,
                "reduction cannot bind a defining plate",
            );
        }

        if matches!(reduction, Reduction::Mean | Reduction::Min | Reduction::Max)
            && self.plates[id.0].extent == 0
        {
            return self.refuse(plate.span, Code::Shape, "reduction needs a non-empty plate");
        }
        let mut plates = scope.plates.to_vec();
        plates.push(id);
        let body = self.expr(
            Scope {
                plates: &plates,
                ..scope
            },
            body,
        )?;
        self.numeric(&body)?;
        if reduction == Reduction::Prod {
            self.dimensionless(&body)?;
        }
        let dimension = body.dimension.clone();
        Some(Expr {
            kind: Expression::Reduce(reduction, id, Box::new(body)),
            value_type: Type::Real,
            dimension,
            span,
        })
    }

    fn branch_types(&mut self, span: Span, left: &Expr, right: &Expr) -> Option<(Type, Dimension)> {
        self.same_dimension(right, &left.dimension)?;
        let value_type = merge_type(&left.value_type, &right.value_type)
            .or_else(|| self.refuse(span, Code::Type, "branches must have one type"))?;
        Some((value_type, left.dimension.clone()))
    }

    fn match_expr(
        &mut self,
        scope: Scope<'_>,
        span: Span,
        subject: &syntax::Expr,
        branches: &[(At<String>, syntax::Expr)],
    ) -> Option<Expr> {
        let subject = self.expr(scope, subject);
        let mut result = None;
        let mut seen = BTreeSet::new();
        let mut arms = Vec::new();
        let mut valid = true;
        for (label, body) in branches {
            let value = self.expr(scope, body);
            let level = match self.names.get(label.value.as_str()).copied() {
                Some(Name::Level(id)) if seen.insert(id) => Some(id),
                Some(Name::Level(_)) => self.refuse(
                    label.span,
                    Code::Duplicate,
                    format!("duplicate match level: {}", label.value),
                ),
                _ => self.refuse(
                    label.span,
                    Code::Unknown,
                    format!("unknown level: {}", label.value),
                ),
            };
            if let Some(value) = &value {
                if let Some((kind, dim)) = &mut result {
                    valid &= self.same_dimension(value, dim).is_some();
                    if let Some(combined) = merge_type(kind, &value.value_type) {
                        *kind = combined;
                    } else {
                        valid = false;
                        self.error(value.span, Code::Type, "arms must have one type");
                    }
                } else {
                    result = Some((value.value_type.clone(), value.dimension.clone()));
                }
            }
            if let (Some(level), Some(value)) = (level, value) {
                arms.push((level, value));
            }
        }
        let subject = subject?;
        if let Type::Level(levels) = &subject.value_type {
            for &level in levels.difference(&seen) {
                valid = false;
                self.error(
                    span,
                    Code::Type,
                    format!("match does not cover level {}", self.levels[level.0]),
                );
            }
            for &level in seen.difference(levels) {
                valid = false;
                self.error(
                    span,
                    Code::Type,
                    format!("match subject has no level {}", self.levels[level.0]),
                );
            }
        } else {
            return self.refuse(
                subject.span,
                Code::Type,
                "match expects a categorical value",
            );
        }
        let (value_type, dimension) = result?;
        (valid && arms.len() == branches.len()).then_some(Expr {
            kind: Expression::Match(Box::new(subject), arms),
            value_type,
            dimension,
            span,
        })
    }
}

pub(super) fn compatible(actual: &Type, expected: &Type) -> bool {
    actual == expected
        || (*actual == Type::Count && *expected == Type::Real)
        || matches!((actual, expected), (Type::Level(a), Type::Level(e)) if a.is_subset(e))
}

fn merge_type(a: &Type, b: &Type) -> Option<Type> {
    if let (Type::Level(a), Type::Level(b)) = (a, b) {
        Some(Type::Level(a.union(b).copied().collect()))
    } else {
        (a == b).then(|| a.clone())
    }
}

fn comparable_levels(a: &Type, b: &Type) -> bool {
    matches!((a, b), (Type::Level(a), Type::Level(b))
        if (a.len() == 1 && a.is_subset(b)) || (b.len() == 1 && b.is_subset(a)))
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Integrality and exact range are checked"
)]
pub(super) fn count(n: f64) -> Option<i64> {
    (n.fract() == 0.0 && n.abs() <= 9_007_199_254_740_992.0).then_some(n as i64)
}

pub(super) fn level_set(values: impl IntoIterator<Item = LevelId>) -> Type {
    Type::Level(values.into_iter().collect())
}
