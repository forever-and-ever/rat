use std::collections::BTreeMap;

use super::{
    Checker, Constant, Expr, Expression, Function, Index, NodeKind, PlateId, Rational, Reduction,
    Reference, Value,
};
use crate::syntax::{Binary, Unary};

impl Checker<'_> {
    pub(super) fn constant(&self, expression: &Expr) -> Option<Value> {
        self.constant_at(expression, BTreeMap::new())
    }

    pub(super) fn constant_at(
        &self,
        expression: &Expr,
        axes: BTreeMap<PlateId, usize>,
    ) -> Option<Value> {
        let mut eval = Evaluator {
            checker: self,
            remaining: 1_000_000,
            depth: 0,
            axes,
        };
        eval.expression(expression)
    }

    pub(super) fn rational(&self, expr: &Expr) -> Option<Rational> {
        self.rational_inner(expr, 0)
    }

    fn rational_inner(&self, expr: &Expr, depth: u8) -> Option<Rational> {
        if depth >= 128 {
            return None;
        }
        let child = |expr: &Expr| self.rational_inner(expr, depth + 1);
        match &expr.kind {
            Expression::Value(Value::Real(n)) => Rational::decimal(*n),
            Expression::Value(Value::Count(n)) => Some(Rational::integer(i128::from(*n))),
            Expression::Reference(reference) if reference.indices.is_empty() => {
                match &self.nodes[reference.node.0].as_ref()?.kind {
                    NodeKind::Computed(expr) | NodeKind::Constant(Constant::Expression(expr)) => {
                        child(expr)
                    }
                    NodeKind::Constant(Constant::Data(values)) => {
                        Rational::decimal(real(*values.first()?)?)
                    }
                    _ => None,
                }
            }
            Expression::Unary(Unary::Negate, expr) => child(expr)?.negate(),
            Expression::Binary(op, left, right) => {
                let (left, right) = (child(left)?, child(right)?);
                match op {
                    Binary::Add => left.plus(right),
                    Binary::Subtract => left.plus(right.negate()?),
                    Binary::Multiply => left.times(right),
                    Binary::Divide => left.times(right.inverse()?),
                    Binary::Power => left.power(right),
                    _ => None,
                }
            }
            Expression::If(condition, yes, no) => child(if flag(self.constant(condition)?)? {
                yes
            } else {
                no
            }),
            Expression::Match(subject, arms) => {
                let Value::Level(level) = self.constant(subject)? else {
                    return None;
                };
                child(&arms.iter().find(|(id, _)| *id == level)?.1)
            }
            Expression::Call(Function::Sqrt, arguments) => {
                let r = child(arguments.first()?)?;
                let n = r.numerator().checked_isqrt()?;
                let d = r.denominator().checked_isqrt()?;
                (n * n == r.numerator() && d * d == r.denominator())
                    .then(|| Rational::new(n, d))
                    .flatten()
            }
            Expression::Call(Function::Abs, arguments) => {
                let r = child(arguments.first()?)?;
                if r.numerator() < 0 {
                    r.negate()
                } else {
                    Some(r)
                }
            }
            Expression::Call(Function::Floor | Function::Ceil, _) => {
                Rational::decimal(real(self.constant(expr)?)?)
            }
            _ => None,
        }
    }
}

struct Evaluator<'a, 'b> {
    checker: &'a Checker<'b>,
    remaining: usize,
    depth: usize,
    axes: BTreeMap<PlateId, usize>,
}

impl Evaluator<'_, '_> {
    fn expression(&mut self, expr: &Expr) -> Option<Value> {
        if self.depth >= 256 {
            return None;
        }
        self.remaining = self.remaining.checked_sub(1)?;
        self.depth += 1;
        let value = self.inner(expr);
        self.depth -= 1;
        value
    }

    fn inner(&mut self, expr: &Expr) -> Option<Value> {
        match &expr.kind {
            Expression::Value(value) => Some(*value),
            Expression::PlateIndex(id) => self.checker.plates[id.0]
                .index(*self.axes.get(id)?)
                .map(Value::Count),
            Expression::Reference(reference) => self.reference(reference),
            Expression::Correlation(_) => None,
            Expression::Unary(Unary::Negate, operand) => finite(-real(self.expression(operand)?)?),
            Expression::Unary(Unary::Not, operand) => {
                Some(Value::Bool(!flag(self.expression(operand)?)?))
            }
            Expression::Binary(operator, left, right) => {
                let left = self.expression(left)?;
                match (operator, left) {
                    (Binary::And, Value::Bool(false)) => Some(Value::Bool(false)),
                    (Binary::Or, Value::Bool(true)) => Some(Value::Bool(true)),
                    _ => binary(*operator, left, self.expression(right)?),
                }
            }
            Expression::Call(function, args) => {
                let arguments = args
                    .iter()
                    .map(|argument| self.expression(argument).and_then(real))
                    .collect::<Option<Vec<_>>>()?;
                call(*function, &arguments)
            }
            Expression::Reduce(reduction, plate, body) => self.reduce(*reduction, *plate, body),
            Expression::If(condition, yes, no) => {
                if flag(self.expression(condition)?)? {
                    self.expression(yes)
                } else {
                    self.expression(no)
                }
            }
            Expression::Match(subject, branches) => {
                let Value::Level(level) = self.expression(subject)? else {
                    return None;
                };
                self.expression(
                    &branches
                        .iter()
                        .find(|(candidate, _)| *candidate == level)?
                        .1,
                )
            }
        }
    }

    fn reference(&mut self, reference: &Reference) -> Option<Value> {
        let node = self.checker.nodes[reference.node.0].as_ref()?;
        if node.recurrence.is_some() {
            return None;
        }
        let mut coordinates = Vec::new();
        let mut flat = 0usize;
        for (&axis, index) in node.plates.iter().zip(&reference.indices) {
            let offset = match index {
                Index::Offset(index) => *index,
                Index::Plate(id) => *self.axes.get(id)?,
                Index::Previous(_) => return None,
            };
            flat = flat
                .checked_mul(self.checker.plates[axis.0].extent)?
                .checked_add(offset)?;
            coordinates.push((axis, offset));
        }
        match &node.kind {
            NodeKind::Constant(Constant::Data(values)) => values.get(flat).copied(),
            NodeKind::Computed(expr) | NodeKind::Constant(Constant::Expression(expr)) => {
                let old = std::mem::replace(&mut self.axes, coordinates.into_iter().collect());
                let result = self.expression(expr);
                self.axes = old;
                result
            }
            _ => None,
        }
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "The evaluator's fuel bounds evaluated extents below f64's exact integer limit"
    )]
    fn reduce(&mut self, reduction: Reduction, plate: PlateId, body: &Expr) -> Option<Value> {
        let extent = self.checker.plates[plate.0].extent;
        let mut result = match reduction {
            Reduction::Sum | Reduction::Mean => 0.0,
            Reduction::Prod => 1.0,
            Reduction::Min => f64::INFINITY,
            Reduction::Max => f64::NEG_INFINITY,
        };
        let old = self.axes.remove(&plate);
        let folded = (0..extent).try_for_each(|offset| {
            self.axes.insert(plate, offset);
            let value = real(self.expression(body)?)?;
            result = match reduction {
                Reduction::Sum | Reduction::Mean => result + value,
                Reduction::Prod => result * value,
                Reduction::Min => result.min(value),
                Reduction::Max => result.max(value),
            };
            Some(())
        });
        self.axes.remove(&plate);
        if let Some(offset) = old {
            self.axes.insert(plate, offset);
        }
        folded?;
        if reduction == Reduction::Mean {
            result /= extent as f64;
        }
        finite(result)
    }
}

fn flag(value: Value) -> Option<bool> {
    if let Value::Bool(value) = value {
        Some(value)
    } else {
        None
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Checked count values are exactly representable as f64"
)]
pub(super) fn real(value: Value) -> Option<f64> {
    match value {
        Value::Real(n) => Some(n),
        Value::Count(n) => Some(n as f64),
        _ => None,
    }
}

fn finite(number: f64) -> Option<Value> {
    number.is_finite().then_some(Value::Real(number))
}

#[expect(clippy::float_cmp, reason = "Model equality is exact numeric equality")]
fn binary(operator: Binary, left: Value, right: Value) -> Option<Value> {
    match operator {
        Binary::Equal | Binary::NotEqual => {
            let equal = match (real(left), real(right)) {
                (Some(a), Some(b)) => a == b,
                _ => left == right,
            };
            return Some(Value::Bool(if operator == Binary::Equal {
                equal
            } else {
                !equal
            }));
        }
        Binary::And => return Some(Value::Bool(flag(left)? && flag(right)?)),
        Binary::Or => return Some(Value::Bool(flag(left)? || flag(right)?)),
        _ => {}
    }
    let (a, b) = (real(left)?, real(right)?);
    match operator {
        Binary::Power => finite(a.powf(b)),
        Binary::Multiply => finite(a * b),
        Binary::Divide => finite(a / b),
        Binary::Add => finite(a + b),
        Binary::Subtract => finite(a - b),
        Binary::Less => Some(Value::Bool(a < b)),
        Binary::LessEqual => Some(Value::Bool(a <= b)),
        Binary::Greater => Some(Value::Bool(a > b)),
        Binary::GreaterEqual => Some(Value::Bool(a >= b)),
        _ => None,
    }
}

fn call(function: Function, args: &[f64]) -> Option<Value> {
    let x = *args.first()?;
    finite(match function {
        Function::Exp => x.exp(),
        Function::Log => x.ln(),
        Function::Log1p => x.ln_1p(),
        Function::Expm1 => x.exp_m1(),
        Function::Sqrt => x.sqrt(),
        Function::Abs => x.abs(),
        Function::Floor => x.floor(),
        Function::Ceil => x.ceil(),
        Function::Logit => x.ln() - (-x).ln_1p(),
        Function::InvLogit => {
            if x >= 0.0 {
                1.0 / (1.0 + (-x).exp())
            } else {
                x.exp() / (1.0 + x.exp())
            }
        }
        Function::Min => x.min(*args.get(1)?),
        Function::Max => x.max(*args.get(1)?),
        Function::Clamp => {
            let (low, high) = (*args.get(1)?, *args.get(2)?);
            if low > high {
                return None;
            }
            x.clamp(low, high)
        }
    })
}
