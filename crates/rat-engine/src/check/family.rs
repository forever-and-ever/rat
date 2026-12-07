use std::collections::BTreeMap;

use super::constant::real;
use super::expression::level_set;
use super::{
    Checker, Code, Dimension, Expr, Expression, Function, Name, PlateId, Rational, Scope, Type,
};
use crate::metalog::{Bounds, Metalog};
use crate::syntax::{self, Binary, Span};

#[derive(Clone, Debug, PartialEq)]
pub enum Distribution {
    Parametric {
        family: Family,
        parameters: Vec<Expr>,
    },
    Quantiles(Metalog),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Normal,
    StudentT,
    Cauchy,
    LogNormal,
    Gamma,
    InverseGamma,
    Exponential,
    Weibull,
    Beta,
    Uniform,
    Pert,
    HalfNormal,
    HalfStudentT,
    Dirichlet,
    Lkj,
    MvNormal,
    Bernoulli,
    Binomial,
    BetaBinomial,
    Categorical,
    Poisson,
    NegativeBinomial,
    Geometric,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Support {
    Computed,
    Real,
    Positive,
    NonNegative,
    Interval {
        low: Option<Expr>,
        high: Option<Expr>,
    },
    Bool,
    Count {
        upper: Option<Expr>,
    },
    Categorical,
    Simplex(PlateId),
    Correlation(PlateId),
    Multivariate(PlateId),
}

impl Support {
    pub const fn event_plate(&self) -> Option<PlateId> {
        match self {
            Self::Simplex(axis) | Self::Correlation(axis) | Self::Multivariate(axis) => Some(*axis),
            _ => None,
        }
    }
}

pub(super) struct CheckedFamily {
    pub(super) distribution: Distribution,
    pub(super) value_type: Type,
    pub(super) dimension: Dimension,
    pub(super) support: Support,
}

#[derive(Clone, Copy)]
enum Units {
    None,
    Value,
    Reciprocal,
    Count,
    Corr,
}

#[derive(Clone, Copy)]
enum Domain {
    Any,
    Positive,
    NonNegative,
    Probability,
    OpenProbability,
    Fold,
    Geometric,
}

#[derive(Clone, Copy)]
struct Rule(&'static str, Units, Domain);

use Domain::{
    Any, Fold, Geometric as GeometricProbability, NonNegative, OpenProbability, Positive,
    Probability,
};
use Units::{Corr, Count, None as Unitless, Reciprocal, Value as ValueUnit};

const MEAN: Rule = Rule("mean", ValueUnit, Any);
const SD: Rule = Rule("sd", ValueUnit, Positive);
const SCALE: Rule = Rule("scale", ValueUnit, Positive);
const DOF: Rule = Rule("dof", Unitless, Positive);
const SHAPE: Rule = Rule("shape", Unitless, Positive);
const RATE: Rule = Rule("rate", Reciprocal, Positive);
const MEDIAN: Rule = Rule("median", ValueUnit, Positive);
const LOW: Rule = Rule("low", ValueUnit, Any);
const HIGH: Rule = Rule("high", ValueUnit, Any);
const ALPHA: Rule = Rule("alpha", Unitless, Positive);
const BETA: Rule = Rule("beta", Unitless, Positive);
const N: Rule = Rule("n", Count, NonNegative);
const P: Rule = Rule("p", Unitless, Probability);
const POSITIVE_MEAN: Rule = Rule("mean", ValueUnit, Positive);

#[derive(Clone, Copy, PartialEq, Eq)]
enum Lowering {
    Direct,
    LogFold,
    LogSigma,
    GammaMoments,
    ExponentialMean,
    BetaMoments,
    Pert,
    BaseRate,
}

use Lowering::{
    BaseRate, BetaMoments, Direct, ExponentialMean, GammaMoments, LogFold, LogSigma, Pert,
};

struct Recipe(Family, &'static [Rule], Lowering);

fn recipes(name: &str) -> Option<&'static [Recipe]> {
    use Family::{
        Bernoulli, Beta, BetaBinomial, Binomial, Cauchy, Dirichlet, Exponential, Gamma, HalfNormal,
        HalfStudentT, InverseGamma, Lkj, LogNormal, MvNormal, NegativeBinomial, Normal, Poisson,
        StudentT, Uniform, Weibull,
    };
    Some(match name {
        "Normal" => &[Recipe(Normal, &[MEAN, SD], Direct)],
        "StudentT" => &[Recipe(StudentT, &[DOF, MEAN, SCALE], Direct)],
        "Cauchy" => &[Recipe(
            Cauchy,
            &[Rule("location", ValueUnit, Any), SCALE],
            Direct,
        )],
        "LogNormal" => &[
            Recipe(
                LogNormal,
                &[MEDIAN, Rule("fold95", Unitless, Fold)],
                LogFold,
            ),
            Recipe(
                LogNormal,
                &[MEDIAN, Rule("sigma", Unitless, Positive)],
                LogSigma,
            ),
        ],
        "Gamma" => &[
            Recipe(Gamma, &[SHAPE, RATE], Direct),
            Recipe(Gamma, &[POSITIVE_MEAN, SD], GammaMoments),
        ],
        "InverseGamma" => &[Recipe(InverseGamma, &[SHAPE, SCALE], Direct)],
        "Exponential" => &[
            Recipe(Exponential, &[RATE], Direct),
            Recipe(Exponential, &[POSITIVE_MEAN], ExponentialMean),
        ],
        "Weibull" => &[Recipe(Weibull, &[SHAPE, SCALE], Direct)],
        "Beta" => &[
            Recipe(Beta, &[ALPHA, BETA], Direct),
            Recipe(
                Beta,
                &[
                    Rule("mean", Unitless, OpenProbability),
                    Rule("concentration", Unitless, Positive),
                ],
                BetaMoments,
            ),
        ],
        "Uniform" => &[Recipe(Uniform, &[LOW, HIGH], Direct)],
        "PERT" => &[Recipe(
            Family::Pert,
            &[LOW, Rule("mode", ValueUnit, Any), HIGH],
            Pert,
        )],
        "BaseRate" => &[Recipe(
            Beta,
            &[
                Rule("hits", Count, NonNegative),
                Rule("of", Count, NonNegative),
            ],
            BaseRate,
        )],
        "HalfNormal" => &[Recipe(HalfNormal, &[SD], Direct)],
        "HalfStudentT" => &[Recipe(HalfStudentT, &[DOF, SCALE], Direct)],
        "Dirichlet" => &[Recipe(Dirichlet, &[ALPHA], Direct)],
        "LKJ" => &[Recipe(Lkj, &[Rule("eta", Unitless, Positive)], Direct)],
        "MvNormal" => &[Recipe(
            MvNormal,
            &[MEAN, SD, Rule("corr", Corr, Any)],
            Direct,
        )],
        "Bernoulli" => &[Recipe(Bernoulli, &[P], Direct)],
        "Binomial" => &[Recipe(Binomial, &[N, P], Direct)],
        "BetaBinomial" => &[Recipe(BetaBinomial, &[N, ALPHA, BETA], Direct)],
        "Poisson" => &[Recipe(
            Poisson,
            &[Rule("rate", ValueUnit, NonNegative)],
            Direct,
        )],
        "NegativeBinomial" => &[Recipe(
            NegativeBinomial,
            &[
                Rule("mean", ValueUnit, NonNegative),
                Rule("dispersion", Unitless, Positive),
            ],
            Direct,
        )],
        "Geometric" => &[Recipe(
            Family::Geometric,
            &[Rule("p", Unitless, GeometricProbability)],
            Direct,
        )],
        _ => return None,
    })
}

type Parameters<'a> = BTreeMap<&'a str, &'a syntax::Parameter>;

impl Checker<'_> {
    pub(super) fn family(
        &mut self,
        scope: Scope<'_>,
        ast: &syntax::Distribution,
    ) -> Option<CheckedFamily> {
        let name = ast.family.value.as_str();
        let span = ast.family.span;
        let mut parameters = BTreeMap::new();
        for parameter in &ast.parameters {
            if parameters
                .insert(parameter.name.value.as_str(), parameter)
                .is_some()
            {
                self.error(
                    parameter.name.span,
                    Code::Duplicate,
                    format!("duplicate parameter: {}", parameter.name.value),
                );
            }
        }
        match name {
            "Categorical" => return self.categorical(scope, span, &ast.parameters),
            "Quantiles" => return self.quantiles(scope, span, &parameters),
            _ => {}
        }
        let Some(recipes) = recipes(name) else {
            return self.refuse(span, Code::Family, format!("unknown family: {name}"));
        };
        let Recipe(family, rules, lowering) =
            *recipes.iter().min_by_key(|Recipe(_, rules, _)| {
                let shared = rules
                    .iter()
                    .filter(|rule| parameters.contains_key(rule.0))
                    .count();
                rules.len() + parameters.len() - 2 * shared
            })?;
        for (key, param) in &parameters {
            if !rules.iter().any(|rule| rule.0 == *key) {
                self.error(
                    param.name.span,
                    Code::Parameter,
                    format!("{name} has no {key} parameter in this parameter set"),
                );
            }
        }
        let event = if matches!(family, Family::Dirichlet | Family::Lkj | Family::MvNormal) {
            let Some(&axis) = scope.plates.last() else {
                return self.refuse(span, Code::Shape, "joint family requires an event plate");
            };
            if self.plates[axis.0].extent < 2 {
                self.error(
                    span,
                    Code::Shape,
                    "event plate requires at least two indices",
                );
            }
            Some(axis)
        } else {
            None
        };
        let outer;
        let scope = if family == Family::Lkj {
            outer = &scope.plates[..scope.plates.len() - 1];
            Scope {
                plates: outer,
                ..scope
            }
        } else {
            scope
        };
        let mut dimension = None;
        let mut values = Vec::new();
        for &rule in rules {
            if let Some(parameter) = parameters.get(rule.0) {
                if let Some(value) =
                    self.parameter(scope, event, rule, &parameter.expression, &mut dimension)
                {
                    values.push(value);
                }
            } else {
                self.error(span, Code::Parameter, format!("{name} requires {}", rule.0));
            }
        }
        if rules.len() != values.len() {
            return None;
        }
        let dimension = dimension.unwrap_or_default();
        match family {
            Family::Uniform => self.ordered(&values[0], &values[1], false),
            Family::Pert => {
                self.ordered(&values[0], &values[2], false);
                self.ordered(&values[0], &values[1], true);
                self.ordered(&values[1], &values[2], true);
            }
            _ => {}
        }
        if lowering == BaseRate {
            let hits = self.constant(&values[0]).and_then(real);
            let of = self.constant(&values[1]).and_then(real);
            if !matches!((hits, of), (Some(h), Some(n)) if h >= 0.0 && h <= n) {
                self.error(
                    span,
                    Code::Parameter,
                    "BaseRate requires constant counts with 0 ≤ hits ≤ of",
                );
            }
        }
        let values = self.lower(span, values, lowering)?;
        let (value_type, support) = match family {
            Family::Normal | Family::StudentT | Family::Cauchy => (Type::Real, Support::Real),
            Family::LogNormal
            | Family::Gamma
            | Family::InverseGamma
            | Family::Exponential
            | Family::Weibull => (Type::Real, Support::Positive),
            Family::Beta => (
                Type::Real,
                interval(Expr::real(span, 0.0), Expr::real(span, 1.0)),
            ),
            Family::Uniform => (Type::Real, interval(values[0].clone(), values[1].clone())),
            Family::Pert => (Type::Real, interval(values[2].clone(), values[3].clone())),
            Family::HalfNormal | Family::HalfStudentT => (Type::Real, Support::NonNegative),
            Family::Dirichlet => (Type::Real, Support::Simplex(event?)),
            Family::Lkj => (Type::Correlation(event?), Support::Correlation(event?)),
            Family::MvNormal => (Type::Real, Support::Multivariate(event?)),
            Family::Bernoulli => (Type::Bool, Support::Bool),
            Family::Binomial | Family::BetaBinomial => (
                Type::Count,
                Support::Count {
                    upper: Some(values[0].clone()),
                },
            ),
            Family::Poisson | Family::NegativeBinomial | Family::Geometric => {
                (Type::Count, Support::Count { upper: None })
            }
            Family::Categorical => return None,
        };
        Some(CheckedFamily {
            distribution: Distribution::Parametric {
                family,
                parameters: values,
            },
            value_type,
            dimension,
            support,
        })
    }

    fn parameter(
        &mut self,
        scope: Scope<'_>,
        event: Option<PlateId>,
        Rule(name, unit, domain): Rule,
        expression: &syntax::Expr,
        dimension: &mut Option<Dimension>,
    ) -> Option<Expr> {
        if matches!(unit, Corr) {
            return self.correlation(scope, event?, expression);
        }
        let expr = self.expr(scope, expression)?;
        self.numeric(&expr)?;
        if let Some(value) = self.constant(&expr).and_then(real)
            && !domain.contains(value)
        {
            self.error(
                expr.span,
                Code::Support,
                format!("{name} must be {}", domain.requirement()),
            );
        }
        match unit {
            Units::None => {
                self.dimensionless(&expr)?;
            }
            Count => return self.checked_count(&expr),
            ValueUnit | Reciprocal => {
                let exponent = Rational::integer(if matches!(unit, Reciprocal) { -1 } else { 1 });
                let candidate = expr.dimension.power(exponent).or_else(|| {
                    self.refuse(
                        expr.span,
                        Code::Dimension,
                        "parameter's dimension exceeds the rational representation",
                    )
                })?;
                if let Some(expected) = dimension {
                    if candidate != *expected {
                        self.error(
                            expr.span,
                            Code::Dimension,
                            format!("dimension does not match the other parameters: {name}"),
                        );
                    }
                } else {
                    *dimension = Some(candidate);
                }
            }
            Corr => {}
        }
        Some(expr)
    }

    fn ordered(&mut self, low: &Expr, high: &Expr, allow_equal: bool) {
        if let (Some(low), Some(upper)) = (
            self.constant(low).and_then(real),
            self.constant(high).and_then(real),
        ) && (upper < low || (!allow_equal && upper <= low))
        {
            self.error(
                high.span,
                Code::Support,
                "family bounds or mode are out of order",
            );
        }
    }

    fn lower(&mut self, span: Span, values: Vec<Expr>, lowering: Lowering) -> Option<Vec<Expr>> {
        let constant = |value| Expr::real(span, value);
        let product = |a: Expr, b: Expr| {
            let dimension = a.dimension.product(&b.dimension)?;
            Some(canonical(Binary::Multiply, a, b, dimension))
        };
        let divide = |a: Expr, b: Expr| {
            let dimension = a
                .dimension
                .product(&b.dimension.power(Rational::integer(-1))?)?;
            Some(canonical(Binary::Divide, a, b, dimension))
        };
        let add = |op, a: Expr, b: Expr| {
            let dimension = a.dimension.clone();
            canonical(op, a, b, dimension)
        };
        let log = |expr: Expr| Expr {
            kind: Expression::Call(Function::Log, vec![expr]),
            value_type: Type::Real,
            dimension: Dimension::default(),
            span,
        };
        let result = (|| match lowering {
            Direct => Some(values),
            LogFold | LogSigma => {
                let [median, spread] = values.try_into().ok()?;
                let sigma = if lowering == LogFold {
                    divide(log(spread), constant(1.959_963_984_540_054))?
                } else {
                    spread
                };
                Some(vec![log(median), sigma])
            }
            GammaMoments => {
                let [mean, sd] = values.try_into().ok()?;
                let ratio = divide(mean.clone(), sd.clone())?;
                Some(vec![
                    product(ratio.clone(), ratio)?,
                    divide(mean, product(sd.clone(), sd)?)?,
                ])
            }
            ExponentialMean => {
                let [mean] = values.try_into().ok()?;
                Some(vec![divide(constant(1.0), mean)?])
            }
            BetaMoments => {
                let [mean, concentration] = values.try_into().ok()?;
                Some(vec![
                    product(mean.clone(), concentration.clone())?,
                    product(add(Binary::Subtract, constant(1.0), mean), concentration)?,
                ])
            }
            Pert => {
                let [low, mode, high]: [Expr; 3] = values.try_into().ok()?;
                let width = add(Binary::Subtract, high.clone(), low.clone());
                let parameter = |part| {
                    Some(add(
                        Binary::Add,
                        constant(1.0),
                        product(constant(4.0), divide(part, width.clone())?)?,
                    ))
                };
                Some(vec![
                    parameter(add(Binary::Subtract, mode.clone(), low.clone()))?,
                    parameter(add(Binary::Subtract, high.clone(), mode))?,
                    low,
                    high,
                ])
            }
            BaseRate => {
                let [hits, of]: [Expr; 2] = values.try_into().ok()?;
                Some(vec![
                    add(Binary::Add, hits.clone(), constant(0.5)),
                    add(Binary::Add, add(Binary::Subtract, of, hits), constant(0.5)),
                ])
            }
        })();
        result.or_else(|| {
            self.refuse(
                span,
                Code::Dimension,
                "cannot represent a lowered parameter's dimension",
            )
        })
    }

    fn categorical(
        &mut self,
        scope: Scope<'_>,
        span: Span,
        parameters: &[syntax::Parameter],
    ) -> Option<CheckedFamily> {
        if parameters.len() < 2 {
            return self.refuse(
                span,
                Code::Parameter,
                "Categorical requires at least two levels",
            );
        }
        let mut weights = BTreeMap::new();
        for parameter in parameters {
            let name = parameter.name.value.as_str();
            let Some(Name::Level(level)) = self.names.get(name).copied() else {
                continue;
            };
            if let Some(value) = self.expr(scope, &parameter.expression) {
                if self.numeric(&value).is_none() || self.dimensionless(&value).is_none() {
                    continue;
                }
                if self
                    .constant(&value)
                    .and_then(real)
                    .is_some_and(|w| w < 0.0)
                {
                    self.error(
                        value.span,
                        Code::Support,
                        "categorical weight must be non-negative",
                    );
                }
                weights.insert(level, value);
            }
        }
        if weights.len() != parameters.len() {
            return None;
        }
        let (levels, values): (Vec<_>, Vec<_>) = weights.into_iter().unzip();
        let sum = std::sync::Arc::new(sum_weights(&values)?);
        if self
            .constant(&sum)
            .and_then(real)
            .is_some_and(|sum| sum <= 0.0)
        {
            self.error(
                span,
                Code::Support,
                "categorical weights must have a positive sum",
            );
        }
        let parameters = values
            .into_iter()
            .map(|value| canonical(Binary::Divide, value, sum.clone(), Dimension::default()))
            .collect();
        Some(CheckedFamily {
            distribution: Distribution::Parametric {
                family: Family::Categorical,
                parameters,
            },
            value_type: level_set(levels),
            dimension: Dimension::default(),
            support: Support::Categorical,
        })
    }

    fn quantiles(
        &mut self,
        scope: Scope<'_>,
        span: Span,
        parameters: &Parameters<'_>,
    ) -> Option<CheckedFamily> {
        let mut low = None;
        let mut high = None;
        let mut points = Vec::new();
        let mut dimension = None;
        let mut valid = true;
        for (&key, parameter) in parameters {
            let recognized = matches!(key, "low" | "high") || probability(key).is_some();
            if !recognized {
                valid = false;
                self.error(
                    parameter.name.span,
                    Code::Parameter,
                    format!("unknown Quantiles parameter: {key}"),
                );
                continue;
            }
            let Some(value) = self.expr(scope, &parameter.expression) else {
                valid = false;
                continue;
            };
            if self.numeric(&value).is_none() {
                valid = false;
                continue;
            }
            if let Some(dim) = &dimension {
                valid &= self.same_dimension(&value, dim).is_some();
            } else {
                dimension = Some(value.dimension.clone());
            }
            let Some(x) = self.constant(&value).and_then(real) else {
                valid = false;
                self.error(
                    value.span,
                    Code::Quantiles,
                    "quantile and bound expressions must be finite constants",
                );
                continue;
            };
            match key {
                "low" => low = Some((x, value)),
                "high" => high = Some((x, value)),
                _ => {
                    if let Some(p) = probability(key) {
                        points.push((p, x));
                    }
                }
            }
        }
        if !valid {
            return None;
        }
        points.sort_by(|(a, _), (b, _)| a.total_cmp(b));
        let bounds = match (&low, &high) {
            (Some((low, _)), Some((high, _))) => Bounds::Both {
                low: *low,
                high: *high,
            },
            (Some((low, _)), None) => Bounds::Lower(*low),
            (None, Some((high, _))) => Bounds::Upper(*high),
            (None, None) => Bounds::Unbounded,
        };
        let support = if low.is_some() || high.is_some() {
            Support::Interval {
                low: low.map(|(_, expr)| expr),
                high: high.map(|(_, expr)| expr),
            }
        } else {
            Support::Real
        };
        match Metalog::fit(&points, bounds) {
            Ok(fit) => Some(CheckedFamily {
                distribution: Distribution::Quantiles(fit),
                value_type: Type::Real,
                dimension: dimension.unwrap_or_default(),
                support,
            }),
            Err(error) => self.refuse(span, Code::Quantiles, error.to_string()),
        }
    }
}

impl Domain {
    fn contains(self, x: f64) -> bool {
        match self {
            Self::Any => true,
            Self::Positive => x > 0.0,
            Self::NonNegative => x >= 0.0,
            Self::Probability => (0.0..=1.0).contains(&x),
            Self::OpenProbability => 0.0 < x && x < 1.0,
            Self::Fold => x > 1.0,
            Self::Geometric => 0.0 < x && x <= 1.0,
        }
    }

    const fn requirement(self) -> &'static str {
        match self {
            Self::Any => "finite",
            Self::Positive => "positive",
            Self::NonNegative => "non-negative",
            Self::Probability => "in [0, 1]",
            Self::OpenProbability => "in (0, 1)",
            Self::Fold => "greater than 1",
            Self::Geometric => "in (0, 1]",
        }
    }
}

fn probability(key: &str) -> Option<f64> {
    Some(match key {
        "p1" => 0.01,
        "p5" => 0.05,
        "p10" => 0.10,
        "p25" => 0.25,
        "p50" => 0.50,
        "p75" => 0.75,
        "p90" => 0.90,
        "p95" => 0.95,
        "p99" => 0.99,
        _ => return None,
    })
}

fn sum_weights(values: &[Expr]) -> Option<Expr> {
    match values {
        [] => None,
        [weight] => Some(weight.clone()),
        _ => {
            let (low, high) = values.split_at(values.len() / 2);
            Some(canonical(
                Binary::Add,
                sum_weights(low)?,
                sum_weights(high)?,
                Dimension::default(),
            ))
        }
    }
}

fn canonical(
    operator: Binary,
    left: Expr,
    right: impl Into<std::sync::Arc<Expr>>,
    dimension: Dimension,
) -> Expr {
    let span = left.span;
    Expr {
        kind: Expression::Binary(operator, left.into(), right.into()),
        value_type: Type::Real,
        dimension,
        span,
    }
}

const fn interval(low: Expr, high: Expr) -> Support {
    Support::Interval {
        low: Some(low),
        high: Some(high),
    }
}
