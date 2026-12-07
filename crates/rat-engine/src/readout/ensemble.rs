use std::collections::BTreeMap;
use std::fmt::{self, Display, Formatter};

use crate::check::{self, Dimension, Graph, NodeId, NodeKind, Type};
use crate::compile::{self, Ensemble, Route};
use crate::syntax::{self, Diagnostics};

use super::importance::psis_for_chains;
use super::query::{ActiveDraws, estimate};
use super::sensitivity::{PowerBase, weighted_power_scaling, weighted_share};
use super::{
    DriverInput, ImportanceWeights, Mass, ParetoTail, PowerScaling, ReadoutError, SuspectReason,
    VarianceShare, count, validate,
};

#[derive(Debug)]
pub struct Readout<'a> {
    graph: &'a Graph,
    ensemble: &'a Ensemble,
    reweighting: Option<Reweighting>,
}

#[derive(Debug)]
struct Reweighting {
    weights: ImportanceWeights,
    log_ratios: Box<[f64]>,
}

#[derive(Debug)]
pub enum Reweight<'a> {
    Accepted(Readout<'a>),
    Rerun(RerunReason),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RerunReason {
    Forward,
    IneligibleChange,
    Support,
    NoOverlap,
    NoVariation,
    Pareto(ParetoTail),
}

#[derive(Debug)]
pub enum QueryError {
    Check(Diagnostics),
    Compile(compile::Error),
    Draw(ReadoutError),
}

impl Display for QueryError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Check(issues) => {
                let mut separator = "";
                for issue in issues {
                    write!(f, "{separator}{issue}")?;
                    separator = "; ";
                }
                Ok(())
            }
            Self::Compile(error) => Display::fmt(error, f),
            Self::Draw(error) => Display::fmt(error, f),
        }
    }
}

impl std::error::Error for QueryError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Check(_) => None,
            Self::Compile(error) => Some(error),
            Self::Draw(error) => Some(error),
        }
    }
}

impl From<compile::Error> for QueryError {
    fn from(error: compile::Error) -> Self {
        Self::Compile(error)
    }
}

impl From<ReadoutError> for QueryError {
    fn from(error: ReadoutError) -> Self {
        Self::Draw(error)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct QueryReadout {
    pub route: Route,
    pub suspect: Vec<SuspectReason>,
    pub draws_remaining: usize,
    pub dimension: Dimension,
    pub value: QueryValue,
}

#[derive(Clone, Debug, PartialEq)]
pub enum QueryValue {
    Summary {
        mean: f64,
        sd: f64,
        quantiles: [f64; 5],
    },
    Probability(f64),
    Expectation(f64),
    StandardDeviation(f64),
    Quantiles(Vec<f64>),
    Correlation(f64),
    NoEstimate(NoEstimate),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoEstimate {
    NoDraws,
    NoWeight,
    ConstantOperand,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DriverReadout {
    pub route: Route,
    pub suspect: Vec<SuspectReason>,
    pub drivers: Vec<Driver>,
    pub power: Option<PowerScaling>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Driver {
    pub node: NodeId,
    pub share: VarianceShare,
}

impl<'a> Readout<'a> {
    pub fn new(graph: &'a Graph, ensemble: &'a Ensemble) -> Self {
        Self {
            graph,
            ensemble,
            reweighting: None,
        }
    }

    /// Checks structural eligibility for prior reweighting. The sampling route,
    /// support containment, overlap and Pareto fit are checked separately.
    pub fn can_reweight(base: &Graph, candidate: &Graph) -> bool {
        eligible(base, candidate)
    }

    /// Tries posterior reuse for a change confined to conditioned root priors.
    ///
    /// # Errors
    /// Returns an error for a malformed Ensemble or an evaluation failure not
    /// resolved by drawing a new Ensemble.
    pub fn reweight(
        base: &'a Graph,
        ensemble: &'a Ensemble,
        candidate: &'a Graph,
    ) -> Result<Reweight<'a>, QueryError> {
        if ensemble.route == Route::Forward {
            return Ok(Reweight::Rerun(RerunReason::Forward));
        }
        if !Self::can_reweight(base, candidate) {
            return Ok(Reweight::Rerun(RerunReason::IneligibleChange));
        }
        let log_ratios = match compile::log_prior_ratio(base, candidate, ensemble) {
            Ok(ratios) => ratios,
            Err(compile::Error::ReweightNotDominated) => {
                return Ok(Reweight::Rerun(RerunReason::Support));
            }
            Err(error) => return Err(error.into()),
        };
        if log_ratios.len() != ensemble.draws {
            return Err(ReadoutError::LengthMismatch.into());
        }
        let weights = match psis_for_chains(&log_ratios, &ensemble.chain_ends) {
            Ok(weights) => weights,
            Err(ReadoutError::NoFiniteImportanceRatio) => {
                return Ok(Reweight::Rerun(RerunReason::NoOverlap));
            }
            Err(error) => return Err(error.into()),
        };
        let tail = weights.tail();
        if tail == ParetoTail::Uniform
            && base
                .nodes
                .iter()
                .zip(&candidate.nodes)
                .any(|(old, new)| old.kind != new.kind)
        {
            // Identical sampled ratios do not prove constancy on unexplored support.
            return Ok(Reweight::Rerun(RerunReason::NoVariation));
        }
        if tail.suspect_reason().is_some() {
            return Ok(Reweight::Rerun(RerunReason::Pareto(tail)));
        }
        Ok(Reweight::Accepted(Self {
            graph: candidate,
            ensemble,
            reweighting: Some(Reweighting {
                weights,
                log_ratios,
            }),
        }))
    }

    pub fn weights(&self) -> Option<&ImportanceWeights> {
        self.reweighting.as_ref().map(|r| &r.weights)
    }

    fn mass(&self) -> Mass<'_> {
        self.weights()
            .map_or(Mass::Uniform, |weights| Mass::Importance(weights.weights()))
    }

    fn eval(&self, expr: &check::Expr) -> Result<Box<[f64]>, QueryError> {
        let values = compile::evaluate_query(self.graph, self.ensemble, expr)?;
        if values.len() != self.ensemble.draws {
            return Err(ReadoutError::LengthMismatch.into());
        }
        Ok(values)
    }

    /// Checks a query, evaluates it on the draw axis, and reports the surviving count.
    ///
    /// # Errors
    /// Returns an error for an invalid query, a malformed Ensemble or an invalid
    /// active draw.
    pub fn query(&self, syntax: &syntax::Query) -> Result<QueryReadout, QueryError> {
        let query = check::check_query(self.graph, syntax).map_err(QueryError::Check)?;
        let condition = query
            .condition
            .as_ref()
            .map(|expr| self.eval(expr))
            .transpose()?;
        let draws = ActiveDraws::new(self.ensemble.draws, condition.as_deref(), self.mass())?;
        let value = if let Some(reasons) = draws.no_estimate() {
            QueryValue::NoEstimate(reasons)
        } else {
            estimate(&query.statistic, &draws, |expr| self.eval(expr))?
        };
        Ok(QueryReadout {
            route: self.ensemble.route,
            suspect: self.ensemble.suspect.clone(),
            draws_remaining: draws.remaining(),
            dimension: query.statistic.dimension(),
            value,
        })
    }

    /// Reports driver estimates for a numeric target expression.
    ///
    /// # Errors
    /// Returns an error for an invalid target, a malformed Ensemble or an
    /// invalid active draw.
    pub fn drivers(&self, target: &syntax::Expr) -> Result<DriverReadout, QueryError> {
        let expr = check::check_read_expression(self.graph, target).map_err(QueryError::Check)?;
        let target = self.eval(&expr)?;
        let mut drivers = Vec::new();
        for (i, node) in self.graph.nodes.iter().enumerate() {
            if !matches!(node.kind, NodeKind::Random { .. }) {
                continue;
            }
            let column = self
                .ensemble
                .columns
                .get(i)
                .ok_or(ReadoutError::LengthMismatch)?;
            let share = driver_share(&node.value_type, column, &target, self.mass())?;
            drivers.push(Driver {
                node: NodeId(i),
                share,
            });
        }
        Ok(DriverReadout {
            route: self.ensemble.route,
            suspect: self.ensemble.suspect.clone(),
            drivers,
            power: self.power(&target)?,
        })
    }

    fn power(&self, target: &[f64]) -> Result<Option<PowerScaling>, QueryError> {
        if self.ensemble.route == Route::Forward {
            return Ok(None);
        }
        let prior = self
            .ensemble
            .log_prior
            .as_deref()
            .ok_or(ReadoutError::MissingLogParts)?;
        let likelihood = self
            .ensemble
            .log_likelihood
            .as_deref()
            .ok_or(ReadoutError::MissingLogParts)?;
        let updated;
        let (prior, base) = if let Some(reweighting) = &self.reweighting {
            if prior.len() != reweighting.log_ratios.len() {
                return Err(ReadoutError::LengthMismatch.into());
            }
            updated = prior
                .iter()
                .zip(&reweighting.log_ratios)
                .map(|(p, ratio)| p + ratio)
                .collect::<Vec<_>>();
            (
                updated.as_slice(),
                Some(PowerBase {
                    weights: reweighting.weights.weights(),
                    log_ratios: &reweighting.log_ratios,
                }),
            )
        } else {
            (prior, None)
        };
        Ok(Some(weighted_power_scaling(
            target,
            prior,
            likelihood,
            &self.ensemble.chain_ends,
            base,
        )?))
    }
}

fn eligible(base: &Graph, candidate: &Graph) -> bool {
    base.nodes.len() == candidate.nodes.len()
        && base.plates == candidate.plates
        && base.units == candidate.units
        && base.levels == candidate.levels
        && base.order == candidate.order
        && base.targets == candidate.targets
        && base.conditioned == candidate.conditioned
        && base.free == candidate.free
        && base.nodes.iter().zip(&candidate.nodes).enumerate().all(|(i, (a, b))| {
            a.name == b.name
                && a.plates == b.plates
                && a.value_type == b.value_type
                && a.dimension == b.dimension
                && a.dependencies == b.dependencies
                && a.recurrence == b.recurrence
                && (a.kind == b.kind
                    || (base.conditioned.contains(&NodeId(i))
                        && a.dependencies.is_empty()
                        && a.recurrence.is_none()
                        && matches!((&a.kind, &b.kind), (
                            NodeKind::Random { centred: ac, .. }, NodeKind::Random { centred: bc, .. }
                        ) if ac == bc)))
        })
}

fn driver_share(
    value_type: &Type,
    column: &[f64],
    target: &[f64],
    mass: Mass<'_>,
) -> Result<VarianceShare, ReadoutError> {
    validate(column)?;
    let draws = target.len();
    if draws == 0 {
        return Err(ReadoutError::EmptyDraws);
    }
    if !column.len().is_multiple_of(draws) {
        return Err(ReadoutError::LengthMismatch);
    }
    let grouped = matches!(value_type, Type::Bool | Type::Level(_));
    if column.len() == draws {
        let input = if grouped {
            DriverInput::Grouped(column)
        } else {
            DriverInput::Ordered(column)
        };
        return weighted_share(input, target, mass);
    }
    let elements = column.len() / draws;
    let aggregate = if matches!(value_type, Type::Level(_)) {
        let mut groups = BTreeMap::new();
        (0..draws)
            .map(|i| {
                let mut histogram = BTreeMap::new();
                for column in column.chunks_exact(draws) {
                    *histogram.entry(column[i].to_bits()).or_insert(0_usize) += 1;
                }
                let next = groups.len();
                count(*groups.entry(histogram).or_insert(next))
            })
            .collect::<Vec<_>>()
    } else {
        let mut aggregate = vec![0.0; draws];
        for column in column.chunks_exact(draws) {
            for (sum, &x) in aggregate.iter_mut().zip(column) {
                *sum += x / count(elements);
            }
        }
        aggregate
    };
    let input = if grouped {
        DriverInput::Grouped(&aggregate)
    } else {
        DriverInput::Ordered(&aggregate)
    };
    weighted_share(input, target, mass)
}
