//! Diagnostics and sensitivity estimates over aligned draws.

mod diagnostics;
mod ensemble;
mod importance;
mod query;
mod sensitivity;
mod support;

use std::cmp::Ordering;
use std::fmt::{self, Display, Formatter};

pub use diagnostics::{
    ChainDiagnostic, NutsDiagnostic, diagnose, mcse_quantile, nuts_diagnostics, relative_efficiency,
};
pub use ensemble::{
    Driver, DriverReadout, NoEstimate, QueryError, QueryReadout, QueryValue, Readout, RerunReason,
    Reweight,
};

pub use importance::{ImportanceWeights, ParetoTail, psis};
pub use sensitivity::{
    DriverInput, PowerScaling, ScaleSensitivity, VarianceShare, power_scaling, variance_share,
};

pub(crate) use support::support_contains;

const MAX_R_HAT: f64 = 1.01;
const MIN_ESS: f64 = 400.0;
const MIN_E_BFMI: f64 = 0.3;
const MAX_PARETO_K: f64 = 0.7;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SuspectReason {
    RHat(f64),
    RHatUnavailable,
    BulkEss(f64),
    TailEss(f64),
    Divergences { chain: usize, count: usize },
    EnergyBfmi { chain: usize, value: f64 },
    EnergyBfmiUnavailable { chain: usize },
    ParetoK(f64),
    ParetoKUnavailable,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadoutError {
    EmptyDraws,
    NonfiniteDraw { index: usize },
    InvalidChainEnds,
    UnequalChains,
    ShortChain { minimum: usize },
    LengthMismatch,
    InvalidProbability,
    InvalidBooleanDraw { index: usize },
    MissingLogParts,
    InvalidRelativeEfficiency,
    NoFiniteImportanceRatio,
    InvalidImportanceRatio { index: usize },
}

impl Display for ReadoutError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        match *self {
            Self::EmptyDraws => formatter.write_str("no draws"),
            Self::NonfiniteDraw { index } => write!(formatter, "nonfinite draw at offset {index}"),
            Self::InvalidChainEnds => formatter.write_str("invalid exclusive chain ends"),
            Self::UnequalChains => formatter.write_str("chains have unequal lengths"),
            Self::ShortChain { minimum } => {
                write!(formatter, "need at least {minimum} draws per chain")
            }
            Self::LengthMismatch => formatter.write_str("draw columns have different lengths"),
            Self::InvalidProbability => formatter.write_str("probability must lie in (0, 1)"),
            Self::InvalidBooleanDraw { index } => {
                write!(formatter, "expected a Bool draw at offset {index}")
            }
            Self::MissingLogParts => {
                formatter.write_str("posterior draws have no log prior or likelihood")
            }
            Self::InvalidRelativeEfficiency => {
                formatter.write_str("relative efficiency must be finite and positive")
            }
            Self::NoFiniteImportanceRatio => formatter.write_str("no finite log importance ratio"),
            Self::InvalidImportanceRatio { index } => {
                write!(formatter, "invalid log importance ratio at offset {index}")
            }
        }
    }
}

impl std::error::Error for ReadoutError {}

#[derive(Clone, Copy, Debug)]
enum Mass<'a> {
    Uniform,
    Importance(&'a [f64]),
}

impl Mass<'_> {
    fn at(self, i: usize) -> f64 {
        match self {
            Self::Uniform => 1.0,
            Self::Importance(weights) => weights[i],
        }
    }
}

fn validate(draws: &[f64]) -> Result<(), ReadoutError> {
    if draws.is_empty() {
        Err(ReadoutError::EmptyDraws)
    } else if let Some(index) = draws.iter().position(|value| !value.is_finite()) {
        Err(ReadoutError::NonfiniteDraw { index })
    } else {
        Ok(())
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "slice lengths fit in the exact integer range of f64 on this machine"
)]
fn count(n: usize) -> f64 {
    n as f64
}

fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / count(xs.len())
}

fn sum_squares(xs: &[f64], mean: f64) -> f64 {
    xs.iter().map(|x| (x - mean).powi(2)).sum()
}

fn magnitude(xs: &[f64]) -> f64 {
    xs.iter().map(|x| x.abs()).fold(0.0, f64::max)
}

fn same_draw(x: f64, y: f64) -> bool {
    x.partial_cmp(&y) == Some(Ordering::Equal)
}

fn sorted_indices(xs: &[f64]) -> Vec<usize> {
    let mut order: Vec<_> = (0..xs.len()).collect();
    order.sort_unstable_by(|&a, &b| xs[a].total_cmp(&xs[b]));
    order
}

#[cfg(test)]
#[path = "../tests/readout/ensemble.rs"]
mod ensemble_test;

#[cfg(test)]
#[path = "../tests/readout/reference.rs"]
mod reference_test;
