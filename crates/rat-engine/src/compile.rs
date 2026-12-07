//! Lowers checked models and readout expressions to named-axis programs.

mod assembly;
mod enumeration;
mod expression;
mod kernels;
#[cfg(test)]
mod reference_test;
mod run;

use std::{
    error::Error as StdError,
    fmt::{self, Display, Formatter},
};

use crate::{
    check::{self, NodeId},
    infer::{InferenceError, NutsTuning},
    program::Fault,
    readout::{ReadoutError, SuspectReason},
    syntax::{self, At, Model, Operation},
};

pub use run::{
    GradientProgram, evaluate_query, gradient_program, infer, log_prior_ratio, plan_route,
};

pub const CACHE_EPOCH: u32 = 2;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Route {
    Forward,
    Nuts,
    Smc,
}

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub seed: u64,
    pub forward_draws: usize,
    pub chains: usize,
    pub tune: u64,
    pub draws: u64,
    pub particles: usize,
    pub evidence: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            seed: 0,
            forward_draws: 16_384,
            chains: 4,
            tune: 1000,
            draws: 1000,
            particles: 4096,
            evidence: false,
        }
    }
}

/// Element-major columns in source plate order, with a contiguous draw slice
/// for each element. An LKJ event stores its packed row-major lower triangle.
#[derive(Clone, Debug)]
pub struct Ensemble {
    pub columns: Vec<Box<[f64]>>,
    pub draws: usize,
    pub chain_ends: Vec<usize>,
    pub chain_tuning: Vec<NutsTuning>,
    pub seed: u64,
    pub route: Route,
    pub log_prior: Option<Box<[f64]>>,
    pub log_likelihood: Option<Box<[f64]>>,
    pub log_evidence: Option<f64>,
    pub suspect: Vec<SuspectReason>,
}

#[derive(Debug)]
pub enum Error {
    Check(syntax::Diagnostics),
    Program(Fault),
    Sampler(InferenceError),
    Readout(ReadoutError),
    InvalidGraph(&'static str),
    InvalidEnsemble,
    IntractableEnumeration,
    NonfiniteColumn {
        node: NodeId,
        element: usize,
        draw: usize,
    },
    ReweightNotDominated,
}

impl Display for Error {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Check(diagnostics) => {
                write!(f, "Gambit refused with {} diagnostics", diagnostics.len())
            }
            Self::Program(error) => error.fmt(f),
            Self::Sampler(error) => error.fmt(f),
            Self::Readout(error) => error.fmt(f),
            Self::InvalidGraph(message) => f.write_str(message),
            Self::InvalidEnsemble => f.write_str("Ensemble columns do not match the graph"),
            Self::IntractableEnumeration => {
                f.write_str("discrete factors couple distinct plate elements")
            }
            Self::NonfiniteColumn {
                node,
                element,
                draw,
            } => {
                write!(
                    f,
                    "node {} has a nonfinite value in element {element}, draw {draw}",
                    node.0
                )
            }
            Self::ReweightNotDominated => {
                f.write_str("the modified root prior is not dominated by its base prior")
            }
        }
    }
}

impl StdError for Error {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        match self {
            Self::Program(error) => Some(error),
            Self::Sampler(error) => Some(error),
            Self::Readout(error) => Some(error),
            _ => None,
        }
    }
}

impl From<Fault> for Error {
    fn from(error: Fault) -> Self {
        Self::Program(error)
    }
}

impl From<InferenceError> for Error {
    fn from(error: InferenceError) -> Self {
        Self::Sampler(error)
    }
}

impl From<ReadoutError> for Error {
    fn from(error: ReadoutError) -> Self {
        Self::Readout(error)
    }
}

/// Applies and checks an optional overlay before inferring its model.
///
/// # Errors
/// Refuses an invalid overlay or a model that cannot be sampled.
pub fn infer_with_gambit(
    model: &Model,
    attachments: &check::Attachments,
    operations: &[At<Operation>],
    settings: Settings,
) -> Result<Ensemble, Error> {
    let modified = syntax::apply(model, operations).map_err(Error::Check)?;
    let graph = check::check(&modified, attachments).map_err(Error::Check)?;
    infer(&graph, settings)
}

#[expect(
    clippy::cast_precision_loss,
    reason = "realizable dimensions fit in exact f64 integer lanes"
)]
fn count(n: usize) -> f64 {
    n as f64
}

#[expect(
    clippy::cast_precision_loss,
    reason = "the engine stores checked count values in f64 lanes"
)]
fn integer(n: i64) -> f64 {
    n as f64
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the count domain is checked before conversion"
)]
fn unsigned(x: f64) -> Option<u64> {
    ((0.0..9_007_199_254_740_992.0).contains(&x) && x.fract() == 0.0).then_some(x as u64)
}
