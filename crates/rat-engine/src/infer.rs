//! Inference over transformed coordinates, independent of the compiler.

mod nuts;
mod pathfinder;
mod smc;

use std::{
    error::Error,
    f64::consts::TAU,
    fmt::{self, Display, Formatter},
};

use nuts_rs::rand::{
    Rng, RngExt,
    distr::{Distribution, Open01},
};

pub use nuts::{ChainDraw, ChainRun, NutsRun, NutsSettings, NutsTuning, nuts};
pub use smc::{LogParts, Particle, Position, SmcRun, TemperedTarget, smc};

/// Evaluation state local to one sampler worker.
pub trait LogDensity {
    fn dimension(&self) -> usize;

    /// Writes the gradient when supplied. A nonfinite result is outside the
    /// usable support; implementations may leave the gradient unspecified there.
    fn evaluate(&mut self, position: &[f64], gradient: Option<&mut [f64]>) -> f64;
}

#[derive(Debug)]
pub enum InferenceError {
    InvalidSchedule,
    InvalidInitialPositions,
    NoInitialPoints,
    ImpossibleLikelihood,
    TemperingStalled,
    SingularCovariance,
    Sampler(Box<dyn Error + Send + Sync>),
    WorkerPanicked,
}

impl Display for InferenceError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSchedule => f.write_str("invalid sampler schedule"),
            Self::InvalidInitialPositions => f.write_str("incompatible initial positions"),
            Self::NoInitialPoints => f.write_str("Pathfinder found no usable initial points"),
            Self::ImpossibleLikelihood => {
                f.write_str("no prior particle has a possible likelihood")
            }
            Self::TemperingStalled => {
                f.write_str("tempering cannot advance without losing its particles")
            }
            Self::SingularCovariance => f.write_str("particle covariance cannot be regularized"),
            Self::Sampler(error) => write!(f, "NUTS: {error}"),
            Self::WorkerPanicked => f.write_str("sampler worker panicked"),
        }
    }
}

impl Error for InferenceError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Sampler(error) => Some(error.as_ref()),
            _ => None,
        }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn axpy(target: &mut [f64], scale: f64, vector: &[f64]) {
    for (x, y) in target.iter_mut().zip(vector) {
        *x += scale * y;
    }
}

fn finite(vector: &[f64]) -> bool {
    vector.iter().all(|x| x.is_finite())
}

fn normal(rng: &mut impl Rng) -> f64 {
    let u: f64 = Open01.sample(rng);
    (-2.0 * u.ln()).sqrt() * (TAU * rng.random::<f64>()).cos()
}

#[expect(
    clippy::cast_precision_loss,
    reason = "resident arrays cannot contain 2^53 samples"
)]
fn count(n: usize) -> f64 {
    n as f64
}

fn systematic(weights: &[f64], size: usize, rng: &mut impl Rng) -> Vec<usize> {
    let total = weights.iter().sum::<f64>();
    let step = total / count(size);
    let offset = rng.random::<f64>() * step;
    let mut index = 0;
    let mut cumulative = weights[0];
    let last_positive = weights.iter().rposition(|&w| w > 0.0).unwrap_or(0);
    (0..size)
        .map(|i| {
            let threshold = offset + count(i) * step;
            while threshold >= cumulative && index < last_positive {
                index += 1;
                cumulative += weights[index];
            }
            index
        })
        .collect()
}
