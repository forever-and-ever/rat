//! Adaptive likelihood tempering with resample-move transitions.

use nuts_rs::rand::{
    Rng, RngExt, SeedableRng,
    distr::{Distribution, Open01},
    rngs::StdRng,
};

use super::{InferenceError, count, dot, finite, normal, systematic};

const ESS_FRACTION: f64 = 0.8;
const SWEEPS: usize = 3;
const MAX_STAGES: usize = 4096;

#[derive(Clone, Debug)]
pub struct Position {
    pub continuous: Box<[f64]>,
    pub discrete: Box<[u64]>,
}

#[derive(Clone, Copy, Debug)]
pub struct LogParts {
    pub prior: f64,
    pub likelihood: f64,
}

/// The prior density includes the transform Jacobian in these coordinates.
pub trait TemperedTarget {
    fn evaluate(&mut self, position: &Position) -> LogParts;
}

#[derive(Clone, Debug)]
pub struct Particle {
    pub position: Position,
    pub log: LogParts,
}

#[derive(Debug)]
pub struct SmcRun {
    pub particles: Vec<Particle>,
    pub log_evidence: f64,
}

/// Begins with independent draws from the normalized prior. The result is
/// equally weighted, including at the last stage.
///
/// # Errors
/// Rejects malformed prior draws, an impossible likelihood, a numerically
/// unusable covariance, or a tempering schedule that cannot reach one.
pub fn smc(
    mut target: impl TemperedTarget,
    prior: Vec<Position>,
    seed: u64,
) -> Result<SmcRun, InferenceError> {
    let size = prior.len();
    let first = prior.first().ok_or(InferenceError::InvalidSchedule)?;
    let dimension = first.continuous.len();
    let counts = first.discrete.len();
    let mut particles: Vec<_> = prior
        .into_iter()
        .map(|position| {
            if position.continuous.len() != dimension
                || position.discrete.len() != counts
                || !finite(&position.continuous)
            {
                return Err(InferenceError::InvalidInitialPositions);
            }
            let log = target.evaluate(&position);
            if !log.prior.is_finite()
                || !(log.likelihood.is_finite() || log.likelihood == f64::NEG_INFINITY)
            {
                return Err(InferenceError::InvalidInitialPositions);
            }
            Ok(Particle { position, log })
        })
        .collect::<Result<_, _>>()?;
    let mut rng = StdRng::seed_from_u64(seed);
    let mut log_evidence = 0.0;

    // A zero likelihood drops out of the support at 0+, independently of
    // the temperature increment. Account for its prior mass before bisection.
    let supported = particles
        .iter()
        .filter(|p| p.log.likelihood.is_finite())
        .count();
    if supported == 0 {
        return Err(InferenceError::ImpossibleLikelihood);
    }
    if supported < size {
        log_evidence += (count(supported) / count(size)).ln();
        let weights = particles
            .iter()
            .map(|p| f64::from(p.log.likelihood.is_finite()))
            .collect::<Vec<_>>();
        particles = resample(&particles, &weights, &mut rng);
    }

    let mut beta = 0.0;
    let mut weights = vec![0.0; size];
    let mut proposal = first_shape(dimension, counts);
    let mut noise = vec![0.0; dimension];
    for _ in 0..MAX_STAGES {
        let max = particles
            .iter()
            .map(|p| p.log.likelihood)
            .fold(f64::NEG_INFINITY, f64::max);
        let next = temperature(&particles, max, beta)?;
        let scale = next - beta;
        for (weight, p) in weights.iter_mut().zip(&particles) {
            *weight = incremental_weight(p.log.likelihood, max, scale);
        }
        log_evidence += scale * max + (weights.iter().sum::<f64>() / count(size)).ln();
        let factor = covariance_factor(&particles, &weights, dimension)?;
        particles = resample(&particles, &weights, &mut rng);

        for particle in &mut particles {
            rejuvenate(
                particle,
                &mut proposal,
                &mut noise,
                &factor,
                next,
                &mut target,
                &mut rng,
            );
        }
        beta = next;
        if beta >= 1.0 {
            return Ok(SmcRun {
                particles,
                log_evidence,
            });
        }
    }
    Err(InferenceError::TemperingStalled)
}

fn first_shape(continuous: usize, discrete: usize) -> Position {
    Position {
        continuous: vec![0.0; continuous].into(),
        discrete: vec![0; discrete].into(),
    }
}

fn resample(particles: &[Particle], weights: &[f64], rng: &mut impl Rng) -> Vec<Particle> {
    systematic(weights, particles.len(), rng)
        .into_iter()
        .map(|index| particles[index].clone())
        .collect()
}

fn temperature(particles: &[Particle], max: f64, beta: f64) -> Result<f64, InferenceError> {
    let threshold = ESS_FRACTION * count(particles.len());
    let meets = |next: f64| {
        let (mut sum, mut squares) = (0.0, 0.0);
        for p in particles {
            let weight = incremental_weight(p.log.likelihood, max, next - beta);
            sum += weight;
            squares += weight * weight;
        }
        sum * sum >= threshold * squares
    };
    if meets(1.0) {
        return Ok(1.0);
    }
    let (mut lower, mut upper) = (beta, 1.0);
    loop {
        let mid = lower.midpoint(upper);
        if mid <= lower || mid >= upper {
            return if lower > beta {
                Ok(lower)
            } else {
                Err(InferenceError::TemperingStalled)
            };
        }
        if meets(mid) {
            lower = mid;
        } else {
            upper = mid;
        }
    }
}

fn incremental_weight(log_likelihood: f64, max: f64, delta: f64) -> f64 {
    let shift = log_likelihood - max;
    // Scale before subtracting only if the centered log likelihood overflows.
    if shift.is_finite() {
        (delta * shift).exp()
    } else {
        (delta * log_likelihood - delta * max).exp()
    }
}

fn covariance_factor(
    particles: &[Particle],
    weights: &[f64],
    dimension: usize,
) -> Result<Vec<f64>, InferenceError> {
    let len = dimension
        .checked_mul(dimension)
        .ok_or(InferenceError::SingularCovariance)?;
    let mut factor = vec![0.0; len];
    if dimension == 0 {
        return Ok(factor);
    }
    let total = weights.iter().sum::<f64>();
    let mut mean = vec![0.0; dimension];
    for (particle, &w) in particles.iter().zip(weights) {
        let w = w / total;
        for (m, x) in mean.iter_mut().zip(&particle.position.continuous) {
            *m += w * x;
        }
    }
    let mut delta = vec![0.0; dimension];
    for (particle, &w) in particles.iter().zip(weights) {
        let w = w / total;
        for ((d, x), m) in delta
            .iter_mut()
            .zip(&particle.position.continuous)
            .zip(&mean)
        {
            *d = x - m;
        }
        for (i, &x) in delta.iter().enumerate() {
            for (j, &y) in delta[..=i].iter().enumerate() {
                factor[i * dimension + j] += w * x * y;
            }
        }
    }
    for i in 0..dimension {
        let ii = i * dimension + i;
        factor[ii] += 1e-6 * factor[ii].max(1.0);
        for j in 0..i {
            let ij = i * dimension + j;
            factor[ij] = (factor[ij]
                - dot(
                    &factor[i * dimension..ij],
                    &factor[j * dimension..j * dimension + j],
                ))
                / factor[j * dimension + j];
        }
        let diagonal = factor[ii] - dot(&factor[i * dimension..ii], &factor[i * dimension..ii]);
        if !diagonal.is_finite() || diagonal <= 0.0 {
            return Err(InferenceError::SingularCovariance);
        }
        factor[ii] = diagonal.sqrt();
    }
    Ok(factor)
}

fn rejuvenate(
    particle: &mut Particle,
    proposal: &mut Position,
    noise: &mut [f64],
    factor: &[f64],
    beta: f64,
    target: &mut impl TemperedTarget,
    rng: &mut impl Rng,
) {
    let dimension = particle.position.continuous.len();
    for _ in 0..SWEEPS {
        if dimension != 0 {
            let scale = 2.38 / count(dimension).sqrt();
            noise.fill_with(|| normal(rng));
            proposal
                .discrete
                .copy_from_slice(&particle.position.discrete);
            for (i, (candidate, &current)) in proposal
                .continuous
                .iter_mut()
                .zip(&particle.position.continuous)
                .enumerate()
            {
                let row = i * dimension;
                *candidate = current + scale * dot(&factor[row..=row + i], &noise[..=i]);
            }
            accept(particle, proposal, beta, target, rng);
        }
        if !particle.position.discrete.is_empty() {
            proposal
                .continuous
                .copy_from_slice(&particle.position.continuous);
            let index = rng.random_range(0..particle.position.discrete.len());
            let current = particle.position.discrete[index];
            // The mixture includes occasional longer jumps, independent of the
            // current value. A jump out of support leaves the state unchanged.
            let reach = 1_u64 << rng.random::<u64>().trailing_zeros().min(53);
            let magnitude = rng.random_range(1..=reach);
            let candidate = if rng.random() {
                current.checked_add(magnitude)
            } else {
                current.checked_sub(magnitude)
            };
            if let Some(candidate) = candidate {
                proposal
                    .discrete
                    .copy_from_slice(&particle.position.discrete);
                proposal.discrete[index] = candidate;
                accept(particle, proposal, beta, target, rng);
            }
        }
    }
}

fn accept(
    particle: &mut Particle,
    proposal: &mut Position,
    beta: f64,
    target: &mut impl TemperedTarget,
    rng: &mut impl Rng,
) {
    let log = target.evaluate(proposal);
    let u: f64 = Open01.sample(rng);
    if log.prior.is_finite()
        && log.likelihood.is_finite()
        && u.ln()
            < (log.prior - particle.log.prior) + beta * (log.likelihood - particle.log.likelihood)
    {
        std::mem::swap(&mut particle.position, proposal);
        particle.log = log;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Coin;

    impl TemperedTarget for Coin {
        fn evaluate(&mut self, position: &Position) -> LogParts {
            let zero = position.discrete[0] == 0;
            let one = position.discrete[0] == 1;
            LogParts {
                prior: if zero || one {
                    -2.0_f64.ln()
                } else {
                    f64::NEG_INFINITY
                },
                likelihood: if one { -3.0 } else { f64::NEG_INFINITY },
            }
        }
    }

    #[test]
    fn zero_likelihood_prior_mass_enters_evidence_once() -> Result<(), InferenceError> {
        let prior = (0..128)
            .map(|i| Position {
                continuous: Box::new([]),
                discrete: Box::new([i % 2]),
            })
            .collect();
        let output = smc(Coin, prior, 317)?;
        assert!(output.particles.iter().all(|p| p.position.discrete[0] == 1));
        assert!((output.log_evidence - (-3.0 - 2.0_f64.ln())).abs() < 1e-14);
        Ok(())
    }
}
