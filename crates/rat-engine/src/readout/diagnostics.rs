use rustfft::FftPlanner;
use rustfft::num_complex::Complex64;
use statrs::distribution::{ContinuousCDF, Normal};

use super::{
    MAX_R_HAT, MIN_E_BFMI, MIN_ESS, ReadoutError, SuspectReason, count, magnitude, mean, same_draw,
    sorted_indices, sum_squares, validate,
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChainDiagnostic {
    pub r_hat: Option<f64>,
    pub bulk_ess: f64,
    pub tail_ess: f64,
    pub mean_mcse: f64,
}

impl ChainDiagnostic {
    pub fn suspect_reasons(self) -> impl Iterator<Item = SuspectReason> {
        [
            match self.r_hat {
                Some(value) if value > MAX_R_HAT => Some(SuspectReason::RHat(value)),
                Some(_) => None,
                None => Some(SuspectReason::RHatUnavailable),
            },
            (self.bulk_ess < MIN_ESS).then_some(SuspectReason::BulkEss(self.bulk_ess)),
            (self.tail_ess < MIN_ESS).then_some(SuspectReason::TailEss(self.tail_ess)),
        ]
        .into_iter()
        .flatten()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NutsDiagnostic {
    pub energy_bfmi: Option<f64>,
    pub divergences: usize,
}

impl NutsDiagnostic {
    pub fn suspect_reasons(self, chain: usize) -> impl Iterator<Item = SuspectReason> {
        [
            (self.divergences != 0).then_some(SuspectReason::Divergences {
                chain,
                count: self.divergences,
            }),
            match self.energy_bfmi {
                Some(value) if value < MIN_E_BFMI => {
                    Some(SuspectReason::EnergyBfmi { chain, value })
                }
                Some(_) => None,
                None => Some(SuspectReason::EnergyBfmiUnavailable { chain }),
            },
        ]
        .into_iter()
        .flatten()
    }
}

/// Computes convergence and mean precision on one scalar draw column.
/// Chain ends are exclusive offsets into the column.
///
/// # Errors
/// Returns an error for nonfinite draws or malformed, unequal or short chains.
pub fn diagnose(draws: &[f64], chain_ends: &[usize]) -> Result<ChainDiagnostic, ReadoutError> {
    let chains = Chains::new(draws, chain_ends)?;
    let mut spectrum = Spectrum::new(chains.half);
    let split = chains.split(draws.iter().copied());
    let ranks = normal_scores(&split);
    let bulk_r_hat = split_r_hat(&ranks, chains.half);
    let r_hat = if chain_ends.len() >= 2 && bulk_r_hat.is_some() {
        let mut sorted_split = split.clone();
        sorted_split.sort_unstable_by(f64::total_cmp);
        let scale = magnitude(&split);
        let divisor = if scale > f64::MAX / 2.0 { 2.0 } else { 1.0 };
        let median = quantile(&sorted_split, 0.5) / divisor;
        let folded: Vec<_> = split.iter().map(|x| (x / divisor - median).abs()).collect();
        match (
            bulk_r_hat,
            split_r_hat(&normal_scores(&folded), chains.half),
        ) {
            (Some(bulk), Some(tail)) => Some(bulk.max(tail)),
            _ => bulk_r_hat,
        }
    } else {
        None
    };
    let bulk_ess = spectrum.ess(&ranks);
    let sorted = chains.sorted();
    let tail_ess = [0.05, 0.95]
        .map(|p| chains.quantile_ess(&sorted, p, &mut spectrum))
        .into_iter()
        .fold(f64::INFINITY, f64::min);

    let scale = magnitude(draws);
    let mean_mcse = if scale == 0.0 {
        0.0
    } else {
        let scaled: Vec<_> = draws.iter().map(|x| x / scale).collect();
        let sample_variance = sum_squares(&scaled, mean(&scaled)) / count(scaled.len() - 1);
        let mean_ess = spectrum.ess(&chains.split(scaled.into_iter()));
        scale * (sample_variance / mean_ess).sqrt()
    };
    Ok(ChainDiagnostic {
        r_hat,
        bulk_ess,
        tail_ess,
        mean_mcse,
    })
}

/// Estimates Monte Carlo error of a scalar quantile at a probability in (0, 1).
///
/// # Errors
/// Returns an error for an invalid probability, nonfinite draws or malformed,
/// unequal or short chains.
pub fn mcse_quantile(
    draws: &[f64],
    chain_ends: &[usize],
    probability: f64,
) -> Result<f64, ReadoutError> {
    if !(probability > 0.0 && probability < 1.0) {
        return Err(ReadoutError::InvalidProbability);
    }
    let chains = Chains::new(draws, chain_ends)?;
    let sorted = chains.sorted();
    let ess = chains.quantile_ess(&sorted, probability, &mut Spectrum::new(chains.half));
    Ok(quantile_mcse(&sorted, ess, probability))
}

// The Beta interval in probability space maps to outward order statistics.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "indices are bounded by the slice"
)]
fn quantile_mcse(sorted: &[f64], ess: f64, p: f64) -> f64 {
    let q = |prob| statrs::function::beta::inv_beta_reg(1.0 + ess * p, 1.0 + ess * (1.0 - p), prob);
    let n = count(sorted.len());
    let lower = (q(0.158_655_3) * n - 1.0).floor().max(0.0) as usize;
    let upper = (q(0.841_344_7) * n - 1.0).ceil().max(0.0).min(n - 1.0) as usize;
    sorted[upper] / 2.0 - sorted[lower] / 2.0
}

/// Returns split-chain ESS divided by the number of retained draws, for
/// adjusting the PSIS fit to autocorrelated importance ratios.
///
/// # Errors
/// Returns an error for nonfinite ratios or malformed, unequal or short chains.
pub fn relative_efficiency(ratios: &[f64], chain_ends: &[usize]) -> Result<f64, ReadoutError> {
    let chains = Chains::new(ratios, chain_ends)?;
    let scale = magnitude(ratios);
    let split = chains.split(
        ratios
            .iter()
            .map(|&x| if scale > 0.0 { x / scale } else { x }),
    );
    Ok(Spectrum::new(chains.half).ess(&split) / count(split.len()))
}

/// Computes energy and divergence diagnostics per chain, in chain order.
/// Chain ends are exclusive offsets into both columns.
///
/// # Errors
/// Returns an error for inconsistent column lengths, nonfinite energies, or
/// malformed or short chains.
pub fn nuts_diagnostics(
    energies: &[f64],
    divergent: &[bool],
    chain_ends: &[usize],
) -> Result<Vec<NutsDiagnostic>, ReadoutError> {
    validate(energies)?;
    if energies.len() != divergent.len() {
        return Err(ReadoutError::LengthMismatch);
    }
    validate_ends(chain_ends, energies.len(), 2)?;
    Ok(chain_extents(chain_ends)
        .map(|(a, b)| {
            let energy = &energies[a..b];
            let scale = magnitude(energy);
            let energy_bfmi = if scale > 0.0 {
                let normalized: Vec<_> = energy.iter().map(|x| x / scale).collect();
                let centered = sum_squares(&normalized, mean(&normalized));
                let differences: f64 = normalized
                    .windows(2)
                    .map(|xs| (xs[1] - xs[0]).powi(2))
                    .sum();
                (centered > 0.0).then(|| differences / centered)
            } else {
                None
            };
            let divergences = divergent[a..b].iter().filter(|&&value| value).count();
            NutsDiagnostic {
                energy_bfmi,
                divergences,
            }
        })
        .collect())
}

struct Chains<'a> {
    draws: &'a [f64],
    length: usize,
    half: usize,
}

impl<'a> Chains<'a> {
    fn new(draws: &'a [f64], ends: &[usize]) -> Result<Self, ReadoutError> {
        validate(draws)?;
        validate_ends(ends, draws.len(), 4)?;
        let length = ends[0];
        if !chain_extents(ends).all(|(a, b)| b - a == length) {
            return Err(ReadoutError::UnequalChains);
        }
        Ok(Self {
            draws,
            length,
            half: length / 2,
        })
    }

    fn split(&self, values: impl Iterator<Item = f64>) -> Vec<f64> {
        values
            .enumerate()
            .filter_map(|(i, x)| {
                (self.length.is_multiple_of(2) || i % self.length != self.half).then_some(x)
            })
            .collect()
    }

    fn sorted(&self) -> Vec<f64> {
        let mut sorted = self.draws.to_vec();
        sorted.sort_unstable_by(f64::total_cmp);
        sorted
    }

    fn quantile_ess(&self, sorted: &[f64], p: f64, spectrum: &mut Spectrum) -> f64 {
        let threshold = quantile(sorted, p);
        spectrum.ess(
            &self.split(
                self.draws
                    .iter()
                    .map(|&x| f64::from(u8::from(x <= threshold))),
            ),
        )
    }
}

fn chain_extents(ends: &[usize]) -> impl Iterator<Item = (usize, usize)> {
    std::iter::once(0)
        .chain(ends.iter().copied())
        .zip(ends.iter().copied())
}

fn validate_ends(ends: &[usize], n: usize, minimum: usize) -> Result<(), ReadoutError> {
    if ends.last() != Some(&n) || chain_extents(ends).any(|(a, b)| a >= b) {
        Err(ReadoutError::InvalidChainEnds)
    } else if chain_extents(ends).any(|(a, b)| b - a < minimum) {
        Err(ReadoutError::ShortChain { minimum })
    } else {
        Ok(())
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "probability lies in [0, 1]"
)]
fn quantile(sorted: &[f64], p: f64) -> f64 {
    let rank = p * count(sorted.len() - 1);
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    let t = rank.fract();
    (1.0 - t) * sorted[lo] + t * sorted[hi]
}

fn normal_scores(xs: &[f64]) -> Vec<f64> {
    let order = sorted_indices(xs);
    let mut scores = vec![0.0; xs.len()];
    let mut start = 0;
    let n = count(xs.len());
    let normal = Normal::standard();
    while start < order.len() {
        let end = start + order[start..].partition_point(|&i| same_draw(xs[i], xs[order[start]]));
        let average_rank = f64::midpoint(count(start) + 1.0, count(end));
        let score = normal.inverse_cdf((average_rank - 0.375) / (n + 0.25));
        for &i in &order[start..end] {
            scores[i] = score;
        }
        start = end;
    }
    scores
}

fn split_r_hat(xs: &[f64], length: usize) -> Option<f64> {
    let means: Vec<_> = xs.chunks_exact(length).map(mean).collect();
    let within = xs
        .chunks_exact(length)
        .zip(&means)
        .map(|(chain, &center)| sum_squares(chain, center))
        .sum::<f64>()
        / (count(means.len()) * count(length - 1));
    let between = sum_squares(&means, mean(&means)) / count(means.len() - 1);
    if within > 0.0 {
        Some((count(length - 1) / count(length) + between / within).sqrt())
    } else {
        (between > 0.0).then_some(f64::INFINITY)
    }
}

struct Spectrum {
    length: usize,
    planner: FftPlanner<f64>,
}

impl Spectrum {
    fn new(length: usize) -> Self {
        Self {
            length,
            planner: FftPlanner::new(),
        }
    }

    fn ess(&mut self, xs: &[f64]) -> f64 {
        let n = count(xs.len());
        if xs.iter().all(|&x| same_draw(x, xs[0])) {
            return n;
        }
        let length = self.length;
        let size = (2 * length).next_power_of_two();
        let forward = self.planner.plan_fft_forward(size);
        let inverse = self.planner.plan_fft_inverse(size);
        let mut scratch = vec![
            Complex64::default();
            forward
                .get_inplace_scratch_len()
                .max(inverse.get_inplace_scratch_len())
        ];
        let mut buffer = vec![Complex64::default(); size];
        let mut covariance = vec![0.0; length];
        let mut means = Vec::with_capacity(xs.len() / length);
        for chain in xs.chunks_exact(length) {
            let center = mean(chain);
            means.push(center);
            buffer.fill(Complex64::default());
            for (slot, &x) in buffer.iter_mut().zip(chain) {
                slot.re = x - center;
            }
            forward.process_with_scratch(&mut buffer, &mut scratch);
            for z in &mut buffer {
                *z = Complex64::new(z.norm_sqr(), 0.0);
            }
            inverse.process_with_scratch(&mut buffer, &mut scratch);
            for (total, z) in covariance.iter_mut().zip(&buffer) {
                *total += z.re;
            }
        }
        for x in &mut covariance {
            *x /= n * count(size);
        }
        let within = covariance[0] * count(length) / count(length - 1);
        let pooled = covariance[0] + sum_squares(&means, mean(&means)) / count(means.len() - 1);
        let rho = |lag: usize| 1.0 - (within - covariance[lag]) / pooled;
        let mut pair = 1.0 + rho(1);
        let mut tau = 2.0 * pair - 1.0;
        // Initial positive and monotone pairs; half weight on the first omitted even lag.
        for lag in (2..length).step_by(2) {
            let even = rho(lag);
            if lag + 1 < length.saturating_sub(3) {
                let next = even + rho(lag + 1);
                if next > 0.0 {
                    pair = pair.min(next);
                    tau += 2.0 * pair;
                    continue;
                }
            }
            tau += even.max(0.0);
            break;
        }
        n / tau.max(1.0 / n.log10())
    }
}
