use super::{MAX_PARETO_K, ReadoutError, SuspectReason, count, same_draw, sorted_indices};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ParetoTail {
    Uniform,
    Estimated(f64),
    Unavailable,
}

impl ParetoTail {
    pub fn suspect_reason(self) -> Option<SuspectReason> {
        match self {
            Self::Estimated(k) if k > MAX_PARETO_K => Some(SuspectReason::ParetoK(k)),
            Self::Unavailable => Some(SuspectReason::ParetoKUnavailable),
            Self::Estimated(_) | Self::Uniform => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ImportanceWeights {
    weights: Vec<f64>,
    tail: ParetoTail,
}

impl ImportanceWeights {
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    pub fn tail(&self) -> ParetoTail {
        self.tail
    }
}

/// Returns normalized Pareto-smoothed weights in draw order. Pass relative
/// efficiency 1 for independent draws. Zero ratios are represented by −∞.
/// If the tail cannot be fitted, weights are normalized but unsmoothed.
///
/// # Errors
/// Returns an error for invalid log ratios, no finite log ratio, or nonpositive
/// or nonfinite relative efficiency.
pub fn psis(
    log_ratios: &[f64],
    relative_efficiency: f64,
) -> Result<ImportanceWeights, ReadoutError> {
    if !relative_efficiency.is_finite() || relative_efficiency <= 0.0 {
        return Err(ReadoutError::InvalidRelativeEfficiency);
    }
    if let Some(index) = log_ratios
        .iter()
        .position(|&x| x.is_nan() || x == f64::INFINITY)
    {
        return Err(ReadoutError::InvalidImportanceRatio { index });
    }
    let maximum = log_ratios.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if maximum == f64::NEG_INFINITY {
        return Err(ReadoutError::NoFiniteImportanceRatio);
    }

    let mut weights: Vec<_> = log_ratios.iter().map(|&x| (x - maximum).exp()).collect();
    let tail = if log_ratios.iter().all(|&x| same_draw(x, maximum)) {
        ParetoTail::Uniform
    } else {
        smooth(&mut weights, relative_efficiency)
    };
    let total: f64 = weights.iter().sum();
    for w in &mut weights {
        *w /= total;
    }
    Ok(ImportanceWeights { weights, tail })
}

pub(super) fn psis_for_chains(
    log_ratios: &[f64],
    chain_ends: &[usize],
) -> Result<ImportanceWeights, ReadoutError> {
    let reff = if chain_ends.is_empty() {
        1.0
    } else {
        let max = log_ratios.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if !max.is_finite() {
            return psis(log_ratios, 1.0);
        }
        let raw: Vec<_> = log_ratios.iter().map(|x| (x - max).exp()).collect();
        super::relative_efficiency(&raw, chain_ends)?
    };
    psis(log_ratios, reff)
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "tail count is bounded by the slice"
)]
fn smooth(weights: &mut [f64], reff: f64) -> ParetoTail {
    let n = weights.len();
    let tail_count = (0.2 * count(n)).min(3.0 * (count(n) / reff).sqrt()) as usize;
    let order = sorted_indices(weights);
    let threshold = weights[order[n - tail_count - 1]].max(f64::MIN_POSITIVE);
    let start = order.partition_point(|&i| weights[i] <= threshold);
    let indices = &order[start..];
    if indices.len() <= 4 {
        return ParetoTail::Unavailable;
    }
    let excess: Vec<_> = indices.iter().map(|&i| weights[i] - threshold).collect();
    let Some(pareto) = Pareto::fit(&excess) else {
        return ParetoTail::Unavailable;
    };

    let n_tail = count(excess.len());
    let mut start = 0;
    while start < excess.len() {
        let end = start + excess[start..].partition_point(|&x| same_draw(x, excess[start]));
        // Average smoothed weights within ties so equal ratios remain exchangeable.
        let replacement = (start..end)
            .map(|rank| (threshold + pareto.quantile((count(rank) + 0.5) / n_tail)).min(1.0))
            .sum::<f64>()
            / count(end - start);
        for &i in &indices[start..end] {
            weights[i] = replacement;
        }
        start = end;
    }
    ParetoTail::Estimated(pareto.shape)
}

struct Pareto {
    shape: f64,
    scale: f64,
}

impl Pareto {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "grid and quartile index are bounded by the slice"
    )]
    fn fit(excess: &[f64]) -> Option<Self> {
        // Zhang–Stephens profile likelihood, with the shrinkage of Vehtari et al.
        let n = count(excess.len());
        let grid_n = 30 + n.sqrt() as usize;
        let quarter = excess[(n / 4.0 + 0.5) as usize - 1];
        let max = *excess.last()?;
        let log_profile = |b: f64| {
            let shape = excess.iter().map(|&x| (-b * x).ln_1p()).sum::<f64>() / n;
            let scale = if b == 0.0 {
                super::mean(excess)
            } else {
                -shape / b
            };
            (shape, scale)
        };
        let grid: Vec<_> = (1..=grid_n)
            .filter_map(|i| {
                let b =
                    (1.0 - (count(grid_n) / (count(i) - 0.5)).sqrt()) / (3.0 * quarter) + 1.0 / max;
                let (shape, scale) = log_profile(b);
                let log_weight = -n * (scale.ln() + shape);
                log_weight.is_finite().then_some((b, log_weight))
            })
            .collect();
        let log_max = grid
            .iter()
            .map(|&(_, w)| w)
            .fold(f64::NEG_INFINITY, f64::max);
        let (weighted_b, total) = grid
            .iter()
            .map(|&(b, log_w)| (b, (log_w - log_max).exp()))
            .fold((0.0, 0.0), |(b_sum, w_sum), (b, w)| {
                (b.mul_add(w, b_sum), w + w_sum)
            });
        let (shape, scale) = log_profile(weighted_b / total);
        let shape = (n * shape + 5.0) / (n + 10.0);
        (shape.is_finite() && scale.is_finite() && scale > 0.0).then_some(Self { shape, scale })
    }

    fn quantile(&self, p: f64) -> f64 {
        let exponential = -(-p).ln_1p();
        if self.shape.abs() < f64::EPSILON {
            self.scale * exponential
        } else {
            self.scale * (self.shape * exponential).exp_m1() / self.shape
        }
    }
}
