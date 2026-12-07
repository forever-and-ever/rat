use super::{
    ParetoTail, ReadoutError, count, magnitude, mean, psis, same_draw, sorted_indices, sum_squares,
    validate,
};
use std::f64::consts::LN_2;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DriverInput<'a> {
    Ordered(&'a [f64]),
    Grouped(&'a [f64]),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum VarianceShare {
    Estimated(f64),
    ConstantTarget,
    SingletonGroup,
}

/// Estimates the first-order share from aligned draws. Ordered inputs use
/// equal-count bins with ties kept intact; grouped inputs use distinct values.
///
/// # Errors
/// Returns an error for empty, nonfinite or differently sized draw columns.
pub fn variance_share(
    input: DriverInput<'_>,
    target: &[f64],
) -> Result<VarianceShare, ReadoutError> {
    let xs = match input {
        DriverInput::Ordered(xs) | DriverInput::Grouped(xs) => xs,
    };
    validate(xs)?;
    validate(target)?;
    if xs.len() != target.len() {
        return Err(ReadoutError::LengthMismatch);
    }
    if target.iter().all(|&y| same_draw(y, target[0])) {
        return Ok(VarianceShare::ConstantTarget);
    }
    let scale = magnitude(target);
    let ys: Vec<_> = target.iter().map(|&y| y / scale).collect();
    let center = mean(&ys);
    let total = sum_squares(&ys, center);
    let order = sorted_indices(xs);
    let n = xs.len();
    let (mut from, mut bias, mut between) = (0, 0.0, 0.0);
    let mut group = Vec::new();
    let root = n.isqrt();
    let bins = match input {
        DriverInput::Ordered(_) => root + usize::from(root * root < n),
        DriverInput::Grouped(_) => n,
    };
    for bin in 1..=bins {
        if from == n {
            break;
        }
        let last = match input {
            DriverInput::Ordered(_) => {
                let nominal_end = n / bins * bin + (n % bins).min(bin);
                if nominal_end <= from {
                    continue;
                }
                nominal_end - 1
            }
            DriverInput::Grouped(_) => from,
        };
        let end = last + order[last..].partition_point(|&i| same_draw(xs[i], xs[order[last]]));
        group.clear();
        group.extend(order[from..end].iter().map(|&i| ys[i]));
        if group.len() == 1 {
            return Ok(VarianceShare::SingletonGroup);
        }
        let size = count(group.len());
        let group_mean = mean(&group);
        let within = sum_squares(&group, group_mean) / (size - 1.0);
        between += size * (group_mean - center).powi(2);
        // With fixed memberships the noisy bin means add (1 − n_j/N) σ_j² to BSS.
        bias += (1.0 - size / count(n)) * within;
        from = end;
    }

    Ok(VarianceShare::Estimated(
        ((between - bias) / total).clamp(0.0, 1.0),
    ))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScaleSensitivity {
    pub derivative: f64,
    pub lower_tail: ParetoTail,
    pub upper_tail: ParetoTail,
}

impl ScaleSensitivity {
    pub fn sensitive(self) -> bool {
        self.derivative > 0.05
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PowerScaling {
    pub prior: ScaleSensitivity,
    pub likelihood: ScaleSensitivity,
}

/// Estimates local sensitivity to the prior and likelihood powers.
/// Use chain ends for MCMC reweighting and an empty slice for independent draws.
///
/// # Errors
/// Returns an error for empty, nonfinite or differently sized draw columns, or
/// invalid chain ends.
pub fn power_scaling(
    target: &[f64],
    log_prior: &[f64],
    log_likelihood: &[f64],
    chain_ends: &[usize],
) -> Result<PowerScaling, ReadoutError> {
    validate(target)?;
    let order = sorted_indices(target);
    let scale = magnitude(target);
    let bins: Vec<_> = order
        .windows(2)
        .map(|index| {
            let (a, b) = (target[index[0]], target[index[1]]);
            let gap = b - a;
            if gap.is_finite() && scale > 0.0 {
                gap / scale
            } else if scale == 0.0 {
                0.0
            } else {
                b / scale - a / scale
            }
        })
        .collect();
    let estimate = |log_density: &[f64]| {
        validate(log_density)?;
        if log_density.len() != target.len() {
            return Err(ReadoutError::LengthMismatch);
        }
        let α: f64 = 1.01;
        let evaluate = |power: f64| {
            let ratios: Vec<_> = log_density.iter().map(|&x| (power - 1.0) * x).collect();
            let reff = if chain_ends.is_empty() {
                1.0
            } else {
                let max = ratios.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let raw: Vec<_> = ratios.iter().map(|x| (x - max).exp()).collect();
                super::relative_efficiency(&raw, chain_ends)?
            };
            let weights = psis(&ratios, reff)?;
            let distance = if weights.tail() == ParetoTail::Uniform {
                0.0
            } else {
                cumulative_js(&bins, &order, weights.weights())
            };
            Ok((distance, weights.tail()))
        };
        let (lower, lower_tail) = evaluate(α.recip())?;
        let (upper, upper_tail) = evaluate(α)?;
        Ok(ScaleSensitivity {
            derivative: (lower + upper) / (2.0 * α.log2()),
            lower_tail,
            upper_tail,
        })
    };
    Ok(PowerScaling {
        prior: estimate(log_prior)?,
        likelihood: estimate(log_likelihood)?,
    })
}

fn cumulative_js(bins: &[f64], order: &[usize], weights: &[f64]) -> f64 {
    let forward = bins.iter().zip(order);
    let reflected = bins.iter().rev().zip(order.iter().rev());
    let cjs = |(divergence, mass): (f64, f64)| {
        if mass > 0.0 {
            (divergence.max(0.0) / mass).sqrt()
        } else {
            0.0
        }
    };
    let n = count(order.len());
    cjs(integrate(forward, weights, n)).max(cjs(integrate(reflected, weights, n)))
}

fn integrate<'a>(
    bins: impl Iterator<Item = (&'a f64, &'a usize)>,
    weights: &[f64],
    n: f64,
) -> (f64, f64) {
    let (mut p, mut divergence, mut mass) = (0.0, 0.0, 0.0);
    for (i, (&gap, &index)) in bins.enumerate() {
        p += weights[index];
        if gap > 0.0 {
            let q = count(i + 1) / n;
            let sum = p + q;
            let t = ((p - q) / sum).abs();
            // The normalized JS integrand is a biased-coin KL to a fair coin.
            let integrand = if t < 1.0 {
                f64::midpoint((-t * t).ln_1p(), t * (t.ln_1p() - (-t).ln_1p())) / LN_2
            } else {
                1.0
            };
            divergence += gap * sum * integrand;
            mass += gap * sum;
        }
    }
    (divergence, mass)
}
