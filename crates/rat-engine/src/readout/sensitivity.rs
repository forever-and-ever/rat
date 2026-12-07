use super::importance::psis_for_chains;
use super::{Mass, ParetoTail, ReadoutError, same_draw, sorted_indices, validate};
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

/// Estimates the first-order variance share from aligned draws. Ordered
/// inputs use equal-count bins with ties intact; grouped inputs use values.
///
/// # Errors
/// Returns an error for empty, nonfinite or differently sized columns.
pub fn variance_share(
    input: DriverInput<'_>,
    target: &[f64],
) -> Result<VarianceShare, ReadoutError> {
    weighted_share(input, target, Mass::Uniform)
}

pub(super) fn weighted_share(
    input: DriverInput<'_>,
    target: &[f64],
    mass: Mass<'_>,
) -> Result<VarianceShare, ReadoutError> {
    let xs = match input {
        DriverInput::Ordered(xs) | DriverInput::Grouped(xs) => xs,
    };
    if xs.len() != target.len() {
        return Err(ReadoutError::LengthMismatch);
    }
    validate(xs)?;
    let mut order = sorted_indices(xs);
    order.retain(|&i| mass.at(i) > 0.0);
    let Some(&first) = order.first() else {
        return Err(ReadoutError::EmptyDraws);
    };
    if let Some(&index) = order.iter().find(|&&i| !target[i].is_finite()) {
        return Err(ReadoutError::NonfiniteDraw { index });
    }
    if order.iter().all(|&i| same_draw(target[i], target[first])) {
        return Ok(VarianceShare::ConstantTarget);
    }
    let scale = order.iter().map(|&i| target[i].abs()).fold(0.0, f64::max);
    let y = |i| target[i] / scale;
    let total_mass: f64 = order.iter().map(|&i| mass.at(i)).sum();
    let center = order.iter().map(|&i| mass.at(i) * y(i)).sum::<f64>() / total_mass;
    let total: f64 = order
        .iter()
        .map(|&i| mass.at(i) * (y(i) - center).powi(2))
        .sum();
    let n = order.len();
    let (mut from, mut bias, mut between) = (0, 0.0, 0.0);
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
        let group = &order[from..end];
        let group_mass: f64 = group.iter().map(|&i| mass.at(i)).sum();
        let squared_mass: f64 = group.iter().map(|&i| mass.at(i).powi(2)).sum();
        let residual_mass = group_mass - squared_mass / group_mass;
        if residual_mass <= 0.0 || group.len() == 1 {
            return Ok(VarianceShare::SingletonGroup);
        }
        let group_mean = group.iter().map(|&i| mass.at(i) * y(i)).sum::<f64>() / group_mass;
        let within = group
            .iter()
            .map(|&i| mass.at(i) * (y(i) - group_mean).powi(2))
            .sum::<f64>()
            / residual_mass;
        between += group_mass * (group_mean - center).powi(2);
        // The weighted bin-mean error inflates between-bin variation.
        bias += (1.0 - group_mass / total_mass) * squared_mass / group_mass * within;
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

/// Estimates local sensitivity to prior and likelihood powers. Use an empty
/// chain-ends slice for independent draws.
///
/// # Errors
/// Returns an error for invalid chains, empty, nonfinite or differently
/// sized draw columns.
pub fn power_scaling(
    target: &[f64],
    log_prior: &[f64],
    log_likelihood: &[f64],
    chain_ends: &[usize],
) -> Result<PowerScaling, ReadoutError> {
    weighted_power_scaling(target, log_prior, log_likelihood, chain_ends, None)
}

#[derive(Clone, Copy)]
pub(super) struct PowerBase<'a> {
    pub weights: &'a [f64],
    pub log_ratios: &'a [f64],
}

pub(super) fn weighted_power_scaling(
    target: &[f64],
    log_prior: &[f64],
    log_likelihood: &[f64],
    chain_ends: &[usize],
    base: Option<PowerBase<'_>>,
) -> Result<PowerScaling, ReadoutError> {
    let ratio = |i| base.as_ref().map_or(0.0, |base| base.log_ratios[i]);
    let validate_active = |values: &[f64]| {
        if let Some(index) = values
            .iter()
            .enumerate()
            .position(|(i, value)| ratio(i).is_finite() && !value.is_finite())
        {
            Err(ReadoutError::NonfiniteDraw { index })
        } else {
            Ok(())
        }
    };
    if target.is_empty() {
        return Err(ReadoutError::EmptyDraws);
    }
    validate_active(target)?;
    let mut order = sorted_indices(target);
    order.retain(|&i| ratio(i).is_finite());
    let scale = order.iter().map(|&i| target[i].abs()).fold(0.0, f64::max);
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
    let mass = base
        .as_ref()
        .map_or(Mass::Uniform, |base| Mass::Importance(base.weights));
    let estimate = |log_density: &[f64]| {
        if log_density.len() != target.len() {
            return Err(ReadoutError::LengthMismatch);
        }
        validate_active(log_density)?;
        let α: f64 = 1.01;
        let evaluate = |power: f64| {
            let ratios: Vec<_> = log_density
                .iter()
                .enumerate()
                .map(|(i, &x)| {
                    let base_ratio = ratio(i);
                    if base_ratio == f64::NEG_INFINITY {
                        base_ratio
                    } else {
                        (power - 1.0).mul_add(x, base_ratio)
                    }
                })
                .collect();
            let weights = psis_for_chains(&ratios, chain_ends)?;
            let distance = if base.is_none() && weights.tail() == ParetoTail::Uniform {
                0.0
            } else {
                cumulative_js(&bins, &order, mass, weights.weights())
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

fn cumulative_js(bins: &[f64], order: &[usize], base: Mass<'_>, weights: &[f64]) -> f64 {
    let forward = bins.iter().zip(order);
    let reflected = bins.iter().rev().zip(order.iter().rev());
    let cjs = |(divergence, mass): (f64, f64)| {
        if mass > 0.0 {
            (divergence.max(0.0) / mass).sqrt()
        } else {
            0.0
        }
    };
    let base_mass = order.iter().map(|&i| base.at(i)).sum::<f64>();
    cjs(integrate(forward, base, weights, base_mass))
        .max(cjs(integrate(reflected, base, weights, base_mass)))
}

fn integrate<'a>(
    bins: impl Iterator<Item = (&'a f64, &'a usize)>,
    base: Mass<'_>,
    weights: &[f64],
    base_mass: f64,
) -> (f64, f64) {
    let (mut p, mut cumulative_base, mut divergence, mut mass) = (0.0, 0.0, 0.0, 0.0);
    for (&gap, &index) in bins {
        p += weights[index];
        cumulative_base += base.at(index);
        if gap > 0.0 {
            let q = cumulative_base / base_mass;
            if p + q == 0.0 {
                continue;
            }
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
