use crate::check::{Expr, Statistic};

use super::ensemble::{NoEstimate, QueryError, QueryValue};
use super::{Mass, ReadoutError, same_draw};

pub(super) struct ActiveDraws {
    remaining: usize,
    indices: Vec<(usize, f64)>,
    mass: f64,
}

impl ActiveDraws {
    pub(super) fn new(
        draws: usize,
        condition: Option<&[f64]>,
        mass: Mass<'_>,
    ) -> Result<Self, ReadoutError> {
        let mut active = Self {
            remaining: 0,
            indices: Vec::with_capacity(draws),
            mass: 0.0,
        };
        for i in 0..draws {
            if let Some(column) = condition
                && !boolean(column[i], i)?
            {
                continue;
            }
            active.remaining += 1;
            let weight = mass.at(i);
            if weight > 0.0 {
                active.indices.push((i, weight));
                active.mass += weight;
            }
        }
        Ok(active)
    }

    pub(super) fn remaining(&self) -> usize {
        self.remaining
    }

    pub(super) fn no_estimate(&self) -> Option<NoEstimate> {
        if self.remaining == 0 {
            Some(NoEstimate::NoDraws)
        } else if self.indices.is_empty() {
            Some(NoEstimate::NoWeight)
        } else {
            None
        }
    }

    fn project(&self, column: &[f64]) -> Result<Vec<f64>, ReadoutError> {
        self.indices
            .iter()
            .map(|&(index, _)| {
                let x = column[index];
                if x.is_finite() {
                    Ok(x)
                } else {
                    Err(ReadoutError::NonfiniteDraw { index })
                }
            })
            .collect()
    }

    fn expectation(&self, values: impl Iterator<Item = f64>) -> f64 {
        self.indices
            .iter()
            .zip(values)
            .map(|(&(_, weight), x)| weight * x)
            .sum::<f64>()
            / self.mass
    }

    fn probability(&self, column: &[f64]) -> Result<f64, ReadoutError> {
        let mut mass = 0.0;
        for &(i, w) in &self.indices {
            if boolean(column[i], i)? {
                mass += w;
            }
        }
        Ok(mass / self.mass)
    }

    fn standardize(&self, values: &[f64]) -> (f64, f64, Vec<f64>) {
        let scale = values.iter().map(|x| x.abs()).fold(0.0, f64::max);
        let representative = values[0];
        if values.iter().all(|&x| same_draw(x, representative)) {
            return (representative, 0.0, vec![0.0; values.len()]);
        }
        let relative = values.iter().map(|&x| {
            let diff = x - representative;
            if diff.is_finite() {
                diff / scale
            } else {
                x / scale - representative / scale
            }
        });
        let center = self.expectation(relative.clone());
        let coordinates: Vec<_> = relative.map(|x| x - center).collect();
        let mean = center.mul_add(scale, representative);
        (mean, scale, coordinates)
    }

    fn quantiles(&self, values: &[f64], probabilities: &[f64]) -> Vec<f64> {
        let mut sorted: Vec<_> = self
            .indices
            .iter()
            .zip(values)
            .map(|(&(_, weight), &x)| (x, weight))
            .collect();
        sorted.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut cumulative = 0.0;
        for (_, weight) in &mut sorted {
            cumulative += *weight;
            *weight = cumulative;
        }
        probabilities
            .iter()
            .map(|&probability| {
                let index = sorted.partition_point(|&(_, mass)| mass < probability * cumulative);
                sorted[index.min(sorted.len() - 1)].0
            })
            .collect()
    }
}

pub(super) fn estimate(
    statistic: &Statistic,
    draws: &ActiveDraws,
    eval: impl Fn(&Expr) -> Result<Box<[f64]>, QueryError>,
) -> Result<QueryValue, QueryError> {
    const SUMMARY: [f64; 5] = [0.05, 0.25, 0.5, 0.75, 0.95];

    let project = |expr| -> Result<Vec<f64>, QueryError> { Ok(draws.project(&eval(expr)?)?) };
    match statistic {
        Statistic::Summary(expr) => {
            let values = project(expr)?;
            let (mean, scale, centered) = draws.standardize(&values);
            let sd = scale * draws.expectation(centered.iter().map(|x| x * x)).sqrt();
            let quantiles = draws.quantiles(&values, &SUMMARY);
            Ok(QueryValue::Summary {
                mean,
                sd,
                quantiles: std::array::from_fn(|i| quantiles[i]),
            })
        }
        Statistic::Probability(expr) => {
            Ok(QueryValue::Probability(draws.probability(&eval(expr)?)?))
        }
        Statistic::Mean(expr) => {
            let values = project(expr)?;
            let (mean, _, _) = draws.standardize(&values);
            Ok(QueryValue::Expectation(mean))
        }
        Statistic::Deviation(expr) => {
            let values = project(expr)?;
            let (_, scale, centered) = draws.standardize(&values);
            let sd = scale * draws.expectation(centered.iter().map(|x| x * x)).sqrt();
            Ok(QueryValue::StandardDeviation(sd))
        }
        Statistic::Quantile(expr, probabilities) => {
            let values = project(expr)?;
            Ok(QueryValue::Quantiles(
                draws.quantiles(&values, probabilities),
            ))
        }
        Statistic::Correlation(a, b) => {
            let (_, _, a) = draws.standardize(&project(a)?);
            let (_, _, b) = draws.standardize(&project(b)?);
            let var_a = draws.expectation(a.iter().map(|x| x * x));
            let var_b = draws.expectation(b.iter().map(|y| y * y));
            if var_a > 0.0 && var_b > 0.0 {
                let covariance = draws.expectation(a.iter().zip(&b).map(|(x, y)| x * y));
                let correlation = (covariance / var_a.sqrt() / var_b.sqrt()).clamp(-1.0, 1.0);
                Ok(QueryValue::Correlation(correlation))
            } else {
                Ok(QueryValue::NoEstimate(NoEstimate::ConstantOperand))
            }
        }
    }
}

fn boolean(x: f64, index: usize) -> Result<bool, ReadoutError> {
    if same_draw(x, 1.0) {
        Ok(true)
    } else if same_draw(x, 0.0) {
        Ok(false)
    } else {
        Err(ReadoutError::InvalidBooleanDraw { index })
    }
}
