#![expect(
    clippy::many_single_char_names,
    reason = "the formulas use conventional statistical and matrix notation"
)]

use super::beta::{beta_cdf_pair, beta_quantile_pair};
use super::positive;
use super::scalar::standard_normal_log_density;
use super::special::{
    beta_cdf, beta_quantile, digamma, ln_beta, ln_gamma, normal_cdf, normal_quantile,
};
use super::transform::{
    JointSupport, correlation_beta_coordinate, correlation_partial, lower_len, real, row, row_mut,
};

#[derive(Clone, Copy, Debug)]
pub enum JointFamily<'a> {
    Dirichlet {
        α: &'a [f64],
    },
    Lkj {
        η: f64,
        dimension: usize,
    },
    MvNormal {
        μ: &'a [f64],
        σ: &'a [f64],
        lower: &'a [f64],
    },
}

impl JointFamily<'_> {
    pub fn support(self) -> JointSupport {
        match self {
            Self::Dirichlet { α } => JointSupport::Simplex(α.len()),
            Self::Lkj { dimension, .. } => JointSupport::CorrelationCholesky(dimension),
            Self::MvNormal { μ, .. } => JointSupport::Real(μ.len()),
        }
    }

    pub fn parameter_count(self) -> usize {
        match self {
            Self::Dirichlet { α } => α.len(),
            Self::Lkj { .. } => 1,
            Self::MvNormal { μ, .. } => 2 * μ.len() + lower_len(μ.len()),
        }
    }

    pub fn uniform_count(self) -> usize {
        self.support().unconstrained_len()
    }

    /// Number of scratch lanes for density, quantile or conditional CDF.
    pub fn scratch_len(self) -> usize {
        match self {
            Self::MvNormal { μ, .. } => μ.len(),
            Self::Dirichlet { .. } | Self::Lkj { .. } => 0,
        }
    }

    pub fn parameters_valid(self) -> bool {
        match self {
            Self::Dirichlet { α } => !α.is_empty() && α.iter().copied().all(positive),
            Self::Lkj { η, dimension } => dimension > 0 && positive(η),
            Self::MvNormal { μ, σ, lower } => {
                !μ.is_empty()
                    && μ.iter().all(|x| x.is_finite())
                    && σ.len() == μ.len()
                    && σ.iter().copied().all(positive)
                    && JointSupport::CorrelationCholesky(μ.len()).contains(lower)
            }
        }
    }

    pub fn log_density(self, x: &[f64], scratch: &mut [f64]) -> f64 {
        self.density(x, None, scratch)
    }

    /// Value and parameter adjoints are ambient derivatives on the support.
    /// `MvNormal` parameter adjoints are grouped as μ, σ and packed lower.
    ///
    /// # Panics
    /// Value and parameter buffers must match the event and canonical parameter lengths.
    pub fn log_density_gradient(
        self,
        x: &[f64],
        value: &mut [f64],
        parameters: &mut [f64],
        scratch: &mut [f64],
    ) -> f64 {
        assert_eq!(value.len(), x.len());
        assert_eq!(parameters.len(), self.parameter_count());
        self.density(x, Some((value, parameters)), scratch)
    }

    fn density(
        self,
        x: &[f64],
        gradient: Option<(&mut [f64], &mut [f64])>,
        scratch: &mut [f64],
    ) -> f64 {
        assert_eq!(x.len(), self.support().constrained_len());
        let scratch = &mut scratch[..self.scratch_len()];
        let valid = self.parameters_valid();
        if !valid || !self.support().contains(x) {
            if let Some((value, parameters)) = gradient {
                value.fill(f64::NAN);
                parameters.fill(f64::NAN);
            }
            return if valid { f64::NEG_INFINITY } else { f64::NAN };
        }

        match self {
            Self::Dirichlet { α } => {
                let total: f64 = α.iter().sum();
                let mut log_density = ln_gamma(total);
                for (&shape, &value) in α.iter().zip(x) {
                    log_density += (shape - 1.0).mul_add(value.ln(), -ln_gamma(shape));
                }
                if let Some((value, parameters)) = gradient {
                    let common = digamma(total);
                    for (i, (&shape, &x)) in α.iter().zip(x).enumerate() {
                        value[i] = (shape - 1.0) / x;
                        parameters[i] = x.ln() + common - digamma(shape);
                    }
                }
                log_density
            }
            Self::Lkj { η, dimension } => lkj_density(η, dimension, x, gradient),
            Self::MvNormal { μ, σ, lower } => {
                innovations(x, μ, σ, lower, scratch);
                let log_density = scratch
                    .iter()
                    .enumerate()
                    .map(|(i, &z)| {
                        standard_normal_log_density(z) - row(lower, i)[i].ln() - σ[i].ln()
                    })
                    .sum();
                if let Some((value, parameters)) = gradient {
                    mv_normal_gradient(x, μ, σ, lower, scratch, value, parameters);
                }
                log_density
            }
        }
    }

    /// Draws one joint event from independent uniforms in event order.
    ///
    /// # Panics
    /// The input must have `uniform_count()` entries and the buffers must fit
    /// the event and scratch lengths. Uniforms must lie in (0, 1).
    pub fn quantile(self, uniforms: &[f64], x: &mut [f64], scratch: &mut [f64]) -> bool {
        assert_eq!(uniforms.len(), self.uniform_count());
        self.draw(|i| uniforms[i], x, scratch)
    }

    /// As quantile, with one call for each uniform address.
    ///
    /// # Panics
    /// The buffers must fit the event and scratch lengths.
    pub fn draw(
        self,
        mut uniform: impl FnMut(usize) -> f64,
        x: &mut [f64],
        scratch: &mut [f64],
    ) -> bool {
        assert_eq!(x.len(), self.support().constrained_len());
        let scratch = &mut scratch[..self.scratch_len()];
        if !self.parameters_valid() {
            x.fill(f64::NAN);
            return false;
        }

        match self {
            Self::Dirichlet { α } => {
                suffix_shapes(α, x);
                let mut remainder = 1.0;
                let Some((last, prefix)) = x.split_last_mut() else {
                    return false;
                };
                for (i, out) in prefix.iter_mut().enumerate() {
                    let (value, rest) = beta_quantile_pair(α[i], *out, uniform(i));
                    *out = remainder * value;
                    remainder *= rest;
                }
                *last = remainder;
            }
            Self::Lkj { η, dimension } => {
                let mut index = 0;
                for i in 0..dimension {
                    let r = row_mut(x, i);
                    let mut radius = 1.0;
                    for (j, out) in r[..i].iter_mut().enumerate() {
                        let a = lkj_shape(η, dimension, j);
                        let p = uniform(index);
                        let (partial, rest) =
                            correlation_partial(beta_quantile(a, a, p.min(1.0 - p)), p < 0.5);
                        *out = radius * partial;
                        radius *= rest;
                        index += 1;
                    }
                    r[i] = radius;
                }
            }
            Self::MvNormal { μ, σ, lower } => {
                for i in 0..scratch.len() {
                    scratch[i] = normal_quantile(uniform(i));
                    x[i] = σ[i].mul_add(dot(row(lower, i), &scratch[..=i]), μ[i]);
                }
            }
        }
        self.support().contains(x)
    }

    /// Writes the conditional CDFs in the same order consumed by quantile.
    ///
    /// # Panics
    /// The buffers must fit the event, uniform and scratch lengths.
    pub fn conditional_cdf(self, x: &[f64], out: &mut [f64], scratch: &mut [f64]) -> bool {
        assert_eq!(x.len(), self.support().constrained_len());
        assert_eq!(out.len(), self.uniform_count());
        let scratch = &mut scratch[..self.scratch_len()];
        if !self.parameters_valid() || !self.support().contains(x) {
            out.fill(f64::NAN);
            return false;
        }

        match self {
            Self::Dirichlet { α } => {
                let k = α.len();
                let mut remaining_shape = α[k - 1];
                let mut remaining_mass = x[k - 1];
                for i in (0..k - 1).rev() {
                    let mass = x[i] + remaining_mass;
                    out[i] =
                        beta_cdf_pair(α[i], remaining_shape, x[i] / mass, remaining_mass / mass);
                    remaining_shape += α[i];
                    remaining_mass = mass;
                }
            }
            Self::Lkj { η, dimension } => {
                for i in 1..dimension {
                    let r = row(x, i);
                    let out = &mut out[lower_len(i - 1)..lower_len(i)];
                    let mut remaining = r[i];
                    for j in (0..i).rev() {
                        let (t, negative) = correlation_beta_coordinate(r[j], remaining);
                        let a = lkj_shape(η, dimension, j);
                        let p = beta_cdf(a, a, t);
                        out[j] = if negative { p } else { 1.0 - p };
                        remaining = remaining.hypot(r[j]);
                    }
                }
            }
            Self::MvNormal { μ, σ, lower } => {
                innovations(x, μ, σ, lower, scratch);
                for (cdf, &z) in out.iter_mut().zip(scratch.iter()) {
                    *cdf = normal_cdf(z);
                }
            }
        }
        true
    }
}

fn suffix_shapes(α: &[f64], out: &mut [f64]) {
    let mut suffix = 0.0;
    for (&a, out) in α.iter().zip(out).rev() {
        *out = suffix;
        suffix += a;
    }
}

#[inline]
fn lkj_shape(η: f64, k: usize, j: usize) -> f64 {
    η + 0.5 * real(k - j - 2)
}

fn lkj_density(η: f64, k: usize, x: &[f64], gradient: Option<(&mut [f64], &mut [f64])>) -> f64 {
    // Lewandowski–Kurowicka–Joe: the CPC in column j has symmetric beta
    // shape η + (k−j−2)/2. Its normalizer in [−1, 1] is B(1/2, shape).
    let log_normalizer = (0..k - 1)
        .map(|j| real(k - j - 1) * ln_beta(0.5, lkj_shape(η, k, j)))
        .sum::<f64>();
    let exponent = |i| 2.0 * (η - 1.0) + real(k - i - 1);
    let log_product = (1..k).map(|i| exponent(i) * row(x, i)[i].ln()).sum::<f64>();

    if let Some((value, parameters)) = gradient {
        value.fill(0.0);
        let mut log_diagonal = 0.0;
        for i in 1..k {
            let diagonal = row(x, i)[i];
            row_mut(value, i)[i] = exponent(i) / diagonal;
            log_diagonal += diagonal.ln();
        }
        parameters[0] = 2.0 * log_diagonal
            + (0..k - 1)
                .map(|j| {
                    let a = lkj_shape(η, k, j);
                    real(k - j - 1) * (digamma(a + 0.5) - digamma(a))
                })
                .sum::<f64>();
    }
    log_product - log_normalizer
}

#[inline]
fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(x, y)| x * y).sum()
}

fn innovations(x: &[f64], μ: &[f64], σ: &[f64], lower: &[f64], z: &mut [f64]) {
    for i in 0..μ.len() {
        let r = row(lower, i);
        z[i] = ((x[i] - μ[i]) / σ[i] - dot(&r[..i], &z[..i])) / r[i];
    }
}

fn mv_normal_gradient(
    x: &[f64],
    μ: &[f64],
    σ: &[f64],
    lower: &[f64],
    z: &[f64],
    value: &mut [f64],
    parameters: &mut [f64],
) {
    let k = μ.len();
    let (gμ, rest) = parameters.split_at_mut(k);
    let (gσ, g_lower) = rest.split_at_mut(k);
    // Lᵀ q = z. Use the value buffer for q until the triangular solve ends.
    value.copy_from_slice(z);
    for i in (0..k).rev() {
        let r = row(lower, i);
        let q = value[i] / r[i];
        value[i] = q;
        for (v, &l) in value[..i].iter_mut().zip(&r[..i]) {
            *v = (-q).mul_add(l, *v);
        }
        for (out, &z) in row_mut(g_lower, i).iter_mut().zip(&z[..=i]) {
            *out = q * z;
        }
        row_mut(g_lower, i)[i] -= 1.0 / r[i];
    }
    for i in 0..k {
        let q = value[i];
        let standardized = (x[i] - μ[i]) / σ[i];
        gμ[i] = q / σ[i];
        gσ[i] = q.mul_add(standardized, -1.0) / σ[i];
        value[i] = -gμ[i];
    }
}
