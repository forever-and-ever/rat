//! Constraining bijections and the pullbacks of the value and log Jacobian.

use std::f64::consts::LN_2;

use super::scalar::ScalarSupport;
use super::special::{inv_logit, log1p_exp};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ScalarTransform {
    Identity,
    Exp,
    Interval { low: f64, high: f64 },
}

impl ScalarSupport {
    pub fn transform(self) -> Option<ScalarTransform> {
        match self {
            Self::Real => Some(ScalarTransform::Identity),
            Self::Positive | Self::NonNegative => Some(ScalarTransform::Exp),
            Self::Interval { low, high } => Some(ScalarTransform::Interval { low, high }),
            Self::Count { .. } => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScalarPoint {
    pub value: f64,
    pub log_jacobian: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScalarPullback {
    pub coordinate: f64,
    /// The bound adjoints are zero unless the support is an interval.
    pub low: f64,
    pub high: f64,
}

impl ScalarTransform {
    // Stan Math identity_constrain, positive_constrain, and lub_constrain.
    #[inline]
    pub fn constrain(self, y: f64) -> ScalarPoint {
        let (value, log_jacobian) = match self {
            Self::Identity => (y, 0.0),
            Self::Exp => (y.exp(), y),
            Self::Interval { low, high } => {
                let width = high - low;
                let log_jacobian = width.ln() - log1p_exp(y) - log1p_exp(-y);
                let value = if y <= 0.0 {
                    width.mul_add(inv_logit(y), low)
                } else {
                    (-width).mul_add(inv_logit(-y), high)
                };
                (value, log_jacobian)
            }
        };
        ScalarPoint {
            value,
            log_jacobian,
        }
    }

    #[inline]
    pub fn unconstrain(self, x: f64) -> f64 {
        match self {
            Self::Identity => x,
            Self::Exp => x.ln(),
            Self::Interval { low, high } => (x - low).ln() - (high - x).ln(),
        }
    }

    #[inline]
    pub fn pullback(self, y: f64, value: f64, log_jacobian: f64) -> ScalarPullback {
        let (coordinate, low, high) = match self {
            Self::Identity => (value, 0.0, 0.0),
            Self::Exp => (y.exp().mul_add(value, log_jacobian), 0.0, 0.0),
            Self::Interval { low, high } => {
                let p = inv_logit(y);
                let q = inv_logit(-y);
                let width = high - low;
                let bounds = log_jacobian / width;
                (
                    (width * p * q).mul_add(value, log_jacobian * (q - p)),
                    q.mul_add(value, -bounds),
                    p.mul_add(value, bounds),
                )
            }
        };
        ScalarPullback {
            coordinate,
            low,
            high,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JointSupport {
    Real(usize),
    Simplex(usize),
    CorrelationCholesky(usize),
}

impl JointSupport {
    pub fn constrained_len(self) -> usize {
        match self {
            Self::Real(k) | Self::Simplex(k) => k,
            Self::CorrelationCholesky(k) => lower_len(k),
        }
    }

    pub fn unconstrained_len(self) -> usize {
        match self {
            Self::Real(k) => k,
            Self::Simplex(k) => k.saturating_sub(1),
            Self::CorrelationCholesky(k) => lower_len(k) - k,
        }
    }

    pub fn contains(self, x: &[f64]) -> bool {
        if x.len() != self.constrained_len() || x.is_empty() || x.iter().any(|v| !v.is_finite()) {
            return false;
        }
        match self {
            Self::Real(_) => true,
            Self::Simplex(_) => {
                x.iter().all(|&v| v > 0.0) && (x.iter().sum::<f64>() - 1.0).abs() <= 1e-12
            }
            Self::CorrelationCholesky(k) => (0..k).all(|i| {
                let row = row(x, i);
                row[i] > 0.0 && (row.iter().map(|v| v * v).sum::<f64>() - 1.0).abs() <= 1e-12
            }),
        }
    }

    /// Writes the constrained value and returns the log absolute Jacobian.
    ///
    /// # Panics
    /// Slice lengths must match their coordinate spaces.
    pub fn constrain(self, y: &[f64], x: &mut [f64]) -> f64 {
        assert_eq!(x.len(), self.constrained_len());
        assert_eq!(y.len(), self.unconstrained_len());
        match self {
            Self::Real(_) => {
                x.copy_from_slice(y);
                0.0
            }
            Self::Simplex(_) => simplex_constrain(y, x),
            Self::CorrelationCholesky(k) => corr_constrain(k, y, x),
        }
    }

    /// Inverts the constraining map in the interior of the support.
    ///
    /// # Panics
    /// Slice lengths must match their coordinate spaces.
    pub fn unconstrain(self, x: &[f64], y: &mut [f64]) {
        assert_eq!(x.len(), self.constrained_len());
        assert_eq!(y.len(), self.unconstrained_len());
        match self {
            Self::Real(_) => y.copy_from_slice(x),
            Self::Simplex(_) => simplex_transpose(y, |i| x[i].ln()),
            Self::CorrelationCholesky(k) => {
                for i in 1..k {
                    let x = row(x, i);
                    let y = &mut y[lower_len(i - 1)..lower_len(i)];
                    let mut radius = x[i];
                    for j in (0..i).rev() {
                        let ratio = x[j] / radius;
                        y[j] = if ratio.is_infinite() && radius > 0.0 {
                            (x[j].abs().ln() - radius.ln() + LN_2).copysign(x[j])
                        } else {
                            ratio.asinh()
                        };
                        radius = radius.hypot(x[j]);
                    }
                }
            }
        }
    }

    /// Writes the unconstrained adjoint. The value and its adjoint use the
    /// same layout; the value must come from `constrain(y)`.
    ///
    /// # Panics
    /// Slice lengths must match their coordinate spaces.
    pub fn pullback(self, y: &[f64], x: &[f64], value: &[f64], log_jacobian: f64, out: &mut [f64]) {
        assert_eq!(x.len(), self.constrained_len());
        assert_eq!(value.len(), x.len());
        assert_eq!(y.len(), self.unconstrained_len());
        assert_eq!(out.len(), y.len());
        match self {
            Self::Real(_) => out.copy_from_slice(value),
            Self::Simplex(k) => {
                let mean = x.iter().zip(value).map(|(x, v)| x * v).sum::<f64>();
                simplex_transpose(out, |i| {
                    x[i].mul_add(value[i] - mean, log_jacobian * (1.0 - real(k) * x[i]))
                });
            }
            Self::CorrelationCholesky(k) => {
                for i in 1..k {
                    let x = row(x, i);
                    let g = row(value, i);
                    let span = lower_len(i - 1)..lower_len(i);
                    let y = &y[span.clone()];
                    let out = &mut out[span];
                    let mut radius = x[i];
                    let mut suffix = x[i] * g[i];
                    for j in (0..i).rev() {
                        let partial = y[j].tanh();
                        let sech = log_sech(y[j]).exp();
                        out[j] = (radius * sech)
                            .mul_add(g[j], -partial * (suffix + real(i - j + 1) * log_jacobian));
                        radius = radius.hypot(x[j]);
                        suffix = x[j].mul_add(g[j], suffix);
                    }
                }
            }
        }
    }
}

#[inline]
pub(crate) const fn lower_len(k: usize) -> usize {
    k * (k + 1) / 2
}

#[inline]
pub(crate) fn row(x: &[f64], i: usize) -> &[f64] {
    &x[lower_len(i)..lower_len(i + 1)]
}

#[inline]
pub(crate) fn row_mut(x: &mut [f64], i: usize) -> &mut [f64] {
    &mut x[lower_len(i)..lower_len(i + 1)]
}

#[expect(
    clippy::cast_precision_loss,
    reason = "realizable dimensions fit in the exact integer range"
)]
#[inline]
pub(crate) fn real(n: usize) -> f64 {
    n as f64
}

#[inline]
fn helmert(n: usize) -> f64 {
    (real(n) * real(n + 1)).sqrt().recip()
}

// Stan Math simplex_constrain: Helmert coordinates, then softmax.
// The density is with respect to the first k−1 entries of the simplex.
fn simplex_constrain(y: &[f64], x: &mut [f64]) -> f64 {
    let Some((first, rest)) = x.split_first_mut() else {
        return f64::NAN;
    };
    let mut suffix = 0.0;
    for j in (0..y.len()).rev() {
        let w = y[j] * helmert(j + 1);
        rest[j] = (-real(j + 1)).mul_add(w, suffix);
        suffix += w;
    }
    *first = suffix;
    let max = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
    let k = real(x.len());
    (-k).mul_add(max + sum.ln(), 0.5 * k.ln())
}

fn simplex_transpose(out: &mut [f64], mut value: impl FnMut(usize) -> f64) {
    if out.is_empty() {
        return;
    }
    let mut prefix = value(0);
    for (j, adjoint) in out.iter_mut().enumerate() {
        let current = value(j + 1);
        *adjoint = (-real(j + 1)).mul_add(current, prefix) * helmert(j + 1);
        prefix += current;
    }
}

#[inline]
fn log_sech(x: f64) -> f64 {
    let x = x.abs();
    if x < 0.5 {
        let s = x.sinh();
        -0.5 * (s * s).ln_1p()
    } else {
        LN_2 - x - (-2.0 * x).exp().ln_1p()
    }
}

// Stan Math cholesky_corr_constrain: row-major CPCs formed by tanh.
// The diagonal of the Jacobian uses the strict lower triangle of x.
fn corr_constrain(k: usize, y: &[f64], x: &mut [f64]) -> f64 {
    let mut input = y.iter().copied();
    let mut jacobian = 0.0;
    for i in 0..k {
        let x = row_mut(x, i);
        let mut radius = 1.0;
        for (j, (out, z)) in x[..i].iter_mut().zip(&mut input).enumerate() {
            let log_sech = log_sech(z);
            *out = radius * z.tanh();
            radius *= log_sech.exp();
            jacobian += real(i - j + 1) * log_sech;
        }
        x[i] = radius;
    }
    jacobian
}

/// Returns a CPC's small beta coordinate and sign from a Cholesky row.
#[inline]
pub(crate) fn correlation_beta_coordinate(value: f64, remaining: f64) -> (f64, bool) {
    let radius = remaining.hypot(value);
    let r = value.abs() / radius;
    let q = remaining / radius;
    ((0.5 * q) * q / (1.0 + r), value.is_sign_negative())
}

/// Inverts a signed beta coordinate without forming 1−r² by subtraction.
#[inline]
pub(crate) fn correlation_partial(tail: f64, negative: bool) -> (f64, f64) {
    let r = (-2.0_f64).mul_add(tail, 1.0);
    (
        if negative { -r } else { r },
        2.0 * (tail * (1.0 - tail)).sqrt(),
    )
}
