//! Real special functions. Gamma and beta integrals are regularized.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use spec_math::cephes64::{igam, igamc, igamci, igami};

pub use super::beta::{beta_cdf, beta_quantile, beta_survival};
use super::{positive, probability};

// Cephes lgam, psi, lbeta, erf, erfc, ndtr, and ndtri.
pub use spec_math::cephes64::{
    erf, erfc, lbeta as ln_beta, lgam as ln_gamma, ndtr as normal_cdf, ndtri as normal_quantile,
    psi as digamma,
};

#[inline]
pub fn log1p(x: f64) -> f64 {
    x.ln_1p()
}

#[inline]
pub fn expm1(x: f64) -> f64 {
    x.exp_m1()
}

// Stan Math log1p_exp: extract the larger of 0 and x before exponentiating.
#[inline]
pub fn log1p_exp(x: f64) -> f64 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

// Stan Math log_sum_exp: shift by the largest input.
pub fn log_sum_exp(xs: &[f64]) -> f64 {
    if xs.iter().any(|x| x.is_nan()) {
        return f64::NAN;
    }
    let max = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if max.is_infinite() {
        max
    } else {
        max + xs.iter().map(|x| (x - max).exp()).sum::<f64>().ln()
    }
}

// Stan Math logit and inv_logit.
#[inline]
pub fn logit(p: f64) -> f64 {
    p.ln() - (-p).ln_1p()
}

#[inline]
pub fn inv_logit(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

// Cephes igam, igamc, igami, and igamci. Inverses use Halley refinement.
#[inline]
pub fn gamma_cdf(a: f64, x: f64) -> f64 {
    if !positive(a) || (x.is_nan() || x < 0.0) {
        return f64::NAN;
    }
    igam(a, x)
}

#[inline]
pub fn gamma_survival(a: f64, x: f64) -> f64 {
    if !positive(a) || (x.is_nan() || x < 0.0) {
        return f64::NAN;
    }
    igamc(a, x)
}

#[inline]
pub fn gamma_quantile(a: f64, p: f64) -> f64 {
    if !positive(a) || !probability(p) {
        return f64::NAN;
    }
    igami(a, p)
}

#[inline]
pub fn gamma_quantile_complement(a: f64, p: f64) -> f64 {
    if !positive(a) || !probability(p) {
        return f64::NAN;
    }
    igamci(a, p)
}

// erfc(x) = 2 Φ(−√2 x). In the subnormal range, solve in log space.
pub fn erfc_inv(p: f64) -> f64 {
    if !(0.0..=2.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::INFINITY;
    }
    if p > 1.0 {
        return -erfc_inv(2.0 - p);
    }
    if p < f64::MIN_POSITIVE && p > 0.0 {
        let mut x = -normal_quantile(p) * FRAC_1_SQRT_2;
        // Cephes erfc underflows here. Its asymptotic power series gives
        // log(erfc(x)) and its log derivative without exponentiating −x².
        let target = p.ln();
        for _ in 0..3 {
            let t = -0.5 / (x * x);
            let series = 1.0 + t * (1.0 + t * (3.0 + t * (15.0 + t * (105.0 + 945.0 * t))));
            let log_erfc = -x * x - x.ln() - 0.5 * PI.ln() + series.ln();
            x += 0.5 * series / x * (log_erfc - target);
        }
        return x;
    }
    -normal_quantile(0.5 * p) * FRAC_1_SQRT_2
}

// For central p, Newton on Cephes erf avoids rounding (1−p) to 1.
pub fn erf_inv(p: f64) -> f64 {
    if !(-1.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p.abs() > 0.125 {
        return erfc_inv(1.0 - p.abs()).copysign(p);
    }
    let factor = 0.5 * PI.sqrt();
    let mut x = factor * p;
    for _ in 0..3 {
        x -= (erf(x) - p) * factor * (x * x).exp();
    }
    x
}

/// x ln(y), continuous at x = 0 for a fixed y ≥ 0.
#[inline]
pub(crate) fn xlogy(x: f64, y: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x * y.ln() }
}

/// x ln(1−y), continuous at x = 0 for a fixed y ≤ 1.
#[inline]
pub(crate) fn xlog1my(x: f64, y: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x * (-y).ln_1p() }
}
