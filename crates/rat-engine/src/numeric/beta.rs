#![expect(
    clippy::float_cmp,
    reason = "exact endpoints, unit shapes, and bracket resolution"
)]
#![expect(
    clippy::many_single_char_names,
    reason = "the continued fraction uses conventional mathematical notation"
)]

use std::f64::consts::LN_2;

use spec_math::cephes64::{incbi, log1pmx};

use super::special::{inv_logit, ln_beta, logit};
use super::{positive, probability};

#[inline]
pub fn beta_cdf(a: f64, b: f64, x: f64) -> f64 {
    if !probability(x) {
        return f64::NAN;
    }
    beta_cdf_pair(a, b, x, 1.0 - x)
}

#[inline]
pub fn beta_survival(a: f64, b: f64, x: f64) -> f64 {
    if !probability(x) {
        return f64::NAN;
    }
    beta_cdf_pair(b, a, 1.0 - x, x)
}

pub(crate) fn beta_cdf_pair(a: f64, b: f64, x: f64, y: f64) -> f64 {
    if !positive(a) || !positive(b) || x.is_nan() || y.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if y <= 0.0 {
        return 1.0;
    }
    let (log_tail, reflected) = beta_tail(a, b, x, y, ln_beta(a, b));
    if reflected {
        -log_tail.exp_m1()
    } else {
        log_tail.exp()
    }
}

pub fn beta_quantile(a: f64, b: f64, p: f64) -> f64 {
    beta_quantile_pair(a, b, p).0
}

pub(crate) fn beta_quantile_pair(a: f64, b: f64, p: f64) -> (f64, f64) {
    if !positive(a) || !positive(b) || !probability(p) {
        return (f64::NAN, f64::NAN);
    }
    if p == 0.0 || p == 1.0 {
        return (p, 1.0 - p);
    }
    if b == 1.0 {
        let log_x = p.ln() / a;
        return (log_x.exp(), -log_x.exp_m1());
    }
    if a == 1.0 {
        let log_y = (-p).ln_1p() / b;
        return (-log_y.exp_m1(), log_y.exp());
    }

    if p > 0.5 {
        let (y, x) = beta_inverse(b, a, 1.0 - p);
        (x, y)
    } else {
        beta_inverse(a, b, p)
    }
}

fn beta_inverse(a: f64, b: f64, p: f64) -> (f64, f64) {
    let norm = ln_beta(a, b);
    let goal = p.ln();
    // Cephes incbi supplies a seed where both coordinates are resolvable.
    // Refine in logit space against the two-coordinate CDF, with bisection
    // guarding Newton steps. The logit derivative is x^a y^b / B(a,b).
    let seed = incbi(a, b, p);
    let seed = if seed > 0.0 && seed < 1.0 {
        logit(seed)
    } else if seed >= 1.0 {
        -((-p).ln_1p() + b.ln() + norm) / b
    } else {
        (goal + a.ln() + norm) / a
    };
    let mut lo = -746.0;
    let mut hi = 746.0;
    let mut z = if seed.is_finite() {
        seed.clamp(lo, hi)
    } else {
        a.ln() - b.ln()
    };
    for _ in 0..80 {
        let x = inv_logit(z);
        let y = inv_logit(-z);
        let (log_tail, reflected) = beta_tail(a, b, x, y, norm);
        let log_cdf = if !reflected {
            log_tail
        } else if log_tail < -LN_2 {
            (-log_tail.exp()).ln_1p()
        } else {
            (-log_tail.exp_m1()).ln()
        };
        if log_cdf.is_nan() {
            return (f64::NAN, f64::NAN);
        }
        let error = log_cdf - goal;
        if error.abs() <= 8.0 * f64::EPSILON * goal.abs().max(1.0) {
            return (x, y);
        }
        if error < 0.0 {
            lo = z;
        } else {
            hi = z;
        }
        let midpoint = f64::midpoint(lo, hi);
        let newton = z - error * (log_cdf - log_prefix(a, b, x, y, norm)).exp();
        let next = if newton > lo && newton < hi && newton != z {
            newton
        } else {
            midpoint
        };
        if next == z || lo == hi {
            break;
        }
        z = next;
    }
    (inv_logit(z), inv_logit(-z))
}

fn beta_tail(a: f64, b: f64, x: f64, y: f64, norm: f64) -> (f64, bool) {
    if x == 0.0 {
        return (f64::NEG_INFINITY, false);
    }
    if y == 0.0 {
        return (f64::NEG_INFINITY, true);
    }
    let reflect = b * x > a * y;
    let (a, b, x, y) = if reflect { (b, a, y, x) } else { (a, b, x, y) };
    let log = if x <= 0.5 && b * x <= 1.0 {
        // Cephes pseries, with the 1/a leading coefficient factored out.
        let mut term = 1.0;
        let mut sum = 1.0;
        for n in 1..=128 {
            let n = f64::from(n);
            term *= ((n - b) * x) / n;
            let delta = term * (a / (a + n));
            sum += delta;
            if delta.abs() <= f64::EPSILON * sum.abs() {
                break;
            }
        }
        a * x.ln() - (norm + a.ln()) + sum.ln()
    } else {
        log_prefix(a, b, x, y, norm) - fraction(a, b, x, y).ln()
    };
    (if log > 0.0 { 0.0 } else { log }, reflect)
}

fn log_prefix(a: f64, b: f64, x: f64, y: f64, norm: f64) -> f64 {
    let log_x = if x <= y { x.ln() } else { (-y).ln_1p() };
    let log_y = if y <= x { y.ln() } else { (-x).ln_1p() };
    if a.min(b) < 8.0 {
        return a.mul_add(log_x, b * log_y) - norm;
    }

    // Boost ibeta_power_terms cancels the large powers before rounding.
    // In Stirling form their linear terms cancel in the centered log1pmx.
    let δ = x.mul_add(b, -y * a);
    let da = δ / a;
    let db = -δ / b;
    let centered = if da >= -0.5 && db >= -0.5 {
        a.mul_add(log1pmx(da), b * log1pmx(db))
    } else {
        a.mul_add(log_x + (b / a).ln_1p(), b * (log_y + (a / b).ln_1p()))
    };
    let min = a.min(b);
    let lead = 0.5 * (min.ln() - (min / a.max(b)).ln_1p()) - 0.918_938_533_204_672_8;
    centered + lead + stirling_tail(a + b) - stirling_tail(a) - stirling_tail(b)
}

#[inline]
fn stirling_tail(z: f64) -> f64 {
    let t = z.recip();
    let q = t * t;
    t * (1.0 / 12.0
        + q * (-1.0 / 360.0
            + q * (1.0 / 1260.0
                + q * (-1.0 / 1680.0 + q * (1.0 / 1188.0 - q * (691.0 / 360_360.0))))))
}

// Boost ibeta_fraction2_t. Copyright John Maddock 2006, Matt Borland 2024.
// Boost Software License 1.0 (LICENSE-BOOST). Modified Lentz evaluation.
fn fraction(a: f64, b: f64, x: f64, y: f64) -> f64 {
    fn nonzero(x: f64) -> f64 {
        const TINY: f64 = 1e-150;
        if x.abs() < TINY { TINY.copysign(x) } else { x }
    }
    let offset = a.mul_add(y, -b * x) + 1.0;
    let mut f = nonzero((a / (a + 1.0)) * offset);
    let mut c = f;
    let mut d = 0.0;
    for m in 1..=10_000 {
        let m = f64::from(m);
        let base = a + 2.0 * m - 1.0;
        let product = (b - m) * x;
        let n = (m * x) * ((a + m - 1.0) / base) * ((a + b + m - 1.0) / base) * product;
        let t =
            m.mul_add(product / base, m) + ((a + m) / (base + 2.0)) * m.mul_add(2.0 - x, offset);
        d = nonzero(n.mul_add(d, t)).recip();
        c = nonzero(t + n / c);
        let ratio = c * d;
        f *= ratio;
        if (ratio - 1.0).abs() <= 4.0 * f64::EPSILON {
            return f;
        }
    }
    f64::NAN
}
