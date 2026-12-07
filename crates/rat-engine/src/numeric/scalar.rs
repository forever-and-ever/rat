#![expect(
    clippy::float_cmp,
    reason = "counts and probability endpoints use exact comparisons"
)]

use super::beta::beta_quantile_pair;

use std::f64::consts::{FRAC_1_SQRT_2, LN_2, PI, SQRT_2};

use super::beta::beta_cdf_pair;
use super::special::{
    beta_cdf, beta_quantile, beta_survival, digamma, erf, erf_inv, erfc, gamma_cdf, gamma_quantile,
    gamma_quantile_complement, gamma_survival, ln_beta, ln_gamma, log_sum_exp, normal_cdf,
    normal_quantile, xlog1my, xlogy,
};
use super::{positive, probability};

const MAX_COUNT: u64 = (1 << 53) - 1;
const LN_SQRT_2PI: f64 = 0.918_938_533_204_672_8;

// Parameters and count values are carried on the engine's f64 lanes.
#[expect(
    clippy::cast_precision_loss,
    reason = "all count lanes are bounded by MAX_COUNT"
)]
#[inline]
fn real(n: u64) -> f64 {
    n as f64
}

#[expect(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    reason = "callers admit a finite integer in 0..=MAX_COUNT"
)]
#[inline]
fn count(x: f64) -> u64 {
    x as u64
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ScalarSupport {
    Real,
    Positive,
    NonNegative,
    Interval { low: f64, high: f64 },
    Count { upper: Option<u64> },
}

impl ScalarSupport {
    pub fn contains(self, x: f64) -> bool {
        x.is_finite()
            && match self {
                Self::Real => true,
                Self::Positive => x > 0.0,
                Self::NonNegative => x >= 0.0,
                Self::Interval { low, high } => low < x && x < high,
                Self::Count { upper } => {
                    x >= 0.0 && x <= real(upper.unwrap_or(MAX_COUNT)) && x.fract() == 0.0
                }
            }
    }
}

/// Canonical parameters are written to gradient buffers in field order.
#[derive(Clone, Copy, Debug)]
pub enum ScalarFamily<'a> {
    Normal {
        μ: f64,
        σ: f64,
    },
    StudentT {
        ν: f64,
        μ: f64,
        σ: f64,
    },
    Cauchy {
        μ: f64,
        σ: f64,
    },
    LogNormal {
        μ: f64,
        σ: f64,
    },
    Gamma {
        α: f64,
        β: f64,
    },
    InverseGamma {
        α: f64,
        β: f64,
    },
    Exponential {
        λ: f64,
    },
    Weibull {
        k: f64,
        λ: f64,
    },
    Beta {
        α: f64,
        β: f64,
    },
    Uniform {
        low: f64,
        high: f64,
    },
    ScaledBeta {
        α: f64,
        β: f64,
        low: f64,
        high: f64,
    },
    HalfNormal {
        σ: f64,
    },
    HalfStudentT {
        ν: f64,
        σ: f64,
    },
    Bernoulli {
        p: f64,
    },
    Binomial {
        n: u64,
        p: f64,
    },
    BetaBinomial {
        n: u64,
        α: f64,
        β: f64,
    },
    Categorical {
        p: &'a [f64],
    },
    Poisson {
        λ: f64,
    },
    NegativeBinomial {
        μ: f64,
        φ: f64,
    },
    Geometric {
        p: f64,
    },
}

impl ScalarFamily<'_> {
    #[inline]
    pub fn support(self) -> ScalarSupport {
        match self {
            Self::Normal { .. } | Self::StudentT { .. } | Self::Cauchy { .. } => {
                ScalarSupport::Real
            }
            Self::LogNormal { .. }
            | Self::Gamma { .. }
            | Self::InverseGamma { .. }
            | Self::Exponential { .. }
            | Self::Weibull { .. } => ScalarSupport::Positive,
            Self::HalfNormal { .. } | Self::HalfStudentT { .. } => ScalarSupport::NonNegative,
            Self::Beta { .. } => ScalarSupport::Interval {
                low: 0.0,
                high: 1.0,
            },
            Self::Uniform { low, high } | Self::ScaledBeta { low, high, .. } => {
                ScalarSupport::Interval { low, high }
            }
            Self::Bernoulli { .. } => ScalarSupport::Count { upper: Some(1) },
            Self::Binomial { n, .. } | Self::BetaBinomial { n, .. } => {
                ScalarSupport::Count { upper: Some(n) }
            }
            Self::Categorical { p } => ScalarSupport::Count {
                upper: Some(p.len().saturating_sub(1) as u64),
            },
            Self::Poisson { .. } | Self::NegativeBinomial { .. } | Self::Geometric { .. } => {
                ScalarSupport::Count { upper: None }
            }
        }
    }

    #[inline]
    pub fn parameter_count(self) -> usize {
        match self {
            Self::Exponential { .. }
            | Self::HalfNormal { .. }
            | Self::Bernoulli { .. }
            | Self::Poisson { .. }
            | Self::Geometric { .. } => 1,
            Self::Normal { .. }
            | Self::Cauchy { .. }
            | Self::LogNormal { .. }
            | Self::Gamma { .. }
            | Self::InverseGamma { .. }
            | Self::Weibull { .. }
            | Self::Beta { .. }
            | Self::Uniform { .. }
            | Self::HalfStudentT { .. }
            | Self::Binomial { .. }
            | Self::NegativeBinomial { .. } => 2,
            Self::StudentT { .. } | Self::BetaBinomial { .. } => 3,
            Self::ScaledBeta { .. } => 4,
            Self::Categorical { p } => p.len(),
        }
    }

    #[inline]
    pub fn parameters_valid(self) -> bool {
        match self {
            Self::Normal { μ, σ } | Self::Cauchy { μ, σ } | Self::LogNormal { μ, σ } => {
                μ.is_finite() && positive(σ)
            }
            Self::StudentT { ν, μ, σ } => positive(ν) && μ.is_finite() && positive(σ),
            Self::Gamma { α, β } | Self::InverseGamma { α, β } | Self::Beta { α, β } => {
                positive(α) && positive(β)
            }
            Self::Exponential { λ } => positive(λ),
            Self::Weibull { k, λ } => positive(k) && positive(λ),
            Self::Uniform { low, high } => low.is_finite() && positive(high - low),
            Self::ScaledBeta { α, β, low, high } => {
                positive(α) && positive(β) && low.is_finite() && positive(high - low)
            }
            Self::HalfNormal { σ } => positive(σ),
            Self::HalfStudentT { ν, σ } => positive(ν) && positive(σ),
            Self::Bernoulli { p } => probability(p),
            Self::Binomial { n, p } => n <= MAX_COUNT && probability(p),
            Self::BetaBinomial { n, α, β } => n <= MAX_COUNT && positive(α) && positive(β),
            Self::Categorical { p } => {
                p.len() >= 2
                    && p.iter().all(|&value| probability(value))
                    && (p.iter().sum::<f64>() - 1.0).abs() <= 1e-12
            }
            Self::Poisson { λ } => λ.is_finite() && λ >= 0.0,
            Self::NegativeBinomial { μ, φ } => μ.is_finite() && μ >= 0.0 && positive(φ),
            Self::Geometric { p } => p > 0.0 && p <= 1.0,
        }
    }

    #[inline]
    pub fn log_density(self, x: f64) -> f64 {
        self.density::<false>(x, &mut 0.0, &mut [])
    }

    /// Returns the log density. The value adjoint and parameter buffer are
    /// overwritten, with zero in discrete coordinates and NaN off support.
    ///
    /// # Panics
    /// The parameter buffer must have exactly the canonical parameter count.
    #[inline]
    pub fn log_density_gradient(self, x: f64, value: &mut f64, parameters: &mut [f64]) -> f64 {
        assert_eq!(parameters.len(), self.parameter_count());
        self.density::<true>(x, value, parameters)
    }

    #[inline]
    fn density<const GRAD: bool>(self, x: f64, value: &mut f64, parameters: &mut [f64]) -> f64 {
        if !self.parameters_valid() {
            if GRAD {
                *value = f64::NAN;
                parameters.fill(f64::NAN);
            }
            return f64::NAN;
        }
        if !self.support().contains(x) {
            if GRAD {
                *value = f64::NAN;
                parameters.fill(f64::NAN);
            }
            return f64::NEG_INFINITY;
        }

        macro_rules! gradient {
            ($dx:expr; $($dp:expr),* $(,)?) => {{
                if GRAD {
                    *value = $dx;
                    parameters.copy_from_slice(&[$($dp),*]);
                }
            }};
        }

        match self {
            Self::Normal { μ, σ } => {
                let z = (x - μ) / σ;
                gradient!(-z / σ; z / σ, (z * z - 1.0) / σ);
                standard_normal_log_density(z) - σ.ln()
            }
            Self::StudentT { ν, μ, σ } => {
                let z = (x - μ) / σ;
                let radial = StudentRadial::new(ν, z);
                if GRAD {
                    let dz = radial.slope(ν, z);
                    gradient!(dz / σ; radial.dof_gradient(ν), -dz / σ, radial.scale_gradient(ν, σ));
                }
                radial.log_density(ν) - σ.ln()
            }
            Self::Cauchy { μ, σ } => {
                let z = (x - μ) / σ;
                if GRAD {
                    let (slope, radial) = if z.abs() <= 1.0 {
                        let r = 1.0 + z * z;
                        (-2.0 * z / r, (z * z - 1.0) / r)
                    } else {
                        let r = 1.0 / z;
                        let r2 = r * r;
                        (-2.0 * r / (1.0 + r2), (1.0 - r2) / (1.0 + r2))
                    };
                    gradient!(slope / σ; -slope / σ, radial / σ);
                }
                -σ.ln() - PI.ln() - log1p_square(z)
            }
            Self::LogNormal { μ, σ } => {
                let log_x = x.ln();
                let z = (log_x - μ) / σ;
                gradient!((-1.0 - z / σ) / x; z / σ, (z * z - 1.0) / σ);
                standard_normal_log_density(z) - σ.ln() - log_x
            }
            Self::Gamma { α, β } => {
                let log_x = x.ln();
                gradient!((α - 1.0) / x - β; β.ln() + log_x - digamma(α), α / β - x);
                (α - 1.0) * log_x + α * β.ln() - β * x - ln_gamma(α)
            }
            Self::InverseGamma { α, β } => {
                let log_x = x.ln();
                let scaled = β / x;
                gradient!((scaled - α - 1.0) / x; β.ln() - log_x - digamma(α), α / β - 1.0 / x);
                α * β.ln() - ln_gamma(α) - (α + 1.0) * log_x - scaled
            }
            Self::Exponential { λ } => {
                gradient!(-λ; 1.0 / λ - x);
                λ.ln() - λ * x
            }
            Self::Weibull { k, λ } => {
                let log_x = x.ln() - λ.ln();
                let z = (k * log_x).exp();
                gradient!((k - 1.0 - k * z) / x; 1.0 / k + (1.0 - z) * log_x, k * (z - 1.0) / λ);
                k.ln() - λ.ln() + (k - 1.0) * log_x - z
            }
            Self::Beta { α, β } => {
                let log_x = x.ln();
                let log_1mx = (-x).ln_1p();
                if GRAD {
                    let common = digamma(α + β);
                    gradient!((α - 1.0) / x - (β - 1.0) / (1.0 - x);
                        log_x + common - digamma(α), log_1mx + common - digamma(β));
                }
                (α - 1.0) * log_x + (β - 1.0) * log_1mx - ln_beta(α, β)
            }
            Self::Uniform { low, high } => {
                let width = high - low;
                gradient!(0.0; 1.0 / width, -1.0 / width);
                -width.ln()
            }
            Self::ScaledBeta { α, β, low, high } => {
                let width = high - low;
                let log_x = (x - low).ln() - width.ln();
                let log_1mx = (high - x).ln() - width.ln();
                if GRAD {
                    let common = digamma(α + β);
                    let slope = (α - 1.0) / (x - low) - (β - 1.0) / (high - x);
                    gradient!(slope;
                        log_x + common - digamma(α), log_1mx + common - digamma(β),
                        (α + β - 1.0) / width - (α - 1.0) / (x - low),
                        (β - 1.0) / (high - x) - (α + β - 1.0) / width);
                }
                (α - 1.0) * log_x + (β - 1.0) * log_1mx - ln_beta(α, β) - width.ln()
            }
            Self::HalfNormal { σ } => {
                let z = x / σ;
                gradient!(-z / σ; (z * z - 1.0) / σ);
                LN_2 + standard_normal_log_density(z) - σ.ln()
            }
            Self::HalfStudentT { ν, σ } => {
                let z = x / σ;
                let radial = StudentRadial::new(ν, z);
                gradient!(radial.slope(ν, z) / σ; radial.dof_gradient(ν), radial.scale_gradient(ν, σ));
                LN_2 + radial.log_density(ν) - σ.ln()
            }
            Self::Bernoulli { p } => {
                gradient!(0.0; score_ratio(x, p) - score_ratio(1.0 - x, 1.0 - p));
                xlogy(x, p) + xlog1my(1.0 - x, p)
            }
            Self::Binomial { n, p } => {
                let n = real(n);
                gradient!(0.0; 0.0, score_ratio(x, p) - score_ratio(n - x, 1.0 - p));
                ln_choose(n, x) + xlogy(x, p) + xlog1my(n - x, p)
            }
            Self::BetaBinomial { n, α, β } => {
                let n = real(n);
                let a = α + x;
                let b = β + (n - x);
                if GRAD {
                    let common = digamma(α + β) - digamma(a + b);
                    gradient!(0.0; 0.0, digamma(a) - digamma(α) + common, digamma(b) - digamma(β) + common);
                }
                ln_choose(n, x) + ln_beta(a, b) - ln_beta(α, β)
            }
            Self::Categorical { p } => {
                let i = usize::try_from(count(x)).unwrap_or(usize::MAX);
                if GRAD {
                    *value = 0.0;
                    parameters.fill(0.0);
                    parameters[i] = 1.0 / p[i];
                }
                p[i].ln()
            }
            Self::Poisson { λ } => {
                gradient!(0.0; score_ratio(x, λ) - 1.0);
                xlogy(x, λ) - λ - ln_gamma(x + 1.0)
            }
            Self::NegativeBinomial { μ, φ } => {
                let log_p = -(μ / φ).ln_1p();
                let log_q = -(φ / μ).ln_1p();
                if GRAD {
                    let d = μ + φ;
                    gradient!(0.0; score_ratio(x, μ) - (x + φ) / d,
                        digamma(x + φ) - digamma(φ) + log_p + (μ - x) / d);
                }
                let failures = if x == 0.0 { 0.0 } else { x * log_q };
                -((φ + x).ln() + ln_beta(φ, x + 1.0)) + φ * log_p + failures
            }
            Self::Geometric { p } => {
                gradient!(0.0; 1.0 / p - score_ratio(x, 1.0 - p));
                p.ln() + xlog1my(x, p)
            }
        }
    }

    #[inline]
    pub fn cdf(self, x: f64) -> f64 {
        self.tail::<false>(x)
    }

    #[inline]
    pub fn survival(self, x: f64) -> f64 {
        self.tail::<true>(x)
    }

    #[inline]
    fn tail<const UPPER: bool>(self, x: f64) -> f64 {
        if x.is_nan() || !self.parameters_valid() {
            return f64::NAN;
        }
        let (low, high) = match self.support() {
            ScalarSupport::Real => (f64::NEG_INFINITY, f64::INFINITY),
            ScalarSupport::Positive | ScalarSupport::NonNegative => (0.0, f64::INFINITY),
            ScalarSupport::Interval { low, high } => (low, high),
            ScalarSupport::Count { upper } => (0.0, upper.map_or(f64::INFINITY, real)),
        };
        if x < low || x == f64::NEG_INFINITY {
            return f64::from(UPPER);
        }
        if x >= high {
            return f64::from(!UPPER);
        }

        match self {
            Self::Normal { μ, σ } => normal_cdf(tail_sign::<UPPER>((x - μ) / σ)),
            Self::StudentT { ν, μ, σ } => student_tail::<UPPER>(ν, (x - μ) / σ),
            Self::Cauchy { μ, σ } => 1.0_f64.atan2(-tail_sign::<UPPER>((x - μ) / σ)) / PI,
            Self::LogNormal { μ, σ } => normal_cdf(tail_sign::<UPPER>((x.ln() - μ) / σ)),
            Self::Gamma { α, β } => gamma_tail::<UPPER>(α, β * x),
            Self::InverseGamma { α, β } => {
                if UPPER {
                    gamma_cdf(α, β / x)
                } else {
                    gamma_survival(α, β / x)
                }
            }
            Self::Exponential { λ } => exp_tail::<UPPER>(-λ * x),
            Self::Weibull { k, λ } => exp_tail::<UPPER>(-(x / λ).powf(k)),
            Self::Beta { α, β } => beta_tail::<UPPER>(α, β, x),
            Self::Uniform { low, high } => (if UPPER { high - x } else { x - low }) / (high - low),
            Self::ScaledBeta { α, β, low, high } => {
                let width = high - low;
                let t = (x - low) / width;
                let u = (high - x) / width;
                if UPPER {
                    beta_cdf_pair(β, α, u, t)
                } else {
                    beta_cdf_pair(α, β, t, u)
                }
            }
            Self::HalfNormal { σ } => {
                let z = x / σ * FRAC_1_SQRT_2;
                if UPPER { erfc(z) } else { erf(z) }
            }
            Self::HalfStudentT { ν, σ } => {
                let z = x / σ;
                let radial = StudentRadial::new(ν, z);
                if UPPER {
                    student_two_sided_tail(ν, &radial)
                } else {
                    beta_cdf_pair(0.5, 0.5 * ν, radial.fraction, radial.complement)
                }
            }
            Self::Bernoulli { p } => {
                if UPPER {
                    p
                } else {
                    1.0 - p
                }
            }
            Self::Binomial { n, p } => {
                let k = x.floor();
                if UPPER {
                    beta_cdf(k + 1.0, real(n) - k, p)
                } else {
                    beta_survival(k + 1.0, real(n) - k, p)
                }
            }
            Self::BetaBinomial { n, α, β } => {
                beta_binomial_tail::<UPPER>(n, α, β, count(x.floor()))
            }
            Self::Categorical { p } => {
                let k = usize::try_from(count(x.floor())).unwrap_or(usize::MAX);
                let mass = if UPPER { &p[k + 1..] } else { &p[..=k] };
                mass.iter().sum::<f64>().clamp(0.0, 1.0)
            }
            Self::Poisson { λ } => {
                if UPPER {
                    gamma_cdf(x.floor() + 1.0, λ)
                } else {
                    gamma_survival(x.floor() + 1.0, λ)
                }
            }
            Self::NegativeBinomial { μ, φ } => {
                let k = x.floor() + 1.0;
                let p = 1.0 / (1.0 + μ / φ);
                let q = 1.0 / (1.0 + φ / μ);
                if UPPER {
                    if q <= 0.5 {
                        beta_cdf(k, φ, q)
                    } else {
                        beta_survival(φ, k, p)
                    }
                } else if p <= 0.5 {
                    beta_cdf(φ, k, p)
                } else {
                    beta_survival(k, φ, q)
                }
            }
            Self::Geometric { p } => exp_tail::<UPPER>((x.floor() + 1.0) * (-p).ln_1p()),
        }
    }

    #[inline]
    pub fn quantile(self, p: f64) -> f64 {
        if !probability(p) || !self.parameters_valid() {
            return f64::NAN;
        }
        match self {
            Self::Normal { μ, σ } => σ.mul_add(normal_quantile(p), μ),
            Self::StudentT { ν, μ, σ } => {
                let t = student_quantile(ν, (2.0 * p - 1.0).abs(), 2.0 * p.min(1.0 - p));
                σ.mul_add(t.copysign(p - 0.5), μ)
            }
            Self::Cauchy { μ, σ } => {
                let tail = p.min(1.0 - p);
                let t = if tail < 0.25 {
                    1.0 / (PI * tail).tan()
                } else {
                    (PI * (0.5 - tail)).tan()
                };
                σ.mul_add(t.copysign(p - 0.5), μ)
            }
            Self::LogNormal { μ, σ } => σ.mul_add(normal_quantile(p), μ).exp(),
            Self::Gamma { α, β } => gamma_quantile(α, p) / β,
            Self::InverseGamma { α, β } => β / gamma_quantile_complement(α, p),
            Self::Exponential { λ } => -(-p).ln_1p() / λ,
            Self::Weibull { k, λ } => λ * (-(-p).ln_1p()).powf(1.0 / k),
            Self::Beta { α, β } => beta_quantile(α, β, p),
            Self::Uniform { low, high } => interpolate(low, high, p),
            Self::ScaledBeta { α, β, low, high } => {
                interpolate(low, high, beta_quantile(α, β, p))
            }
            Self::HalfNormal { σ } => σ * (SQRT_2 * erf_inv(p)),
            Self::HalfStudentT { ν, σ } => σ * student_quantile(ν, p, 1.0 - p),
            Self::Bernoulli { p: success } => f64::from(p > 1.0 - success),
            Self::Categorical { p: probabilities } => categorical_quantile(probabilities, p),
            Self::BetaBinomial { n, α, β } => beta_binomial_quantile(n, α, β, p),
            Self::Binomial { n, p: 1.0 } => real(n),
            Self::Binomial { p: 0.0, .. }
            | Self::Poisson { λ: 0.0 }
            | Self::NegativeBinomial { μ: 0.0, .. }
            | Self::Geometric { p: 1.0 } => 0.0,
            Self::Binomial { n, .. } => self.count_quantile(p, Some(n)),
            Self::Poisson { .. } | Self::NegativeBinomial { .. } => self.count_quantile(p, None),
            Self::Geometric { p: success } => {
                let k = ((-p).ln_1p() / (-success).ln_1p()).ceil() - 1.0;
                if k > real(MAX_COUNT) {
                    f64::INFINITY
                } else {
                    k.max(0.0)
                }
            }
        }
    }

    fn count_quantile(self, u: f64, upper: Option<u64>) -> f64 {
        if u == 0.0 {
            return 0.0;
        }
        if u == 1.0 {
            return upper.map_or(f64::INFINITY, real);
        }
        let exceeds = |k| {
            if u > 0.5 {
                self.survival(real(k)) <= 1.0 - u
            } else {
                self.cdf(real(k)) >= u
            }
        };
        if exceeds(0) {
            return 0.0;
        }
        let mut lo = 0;
        let mut hi = upper.unwrap_or(1);
        if upper.is_none() {
            while hi < MAX_COUNT && !exceeds(hi) {
                lo = hi;
                hi = hi.saturating_mul(2).min(MAX_COUNT);
            }
            if hi == MAX_COUNT && !exceeds(hi) {
                return f64::INFINITY;
            }
        }
        while hi - lo > 1 {
            let k = u64::midpoint(lo, hi);
            if exceeds(k) { hi = k } else { lo = k }
        }
        real(hi)
    }
}

#[inline]
pub(crate) fn standard_normal_log_density(z: f64) -> f64 {
    (-0.5 * z).mul_add(z, -LN_SQRT_2PI)
}

#[inline]
fn score_ratio(numerator: f64, denominator: f64) -> f64 {
    if numerator == 0.0 {
        0.0
    } else {
        numerator / denominator
    }
}

#[inline]
fn ln_choose(n: f64, k: f64) -> f64 {
    if k == 0.0 || k == n {
        0.0
    } else {
        -(n + 1.0).ln() - ln_beta(k + 1.0, n - k + 1.0)
    }
}

#[inline]
fn tail_sign<const UPPER: bool>(x: f64) -> f64 {
    if UPPER { -x } else { x }
}

#[inline]
fn beta_tail<const UPPER: bool>(a: f64, b: f64, x: f64) -> f64 {
    if UPPER {
        beta_survival(a, b, x)
    } else {
        beta_cdf(a, b, x)
    }
}

#[inline]
fn gamma_tail<const UPPER: bool>(a: f64, x: f64) -> f64 {
    if UPPER {
        gamma_survival(a, x)
    } else {
        gamma_cdf(a, x)
    }
}

#[inline]
fn exp_tail<const UPPER: bool>(log_q: f64) -> f64 {
    if UPPER { log_q.exp() } else { -log_q.exp_m1() }
}

#[inline]
fn interpolate(low: f64, high: f64, p: f64) -> f64 {
    if p <= 0.5 {
        (high - low).mul_add(p, low)
    } else {
        (low - high).mul_add(1.0 - p, high)
    }
}

#[inline]
fn log1p_square(x: f64) -> f64 {
    let x2 = x * x;
    if x2.is_finite() {
        x2.ln_1p()
    } else {
        2.0 * x.abs().ln()
    }
}

struct StudentRadial {
    fraction: f64,
    complement: f64,
    log1p: f64,
}

impl StudentRadial {
    #[inline]
    fn new(ν: f64, z: f64) -> Self {
        let t = z / ν.sqrt();
        let (fraction, complement) = if t.abs() <= 1.0 {
            let zz = t * t;
            (zz / (1.0 + zz), 1.0 / (1.0 + zz))
        } else {
            let r = 1.0 / t;
            let rr = r * r;
            (1.0 / (1.0 + rr), rr / (1.0 + rr))
        };
        Self {
            fraction,
            complement,
            log1p: if t.is_infinite() && z.is_finite() {
                2.0 * z.abs().ln() - ν.ln()
            } else {
                log1p_square(t)
            },
        }
    }

    #[inline]
    fn log_density(&self, ν: f64) -> f64 {
        -0.5 * ν.ln() - ln_beta(0.5 * ν, 0.5) - f64::midpoint(ν, 1.0) * self.log1p
    }

    #[inline]
    fn slope(&self, ν: f64, z: f64) -> f64 {
        if z.abs() <= ν.sqrt() {
            -((ν + 1.0) / ν) * z * self.complement
        } else {
            -((ν + 1.0) / z) * self.fraction
        }
    }

    #[inline]
    fn dof_gradient(&self, ν: f64) -> f64 {
        0.5 * (digamma(f64::midpoint(ν, 1.0)) - digamma(0.5 * ν) - 1.0 / ν - self.log1p)
            + f64::midpoint(ν, 1.0) / ν * self.fraction
    }

    #[inline]
    fn scale_gradient(&self, ν: f64, σ: f64) -> f64 {
        ((ν + 1.0) * self.fraction - 1.0) / σ
    }
}

#[inline]
fn student_two_sided_tail(ν: f64, radial: &StudentRadial) -> f64 {
    if radial.complement < f64::MIN_POSITIVE {
        let a = 0.5 * ν;
        // The first term of the incomplete-beta series is exact to binary64
        // precision here. The beta coordinate can underflow before the CDF.
        (-a * radial.log1p - (ln_beta(a, 0.5) + a.ln())).exp()
    } else {
        beta_cdf_pair(0.5 * ν, 0.5, radial.complement, radial.fraction)
    }
}

#[inline]
fn student_tail<const UPPER: bool>(ν: f64, z: f64) -> f64 {
    let radial = StudentRadial::new(ν, z);
    if radial.fraction < 0.5 {
        let central = beta_cdf_pair(0.5, 0.5 * ν, radial.fraction, radial.complement);
        0.5 + 0.5 * central.copysign(tail_sign::<UPPER>(z))
    } else {
        let q = 0.5 * student_two_sided_tail(ν, &radial);
        if tail_sign::<UPPER>(z) <= 0.0 {
            q
        } else {
            1.0 - q
        }
    }
}

#[inline]
fn student_quantile(ν: f64, central: f64, tail: f64) -> f64 {
    // Invert the central probability near zero and the tail near infinity.
    let a = 0.5 * ν;
    if central <= 0.5 {
        let (w, v) = beta_quantile_pair(0.5, a, central);
        if w < f64::MIN_POSITIVE && central > 0.0 {
            // The squared quantile can underflow before the quantile itself.
            (0.5 * ν.ln() + central.ln() + ln_beta(0.5, a) - LN_2).exp()
        } else {
            ν.sqrt() * w.sqrt() / v.sqrt()
        }
    } else {
        let (w, v) = beta_quantile_pair(a, 0.5, tail);
        if w < f64::MIN_POSITIVE && tail > 0.0 {
            let log_w = (tail.ln() + ln_beta(a, 0.5) + a.ln()) / a;
            (0.5 * (ν.ln() - log_w)).exp()
        } else {
            ν.sqrt() * v.sqrt() / w.sqrt()
        }
    }
}

fn categorical_quantile(probabilities: &[f64], p: f64) -> f64 {
    let mut cumulative = 0.0;
    let mut last = 0;
    for (i, &mass) in probabilities.iter().enumerate() {
        if mass != 0.0 {
            last = i as u64;
            cumulative += mass;
            if cumulative >= p {
                break;
            }
        }
    }
    real(last)
}

struct BetaBinomialMass {
    n: f64,
    a: f64,
    b: f64,
    k: f64,
    log_mass: f64,
}

impl BetaBinomialMass {
    fn new<const UPPER: bool>(n: u64, a: f64, b: f64) -> Self {
        let n = real(n);
        let (a, b) = if UPPER { (b, a) } else { (a, b) };
        Self {
            n,
            a,
            b,
            k: 0.0,
            log_mass: ln_beta(a, b + n) - ln_beta(a, b),
        }
    }
}

impl Iterator for BetaBinomialMass {
    type Item = f64;

    fn next(&mut self) -> Option<Self::Item> {
        if self.k > self.n {
            return None;
        }
        let log_mass = self.log_mass;
        let failures = self.n - self.k;
        if failures > 0.0 {
            self.log_mass += (failures / (self.k + 1.0)).ln()
                + ((self.k + self.a) / ((failures - 1.0) + self.b)).ln();
        }
        self.k += 1.0;
        Some(log_mass)
    }
}

fn beta_binomial_tail<const UPPER: bool>(n: u64, a: f64, b: f64, k: u64) -> f64 {
    let end = if UPPER { n - k } else { k + 1 };
    let Ok(end) = usize::try_from(end) else {
        return f64::NAN;
    };
    BetaBinomialMass::new::<UPPER>(n, a, b)
        .take(end)
        .fold(f64::NEG_INFINITY, |sum, mass| log_sum_exp(&[sum, mass]))
        .exp()
        .min(1.0)
}

fn beta_binomial_quantile(n: u64, a: f64, b: f64, p: f64) -> f64 {
    if p == 0.0 || n == 0 {
        return 0.0;
    }
    if p == 1.0 {
        return real(n);
    }
    let upper = p > 0.5;
    let (mut mass, goal) = if upper {
        (BetaBinomialMass::new::<true>(n, a, b), (-p).ln_1p())
    } else {
        (BetaBinomialMass::new::<false>(n, a, b), p.ln())
    };
    let mut cumulative = f64::NEG_INFINITY;
    for (i, log_p) in (&mut mass).enumerate() {
        cumulative = log_sum_exp(&[cumulative, log_p]);
        if upper && cumulative > goal {
            return real(n - i as u64);
        }
        if !upper && cumulative >= goal {
            return real(i as u64);
        }
    }
    if upper { 0.0 } else { real(n) }
}
