use crate::numeric::{ScalarFamily, ScalarSupport};

/// Tests whether a candidate kernel puts any mass outside a valid base kernel.
pub fn support_contains(base: ScalarFamily<'_>, candidate: ScalarFamily<'_>) -> bool {
    use ScalarFamily::Categorical;

    if !base.parameters_valid() || !candidate.parameters_valid() {
        return false;
    }
    match (base, candidate) {
        (Categorical { p: base }, Categorical { p: candidate }) => {
            base.len() == candidate.len()
                && base
                    .iter()
                    .zip(candidate)
                    .all(|(a, b)| *b <= 0.0 || *a > 0.0)
        }
        (Categorical { .. }, _) | (_, Categorical { .. }) => false,
        _ => match (support(base), support(candidate)) {
            (
                KernelSupport::Continuous { lower: a, upper: b },
                KernelSupport::Continuous { lower: c, upper: d },
            ) => a <= c && d <= b,
            (
                KernelSupport::Count { lower: a, upper: b },
                KernelSupport::Count { lower: c, upper: d },
            ) => {
                c >= a
                    && match (b, d) {
                        (None, _) => true,
                        (Some(b), Some(d)) => d <= b,
                        (Some(_), None) => false,
                    }
            }
            _ => false,
        },
    }
}

enum KernelSupport {
    Continuous { lower: f64, upper: f64 },
    Count { lower: u64, upper: Option<u64> },
}

fn support(kernel: ScalarFamily<'_>) -> KernelSupport {
    use ScalarFamily::{Bernoulli, Binomial, Geometric, NegativeBinomial, Poisson};

    let point = |x| KernelSupport::Count {
        lower: x,
        upper: Some(x),
    };
    match kernel {
        Bernoulli { p } | Binomial { p, .. } if p <= 0.0 => point(0),
        Binomial { n, p } if p >= 1.0 => point(n),
        Bernoulli { p } if p >= 1.0 => point(1),
        Geometric { p } if p >= 1.0 => point(0),
        Poisson { λ } | NegativeBinomial { μ: λ, .. } if λ <= 0.0 => point(0),
        _ => match kernel.support() {
            ScalarSupport::Real => KernelSupport::Continuous {
                lower: f64::NEG_INFINITY,
                upper: f64::INFINITY,
            },
            // Both kinds are absolutely continuous and differ only at zero.
            ScalarSupport::Positive | ScalarSupport::NonNegative => KernelSupport::Continuous {
                lower: 0.0,
                upper: f64::INFINITY,
            },
            ScalarSupport::Interval { low, high } => KernelSupport::Continuous {
                lower: low,
                upper: high,
            },
            ScalarSupport::Count { upper } => KernelSupport::Count { lower: 0, upper },
        },
    }
}
