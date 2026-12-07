use crate::{
    check::Family,
    metalog::{Bounds, Metalog},
    numeric::{
        JointFamily, ScalarFamily,
        transform::{JointSupport, ScalarTransform},
    },
    program::Kernel,
};

use super::{count, unsigned};

#[derive(Clone, Debug)]
pub(super) struct FamilySpec {
    pub family: Family,
    pub event: usize,
    pub levels: Box<[f64]>,
}

impl FamilySpec {
    pub fn joint(&self) -> Option<JointSupport> {
        match self.family {
            Family::Dirichlet => Some(JointSupport::Simplex(self.event)),
            Family::Lkj => Some(JointSupport::CorrelationCholesky(self.event)),
            Family::MvNormal => Some(JointSupport::Real(self.event)),
            _ => None,
        }
    }

    fn scalar<'a>(&self, p: &'a [f64]) -> Option<ScalarFamily<'a>> {
        let family = match self.family {
            Family::Normal => ScalarFamily::Normal { μ: p[0], σ: p[1] },
            Family::StudentT => ScalarFamily::StudentT {
                ν: p[0],
                μ: p[1],
                σ: p[2],
            },
            Family::Cauchy => ScalarFamily::Cauchy { μ: p[0], σ: p[1] },
            Family::LogNormal => ScalarFamily::LogNormal { μ: p[0], σ: p[1] },
            Family::Gamma => ScalarFamily::Gamma { α: p[0], β: p[1] },
            Family::InverseGamma => ScalarFamily::InverseGamma { α: p[0], β: p[1] },
            Family::Exponential => ScalarFamily::Exponential { λ: p[0] },
            Family::Weibull => ScalarFamily::Weibull { k: p[0], λ: p[1] },
            Family::Beta => ScalarFamily::Beta { α: p[0], β: p[1] },
            Family::Uniform => ScalarFamily::Uniform {
                low: p[0],
                high: p[1],
            },
            Family::Pert => ScalarFamily::ScaledBeta {
                α: p[0],
                β: p[1],
                low: p[2],
                high: p[3],
            },
            Family::HalfNormal => ScalarFamily::HalfNormal { σ: p[0] },
            Family::HalfStudentT => ScalarFamily::HalfStudentT { ν: p[0], σ: p[1] },
            Family::Bernoulli => ScalarFamily::Bernoulli { p: p[0] },
            Family::Binomial => ScalarFamily::Binomial {
                n: unsigned(p[0])?,
                p: p[1],
            },
            Family::BetaBinomial => ScalarFamily::BetaBinomial {
                n: unsigned(p[0])?,
                α: p[1],
                β: p[2],
            },
            Family::Categorical => ScalarFamily::Categorical { p },
            Family::Poisson => ScalarFamily::Poisson { λ: p[0] },
            Family::NegativeBinomial => ScalarFamily::NegativeBinomial { μ: p[0], φ: p[1] },
            Family::Geometric => ScalarFamily::Geometric { p: p[0] },
            Family::Dirichlet | Family::Lkj | Family::MvNormal => return None,
        };
        Some(family)
    }

    fn joint_family<'a>(&self, p: &'a [f64]) -> JointFamily<'a> {
        match self.family {
            Family::Dirichlet => JointFamily::Dirichlet { α: p },
            Family::Lkj => JointFamily::Lkj {
                η: p[0],
                dimension: self.event,
            },
            _ => JointFamily::MvNormal {
                μ: &p[..self.event],
                σ: &p[self.event..2 * self.event],
                lower: &p[2 * self.event..],
            },
        }
    }

    #[expect(clippy::float_cmp, reason = "LevelId occupies integer lanes")]
    fn index(&self, x: f64) -> f64 {
        if self.levels.is_empty() {
            x
        } else {
            self.levels
                .iter()
                .position(|&level| level == x)
                .map_or(-1.0, count)
        }
    }

    fn value(&self, x: f64) -> f64 {
        if self.levels.is_empty() {
            x
        } else {
            unsigned(x)
                .and_then(|i| usize::try_from(i).ok())
                .and_then(|i| self.levels.get(i))
                .copied()
                .unwrap_or(f64::NAN)
        }
    }
}

#[derive(Clone, Debug)]
pub(super) enum Probability {
    Density(FamilySpec),
    Quantile {
        spec: FamilySpec,
        innovations: usize,
    },
    Metalog(Metalog),
    MetalogDensity(Metalog),
    MetalogUniformDensity(Metalog),
}

impl Kernel for Probability {
    fn scratch(&self) -> usize {
        match self {
            Self::Density(spec) | Self::Quantile { spec, .. }
                if spec.family == Family::MvNormal =>
            {
                spec.event
            }
            _ => 0,
        }
    }

    fn forward(&self, x: &[f64], out: &mut [f64], scratch: &mut [f64]) {
        match self {
            Self::Density(spec) => {
                let len = spec.joint().map_or(1, JointSupport::constrained_len);
                let (value, p) = x.split_at(len);
                let density = if spec.joint().is_some() {
                    spec.joint_family(p).log_density(value, scratch)
                } else {
                    spec.scalar(p).map_or(f64::NEG_INFINITY, |family| {
                        family.log_density(spec.index(value[0]))
                    })
                };
                out[0] = if density.is_nan() {
                    f64::NEG_INFINITY
                } else {
                    density
                };
            }
            Self::Quantile { spec, innovations } => {
                let (u, p) = x.split_at(*innovations);
                if spec.joint().is_some() {
                    spec.joint_family(p).quantile(u, out, scratch);
                } else {
                    out[0] = spec
                        .scalar(p)
                        .map_or(f64::NAN, |f| spec.value(f.quantile(u[0])));
                }
            }
            Self::Metalog(fit) => out[0] = fit.quantile(x[0]).unwrap_or(f64::NAN),
            Self::MetalogDensity(fit) => out[0] = metalog_density(fit, x[0]),
            Self::MetalogUniformDensity(fit) => {
                out[0] = fit
                    .derivative(x[0])
                    .map_or(f64::NEG_INFINITY, |slope| -slope.ln());
            }
        }
    }

    fn reverse(
        &self,
        x: &[f64],
        _: &[f64],
        upstream: &[f64],
        grad: &mut [f64],
        scratch: &mut [f64],
    ) {
        match self {
            Self::Density(spec) => {
                let len = spec.joint().map_or(1, JointSupport::constrained_len);
                let (value, p) = x.split_at(len);
                let (value_grad, parameter_grad) = grad.split_at_mut(len);
                let lp = if spec.joint().is_some() {
                    spec.joint_family(p).log_density_gradient(
                        value,
                        value_grad,
                        parameter_grad,
                        scratch,
                    )
                } else if let Some(family) = spec.scalar(p) {
                    family.log_density_gradient(
                        spec.index(value[0]),
                        &mut value_grad[0],
                        parameter_grad,
                    )
                } else {
                    f64::NEG_INFINITY
                };
                if lp.is_finite() {
                    for slope in grad {
                        *slope *= upstream[0];
                    }
                } else {
                    grad.fill(0.0);
                }
            }
            Self::Metalog(fit) => grad[0] = upstream[0] * fit.derivative(x[0]).unwrap_or(f64::NAN),
            Self::Quantile { .. } | Self::MetalogDensity(_) | Self::MetalogUniformDensity(_) => {
                grad.fill(0.0);
            }
        }
    }
}

fn metalog_density(fit: &Metalog, x: f64) -> f64 {
    let inside = match fit.bounds() {
        Bounds::Unbounded => x.is_finite(),
        Bounds::Lower(low) => x > low,
        Bounds::Upper(high) => x < high,
        Bounds::Both { low, high } => x > low && x < high,
    };
    if !inside {
        return f64::NEG_INFINITY;
    }
    let (mut low, mut high) = (0.0_f64, 1.0_f64);
    loop {
        let mid = low.midpoint(high);
        let Some((value, derivative)) = fit.evaluate(mid) else {
            return f64::NEG_INFINITY;
        };
        if mid <= low || mid >= high || (value - x).abs() <= f64::EPSILON * x.abs() {
            return -derivative.ln();
        }
        if value < x {
            low = mid;
        } else {
            high = mid;
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Parametrization {
    Identity,
    Positive,
    Interval,
    Joint(JointSupport),
}

impl Parametrization {
    fn scalar(self, x: &[f64]) -> ScalarTransform {
        match self {
            Self::Interval => ScalarTransform::Interval {
                low: x[1],
                high: x[2],
            },
            Self::Positive => ScalarTransform::Exp,
            Self::Identity | Self::Joint(_) => ScalarTransform::Identity,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Transform {
    Constrain(Parametrization),
    Unconstrain(Parametrization),
}

// The final output lane of Constrain is the log Jacobian.
impl Kernel for Transform {
    fn forward(&self, x: &[f64], out: &mut [f64], _: &mut [f64]) {
        match *self {
            Self::Constrain(Parametrization::Joint(support)) => {
                let (jac, value) = out.split_last_mut().unwrap_or_else(|| unreachable!());
                *jac = support.constrain(x, value);
            }
            Self::Constrain(support) => {
                let point = support.scalar(x).constrain(x[0]);
                out.copy_from_slice(&[point.value, point.log_jacobian]);
            }
            Self::Unconstrain(Parametrization::Joint(support)) => support.unconstrain(x, out),
            Self::Unconstrain(support) => out[0] = support.scalar(x).unconstrain(x[0]),
        }
    }

    fn reverse(&self, x: &[f64], out: &[f64], upstream: &[f64], grad: &mut [f64], _: &mut [f64]) {
        match *self {
            Self::Constrain(Parametrization::Joint(support)) => {
                let width = support.constrained_len();
                support.pullback(x, &out[..width], &upstream[..width], upstream[width], grad);
            }
            Self::Constrain(support) => {
                let gradient = support.scalar(x).pullback(x[0], upstream[0], upstream[1]);
                grad[0] = gradient.coordinate;
                if matches!(support, Parametrization::Interval) {
                    grad[1] = gradient.low;
                    grad[2] = gradient.high;
                }
            }
            Self::Unconstrain(_) => grad.fill(0.0),
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct Noncentred(FamilySpec);

impl Noncentred {
    pub fn new(spec: &FamilySpec) -> Self {
        Self(spec.clone())
    }

    fn location_scale(&self, p: &[f64]) -> (usize, usize) {
        let offset = usize::from(self.0.family == Family::StudentT);
        (offset, (offset + 1).min(p.len() - 1))
    }

    pub fn standardized(&self) -> FamilySpec {
        let mut spec = self.0.clone();
        if spec.family == Family::LogNormal {
            spec.family = Family::Normal;
        }
        spec
    }
}

// Maps a standardized coordinate to the original support. An invalid scale
// must invalidate the factor even when no observation uses the physical value.
impl Kernel for Noncentred {
    fn forward(&self, x: &[f64], out: &mut [f64], _: &mut [f64]) {
        let (p, coordinate) = (&x[1..], x[0]);
        let (location, scale) = self.location_scale(p);
        let valid = self.0.scalar(p).is_some_and(ScalarFamily::parameters_valid);
        let physical = p[scale].mul_add(coordinate, p[location]);
        out[0] = if !valid {
            f64::NAN
        } else if self.0.family == Family::LogNormal {
            physical.exp()
        } else {
            physical
        };
        out[1] = if out[0].is_finite() {
            0.0
        } else {
            f64::NEG_INFINITY
        };
    }

    fn reverse(&self, x: &[f64], out: &[f64], upstream: &[f64], grad: &mut [f64], _: &mut [f64]) {
        grad.fill(0.0);
        if upstream[0] != 0.0 {
            let p = &x[1..];
            let (location, scale) = self.location_scale(p);
            let slope = if self.0.family == Family::LogNormal {
                upstream[0] * out[0]
            } else {
                upstream[0]
            };
            grad[0] = slope * p[scale];
            grad[1 + location] = slope;
            grad[1 + scale] = slope * x[0];
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct Dominance {
    base: SupportKernel,
    modified: SupportKernel,
    split: usize,
}

#[derive(Clone, Debug)]
enum SupportKernel {
    Parametric(FamilySpec),
    Metalog(Bounds),
}

impl Dominance {
    pub(super) fn check(
        program: &mut crate::program::Program,
        base: &super::assembly::ModelFamily,
        modified: &super::assembly::ModelFamily,
        outer: &[crate::program::Axis],
    ) -> Result<crate::program::Value, super::Error> {
        use super::assembly::ModelFamily;

        fn unpack(
            family: &ModelFamily,
        ) -> (
            SupportKernel,
            &[(crate::program::Value, Option<crate::program::Axis>)],
        ) {
            match family {
                ModelFamily::Parametric {
                    spec, parameters, ..
                } => (SupportKernel::Parametric(spec.clone()), parameters),
                ModelFamily::Metalog(fit) => (SupportKernel::Metalog(fit.bounds()), &[]),
            }
        }

        let (base, from) = unpack(base);
        let (modified, to) = unpack(modified);
        let mut split = 0;
        for &(_, axis) in from {
            split += axis.and_then(|axis| program.extent(axis)).unwrap_or(1);
        }
        let args = from.iter().chain(to).copied().collect::<Vec<_>>();
        Ok(program.map(
            Self {
                base,
                modified,
                split,
            },
            &args,
            outer,
            None,
        )?)
    }
}

impl Kernel for Dominance {
    fn forward(&self, args: &[f64], out: &mut [f64], _: &mut [f64]) {
        let (from, to) = args.split_at(self.split);
        let contained = match (&self.base, &self.modified) {
            (SupportKernel::Parametric(base), SupportKernel::Parametric(modified)) => {
                if base.joint().is_some() {
                    base.joint() == modified.joint()
                        && base.joint_family(from).parameters_valid()
                        && modified.joint_family(to).parameters_valid()
                } else {
                    base.levels == modified.levels
                        && base.scalar(from).zip(modified.scalar(to)).is_some_and(
                            |(base, modified)| crate::readout::support_contains(base, modified),
                        )
                }
            }
            (SupportKernel::Metalog(base), SupportKernel::Metalog(modified)) => {
                let (low, high) = range(*base);
                let (lo, hi) = range(*modified);
                low <= lo && hi <= high
            }
            (SupportKernel::Parametric(base), SupportKernel::Metalog(modified)) => {
                base.scalar(from).is_some_and(|family| {
                    family.parameters_valid() && within(family, *modified, false)
                })
            }
            (SupportKernel::Metalog(base), SupportKernel::Parametric(modified)) => modified
                .scalar(to)
                .is_some_and(|family| family.parameters_valid() && within(family, *base, true)),
        };
        out[0] = f64::from(contained);
    }
}

fn range(bounds: Bounds) -> (f64, f64) {
    match bounds {
        Bounds::Unbounded => (f64::NEG_INFINITY, f64::INFINITY),
        Bounds::Lower(low) => (low, f64::INFINITY),
        Bounds::Upper(high) => (f64::NEG_INFINITY, high),
        Bounds::Both { low, high } => (low, high),
    }
}

fn within(family: ScalarFamily<'_>, bounds: Bounds, metalog_is_base: bool) -> bool {
    use crate::numeric::ScalarSupport;
    let (low, high) = match family.support() {
        ScalarSupport::Real => range(Bounds::Unbounded),
        ScalarSupport::Positive | ScalarSupport::NonNegative => range(Bounds::Lower(0.0)),
        ScalarSupport::Interval { low, high } => (low, high),
        ScalarSupport::Count { .. } => return false,
    };
    let (lo, hi) = range(bounds);
    if metalog_is_base {
        lo <= low && high <= hi
    } else {
        low <= lo && hi <= high
    }
}
