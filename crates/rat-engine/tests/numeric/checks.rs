#![expect(
    clippy::many_single_char_names,
    reason = "indexed coordinates and statistical parameters use conventional mathematical names"
)]

use std::cmp::Ordering;

use crate::numeric::special::{
    beta_cdf, beta_quantile, beta_survival, digamma, erf, erf_inv, erfc, erfc_inv, expm1,
    gamma_cdf, gamma_quantile, gamma_quantile_complement, gamma_survival, inv_logit, ln_beta,
    ln_gamma, log_sum_exp, log1p, log1p_exp, logit, normal_cdf, normal_quantile,
};
use crate::numeric::transform::{JointSupport, ScalarTransform};
use crate::numeric::{JointFamily, ScalarFamily, UniformStream};

fn fixture(table: &str) -> impl Iterator<Item = (&str, Vec<f64>, Vec<f64>)> {
    let parse = |field: &str| -> Vec<f64> {
        field
            .split_whitespace()
            .filter_map(|word| word.parse().ok())
            .collect()
    };
    table
        .lines()
        .filter(|line| !line.starts_with('#'))
        .filter_map(move |line| {
            let (name, rest) = line.split_once('\t')?;
            let (args, expected) = rest.split_once('\t')?;
            Some((name, parse(args), parse(expected)))
        })
}

fn special(name: &str, x: &[f64]) -> f64 {
    match (name, x) {
        ("ln_gamma", [x]) => ln_gamma(*x),
        ("digamma", [x]) => digamma(*x),
        ("ln_beta", [a, b]) => ln_beta(*a, *b),
        ("beta_cdf", [a, b, x]) => beta_cdf(*a, *b, *x),
        ("beta_survival", [a, b, x]) => beta_survival(*a, *b, *x),
        ("beta_quantile", [a, b, p]) => beta_quantile(*a, *b, *p),
        ("gamma_cdf", [a, x]) => gamma_cdf(*a, *x),
        ("gamma_survival", [a, x]) => gamma_survival(*a, *x),
        ("gamma_quantile", [a, p]) => gamma_quantile(*a, *p),
        ("gamma_quantile_complement", [a, p]) => gamma_quantile_complement(*a, *p),
        ("erf", [x]) => erf(*x),
        ("erfc", [x]) => erfc(*x),
        ("erf_inv", [x]) => erf_inv(*x),
        ("erfc_inv", [x]) => erfc_inv(*x),
        ("normal_cdf", [x]) => normal_cdf(*x),
        ("normal_quantile", [p]) => normal_quantile(*p),
        ("log1p", [x]) => log1p(*x),
        ("expm1", [x]) => expm1(*x),
        ("log1p_exp", [x]) => log1p_exp(*x),
        ("logit", [p]) => logit(*p),
        ("inv_logit", [x]) => inv_logit(*x),
        ("log_sum_exp", x) => log_sum_exp(x),
        _ => f64::NAN,
    }
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the fixtures give exact nonnegative counts"
)]
fn scalar<'a>(name: &str, x: &'a [f64]) -> Option<ScalarFamily<'a>> {
    Some(match (name, x) {
        ("normal", &[μ, σ]) => ScalarFamily::Normal { μ, σ },
        ("student_t", &[ν, μ, σ]) => ScalarFamily::StudentT { ν, μ, σ },
        ("cauchy", &[μ, σ]) => ScalarFamily::Cauchy { μ, σ },
        ("log_normal", &[μ, σ]) => ScalarFamily::LogNormal { μ, σ },
        ("gamma", &[α, β]) => ScalarFamily::Gamma { α, β },
        ("inverse_gamma", &[α, β]) => ScalarFamily::InverseGamma { α, β },
        ("exponential", &[λ]) => ScalarFamily::Exponential { λ },
        ("weibull", &[k, λ]) => ScalarFamily::Weibull { k, λ },
        ("beta", &[α, β]) => ScalarFamily::Beta { α, β },
        ("uniform", &[low, high]) => ScalarFamily::Uniform { low, high },
        ("scaled_beta", &[α, β, low, high]) => ScalarFamily::ScaledBeta { α, β, low, high },
        ("half_normal", &[σ]) => ScalarFamily::HalfNormal { σ },
        ("half_student_t", &[ν, σ]) => ScalarFamily::HalfStudentT { ν, σ },
        ("bernoulli", &[p]) => ScalarFamily::Bernoulli { p },
        ("binomial", &[n, p]) => ScalarFamily::Binomial { n: n as u64, p },
        ("beta_binomial", &[n, α, β]) => ScalarFamily::BetaBinomial {
            n: n as u64, α, β
        },
        ("categorical", p) => ScalarFamily::Categorical { p },
        ("poisson", &[λ]) => ScalarFamily::Poisson { λ },
        ("negative_binomial", &[μ, φ]) => ScalarFamily::NegativeBinomial { μ, φ },
        ("geometric", &[p]) => ScalarFamily::Geometric { p },
        _ => return None,
    })
}

fn check_close(errors: &mut Vec<String>, case: &str, got: f64, expected: f64, rel: f64, abs: f64) {
    let tolerance = rel * expected.abs() + abs;
    if (got - expected)
        .abs()
        .partial_cmp(&tolerance)
        .is_none_or(Ordering::is_gt)
    {
        errors.push(format!(
            "{case}: {got:.17e} ≠ {expected:.17e} (tol {tolerance:e})"
        ));
    }
}

fn assert_no_errors(errors: &[String]) {
    assert!(
        errors.is_empty(),
        "{} failures:\n{}",
        errors.len(),
        errors[..errors.len().min(40)].join("\n")
    );
}

#[test]
fn special_functions_and_quantiles_match_mpmath() {
    let mut errors = Vec::new();
    for (name, args, expected) in fixture(include_str!("special.tsv")) {
        let abs = match name {
            "digamma" | "ln_gamma" | "logit" | "ln_beta" => 8e-15,
            _ => 0.0,
        };
        check_close(
            &mut errors,
            &format!("{name}{args:?}"),
            special(name, &args),
            expected[0],
            3e-11,
            abs,
        );
    }
    for (name, args, expected) in fixture(include_str!("scalar.tsv")) {
        let Some((&p, args)) = args.split_last() else {
            continue;
        };
        let family = scalar(name, args);
        let got = family.map_or(f64::NAN, |family| family.quantile(p));
        let case = format!("{name}{args:?} at {p}");
        check_close(&mut errors, &case, got, expected[0], 5e-11, 0.0);
        if let Some(family) = family {
            // Check both probability tails at the oracle quantile when changing
            // the last-place bit of x cannot swamp the probability.
            let x = expected[0];
            let dx = x.next_up() - x;
            let cdf = family.cdf(x);
            let survival = family.survival(x);
            check_close(
                &mut errors,
                &format!("{case} complementary tails"),
                cdf + survival,
                1.0,
                1e-10,
                0.0,
            );
            if family.support().transform().is_none() {
                assert!(
                    cdf + 1e-10 >= p && family.cdf(x - 1.0) <= p + 1e-10,
                    "{case}"
                );
            } else if family.support().contains(x) && dx * family.log_density(x).exp() < 1e-12 {
                check_close(&mut errors, &format!("{case} CDF"), cdf, p, 5e-10, 1e-12);
            }
        }
    }
    for (name, uniforms, expected) in fixture(include_str!("joint.tsv")) {
        let family = match name {
            "dirichlet" => JointFamily::Dirichlet {
                α: &[0.3, 1.5, 4.0],
            },
            "lkj" => JointFamily::Lkj {
                η: 1.2,
                dimension: 3,
            },
            "mv_normal" => JointFamily::MvNormal {
                μ: &[2.0, -1.0, 0.0],
                σ: &[1.0, 2.0, 0.5],
                lower: &[1.0, 0.6, 0.8, -0.8, 0.36, 0.48],
            },
            _ => {
                errors.push(format!("unknown joint fixture {name}"));
                continue;
            }
        };
        let mut scratch = vec![0.0; family.scratch_len()];
        let mut event = vec![0.0; family.support().constrained_len()];
        let mut inverse = vec![0.0; family.uniform_count()];
        assert!(
            family.quantile(&uniforms, &mut event, &mut scratch),
            "{name}"
        );
        assert!(
            family.conditional_cdf(&expected, &mut inverse, &mut scratch),
            "{name}"
        );
        for (got, expected) in event.into_iter().zip(expected) {
            check_close(&mut errors, name, got, expected, 5e-11, 0.0);
        }
        for (got, expected) in inverse.into_iter().zip(uniforms) {
            check_close(&mut errors, name, got, expected, 5e-11, 0.0);
        }
    }
    assert_no_errors(&errors);
}

fn gradient_check(
    errors: &mut Vec<String>,
    name: &str,
    x: &[f64],
    g: &[f64],
    range: impl IntoIterator<Item = usize>,
    mut objective: impl FnMut(&[f64]) -> f64,
) {
    let mut probe = x.to_vec();
    for i in range {
        let dx = 2e-5 * x[i].abs().max(1.0);
        probe[i] += dx;
        let upper = objective(&probe);
        probe[i] -= 2.0 * dx;
        let lower = objective(&probe);
        probe[i] = x[i];
        check_close(
            errors,
            &format!("{name}[{i}] {x:?}"),
            g[i],
            (upper - lower) / (2.0 * dx),
            4e-6,
            5e-8,
        );
    }
}

fn scalar_gradient(errors: &mut Vec<String>, uniform: impl Fn(u64) -> f64) {
    let r = uniform(0);
    let q = uniform(1);
    let a = 0.35 + 5.0 * r;
    let b = 0.4 + 4.0 * q;
    let p = 0.05 + 0.9 * uniform(2);
    let μ = 5.0 * uniform(3) - 2.0;
    let x = 0.3 + 5.0 * uniform(4);
    let discrete = (12.0 * uniform(5)).floor();
    let low = x - 1.0;
    let high = x + 3.0;
    let trials: [(&str, &[f64], f64, usize); 19] = [
        ("normal", &[μ, b], x, 0),
        ("student_t", &[a, μ, b], x, 0),
        ("cauchy", &[μ, b], x, 0),
        ("log_normal", &[μ, b], x, 0),
        ("gamma", &[a, b], x, 0),
        ("inverse_gamma", &[a, b], x, 0),
        ("exponential", &[a], x, 0),
        ("weibull", &[a, b], x, 0),
        ("beta", &[a, b], p, 0),
        ("uniform", &[low, high], x, 0),
        ("scaled_beta", &[a, b, low, high], x, 0),
        ("half_normal", &[b], x, 0),
        ("half_student_t", &[a, b], x, 0),
        ("bernoulli", &[p], discrete % 2.0, 0),
        ("binomial", &[13.0, p], discrete, 1),
        ("beta_binomial", &[13.0, a, b], discrete, 1),
        ("poisson", &[a], discrete, 0),
        ("negative_binomial", &[b, a], discrete, 0),
        ("geometric", &[p], discrete, 0),
    ];
    for (name, parameters, x, first) in trials {
        let Some(family) = scalar(name, parameters) else {
            continue;
        };
        let mut x_gradient = 0.0;
        let mut parameter_gradient = [0.0; 4];
        let dp = &mut parameter_gradient[..parameters.len()];
        family.log_density_gradient(x, &mut x_gradient, dp);
        gradient_check(errors, name, parameters, dp, first..dp.len(), |params| {
            scalar(name, params).map_or(f64::NAN, |family| family.log_density(x))
        });
        if family.support().transform().is_some() {
            gradient_check(errors, name, &[x], &[x_gradient], 0..1, |x| {
                family.log_density(x[0])
            });
        } else {
            assert_eq!(x_gradient, 0.0);
            assert!(dp[..first].iter().all(|&d| d == 0.0));
        }
    }
    let probabilities = [p, 0.45 * (1.0 - p), 0.55 * (1.0 - p)];
    let mut dp = [0.0; 3];
    let mut dx = 0.0;
    let x = discrete % 3.0;
    ScalarFamily::Categorical { p: &probabilities }.log_density_gradient(x, &mut dx, &mut dp);
    assert_eq!(dx, 0.0);
    let g = [dp[0] - dp[2], dp[1] - dp[2]];
    gradient_check(errors, "categorical", &probabilities[..2], &g, 0..2, |y| {
        ScalarFamily::Categorical {
            p: &[y[0], y[1], 1.0 - y[0] - y[1]],
        }
        .log_density(x)
    });
}

fn joint_gradient(errors: &mut Vec<String>, uniform: impl Fn(u64) -> f64) {
    let mut coords = [0.0; 3];
    let mut scale = [0.0; 3];
    let mut shape = [0.0; 3];
    let mut mean = [0.0; 3];
    for (i, (coord, (scale, (shape, mean)))) in coords
        .iter_mut()
        .zip(scale.iter_mut().zip(shape.iter_mut().zip(mean.iter_mut())))
        .enumerate()
    {
        let j = 5 * i as u64;
        *coord = 4.0 * uniform(j) - 2.0;
        *scale = 0.5 + uniform(j + 1);
        *shape = 0.4 + 4.0 * uniform(j + 2);
        *mean = 2.0 * uniform(j + 3) - 1.0;
    }
    let eta = 0.2 + 3.0 * uniform(15);
    let simplex = JointSupport::Simplex(3);
    let corr = JointSupport::CorrelationCholesky(3);
    let mut simplex_value = [0.0; 3];
    let mut lower = [0.0; 6];
    simplex.constrain(&coords[..2], &mut simplex_value);
    corr.constrain(&coords, &mut lower);
    let mut work = [0.0; 3];

    let dirichlet = JointFamily::Dirichlet { α: &shape };
    let mut dp = [0.0; 3];
    let mut gx = [0.0; 3];
    dirichlet.log_density_gradient(&simplex_value, &mut gx, &mut dp, &mut []);
    gradient_check(errors, "Dirichlet α", &shape, &dp, 0..3, |x| {
        JointFamily::Dirichlet { α: x }.log_density(&simplex_value, &mut [])
    });
    constrained_gradient(
        errors,
        dirichlet,
        &coords[..2],
        &simplex_value,
        &gx,
        &mut [],
    );

    let lkj = JointFamily::Lkj {
        η: eta,
        dimension: 3,
    };
    let mut dp = [0.0];
    let mut gx = [0.0; 6];
    lkj.log_density_gradient(&lower, &mut gx, &mut dp, &mut []);
    gradient_check(errors, "LKJ η", &[eta], &dp, 0..1, |x| {
        JointFamily::Lkj {
            η: x[0],
            dimension: 3,
        }
        .log_density(&lower, &mut [])
    });
    constrained_gradient(errors, lkj, &coords, &lower, &gx, &mut []);

    let mvn = JointFamily::MvNormal {
        μ: &mean,
        σ: &scale,
        lower: &lower,
    };
    let mut dp = [0.0; 12];
    let mut gx = [0.0; 3];
    let x = [uniform(16), uniform(17), uniform(18)];
    mvn.log_density_gradient(&x, &mut gx, &mut dp, &mut work);
    gradient_check(errors, "MvNormal x", &x, &gx, 0..3, |x| {
        mvn.log_density(x, &mut work)
    });
    gradient_check(errors, "MvNormal μ", &mean, &dp[..3], 0..3, |μ| {
        JointFamily::MvNormal {
            μ,
            σ: &scale,
            lower: &lower,
        }
        .log_density(&x, &mut work)
    });
    gradient_check(errors, "MvNormal σ", &scale, &dp[3..6], 0..3, |σ| {
        JointFamily::MvNormal {
            μ: &mean,
            σ,
            lower: &lower,
        }
        .log_density(&x, &mut work)
    });
    let mut g = [0.0; 3];
    corr.pullback(&coords, &lower, &dp[6..], 1.0, &mut g);
    gradient_check(errors, "MvNormal L", &coords, &g, 0..3, |z| {
        let jacobian = corr.constrain(z, &mut lower);
        JointFamily::MvNormal {
            μ: &mean,
            σ: &scale,
            lower: &lower,
        }
        .log_density(&x, &mut work)
            + jacobian
    });
}

fn constrained_gradient(
    errors: &mut Vec<String>,
    family: JointFamily<'_>,
    coords: &[f64],
    value: &[f64],
    gradient: &[f64],
    scratch: &mut [f64],
) {
    let support = family.support();
    let mut g = vec![0.0; coords.len()];
    let mut recovered = vec![0.0; coords.len()];
    support.pullback(coords, value, gradient, 1.0, &mut g);
    support.unconstrain(value, &mut recovered);
    for (&coord, r) in coords.iter().zip(recovered) {
        check_close(errors, "joint transform inverse", r, coord, 3e-13, 3e-15);
    }
    let log_det = numeric_log_det(support, coords);
    let exact_log_det = support.constrain(coords, &mut value.to_vec());
    check_close(
        errors,
        "joint transform determinant",
        exact_log_det,
        log_det,
        3e-8,
        3e-8,
    );
    let mut x = value.to_vec();
    gradient_check(
        errors,
        "joint constrained density",
        coords,
        &g,
        0..coords.len(),
        |y| {
            let jacobian = support.constrain(y, &mut x);
            family.log_density(&x, scratch) + jacobian
        },
    );
}

// Only the free constrained coordinates enter the change-of-variables formula.
fn numeric_log_det(support: JointSupport, y: &[f64]) -> f64 {
    let mut matrix = [[0.0; 3]; 3];
    let mut probe = y.to_vec();
    let mut low = [0.0; 6];
    let mut high = [0.0; 6];
    let coordinates: &[usize] = match support {
        JointSupport::Simplex(3) => &[0, 1],
        JointSupport::CorrelationCholesky(3) => &[1, 3, 4],
        _ => return f64::NAN,
    };
    let n = support.constrained_len();
    let δ = 2e-5;
    for j in 0..y.len() {
        probe[j] = y[j] + δ;
        support.constrain(&probe, &mut high[..n]);
        probe[j] = y[j] - δ;
        support.constrain(&probe, &mut low[..n]);
        probe[j] = y[j];
        for (i, &coordinate) in coordinates.iter().enumerate() {
            matrix[i][j] = (high[coordinate] - low[coordinate]) / (2.0 * δ);
        }
    }
    let [a, b, c] = matrix;
    let minor = a[0] * b[1] - a[1] * b[0];
    let det = if y.len() == 2 {
        minor
    } else {
        minor * c[2] + (a[1] * b[2] - a[2] * b[1]) * c[0] + (a[2] * b[0] - a[0] * b[2]) * c[1]
    };
    det.abs().ln()
}

fn transform_gradient(errors: &mut Vec<String>, uniform: impl Fn(u64) -> f64) {
    let y = 10.0 * uniform(0) - 5.0;
    let low = uniform(1) - 3.0;
    let high = uniform(2) + 7.0;
    let value_seed = 2.0 * uniform(3) - 1.0;
    let jacobian_seed = 2.0 * uniform(4) - 1.0;
    for map in [
        ScalarTransform::Identity,
        ScalarTransform::Exp,
        ScalarTransform::Interval { low, high },
    ] {
        let g = map.pullback(y, value_seed, jacobian_seed);
        check_close(
            errors,
            "scalar transform inverse",
            map.unconstrain(map.constrain(y).value),
            y,
            3e-13,
            3e-15,
        );
        gradient_check(
            errors,
            "scalar transform pullback",
            &[y, low, high],
            &[g.coordinate, g.low, g.high],
            0..3,
            |x| {
                let map = match map {
                    ScalarTransform::Interval { .. } => ScalarTransform::Interval {
                        low: x[1],
                        high: x[2],
                    },
                    _ => map,
                };
                let point = map.constrain(x[0]);
                value_seed.mul_add(point.value, jacobian_seed * point.log_jacobian)
            },
        );
    }
}

#[test]
fn analytic_gradients_agree_with_central_differences() {
    let stream = UniformStream::new(19, "gradient_probe");
    let mut errors = Vec::new();
    for draw in 0..96 {
        scalar_gradient(&mut errors, |component| stream.at(0, draw, component));
        joint_gradient(&mut errors, |component| stream.at(1, draw, component));
        transform_gradient(&mut errors, |component| stream.at(2, draw, component));
    }
    assert_no_errors(&errors);
}
