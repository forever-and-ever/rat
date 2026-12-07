use std::f64::consts::TAU;

use crate::{check, syntax};

use super::{
    Ensemble, Error, Route, Settings,
    assembly::Density,
    evaluate_query, infer, log_prior_ratio, plan_route,
    run::{Target, plan},
};
use crate::infer::LogDensity;

#[test]
fn funnel_density_uses_standard_normal_plate_coordinates() -> Result<(), Error> {
    let model = graph(
        r#"
question "What is the common noise scale?"
plate group = 1 ..= 2
scale ~ LogNormal(median: 1, sigma: 1)
  gloss "Common scale"
state[group] ~ Normal(mean: 0, sd: scale)
  gloss "Group effect"
answer ~ Normal(mean: state[1], sd: 0.6) = 1.3
  gloss "Measured first group effect"
  because "One member's measurement" data by owner
  source "Calibration fixture"
target scale
"#,
    )?;
    let compiled = super::gradient_program(&model)?.ok_or(Error::InvalidGraph("funnel route"))?;
    let mut target = compiled.evaluator();
    assert_eq!(target.dimension(), 3);
    // The log-scale Jacobian cancels the LogNormal factor, and both plate
    // coordinates retain their standard normal priors. Only the observed
    // member carries the posterior coupling between log scale and state.
    for [t, z, free] in [[-0.7_f64, 0.35, -0.4], [1.1, -0.7, 0.25]] {
        let mut actual = [0.0; 3];
        let logp = target.evaluate(&[t, z, free], Some(&mut actual));
        let scale = t.exp();
        let effect = scale * z;
        let residual = (1.3 - effect) / 0.6;
        let expected = -0.5 * (t * t + z * z + free * free + residual * residual)
            - 2.0 * TAU.ln()
            - 0.6_f64.ln();
        assert!((logp - expected).abs() < 1e-12);
        let gradient = [
            -t + residual * effect / 0.6,
            -z + residual * scale / 0.6,
            -free,
        ];
        assert!(
            actual
                .into_iter()
                .zip(gradient)
                .all(|(a, b)| (a - b).abs() < 1e-12)
        );
    }
    Ok(())
}

fn graph(source: &str) -> Result<check::Graph, Error> {
    let model = syntax::parse(source).map_err(Error::Check)?;
    check::check(&model, &check::Attachments::new()).map_err(Error::Check)
}

#[test]
fn compiled_density_adjoint_handles_joint_events_and_sparse_noncentring() -> Result<(), Error> {
    let graph = graph(
        r#"
question "Do the differentiated factors agree?"
plate event = 1 ..= 2
plate region = 1 ..= 2
scale ~ HalfNormal(sd: 1)
  gloss "Common noise scale"
correlation[event] ~ LKJ(eta: 1)
  gloss "Correlation factor"
effect[event] ~ MvNormal(mean: 0, sd: scale, corr: correlation)
  gloss "Correlated effects"
weight[event] ~ Dirichlet(alpha: 1)
  gloss "Effect weight"
reading[region, event] ~ Normal(mean: effect[event] * weight[event], sd: scale) = { [1, 1]: 0, [1, 2]: 1, [2, 2]: 0 }
  gloss "Sparse readings"
  because "Three completed readings" data by owner
  source "Sensor records"
summary ~ Normal(mean: reading[2, 1], sd: 1) = 1
  gloss "Indirect reading"
  because "The independent reading" data by owner
  source "Scale reading"
target reading[2, 1]
"#,
    )?;
    let (route, density) = plan(&graph, false)?;
    assert_eq!(route, Route::Nuts);
    let density = density.ok_or(Error::InvalidGraph("missing gradient fixture"))?;
    let Some(Density::Marginal(contraction)) = &density.density else {
        return Err(Error::InvalidGraph("missing marginal gradient fixture"));
    };
    let mut target = Target::new(&density, contraction.density);
    let mut x = [-0.23, 0.12, 0.64, -0.25, 0.43, 0.09];
    let mut gradient = [0.0; 6];
    assert_eq!(target.dimension(), x.len());
    assert!(target.evaluate(&x, Some(&mut gradient)).is_finite());
    for (i, derivative) in gradient.into_iter().enumerate() {
        let original = x[i];
        let ε = 2e-6;
        x[i] = original + ε;
        let above = target.evaluate(&x, None);
        x[i] = original - ε;
        let below = target.evaluate(&x, None);
        x[i] = original;
        assert!((derivative - (above - below) / (2.0 * ε)).abs() < 2e-6);
    }

    let ensemble = infer(
        &graph,
        Settings {
            seed: 271,
            chains: 2,
            tune: 120,
            draws: 24,
            ..Settings::default()
        },
    )?;
    assert_eq!(ensemble.chain_ends, [24, 48]);
    let observed = ensemble.columns[4]
        .chunks_exact(ensemble.draws)
        .collect::<Vec<_>>();
    assert!(observed[0].iter().chain(observed[3]).all(|&x| x == 0.0));
    assert!(
        observed[1]
            .iter()
            .all(|&x| x.to_bits() == 1.0_f64.to_bits())
    );
    let likelihood = ensemble
        .log_likelihood
        .ok_or(Error::InvalidGraph("missing likelihood"))?;
    assert!(likelihood.iter().all(|x| x.is_finite()));
    Ok(())
}

#[test]
fn coupled_plates_and_uncovered_prior_support_do_not_silently_reweight() -> Result<(), Error> {
    let coupled = graph(
        r#"
question "Can the plate states be contracted independently?"
plate item = 1 ..= 3
state[item] ~ Bernoulli(p: 0.5)
  gloss "Item state"
  because "Equally likely states" judgment by owner
total = sum(item: if state[item] { 1 } else { 0 })
  gloss "Count of active items"
signal ~ Normal(mean: total, sd: 1) = 1
  gloss "Noisy total"
  because "One signal recorded" data by owner
  source "Totalizer"
target total
"#,
    )?;
    assert_eq!(plan_route(&coupled, false)?, Route::Smc);
    let base = r#"
question "Can the prior be narrowed by ratios?"
latency ~ Uniform(low: 0, high: 1)
  gloss "Unknown latency"
signal ~ Normal(mean: latency, sd: 1) = 0
  gloss "Recorded latency"
  because "One value recorded" data by owner
  source "Sensor"
target latency
"#;
    let base = graph(base)?;
    let replacement = |half| {
        let mut modified = base.clone();
        let check::NodeKind::Random {
            distribution: check::Distribution::Parametric { parameters, .. },
            ..
        } = &mut modified.nodes[0].kind
        else {
            return Err(Error::InvalidGraph("prior fixture"));
        };
        parameters[1].kind = check::Expression::Value(check::Value::Real(half));
        Ok(modified)
    };
    let ensemble = Ensemble {
        columns: vec![Box::new([0.1, 0.9]), Box::new([0.0, 0.0])],
        draws: 2,
        chain_ends: vec![],
        chain_tuning: vec![],
        seed: 1,
        route: Route::Smc,
        log_prior: None,
        log_likelihood: None,
        log_evidence: None,
        suspect: vec![],
    };
    let ratios = log_prior_ratio(&base, &replacement(0.5)?, &ensemble)?;
    assert!((ratios[0] - 2.0_f64.ln()).abs() < 1e-12);
    assert_eq!(ratios[1], f64::NEG_INFINITY);
    assert!(matches!(
        log_prior_ratio(&base, &replacement(2.0)?, &ensemble),
        Err(Error::ReweightNotDominated)
    ));
    let query = syntax::parse_expression("log(latency - 1 / 2)").map_err(Error::Check)?;
    let query = check::check_read_expression(&base, &query).map_err(Error::Check)?;
    let values = evaluate_query(&base, &ensemble, &query)?;
    assert!(values[0].is_nan() && values[1].is_finite());
    let forward = infer(
        &coupled,
        Settings {
            seed: 7,
            particles: 32,
            ..Settings::default()
        },
    )?;
    assert_eq!(forward.route, Route::Smc);
    Ok(())
}
