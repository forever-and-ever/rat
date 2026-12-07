use std::collections::BTreeMap;
use std::error::Error;

use crate::check::{self, Graph, NodeId};
use crate::compile::{Ensemble, Route};
use crate::readout::{
    NoEstimate, QueryValue, Readout, RerunReason, Reweight, SuspectReason, VarianceShare,
};
use crate::syntax::{self, Model, Query};

type TestResult<T> = Result<T, Box<dyn Error>>;

const MODEL: &str = r#"
question "How does seasonal cash vary?"
unit usd
plate quarter = 1 ..= 2

cash[quarter] ~ Normal(mean: 0 * usd, sd: usd)
  gloss "Seasonal cash"
flag ~ Bernoulli(p: 0.5)
  gloss "An independent flag"
  because "A fair coin" judgment by agent
total ~ Normal(mean: sum(quarter: cash[quarter]), sd: usd) = 0 * usd
  gloss "Observed total"
  because "The ledger balances" judgment by owner

target cash[1]
"#;

fn query(text: &str) -> TestResult<Query> {
    syntax::parse_query(text).map_err(|issues| format!("{issues:?}").into())
}

fn graph(model: &Model) -> TestResult<Graph> {
    check::check(model, &BTreeMap::new()).map_err(|issues| format!("{issues:?}").into())
}

fn candidate(model: &Model, prior: &str) -> TestResult<Graph> {
    let operations = syntax::parse_operations(prior).map_err(|issues| format!("{issues:?}"))?;
    let replacement = syntax::apply(model, &operations).map_err(|issues| format!("{issues:?}"))?;
    graph(&replacement)
}

#[test]
fn reads_conditioned_plate_draws_and_admits_only_dominated_reuse() -> TestResult<()> {
    const N: usize = 100;
    let model = syntax::parse(MODEL).map_err(|issues| format!("{issues:?}"))?;
    let base = graph(&model)?;
    let first: Vec<_> = (0..100).map(|i| f64::from(i - 50) / 10.0).collect();
    let second: Vec<_> = first.iter().map(|&x| 2.0 * x).collect();
    let cash = first.iter().chain(&second).copied().collect();
    let flag = (0..N)
        .map(|i| if i.is_multiple_of(2) { 1.0 } else { 0.0 })
        .collect();
    let mut ensemble = Ensemble {
        columns: vec![cash, flag, vec![0.0; N].into_boxed_slice()],
        draws: N,
        chain_ends: Vec::new(),
        chain_tuning: Vec::new(),
        route: Route::Smc,
        seed: 32,
        log_prior: Some(
            first
                .iter()
                .zip(&second)
                .map(|(x, y)| -0.5 * (x * x + y * y))
                .collect(),
        ),
        log_likelihood: Some(
            first
                .iter()
                .zip(&second)
                .map(|(x, y)| -0.5 * (x + y).powi(2))
                .collect(),
        ),
        log_evidence: None,
        suspect: vec![SuspectReason::ParetoK(0.9)],
    };
    let readout = Readout::new(&base, &ensemble);

    let conditioned = readout.query(&query("E(log(cash[1] / usd) | cash[1] > 0 * usd)")?)?;
    let QueryValue::Expectation(actual) = conditioned.value else {
        return Err("expected a conditional mean".into());
    };
    let expected = first
        .iter()
        .filter(|&&x| x > 0.0)
        .map(|x| x.ln())
        .sum::<f64>()
        / 49.0;
    assert!((actual - expected).abs() < 1e-13);
    assert_eq!(conditioned.draws_remaining, 49);
    assert_eq!(conditioned.route, Route::Smc);
    assert_eq!(conditioned.suspect, ensemble.suspect);

    let reduced = query("E(sum(quarter: cash[quarter]) | flag)")?;
    let total = readout.query(&reduced)?;
    assert_eq!(total.draws_remaining, 50);
    let QueryValue::Expectation(mean) = total.value else {
        return Err("expected a plate reduction".into());
    };
    assert!((mean + 0.3).abs() < 1e-13);

    let empty = readout.query(&query("P(flag | cash[1] > 100 * usd)")?)?;
    assert_eq!(empty.value, QueryValue::NoEstimate(NoEstimate::NoDraws));
    let bad = query("P(cash[1])")?;
    assert!(matches!(
        readout.query(&bad),
        Err(crate::readout::QueryError::Check(_))
    ));

    let moved = candidate(&model, "prior cash ~ Normal(mean: 0.3 * usd, sd: usd)")?;
    let Reweight::Accepted(reused) = Readout::reweight(&base, &ensemble, &moved)? else {
        return Err("expected dominated root change to reuse draws".into());
    };
    let result = reused.query(&reduced)?;
    let QueryValue::Expectation(reused_mean) = result.value else {
        return Err("expected a reweighted mean".into());
    };
    assert!(reused_mean > mean);
    assert_eq!(result.draws_remaining, total.draws_remaining);
    assert_eq!(result.suspect, ensemble.suspect);

    let bounded = candidate(
        &model,
        "prior cash ~ Uniform(low: -12 * usd, high: 12 * usd)",
    )?;
    assert!(matches!(
        Readout::reweight(&bounded, &ensemble, &base)?,
        Reweight::Rerun(RerunReason::Support)
    ));

    let target = syntax::parse_expression("cash[1]").map_err(|issues| format!("{issues:?}"))?;
    let drivers = reused.drivers(&target)?;
    assert!(drivers.power.is_some());
    assert!(drivers.drivers.iter().any(|driver| driver.node == NodeId(0)
        && matches!(driver.share, VarianceShare::Estimated(share) if share > 0.9)));
    ensemble.columns[0].fill(0.0);
    assert!(matches!(
        Readout::reweight(&base, &ensemble, &moved)?,
        Reweight::Rerun(RerunReason::NoVariation)
    ));
    Ok(())
}
