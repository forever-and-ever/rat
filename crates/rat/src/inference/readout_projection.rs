use rat_engine::{
    check::{Dimension, Graph},
    readout::{
        DriverReadout, NoEstimate, ParetoTail, QueryReadout, QueryValue, ScaleSensitivity,
        SuspectReason, VarianceShare,
    },
    syntax::{Query, Statistic},
};

use crate::{Fault, Result};

use super::{Answer, AnswerValue, Driver, Drivers, Quantile, Sensitivity, Tail};

pub(super) fn answer(
    graph: &Graph,
    text: &str,
    query: &Query,
    result: QueryReadout,
) -> Result<Answer> {
    let value = match result.value {
        QueryValue::Summary {
            mean,
            sd,
            quantiles: [p5, p25, p50, p75, p95],
        } => AnswerValue::Summary {
            mean,
            sd,
            p5,
            p25,
            p50,
            p75,
            p95,
        },
        QueryValue::Probability(value) => AnswerValue::Scalar {
            statistic: "probability",
            value,
        },
        QueryValue::Expectation(value) => AnswerValue::Scalar {
            statistic: "expectation",
            value,
        },
        QueryValue::StandardDeviation(value) => AnswerValue::Scalar {
            statistic: "sd",
            value,
        },
        QueryValue::Correlation(value) => AnswerValue::Scalar {
            statistic: "correlation",
            value,
        },
        QueryValue::Quantiles(values) => {
            let probabilities = match query {
                Query::Statistic { statistic, .. } => match statistic.as_ref() {
                    Statistic::Quantile(_, probabilities) => probabilities,
                    _ => {
                        return Err(Fault::Inference(
                            "quantiles returned for a different query".into(),
                        ));
                    }
                },
                Query::Reference(_) => {
                    return Err(Fault::Inference(
                        "quantiles returned for a different query".into(),
                    ));
                }
            };
            if values.len() != probabilities.len() {
                return Err(Fault::Inference(
                    "quantile count differs from the query".into(),
                ));
            }
            AnswerValue::Quantiles {
                quantiles: probabilities
                    .iter()
                    .zip(values)
                    .map(|(p, value)| Quantile {
                        probability: p.value,
                        value,
                    })
                    .collect(),
            }
        }
        QueryValue::NoEstimate(reason) => AnswerValue::NoEstimate {
            reason: match reason {
                NoEstimate::NoDraws => "no draws satisfy the condition",
                NoEstimate::NoWeight => "satisfying draws have no posterior mass",
                NoEstimate::ConstantOperand => "correlation is undefined for a constant operand",
            },
        },
    };
    Ok(Answer {
        query: text.to_owned(),
        draws: result.draws_remaining,
        unit: dimension(graph, &result.dimension)?,
        value,
    })
}

fn dimension(graph: &Graph, dimension: &Dimension) -> Result<Option<String>> {
    let mut factors = Vec::new();
    for (id, power) in dimension.exponents() {
        let unit = graph
            .units
            .get(id.0)
            .ok_or_else(|| Fault::Inference("query unit is absent from its graph".into()))?;
        let exponent = power.numerator();
        let denominator = power.denominator();
        let factor = match (exponent, denominator) {
            (1, 1) => unit.to_owned(),
            (_, 1) => format!("{unit}^{exponent}"),
            (_, _) => format!("{unit}^({exponent}/{denominator})"),
        };
        factors.push(factor);
    }
    Ok((!factors.is_empty()).then(|| factors.join(" * ")))
}

pub(super) fn drivers(
    graph: &Graph,
    target: &str,
    reweight: Option<ParetoTail>,
    result: DriverReadout,
) -> Result<Drivers> {
    let mut reasons = result.suspect;
    let (prior, likelihood) = if let Some(power) = result.power {
        for tail in [
            power.prior.lower_tail,
            power.prior.upper_tail,
            power.likelihood.lower_tail,
            power.likelihood.upper_tail,
        ] {
            if let Some(reason) = tail.suspect_reason()
                && !reasons.contains(&reason)
            {
                reasons.push(reason);
            }
        }
        (
            Some(sensitivity(power.prior)),
            Some(sensitivity(power.likelihood)),
        )
    } else {
        (None, None)
    };
    let drivers = result
        .drivers
        .into_iter()
        .map(|driver| {
            let node = graph
                .nodes
                .get(driver.node.0)
                .ok_or_else(|| Fault::Inference("driver node is absent from its graph".into()))?
                .name
                .clone();
            let (share, unavailable) = match driver.share {
                VarianceShare::Estimated(share) => (Some(share), None),
                VarianceShare::ConstantTarget => (None, Some("the target is constant")),
                VarianceShare::SingletonGroup => (None, Some("a group has only one draw")),
            };
            Ok(Driver {
                node,
                share,
                unavailable,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Drivers {
        target: target.into(),
        route: result.route,
        suspect: suspect(&reasons),
        reweight: reweight.map(tail),
        drivers,
        prior_sensitivity: prior,
        likelihood_sensitivity: likelihood,
    })
}

fn sensitivity(value: ScaleSensitivity) -> Sensitivity {
    Sensitivity {
        derivative: value.derivative,
        sensitive: value.sensitive(),
        lower_tail: tail(value.lower_tail),
        upper_tail: tail(value.upper_tail),
    }
}

pub(super) const fn tail(value: ParetoTail) -> Tail {
    match value {
        ParetoTail::Uniform => Tail::Uniform,
        ParetoTail::Estimated(pareto_k) => Tail::Estimated { pareto_k },
        ParetoTail::Unavailable => Tail::Unavailable,
    }
}

pub(super) fn suspect(reasons: &[SuspectReason]) -> Vec<String> {
    reasons
        .iter()
        .map(|reason| match reason {
            SuspectReason::RHat(value) => format!("split R-hat {value} exceeds 1.01"),
            SuspectReason::RHatUnavailable => "split R-hat unavailable".into(),
            SuspectReason::BulkEss(value) => format!("bulk ESS {value} is below 400"),
            SuspectReason::TailEss(value) => format!("tail ESS {value} is below 400"),
            SuspectReason::Divergences { chain, count } => {
                format!("chain {}: {count} divergent transitions", chain + 1)
            }
            SuspectReason::EnergyBfmi { chain, value } => {
                format!("chain {}: E-BFMI {value} is below 0.3", chain + 1)
            }
            SuspectReason::EnergyBfmiUnavailable { chain } => {
                format!("chain {}: E-BFMI unavailable", chain + 1)
            }
            SuspectReason::ParetoK(value) => format!("Pareto k {value} exceeds 0.7"),
            SuspectReason::ParetoKUnavailable => "Pareto k unavailable".into(),
        })
        .collect()
}
