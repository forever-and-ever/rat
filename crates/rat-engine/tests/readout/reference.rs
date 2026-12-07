use std::collections::BTreeMap;
use std::error::Error;

use crate::readout::{
    DriverInput, ParetoTail, SuspectReason, VarianceShare, diagnose, mcse_quantile,
    nuts_diagnostics, power_scaling, psis, variance_share,
};

type TestResult<T> = Result<T, Box<dyn Error>>;

fn table(tsv: &str) -> TestResult<BTreeMap<&str, Vec<f64>>> {
    let mut lines = tsv.lines();
    let header = lines.next().ok_or("missing table header")?;
    let mut columns: Vec<_> = header.split('\t').map(|name| (name, Vec::new())).collect();
    for row in lines {
        let mut cells = row.split('\t');
        for (_, values) in &mut columns {
            values.push(cells.next().ok_or("missing table cell")?.parse()?);
        }
        if cells.next().is_some() {
            return Err("unexpected table cell".into());
        }
    }
    Ok(columns.into_iter().collect())
}

fn estimates(tsv: &str) -> TestResult<BTreeMap<&str, f64>> {
    tsv.lines()
        .skip(1)
        .map(|line| {
            let (name, value) = line.split_once('\t').ok_or("missing estimate")?;
            Ok((name, value.parse()?))
        })
        .collect()
}

fn close(name: &str, actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 3e-9 * expected.abs().max(1.0),
        "{name}: expected {expected}, got {actual}"
    );
}

fn known_tail(value: ParetoTail) -> TestResult<f64> {
    if let ParetoTail::Estimated(k) = value {
        Ok(k)
    } else {
        Err("missing fitted Pareto tail".into())
    }
}

fn known_share(value: VarianceShare) -> TestResult<f64> {
    if let VarianceShare::Estimated(share) = value {
        Ok(share)
    } else {
        Err("missing variance share".into())
    }
}

#[test]
fn readout_matches_external_estimates() -> TestResult<()> {
    let cases = table(include_str!("draws.tsv"))?;
    let expected = estimates(include_str!("estimates.tsv"))?;
    let expected_weights = table(include_str!("weights.tsv"))?;
    let ends = [100, 200, 300, 400];

    for name in ["sticky", "antithetic", "dispersed", "bool"] {
        let draws = &cases[name];
        let stats = diagnose(draws, &ends)?;
        for (metric, actual) in [
            ("rhat", stats.r_hat.ok_or("missing R-hat")?),
            ("bulk", stats.bulk_ess),
            ("tail", stats.tail_ess),
            ("mcse.mean", stats.mean_mcse),
        ] {
            let key = format!("{name}.{metric}");
            close(&key, actual, expected[key.as_str()]);
        }
        for p in [0.05, 0.5, 0.95] {
            let key = format!("{name}.mcse.{p}");
            close(
                &key,
                mcse_quantile(draws, &ends, p)?,
                expected[key.as_str()],
            );
        }
        let reasons: Vec<_> = stats.suspect_reasons().collect();
        assert_eq!(
            reasons
                .iter()
                .any(|reason| matches!(reason, SuspectReason::RHat(_))),
            expected[format!("{name}.rhat").as_str()] > 1.01
        );
    }
    let divergences: Vec<_> = cases["divergent"].iter().map(|&flag| flag > 0.0).collect();
    for (i, stats) in nuts_diagnostics(&cases["energy"], &divergences, &ends)?
        .into_iter()
        .enumerate()
    {
        let key = format!("bfmi.{i}");
        close(
            &key,
            stats.energy_bfmi.ok_or("missing E-BFMI")?,
            expected[key.as_str()],
        );
        let key = format!("divergent.{i}");
        close(
            &key,
            f64::from(u32::try_from(stats.divergences)?),
            expected[key.as_str()],
        );
        assert_eq!(
            stats.suspect_reasons(i).any(
                |reason| matches!(reason, SuspectReason::Divergences { chain, .. } if chain == i)
            ),
            stats.divergences > 0
        );
    }

    let target = &cases["target"];
    for (key, input) in [
        ("ordered", DriverInput::Ordered(&cases["ordered"])),
        ("bool", DriverInput::Grouped(&cases["bool"])),
        ("level", DriverInput::Grouped(&cases["level"])),
    ] {
        let key = format!("share.{key}");
        close(
            &key,
            known_share(variance_share(input, target)?)?,
            expected[key.as_str()],
        );
    }
    let relabeled: Vec<_> = cases["level"]
        .iter()
        .map(|&x| {
            if x < 0.5 {
                42.0
            } else if x < 1.5 {
                -1.0
            } else {
                17.0
            }
        })
        .collect();
    close(
        "relabeled",
        known_share(variance_share(DriverInput::Grouped(&relabeled), target)?)?,
        expected["share.level"],
    );

    for name in ["light", "heavy"] {
        let weights = psis(&cases[name], 1.0)?;
        let key = format!("{name}.k");
        close(&key, known_tail(weights.tail())?, expected[key.as_str()]);
        assert_eq!(weights.tail().suspect_reason().is_some(), name == "heavy");
        for (&actual, &expected) in weights.weights().iter().zip(&expected_weights[name]) {
            close(name, actual, expected);
        }
    }
    let equal = psis(&[10.0; 32], 1.0)?;
    assert_eq!(equal.tail(), ParetoTail::Uniform);
    close("uniform mass", equal.weights().iter().sum(), 1.0);

    let scaled = power_scaling(target, &cases["prior"], &cases["likelihood"], &[])?;
    let reflected: Vec<_> = target.iter().map(|&x| -x).collect();
    let reflected = power_scaling(&reflected, &cases["prior"], &cases["likelihood"], &[])?;
    for (name, stats, reflection) in [
        ("prior", scaled.prior, reflected.prior),
        ("likelihood", scaled.likelihood, reflected.likelihood),
    ] {
        let key = format!("{name}.sensitivity");
        close(&key, stats.derivative, expected[key.as_str()]);
        close(&key, reflection.derivative, stats.derivative);
        assert_eq!(stats.sensitive(), name == "prior");
        for (suffix, tail) in [("lower_k", stats.lower_tail), ("upper_k", stats.upper_tail)] {
            let key = format!("{name}.{suffix}");
            close(&key, known_tail(tail)?, expected[key.as_str()]);
        }
    }
    Ok(())
}
