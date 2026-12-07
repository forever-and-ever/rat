//! Low-rank No-U-Turn sampling via nuts-rs.

use std::{
    collections::HashMap,
    error::Error,
    fmt::{self, Display, Formatter},
    thread,
};

use nuts_rs::{
    Chain, CpuLogpFunc, CpuMath, CpuMathError, HasDims, LogpError, LowRankNutsSettings, Settings,
    rand::{Rng, RngExt, SeedableRng, rngs::StdRng},
};

use crate::readout::ParetoTail;

use super::{InferenceError, LogDensity, finite, pathfinder};

#[derive(Clone, Copy, Debug)]
pub struct NutsSettings {
    pub chains: usize,
    pub tune: u64,
    pub draws: u64,
    pub seed: u64,
}

#[derive(Debug)]
pub struct ChainDraw {
    pub position: Box<[f64]>,
    pub energy: f64,
    pub divergent: bool,
}

#[derive(Debug)]
pub struct NutsRun {
    pub chains: Vec<Vec<ChainDraw>>,
    pub pathfinder_tail: ParetoTail,
}

/// Runs four independent Pathfinder fits, then one NUTS worker per chain.
/// The fallback positions are tried if uniform initializations are outside
/// the support.
///
/// # Errors
/// Rejects invalid schedules, incompatible positions and sampler failures.
pub fn nuts<D: LogDensity>(
    make: impl Fn() -> D + Sync,
    settings: NutsSettings,
    fallback: &[Box<[f64]>],
) -> Result<NutsRun, InferenceError> {
    let dimension = make().dimension();
    if settings.chains == 0
        || settings.draws == 0
        || dimension == 0
        || settings.tune.checked_add(settings.draws).is_none()
        || usize::try_from(settings.draws).is_err()
    {
        return Err(InferenceError::InvalidSchedule);
    }
    if fallback.iter().any(|x| x.len() != dimension) {
        return Err(InferenceError::InvalidInitialPositions);
    }
    let mut rng = StdRng::seed_from_u64(settings.seed);
    let starts = pathfinder::starts(&make, fallback, dimension, settings.chains, &mut rng)?;
    let make = &make;
    let chains = thread::scope(|scope| {
        let workers: Vec<_> = starts
            .positions
            .into_iter()
            .enumerate()
            .map(|(index, start)| {
                let seed = rng.random();
                scope.spawn(move || chain(make(), settings, index as u64, seed, &start))
            })
            .collect();
        workers
            .into_iter()
            .map(|worker| worker.join().map_err(|_| InferenceError::WorkerPanicked)?)
            .collect::<Result<Vec<_>, _>>()
    })?;
    Ok(NutsRun {
        chains,
        pathfinder_tail: starts.tail,
    })
}

#[derive(Debug)]
struct OutsideSupport;

impl Display for OutsideSupport {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str("nonfinite log density or gradient")
    }
}

impl Error for OutsideSupport {}

impl LogpError for OutsideSupport {
    fn is_recoverable(&self) -> bool {
        true
    }
}

struct Target<D>(D);

impl<D: LogDensity> HasDims for Target<D> {
    fn dim_sizes(&self) -> HashMap<String, u64> {
        HashMap::from([("coordinate".into(), self.0.dimension() as u64)])
    }
}

impl<D: LogDensity> CpuLogpFunc for Target<D> {
    type LogpError = OutsideSupport;
    type FlowParameters = ();
    type ExpandedVector = ();

    fn dim(&self) -> usize {
        self.0.dimension()
    }

    fn logp(&mut self, position: &[f64], gradient: &mut [f64]) -> Result<f64, OutsideSupport> {
        let value = self.0.evaluate(position, Some(gradient));
        if value.is_finite() && finite(gradient) {
            Ok(value)
        } else {
            Err(OutsideSupport)
        }
    }

    fn expand_vector<R: Rng + ?Sized>(&mut self, _: &mut R, _: &[f64]) -> Result<(), CpuMathError> {
        Ok(())
    }
}

fn chain(
    target: impl LogDensity,
    schedule: NutsSettings,
    index: u64,
    seed: u64,
    start: &[f64],
) -> Result<Vec<ChainDraw>, InferenceError> {
    let mut settings = LowRankNutsSettings {
        num_tune: schedule.tune,
        num_draws: schedule.draws,
        seed,
        ..LowRankNutsSettings::default()
    };
    settings.adapt_options.step_size_settings.target_accept = 0.9;
    let mut rng = StdRng::seed_from_u64(seed);
    let mut sampler = settings
        .new_chain(index, CpuMath::new(Target(target)), &mut rng)
        .map_err(|error| InferenceError::Sampler(error.into()))?;
    sampler
        .set_position(start)
        .map_err(|error| InferenceError::Sampler(error.into()))?;
    for _ in 0..schedule.tune {
        sampler
            .draw()
            .map_err(|error| InferenceError::Sampler(error.into()))?;
    }

    (0..schedule.draws)
        .map(|_| {
            let (position, _, stats, progress) = sampler
                .expanded_draw()
                .map_err(|error| InferenceError::Sampler(error.into()))?;
            // E-BFMI compares energies after the trajectory's momentum refresh.
            let energy = stats.point.energy - stats.point.energy_error;
            Ok(ChainDraw {
                position,
                energy,
                divergent: progress.diverging,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    struct CorrelatedNormal;

    impl LogDensity for CorrelatedNormal {
        fn dimension(&self) -> usize {
            2
        }

        fn evaluate(&mut self, x: &[f64], grad: Option<&mut [f64]>) -> f64 {
            let along = x[0] + x[1] - 6.0;
            let across = 10.0 * (x[0] - x[1]);
            if let Some(g) = grad {
                g[0] = -along - 10.0 * across;
                g[1] = -along + 10.0 * across;
            }
            -0.5 * (along * along + across * across)
        }
    }

    #[test]
    fn low_rank_chain_retains_positions_and_energy() -> Result<(), InferenceError> {
        let settings = NutsSettings {
            chains: 2,
            tune: 400,
            draws: 300,
            seed: 841,
        };
        let run = nuts(|| CorrelatedNormal, settings, &[])?;
        assert_eq!(
            run.chains.iter().map(Vec::len).collect::<Vec<_>>(),
            [300, 300]
        );
        for chain in run.chains {
            let mut sum = [0.0; 2];
            for draw in chain {
                assert!(draw.energy.is_finite());
                for (total, x) in sum.iter_mut().zip(draw.position) {
                    *total += x;
                }
            }
            assert!(sum.iter().all(|x| (x / 300.0 - 3.0).abs() < 0.25));
        }
        Ok(())
    }
}
