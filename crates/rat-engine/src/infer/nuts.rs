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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NutsTuning {
    Fast,
    Careful,
    Thorough,
}

impl NutsTuning {
    pub const fn target_accept(self) -> f64 {
        match self {
            Self::Fast => 0.90,
            Self::Careful => 0.95,
            Self::Thorough => 0.99,
        }
    }

    pub const fn max_depth(self) -> u64 {
        match self {
            Self::Fast | Self::Careful => 10,
            Self::Thorough => 12,
        }
    }

    const fn tighter(self) -> Option<Self> {
        match self {
            Self::Fast => Some(Self::Careful),
            Self::Careful => Some(Self::Thorough),
            Self::Thorough => None,
        }
    }
}

#[derive(Debug)]
pub struct ChainDraw {
    pub position: Box<[f64]>,
    pub energy: f64,
    pub divergent: bool,
}

#[derive(Debug)]
pub struct NutsRun {
    pub chains: Vec<ChainRun>,
    pub pathfinder_tail: ParetoTail,
}

#[derive(Debug)]
pub struct ChainRun {
    pub tuning: NutsTuning,
    pub draws: Vec<ChainDraw>,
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
        || settings
            .tune
            .checked_add(settings.draws)
            .and_then(|total| total.checked_add(pilot_size(settings)))
            .is_none()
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
                scope.spawn(move || chain(make, settings, index as u64, seed, &start))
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

fn pilot_size(schedule: NutsSettings) -> u64 {
    if schedule.tune == 0 {
        0
    } else {
        schedule.draws.min(128)
    }
}

fn chain<D: LogDensity>(
    make: &impl Fn() -> D,
    schedule: NutsSettings,
    index: u64,
    seed: u64,
    start: &[f64],
) -> Result<ChainRun, InferenceError> {
    let pilots = pilot_size(schedule);
    let mut attempt_seed = seed;
    let mut retries = StdRng::seed_from_u64(seed ^ 0x8271_b818_9e61_af8d);
    let mut tuning = NutsTuning::Fast;
    'attempt: loop {
        let mut settings = LowRankNutsSettings {
            num_tune: schedule.tune,
            num_draws: schedule.draws + pilots,
            maxdepth: tuning.max_depth(),
            seed: attempt_seed,
            ..LowRankNutsSettings::default()
        };
        settings.adapt_options.step_size_settings.target_accept = tuning.target_accept();
        let mut rng = StdRng::seed_from_u64(attempt_seed);
        let mut sampler = settings
            .new_chain(index, CpuMath::new(Target(make())), &mut rng)
            .map_err(|error| InferenceError::Sampler(error.into()))?;
        sampler
            .set_position(start)
            .map_err(|error| InferenceError::Sampler(error.into()))?;
        let final_window = schedule.tune - schedule.tune / 8;
        for draw in 0..schedule.tune {
            if draw >= final_window
                && let Some(next) = tuning.tighter()
            {
                let (_, _, stats, progress) = sampler
                    .expanded_draw()
                    .map_err(|error| InferenceError::Sampler(error.into()))?;
                // After mass adaptation, an error of this size already
                // makes one end of a reversible step practically unreachable.
                if progress.diverging || stats.adapt.step_size.max_energy_error.abs() > 25.0 {
                    tuning = next;
                    attempt_seed = retries.random();
                    continue 'attempt;
                }
            } else {
                sampler
                    .draw()
                    .map_err(|error| InferenceError::Sampler(error.into()))?;
            }
        }

        // Select on discarded transitions under the frozen adaptation, never
        // on retained draws. The final rung retains every outcome.
        for _ in 0..pilots {
            let (_, progress) = sampler
                .draw()
                .map_err(|error| InferenceError::Sampler(error.into()))?;
            if progress.diverging
                && let Some(next) = tuning.tighter()
            {
                tuning = next;
                attempt_seed = retries.random();
                continue 'attempt;
            }
        }
        let draws = (0..schedule.draws)
            .map(|_| {
                let (position, _, stats, progress) = sampler
                    .expanded_draw()
                    .map_err(|error| InferenceError::Sampler(error.into()))?;
                // Use energy after the trajectory's momentum refresh.
                let energy = stats.point.energy - stats.point.energy_error;
                Ok(ChainDraw {
                    position,
                    energy,
                    divergent: progress.diverging,
                })
            })
            .collect::<Result<_, InferenceError>>()?;
        return Ok(ChainRun { tuning, draws });
    }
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
            run.chains
                .iter()
                .map(|chain| chain.draws.len())
                .collect::<Vec<_>>(),
            [300, 300]
        );
        for chain in run.chains {
            let mut sum = [0.0; 2];
            for draw in chain.draws {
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
