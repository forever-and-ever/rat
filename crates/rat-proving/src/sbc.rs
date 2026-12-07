use std::{
    borrow::Cow,
    fmt::{self, Display, Formatter},
};

use rand::{
    Rng, RngExt, SeedableRng,
    distr::{Distribution, Open01},
    rngs::StdRng,
};
use rat_engine::{
    check::{Attachments, Graph},
    compile::{self, Ensemble, Route, Settings},
    numeric::ScalarFamily,
    readout::{SuspectReason, diagnose},
};

use super::conformance::column;
use super::{Result, graph, real};

const CHAINS: usize = 4;
const PER_CHAIN: usize = 4;
const POSTERIOR: usize = CHAINS * PER_CHAIN;
const QUANTITIES: usize = 3;
const NULL_REPLICATES: usize = 8192;
const SEED: u64 = 0x9385_b949_78aa_c311;

#[derive(Clone, Copy)]
enum Scenario {
    Funnel,
    Mixture,
    Recurrence,
    Smc,
    Sparse,
    Quantiles,
}

impl Scenario {
    const ALL: [Self; 6] = [
        Self::Funnel,
        Self::Mixture,
        Self::Recurrence,
        Self::Smc,
        Self::Sparse,
        Self::Quantiles,
    ];

    const fn name(self) -> &'static str {
        match self {
            Self::Funnel => "funnel",
            Self::Mixture => "mixture",
            Self::Recurrence => "recurrence",
            Self::Smc => "smc",
            Self::Sparse => "sparse",
            Self::Quantiles => "quantiles",
        }
    }
}

impl Display for Scenario {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

struct Simulated {
    source: String,
    names: [&'static str; QUANTITIES - 1],
    truths: [f64; QUANTITIES],
    route: Route,
    likelihood: Likelihood,
    sparse_pit: Option<f64>,
}

enum Likelihood {
    Reported,
    Mixture([f64; 4]),
    CountSignal(f64),
}

pub(super) fn run(selection: Option<&str>, trials: usize, seed: Option<u64>) -> Result<bool> {
    if !(32..=4096).contains(&trials) {
        return Err("SBC requires 32 to 4096 replications".into());
    }
    let mut passed = true;
    let mut matched = 0;
    let bands = Bands::new(trials);
    let seed = seed.unwrap_or(SEED);
    println!(
        "sbc-config\t{trials}\t{POSTERIOR}\t{NULL_REPLICATES}\t{seed:016x}\t{:.9}",
        bands.gamma
    );
    for (index, scenario) in Scenario::ALL.into_iter().enumerate() {
        if selection.is_some_and(|selected| selected != scenario.name()) {
            continue;
        }
        matched += 1;
        let result = calibrate(scenario, trials, &bands, seed.wrapping_add(index as u64));
        match result {
            Ok(verdict) => passed &= verdict,
            Err(error) => {
                println!(
                    "sbc\t{scenario}\tERROR\t{}",
                    error.to_string().replace(['\t', '\n', '\r'], " ")
                );
                passed = false;
            }
        }
    }
    if matched == 0 {
        return Err("unknown SBC scenario".into());
    }
    Ok(passed)
}

fn calibrate(scenario: Scenario, trials: usize, bands: &Bands, seed: u64) -> Result<bool> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut hist = [[0; POSTERIOR + 1]; QUANTITIES];
    let mut analytic = [0; POSTERIOR + 1];
    let mut suspect = 0;
    let mut divergent = 0;
    let mut low_bfmi = 0;
    let mut low_ess = 0;
    let mut transitions = 0;
    let mut extended = 0;
    let mut names = [""; QUANTITIES];
    for trial in 0..trials {
        let sim = simulate(scenario, &mut rng);
        names = [sim.names[0], sim.names[1], "joint log likelihood"];
        if let Some(pit) = sim.sparse_pit {
            analytic[index(pit * real(POSTERIOR + 1)).min(POSTERIOR)] += 1;
        }
        let graph = graph(&sim.source, &Attachments::new())
            .map_err(|e| format!("replication {trial}: {e}"))?;
        let draws =
            sample(&graph, &sim, &mut rng).map_err(|e| format!("replication {trial}: {e}"))?;
        suspect += usize::from(draws.suspect());
        divergent += usize::from(draws.divergences != 0);
        low_bfmi += usize::from(draws.low_bfmi);
        low_ess += usize::from(draws.low_ess);
        transitions += draws.divergences;
        extended += usize::from(draws.extended);
        for ((hist, draws), truth) in hist.iter_mut().zip(&draws.columns).zip(sim.truths) {
            let less = draws.iter().filter(|&&x| x < truth).count();
            let equal = draws
                .iter()
                .filter(|x| {
                    x.partial_cmp(&&truth)
                        .is_some_and(std::cmp::Ordering::is_eq)
                })
                .count();
            let rank = less + rng.random_range(0..=equal);
            hist[rank] += 1;
        }
    }
    let mut failed = false;
    for (name, histogram) in names.into_iter().zip(hist) {
        let test = bands.test(&histogram);
        failed |= test.crossings > 0;
        println!(
            "rank\t{scenario}\t{name}\t{:.5}\t{}\t{histogram:?}",
            test.p, test.crossings
        );
    }
    if analytic.iter().any(|&frequency| frequency != 0) {
        let control = bands.test(&analytic);
        println!(
            "control\t{scenario}\texact missing-value PIT\t{:.5}\t{}\t{analytic:?}",
            control.p, control.crossings
        );
    }
    println!(
        "sbc-diagnostics\t{scenario}\tdivergent replications={divergent}\tdivergent transitions={transitions}\tlow E-BFMI={low_bfmi}\tlow ESS={low_ess}"
    );
    let verdict = if failed { "FAIL" } else { "PASS" };
    println!("sbc\t{scenario}\t{verdict}\t{trials}\t{extended}\t{suspect}");
    Ok(!failed)
}

struct Batched {
    columns: [[f64; POSTERIOR]; QUANTITIES],
    divergences: usize,
    low_bfmi: bool,
    low_ess: bool,
    extended: bool,
}

impl Batched {
    fn suspect(&self) -> bool {
        self.divergences > 0 || self.low_bfmi || self.low_ess
    }
}

fn sample(graph: &Graph, simulated: &Simulated, rng: &mut impl Rng) -> Result<Batched> {
    let mut columns = [[0.0; POSTERIOR]; QUANTITIES];
    let mut divergences = 0;
    let mut low_bfmi = false;
    let mut low_ess = false;
    let mut extended = false;
    match simulated.route {
        Route::Smc => {
            // One draw per independently initialized cloud avoids sibling-particle
            // dependence in the rank statistic.
            for i in 0..POSTERIOR {
                let ensemble = compile::infer(
                    graph,
                    Settings {
                        seed: rng.random(),
                        particles: 384,
                        ..Settings::default()
                    },
                )?;
                if ensemble.route != Route::Smc {
                    return Err("SBC did not select SMC".into());
                }
                let sample = rng.random_range(0..ensemble.draws);
                for (target, source) in columns
                    .iter_mut()
                    .zip(quantities(graph, &ensemble, simulated)?)
                {
                    target[i] = source[sample];
                }
            }
        }
        Route::Nuts => {
            for draws in [160, 640] {
                let settings = Settings {
                    seed: rng.random(),
                    tune: 240,
                    draws,
                    chains: CHAINS,
                    ..Settings::default()
                };
                let ensemble = compile::infer(graph, settings)?;
                if ensemble.route != Route::Nuts || ensemble.chain_ends.len() != CHAINS {
                    return Err("SBC did not select continuous NUTS".into());
                }
                let quantities = quantities(graph, &ensemble, simulated)?;
                let diagnostics = quantities
                    .iter()
                    .map(|draws| diagnose(draws, &ensemble.chain_ends))
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                let adequate = diagnostics
                    .iter()
                    .all(|d| d.bulk_ess.min(d.tail_ess) >= real(POSTERIOR) * 2.0);
                if !adequate && draws == 160 {
                    extended = true;
                    continue;
                }
                low_ess = !adequate;
                for reason in &ensemble.suspect {
                    match *reason {
                        SuspectReason::Divergences { count, .. } => divergences += count,
                        SuspectReason::EnergyBfmi { .. }
                        | SuspectReason::EnergyBfmiUnavailable { .. } => low_bfmi = true,
                        _ => {}
                    }
                }
                for (chain, &last) in ensemble.chain_ends.iter().enumerate() {
                    let first = if chain == 0 {
                        0
                    } else {
                        ensemble.chain_ends[chain - 1]
                    };
                    let spacing = (last - first) / PER_CHAIN;
                    let offset = rng.random_range(0..spacing);
                    for k in 0..PER_CHAIN {
                        let draw = first + offset + k * spacing;
                        for (target, source) in columns.iter_mut().zip(&quantities) {
                            target[chain * PER_CHAIN + k] = source[draw];
                        }
                    }
                }
                break;
            }
        }
        Route::Forward => return Err("SBC must draw a posterior".into()),
    }
    Ok(Batched {
        columns,
        divergences,
        low_bfmi,
        low_ess,
        extended,
    })
}

fn quantities<'a>(
    graph: &Graph,
    ensemble: &'a Ensemble,
    sim: &Simulated,
) -> Result<[Cow<'a, [f64]>; QUANTITIES]> {
    let reported = ensemble
        .log_likelihood
        .as_deref()
        .ok_or("missing likelihood column")?;
    // On discrete states, evaluating one side with a different arithmetic
    // order can split exact ties and put entire atoms at the end ranks.
    let likelihood = match &sim.likelihood {
        Likelihood::Reported => Cow::Borrowed(reported),
        Likelihood::Mixture(observed) => {
            let states = ["left[1]", "left[2]", "left[3]", "left[4]"]
                .map(|name| column(graph, ensemble, name));
            let [a, b, c, d] = states;
            let states = [a?, b?, c?, d?];
            Cow::Owned(
                (0..ensemble.draws)
                    .map(|i| {
                        mixture_likelihood(
                            *observed,
                            states.map(|col| if col[i] == 0.0 { 1.0 } else { -1.0 }),
                        )
                    })
                    .collect(),
            )
        }
        Likelihood::CountSignal(observed) => {
            let states = column(graph, ensemble, "events")?;
            Cow::Owned(
                states
                    .iter()
                    .map(|&state| normal_log(*observed, state, 1.0))
                    .collect(),
            )
        }
    };
    if reported
        .iter()
        .zip(likelihood.iter())
        .any(|(&actual, &expected)| {
            !(actual - expected)
                .abs()
                .partial_cmp(&(1e-11 * (1.0 + expected.abs())))
                .is_some_and(std::cmp::Ordering::is_le)
        })
    {
        return Err("reported likelihood differs from the independent discrete likelihood".into());
    }
    Ok([
        Cow::Borrowed(column(graph, ensemble, sim.names[0])?),
        Cow::Borrowed(column(graph, ensemble, sim.names[1])?),
        likelihood,
    ])
}

struct Test {
    p: f64,
    crossings: usize,
}

#[derive(Clone)]
struct Bands {
    cutoffs: Box<[[usize; 2]]>,
    probabilities: Box<[Vec<f64>]>,
    null: Box<[f64]>,
    gamma: f64,
}

impl Bands {
    fn new(trials: usize) -> Self {
        let binomial = |rank| ScalarFamily::Binomial {
            n: trials as u64,
            p: real(rank + 1) / real(POSTERIOR + 1),
        };
        let probabilities: Box<_> = (0..POSTERIOR)
            .map(|rank| {
                let binomial = binomial(rank);
                (0..=trials)
                    .map(|count| {
                        // Eq. (13): the smaller inclusive binomial tail.
                        2.0 * binomial
                            .cdf(real(count))
                            .min(binomial.survival(real(count) - 1.0))
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        let mut rng = StdRng::seed_from_u64(SEED ^ 0xbd96_b33a_adbb_1bb7);
        let mut null: Box<_> = (0..NULL_REPLICATES)
            .map(|_| {
                let mut counts = [0; POSTERIOR + 1];
                for _ in 0..trials {
                    counts[rng.random_range(0..=POSTERIOR)] += 1;
                }
                adjusted_tail(&probabilities, &counts)
            })
            .collect();
        null.sort_unstable_by(f64::total_cmp);
        // Bonferroni across test quantities, with dependence across ranks
        // accounted for by simulating entire null trajectories.
        let gamma = null[NULL_REPLICATES / (20 * QUANTITIES)];
        let cutoffs = (0..POSTERIOR)
            .map(|rank| {
                let binomial = binomial(rank);
                [
                    binomial.quantile(gamma / 2.0),
                    binomial.quantile(1.0 - gamma / 2.0),
                ]
                .map(index)
            })
            .collect();
        Self {
            cutoffs,
            probabilities,
            null,
            gamma,
        }
    }

    fn test(&self, counts: &[usize; POSTERIOR + 1]) -> Test {
        let tail = adjusted_tail(&self.probabilities, counts);
        let p =
            real(self.null.partition_point(|&value| value <= tail) + 1) / real(self.null.len() + 1);
        let mut seen = 0;
        let crossings = counts
            .iter()
            .zip(&self.cutoffs)
            .filter(|&(&count, &[low, high])| {
                seen += count;
                !(low..=high).contains(&seen)
            })
            .count();
        Test { p, crossings }
    }
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the binomial quantile is a count in 0..=trials"
)]
fn index(x: f64) -> usize {
    x as usize
}

fn adjusted_tail(probabilities: &[Vec<f64>], counts: &[usize]) -> f64 {
    let mut seen = 0;
    counts
        .iter()
        .zip(probabilities)
        .map(|(&count, row)| {
            seen += count;
            row[seen]
        })
        .fold(1.0, f64::min)
}

fn uniform(rng: &mut impl Rng) -> f64 {
    Open01.sample(rng)
}

fn normal(rng: &mut impl Rng) -> f64 {
    let a = uniform(rng);
    let b = uniform(rng);
    (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
}

fn normal_log(data: f64, mean: f64, scale: f64) -> f64 {
    -0.5 * ((data - mean) / scale).powi(2) - scale.ln() - 0.918_938_533_204_672_8
}

fn mixture_likelihood(observed: [f64; 4], centres: [f64; 4]) -> f64 {
    observed
        .into_iter()
        .zip(centres)
        .map(|(y, centre)| normal_log(y, centre, 0.55))
        .sum()
}

fn poisson(rate: f64, rng: &mut impl Rng) -> usize {
    let threshold = (-rate).exp();
    let mut product = uniform(rng);
    let mut count = 0;
    while product > threshold {
        product *= uniform(rng);
        count += 1;
    }
    count
}

fn simulate(scenario: Scenario, rng: &mut impl Rng) -> Simulated {
    let continuous = |source, names, truths| Simulated {
        source,
        names,
        truths,
        route: Route::Nuts,
        likelihood: Likelihood::Reported,
        sparse_pit: None,
    };
    match scenario {
        Scenario::Funnel => {
            let scale = normal(rng).exp();
            let state = scale * normal(rng);
            let y = state + 0.6 * normal(rng);
            continuous(
                format!(
                    r#"
question "What is the common noise scale?"
plate group = 1 ..= 2
scale ~ LogNormal(median: 1, sigma: 1)
  gloss "Common scale"
state[group] ~ Normal(mean: 0, sd: scale)
  gloss "Group effect"
answer ~ Normal(mean: state[1], sd: 0.6) = {y}
  gloss "Measured first group effect"
  because "Independent simulated group measurement" data by owner
  source "SBC generator"
target scale
"#
                ),
                ["scale", "state[1]"],
                [scale, state, normal_log(y, state, 0.6)],
            )
        }
        Scenario::Mixture => {
            let p = uniform(rng);
            let states: [bool; 4] = std::array::from_fn(|_| uniform(rng) < p);
            let centres = states.map(|left| if left { -1.0 } else { 1.0 });
            let [first, second, third, fourth] = centres.map(|m| m + 0.55 * normal(rng));
            let observed = [first, second, third, fourth];
            let likelihood = mixture_likelihood(observed, centres);
            let mut simulated = continuous(
                format!(
                    r#"
question "Which component was more frequent?"
plate observation = 1 ..= 4
p ~ Beta(alpha: 1, beta: 1)
  gloss "Mixing fraction"
left[observation] ~ Bernoulli(p: p)
  gloss "First component"
record[observation] ~ Normal(mean: if left[observation] {{ -1 }} else {{ 1 }}, sd: 0.55) = [{first}, {second}, {third}, {fourth}]
  gloss "Mixture observation"
  because "Independent simulated mixture measurements" data by owner
  source "SBC generator"
target p
"#
                ),
                ["p", "left[1]"],
                [p, f64::from(states[0]), likelihood],
            );
            simulated.likelihood = Likelihood::Mixture(observed);
            simulated
        }
        Scenario::Recurrence => {
            let start = 0.5 * normal(rng);
            let middle = 0.6_f64.mul_add(start, 0.5 * normal(rng));
            let last = 0.6_f64.mul_add(middle, 0.5 * normal(rng));
            let [a, b, c] = [start, middle, last].map(|m| m + 0.4 * normal(rng));
            let likelihood: f64 = [a, b, c]
                .into_iter()
                .zip([start, middle, last])
                .map(|(y, m)| normal_log(y, m, 0.4))
                .sum();
            continuous(
                format!(
                    r#"
question "What is the latent time series?"
plate epoch = 1 ..= 3
state[epoch] ~ Normal(mean: 0.6 * state[epoch - 1], sd: 0.5) from 0
  gloss "Latent series"
  because "Fixed autoregression and innovation scale" judgment by owner
record[epoch] ~ Normal(mean: state[epoch], sd: 0.4) = [{a}, {b}, {c}]
  gloss "Measured series"
  because "Independent simulated series measurements" data by owner
  source "SBC generator"
target state
"#
                ),
                ["state[1]", "state[3]"],
                [start, last, likelihood],
            )
        }
        Scenario::Smc => {
            let rate = -uniform(rng).ln() - uniform(rng).ln();
            let latent = real(poisson(rate, rng));
            let y = latent + normal(rng);
            Simulated {
                source: format!(
                    r#"
question "How many events generated the signal?"
rate ~ Gamma(shape: 2, rate: 1)
  gloss "Event intensity"
  because "Fixed Gamma prior" judgment by owner
events ~ Poisson(rate: rate)
  gloss "Latent unbounded event count"
signal ~ Normal(mean: events, sd: 1) = {y}
  gloss "Measured signal"
  because "Independent simulated signal" data by owner
  source "SBC generator"
target rate
"#
                ),
                names: ["rate", "events"],
                truths: [rate, latent, normal_log(y, latent, 1.0)],
                route: Route::Smc,
                likelihood: Likelihood::CountSignal(y),
                sparse_pit: None,
            }
        }
        Scenario::Sparse => {
            let mean = normal(rng);
            let missing = mean + normal(rng);
            let y = mean + normal(rng);
            let follow = missing + 0.6 * normal(rng);
            let mut simulated = continuous(
                format!(
                    r#"
question "What reading was missing?"
plate trial = 1 ..= 2
mu ~ Normal(mean: 0, sd: 1)
  gloss "Common mean"
reading[trial] ~ Normal(mean: mu, sd: 1) = {{ [2]: {y} }}
  gloss "Sparse measurements"
  because "Independent measurement of second value" data by owner
  source "SBC generator"
follow ~ Normal(mean: reading[1], sd: 0.6) = {follow}
  gloss "Indirect measurement of missing first value"
  because "Independent simulated indirect measurement" data by owner
  source "SBC generator"
target reading[1]
"#
                ),
                ["mu", "reading[1]"],
                [
                    mean,
                    missing,
                    normal_log(y, mean, 1.0) + normal_log(follow, missing, 0.6),
                ],
            );
            // Conditional on y, the missing value has prior mean y/2 and
            // variance 3/2. The follow-up adds independent variance 0.36.
            let precision = 1.0_f64 / 1.5 + 1.0 / 0.36;
            let posterior = (y / 3.0 + follow / 0.36) / precision;
            simulated.sparse_pit = Some(rat_engine::numeric::special::normal_cdf(
                (missing - posterior) * precision.sqrt(),
            ));
            simulated
        }
        Scenario::Quantiles => {
            let u = uniform(rng);
            let latent = u.ln() - (-u).ln_1p();
            let other = normal(rng);
            let average = latent + other;
            let y = average + normal(rng);
            let log3 = 3.0_f64.ln();
            continuous(
                format!(
                    r#"
question "How much of the observed signal follows the elicited prior?"
theta ~ Quantiles(p25: -{log3}, p50: 0, p75: {log3})
  gloss "Elicited latent signal"
  because "Three exact logistic quantiles" judgment by owner
eta ~ Normal(mean: 0, sd: 1)
  gloss "Independent offset"
record ~ Normal(mean: theta + eta, sd: 1) = {y}
  gloss "Measured signal"
  because "Independent simulated measurement" data by owner
  source "SBC generator"
target theta
"#
                ),
                ["theta", "eta"],
                [latent, other, normal_log(y, average, 1.0)],
            )
        }
    }
}
