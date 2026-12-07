# Engine

`eternalist-rat-engine` turns model text into an Ensemble of joint draws and
reads beliefs from it. It holds no UI, MCP or filesystem code; its callers
supply text, attachment bytes and settings.

## Modules

| Module | Owns |
|---|---|
| `syntax` | lexer, parser, syntax tree with source spans, canonical printer, edits (put, drop, rename, plate, target, omission, question) and Gambit operations on the syntax tree |
| `check` | name resolution, types, units, plates, recurrences, the explanation law, lowering of each parameter set to canonical parameters; produces the typed graph |
| `numeric` | special functions; per family the log density and its gradient, CDF and quantile function; constraining transforms; metalog fitting |
| `program` | arrays over named axes, the instruction set, forward evaluation, reverse-mode gradients |
| `compile` | typed graph and optional Gambit to a forward program and, when there are observations, a density program |
| `infer` | the routes below; drawing enumerated nodes after NUTS |
| `readout` | diagnostics, importance reweighting, queries, drivers |

## Values

Every value is an array over named axes: plates, the draw axis of forward
programs and SMC particles, and enumeration axes. Operations broadcast by axis
name, and the adjoint of a broadcast sums over the broadcast axes.
Recurrences unroll along their plate at compile time. An enumerated discrete
node carries its own axis, and log-density factors are contracted by tensor
variable elimination over plated factor graphs (Obermeyer et al. 2019): an
enumeration axis local to a plate is eliminated by log-sum-exp before that
plate is summed; a global one after every plate is summed.

## Canonical parameters

The checker lowers every parameter set to these parameters, as expressions,
so gradients flow through the conversion; `numeric` implements densities in
these terms only.

| Family | Canonical parameters | Lowering |
|---|---|---|
| Normal | μ, σ | |
| StudentT | ν, μ, σ | |
| Cauchy | μ, σ | |
| LogNormal | μ, σ of ln x | μ = ln median; σ = ln fold95 / 1.959963984540054 |
| Gamma | α, β (rate) | α = mean² / sd², β = mean / sd² |
| InverseGamma | α, β (scale) | |
| Exponential | λ | λ = 1 / mean |
| Weibull | k, λ | |
| Beta | α, β | α = m c, β = (1 − m) c |
| Uniform | a, b | |
| PERT | Beta(α, β) on (a, b) | α = 1 + 4 (mode − a) / (b − a), β = 1 + 4 (b − mode) / (b − a) |
| Quantiles | metalog coefficients and bounds | fitted at check time |
| BaseRate | Beta(α, β) | α = hits + ½, β = of − hits + ½ |
| HalfNormal | σ | |
| HalfStudentT | ν, σ | |
| Dirichlet | α₁ … α_K | |
| LKJ | η on K × K Cholesky factors | |
| MvNormal | μ, σ, L, the correlation's Cholesky factor | |
| Bernoulli | p | |
| Binomial | n, p | |
| BetaBinomial | n, α, β | |
| Categorical | p₁ … p_K | weights divided by their sum |
| Poisson | λ | |
| NegativeBinomial | μ, φ, variance μ + μ² / φ | |
| Geometric | p | |

## Routes

The observed nodes and their random ancestors form the conditioned set; every
other random node is in the free set. A route draws the conditioned set; the
free set and the computed nodes are then evaluated forward for each draw.

1. **Forward**: the conditioned set is empty. Exact ancestral sampling,
   vectorized over the draw axis and batched across threads.
2. **NUTS**: every conditioned random node is continuous or has finite
   support fixed by constants (Bernoulli, Categorical, and Binomial or
   BetaBinomial with constant n). Continuous nodes become unconstrained
   coordinates. Finite discrete nodes are enumerated when the product of the
   global enumeration sizes is at most 4 096 and every plate-local discrete
   node's factors stay inside its plate element. Pathfinder (Zhang et al.
   2022), four paths, supplies initial points; `nuts-rs` runs the chains with
   low-rank mass-matrix adaptation. Each enumerated node is then drawn from
   its exact conditional given each draw.
3. **SMC**: any other conditioned set, or a request for the model evidence.
   Adaptive tempering from prior to posterior, systematic resampling,
   Metropolis rejuvenation of discrete nodes and random-walk rejuvenation of
   continuous coordinates scaled by the weighted particle covariance. Each
   step advances as far as an incremental ESS of at least 80 % of the
   particle count permits. The log evidence includes the prior mass of the
   positive-likelihood support and the successive log mean incremental
   weights, with that support restriction accounted for only once.

Draw, chain and particle counts come from the configuration
(`docs/format.md`).

## Parameterization

- Constrained coordinates map to unconstrained space with log-Jacobian terms
  as the Stan reference manual specifies: exp for positive and non-negative
  supports, scaled logistic for intervals, and Stan's current simplex and
  correlation-Cholesky transforms.
- Automatic non-centring: a random Normal, StudentT, Cauchy or LogNormal node
  inside a plate whose scale depends on a random node is drawn as location +
  scale × z with standard z (on the log scale for LogNormal), unless it is
  marked `centred`.
- A Quantiles node is Q(u), with Q its fitted metalog quantile function and u
  uniform on (0, 1); it never needs a density.

## Randomness

Every forward draw transforms one uniform from a counter-based generator keyed
by (seed, node name, element, draw) through the family's quantile function,
inverted numerically where no closed form exists; joint families draw their
components the same way. The seed belongs to the Sandtable, so every Revision
and every Gambit reuses the draws of each random node whose distribution is
unchanged, and a changed parameter moves each draw monotonically. Differences
between forward Ensembles of one Sandtable are therefore free of Monte Carlo
noise from unchanged nodes.

## Diagnostics

For NUTS, each monitored draw column reports the larger of the
rank-normalized and folded split R̂, bulk and tail effective sample size
(ESS), and Monte Carlo standard errors for means and requested quantiles
(Vehtari et al. 2021). Energy Bayesian fraction of missing information
(E-BFMI; Betancourt 2016) and counts of divergent transitions are per chain.

An Ensemble is suspect when any applicable check fails: R̂ ≤ 1.01, bulk
and tail ESS ≥ 400, no divergent transitions, E-BFMI ≥ 0.3, and Pareto
k̂ ≤ 0.7 wherever importance weights are used (Vehtari et al. 2024).
Unavailable R̂, E-BFMI or k̂ also fail their checks. Equal importance
ratios need no tail fit and pass the importance check. The reasons travel
with every readout taken from the Ensemble.

## What-ifs

A Gambit on the forward route runs its model forward with the base seed. On
the other routes, a Gambit that changes only priors of conditioned root nodes
reweights the base Ensemble by the prior ratio with Pareto-smoothed importance
sampling and is accepted when k̂ ≤ 0.7; any other Gambit runs its model.

## Drivers

For a target expression T, each random node X receives the share of
Var(T) it explains, Var(E[T | X]) / Var(T). The given-data estimator
(Plischke, Borgonovo and Smith 2013, §8) divides the sum of squares between
bins by the total sum of squares. Use ⌈√N⌉ equal-count bins, moving each
boundary past any tied values. Bool and Level draws are grouped by value;
a numeric node over plates enters through the mean of its elements.
For a bin of size n, subtract (1 − n/N) times its sample variance from
the between-bin sum of squares to correct inflation from noisy bin means.
Clamp negative estimates to zero. The estimate is unavailable for constant
targets or singleton bins.

On NUTS and SMC, power-scaling sensitivity (Kallioinen et al. 2024) reports
the mean absolute slope of the cumulative Jensen–Shannon distance of T
with respect to log₂(power), using PSIS at powers 1/1.01 and 1.01. A value
above 0.05 flags sensitivity. Both fits report their Pareto tail status.

## Ensemble

One f64 value per node, element and draw; chain boundaries; the route; the
seed; the diagnostics; on the NUTS and SMC routes, per-draw log prior and log
likelihood. The on-disk layout is in `docs/format.md`.

## Sources

Papers and manuals are kept under the gitignored `references/` per
`$ad-fontes`.

- Stan reference manual and Stan Math: densities and transforms.
- Boost.Math and Cephes: special functions.
- Hoffman and Gelman 2014, and `nuts-rs`: NUTS.
- Zhang, Carpenter, Gelman and Vehtari 2022: Pathfinder.
- Del Moral, Doucet and Jasra 2006, and PyMC: tempered SMC.
- Obermeyer et al. 2019: tensor variable elimination.
- Vehtari et al. 2021: R̂ and ESS. Vehtari et al. 2024: PSIS.
- Kallioinen et al. 2024: power-scaling sensitivity.
- Plischke, Borgonovo and Smith 2013: given-data sensitivity.
- Keelin 2016: metalog distributions.
- Talts et al. 2018 and Modrák et al. 2023: simulation-based calibration.
- Magnusson et al.: posteriordb.

## Verification

`crates/rat-proving` holds posteriordb conformance, simulation-based
calibration and special-function accuracy against mpmath tables. Timing runs
go through Slurm.
