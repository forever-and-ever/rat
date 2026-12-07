# Engine

`eternalist-rat-engine` turns model text into an Ensemble of joint draws and
reads beliefs from it. It holds no UI, MCP or filesystem code; its callers
supply text, attachment bytes and settings.

## Modules

| Module | Owns |
|---|---|
| `syntax` | lexer, parser, syntax tree with source spans, canonical printer, edits (put, drop, rename, plate, target, omission, question) and Gambit operations on the syntax tree |
| `check` | name resolution, types, units, plates, recurrences, the explanation law, lowering of each parameter set to canonical parameters; produces the typed graph |
| `numeric` | special functions; per family the log density and its gradient, CDF and quantile function; constraining transforms; forward uniforms |
| `metalog` | fitting Quantiles from three to five quantiles, feasibility, quantile function and derivative |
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
| PERT | ScaledBeta(α, β, a, b) | α = 1 + 4 (mode − a) / (b − a), β = 1 + 4 (b − mode) / (b − a) |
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
| Categorical | p₁ … p_K, in ascending level identity | weights divided by their sum |
| Poisson | λ | |
| NegativeBinomial | μ, φ, variance μ + μ² / φ | |
| Geometric | p | |

BaseRate shares Beta's kernel; Quantiles uses `metalog`. Scalar values and
discrete outcomes occupy one f64 lane. Categorical uses zero-based level
indices in declaration order. Count lanes are limited to 2⁵³ − 1 so
adjacent outcomes remain distinguishable. A quantile beyond that range
returns +∞. Joint events use contiguous event
lanes. Cholesky factors pack the lower triangle by row, including the
diagonal; MvNormal scales the rows of this factor by σ.

The density kernels take canonical parameters in table order and overwrite
caller buffers with value and parameter gradients in the same layout.
Discrete coordinates, including n, have zero adjoints. Simplex and
Cholesky gradients are ambient; the constraining pullback restricts them to
the free coordinates. A value outside the support has log density −∞;
an invalid parameter has log density NaN. Neither case yields a gradient.

## Routes

The observed nodes and their random ancestors form the conditioned set; every
other random node is in the free set. A route draws the conditioned set; the
free set and the computed nodes are then evaluated forward for each draw.
An observed node with sparse data retains random elements in the conditioned set.

1. **Forward**: the conditioned set is empty. Exact ancestral sampling,
   vectorized over the draw axis and batched across threads.
2. **NUTS**: every conditioned random node is continuous or has finite
   support fixed by constants (Bernoulli, Categorical, and Binomial or
   BetaBinomial with constant n). Continuous nodes become unconstrained
   coordinates. Finite discrete nodes are enumerated when the product of the
   global enumeration sizes is at most 4 096, every plate-local discrete
   node's factors stay inside its plate element, and the scalar density
   program fits an arena of 2²³ values. Four Pathfinder paths (Zhang et al.
   2022) supply initial points by Pareto-smoothed importance resampling;
   `nuts-rs` runs the chains with low-rank mass-matrix adaptation. Each
   chain starts at target acceptance 0.90 and maximum tree depth 10.
   The last eighth of warmup screens for divergences or absolute energy
   errors above 25. After warmup, up to 128 discarded transitions at the
   adapted step size screen for divergences. A failed screen restarts only
   that chain at 0.95 and depth 10, then at 0.99 and depth 12 if needed.
   Without warmup there is no screen; the pilot never exceeds the retained
   draw count. Retained transitions neither choose the settings nor lose
   their divergence flags.
   The Ensemble records each chain's settings. The eliminated nodes are
   drawn from their exact joint conditional given
   each continuous draw by reversing the contractions. If no continuous
   coordinates remain, contraction alone yields independent draws, without
   chains or Hamiltonian diagnostics.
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
  supports, scaled logistic for intervals, inverse isometric log ratio
  (Helmert basis and softmax) for the simplex, and tanh with quadratic
  stick breaking by row for correlation Cholesky factors. The determinant
  uses the first K − 1 simplex entries or the strict lower triangle,
  respectively. Finite-precision transforms can round to a boundary.
- Automatic non-centring: a random Normal, StudentT, Cauchy or LogNormal node
  inside a plate whose scale depends on a random node is drawn as location +
  scale × z with standard z (on the log scale for LogNormal), unless it is
  marked `centred`.
- A latent Quantiles node is Q(u), with Q its fitted metalog quantile function
  and u uniform on (0, 1). Its inference factor is that of u, with the
  logistic transform's Jacobian, not the density of Q(u). A physical density
  uses 1/Q′(u), inverting Q for observations and prior ratios.

## Randomness

A scalar forward draw is its quantile at a uniform in (0, 1). A joint draw
uses one uniform per conditional innovation: beta stick breaking for
Dirichlet, symmetric beta canonical partial correlations for LKJ, and
standard normals followed by the Cholesky factor for MvNormal. The
conditional CDFs invert these transports in the same order.

SipHash-2-4 maps the address (seed, node name, element, draw, component)
to a word. The key words are the 64-bit seed and its 32-bit rotation.
The message is `rat.forward\0`, the byte length and UTF-8 bytes of the node
name, then the element, draw and component indices. All integers are
64-bit little endian. The uniform is the midpoint of the bin indexed by
the word's high 52 bits. Scalar events use component zero.

The seed belongs to the Sandtable. Revisions and Gambits reuse uniforms
at unchanged addresses. Equal canonical parameters at an unchanged
address produce the same draw; scalar families with changed parameters
reuse the same probability rank. This coupling does not imply
coordinatewise monotonicity in every parameter.

## Diagnostics

For chained NUTS draws, diagnostics include the larger of the rank-normalized
and folded split R̂ and bulk and tail effective sample size (ESS) for each
monitored column. These diagnostics estimate Monte Carlo standard errors
for means and requested quantiles (Vehtari et al. 2021). Energy Bayesian
fraction of missing information (E-BFMI; Betancourt 2016) and counts of
divergent transitions are per chain.

An Ensemble is suspect when any applicable check fails: R̂ ≤ 1.01, bulk
and tail ESS ≥ 400, no divergent transitions, E-BFMI ≥ 0.3, and Pareto
k̂ ≤ 0.7 wherever importance weights are used (Vehtari et al. 2024).
Unavailable R̂, E-BFMI or k̂ also fail their checks. Equal importance
ratios need no tail fit and pass the importance check. The reasons travel
with every readout taken from the Ensemble.

## What-ifs

A Gambit on the forward route runs its model forward with the base seed.
On the other routes, reuse the base Ensemble only for changes confined to
conditioned root priors with no mass outside their base support. Reweight
the base draws by the prior ratio with Pareto-smoothed importance sampling.
Reuse requires positive overlap and a passing importance diagnostic. A
prior change with identical sampled ratios runs its model rather than
inferring that the ratio is constant on unexplored support. The readout
uses the normalized weights without resampling.

## Drivers

For a target expression T, each random node X receives the share of
Var(T) it explains, Var(E[T | X]) / Var(T). The given-data estimator
(Plischke, Borgonovo and Smith 2013, §8) divides the sum of squares between
bins by the total sum of squares. Use ⌈√N⌉ equal-count bins, moving each
boundary past any tied values. Group Bool and Level draws by value. For
a node over plates, use the mean of its elements; use level proportions
for a Level node rather than averaging codes. For a bin of size n, subtract
(1 − n/N) times its sample variance from the between-bin sum of squares
to correct inflation from noisy bin means. For weighted draws, use
positive-mass draws to form bins and compute the means, variance and
finite-count correction with their weights. Clamp negative estimates to
zero. The estimate is unavailable for constant targets or singleton bins.

On NUTS and SMC, power-scaling sensitivity (Kallioinen et al. 2024) reports
the mean absolute slope of the cumulative Jensen–Shannon distance of T
with respect to log₂(power), using PSIS at powers 1/1.01 and 1.01. A value
above 0.05 flags sensitivity. Both fits report their Pareto tail status.

## Ensemble

One f64 value per node, element and draw; chain boundaries; the route; the
seed; and the diagnostics. NUTS and SMC carry the per-draw log prior of all
random elements and the likelihood of all observed elements in model
coordinates, before transform Jacobians. SMC also carries log evidence.
An LKJ event stores its packed row-major Cholesky lower triangle. The
on-disk layout is in `docs/format.md`.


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

`scripts/numeric-reference` regenerates the mpmath tables under
`crates/rat-engine/tests/numeric/`. The engine checks special functions
and quantiles against those tables and checks analytic gradients against
central differences. [The proving ground](../crates/rat-proving/README.md) holds posteriordb
conformance and simulation-based calibration. [Results](../crates/rat-proving/REPORT.md)
report statistical verdicts and Slurm timings.
