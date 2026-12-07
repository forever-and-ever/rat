# Engine

`eternalist-rat-engine` turns model text into an Ensemble of joint draws and
reads beliefs from it. It holds no UI, MCP or filesystem code; its callers
supply text, attachment bytes and settings.

## Modules

| Module | Owns |
|---|---|
| `syntax` | lexer, parser, syntax tree with source spans, canonical printer, edits (put, drop, rename, plate, target, omission, question) and Gambit operations on the syntax tree |
| `check` | name resolution, types, units, plates, recurrences, the explanation law, lowering of each parameter set to canonical parameters; produces the typed graph |
| `numeric` | special functions, canonical families, constraining transforms and forward uniforms |
| `metalog` | fitting and evaluating Quantiles |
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
| Categorical | p₁ … p_K | weights divided by their sum |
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
   continuous coordinates scaled by the particle covariance. Reports the log
   evidence.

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
- A Quantiles node is Q(u), with Q its fitted metalog quantile function and u
  uniform on (0, 1); it never needs a density.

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

An Ensemble is suspect when any of these fail: rank-normalized split R̂ ≤
1.01, bulk and tail ESS ≥ 400, no divergent transitions, E-BFMI ≥ 0.3
(Vehtari et al. 2021), and Pareto k̂ ≤ 0.7 wherever importance weights are used
(Vehtari et al. 2024). The reasons travel with every readout taken from it.

## What-ifs

A Gambit on the forward route runs its model forward with the base seed. On
the other routes, a Gambit that changes only priors of conditioned root nodes
reweights the base Ensemble by the prior ratio with Pareto-smoothed importance
sampling and is accepted when k̂ ≤ 0.7; any other Gambit runs its model.

## Drivers

For a target expression T, each random node X receives the share of Var(T) it
explains, Var(E[T | X]) / Var(T), estimated from the Ensemble by binning the
draws on X into ⌈√N⌉ equal-count bins with the given-data bias correction
(Plischke, Borgonovo and Smith 2013). A node over plates enters through the
mean of its elements; Bool and Level nodes are grouped by value. On the NUTS
and SMC routes, power-scaling sensitivity (Kallioinen et al. 2024) adds, for
the prior and for the likelihood, the derivative of the cumulative
Jensen–Shannon distance of T under powers 1 ± 0.01 obtained by PSIS
reweighting; a value above 0.05 flags sensitivity.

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

`scripts/numeric-reference` regenerates the mpmath tables under
`crates/rat-engine/tests/numeric/`. The engine checks special functions
and quantiles against those tables and checks analytic gradients against
central differences. `crates/rat-proving` holds posteriordb conformance and
simulation-based calibration. Timing runs go through Slurm.
