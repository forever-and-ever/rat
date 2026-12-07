# Rat proving results

PosteriorDB revision 91027f9cdd13b7e76283fec3f2898f59d4b83ec4. Release build
of the [proving ground](README.md). Conformance and timing ran together
on native Slurm job array 61051. Each case used four chains on four
distinct physical cores.

## PosteriorDB

16 passed all comparisons. One failed. Seven candidate posteriors are
listed separately as gaps. “Max error” is the largest absolute difference
in combined MCSE units; convergence warnings are separate from that test.

| Posterior | Verdict | Reference columns | Max error | Wall s | Min bulk ESS | Wall µs / ESS | Gradients / s |
|---|---:|---:|---:|---:|---:|---:|---:|
| rate-1 | PASS | 1 | 1.099 | 0.018404 | 3,771.2 | 4.88 | 1,387,827 |
| rate-2 | PASS | 2 | 1.977 | 0.042680 | 8,903.7 | 4.79 | 724,445 |
| rate-3 | PASS | 1 | 1.020 | 0.021557 | 3,683.0 | 5.85 | 1,052,231 |
| rate-5 | PASS | 1 | 1.771 | 0.027248 | 3,605.4 | 7.56 | 1,302,840 |
| eight-schools-centered | PASS | 10 | 2.387 | 0.396004 | 91.2 | 4,340.43 | 495,817 |
| eight-schools-noncentered | PASS | 10 | 2.158 | 0.382583 | 4,613.0 | 82.94 | 389,243 |
| radon-all | PASS | 3 | 1.499 | 0.069149 | 6,827.5 | 10.13 | 444,604 |
| radon-mn | PASS | 3 | 1.311 | 0.052758 | 7,180.8 | 7.35 | 678,922 |
| sblrc | PASS | 6 | 2.540 | 0.461714 | 11,590.1 | 39.84 | 68,939 |
| sblri | PASS | 6 | 2.941 | 0.452150 | 12,450.5 | 36.32 | 69,099 |
| ark | PASS | 7 | 2.649 | 0.877337 | 14,342.1 | 61.17 | 34,827 |
| arma | PASS | 4 | 2.080 | 1.903118 | 9,869.6 | 192.83 | 19,822 |
| gaussian-mixture | PASS | 5 | 1.598 | 13.456024 | 9,766.3 | 1,377.81 | 2,234 |
| dogs | PASS | 3 | 0.818 | 1.837480 | 6,849.8 | 268.25 | 11,978 |
| dogs-hierarchical | PASS | 2 | 1.861 | 2.190502 | 4,658.1 | 470.26 | 8,316 |
| diamonds | PASS | 26 | 2.294 | 0.953970 | 11,599.1 | 82.25 | 65,825 |
| mcycle-gp | FAIL | 66 | 5.991 | 56.399648 | 12.8 | 4,414,800.41 | 7,345 |

Hamden forward: 16,384 draws, median **10.256 ms**, range
6.893–13.013 ms over 11 runs. End-to-end inference is timed after input
loading and checking; gradient throughput excludes setup.

- **mcycle-gp:** the 5th percentile of Intercept was −55.1194 versus
  Stan's −36.0064 (5.991 MCSE). The 95th percentiles of zgp_1[28] and
  zgp_1[29] were respectively 1.6793 versus 1.8647 (5.493 MCSE), and
  1.3070 versus 1.4201 (4.050 MCSE). There were 1,270 divergent
  transitions; one chain accounted for 1,164 of them. Worst R̂ was
  1.276, minimum tail ESS was 15.5, and Pathfinder's Pareto k was 2.29.
  The run did not establish a reliable posterior. These results do not
  distinguish poor sampling geometry from a model or engine defect.
- **Eight schools, centred:** passed the comparisons but had 16
  divergences, minimum E-BFMI 0.098, worst R̂ 1.037 and minimum tail ESS
  17.7. The non-centred version reached 4,613 minimum bulk ESS in
  about the same time, instead of 91.
- Pathfinder reported suspect Pareto k for eight schools non-centred
  (0.746), radon-mn (0.726), dogs-hierarchical (0.767), and diamonds
  (1.21). Some recovered Gaussian mixture labels were constant across
  sampled chains, so R̂ was unavailable for those labels.

| Candidate posterior | Gap |
|---|---|
| radon_mn-radon_hierarchical_intercept_noncentered | No pinned reference draws; the pooled radon fixtures are not hierarchical substitutes. |
| hmm_example-hmm_example | The forward recurrence needs multiple preceding state components; Rat permits only an element's own scalar predecessor. |
| garch-garch11 | Improper flat priors on real and positive parameters. |
| wells_data-wells_dist | Improper flat coefficient priors. |
| kidiq-kidscore_momhsiq | Improper flat coefficient priors. |
| one_comp_mm_elim_abs-one_comp_mm_elim_abs | Requires a parameter-dependent stiff ODE solver. |
| gp_pois_regr-gp_regr | Requires a deterministic Cholesky of a parameter-dependent covariance. |

## Simulation-based calibration

128 replications per case, except for the independent sparse follow-up.
The rank verdict is whether any ECDF crosses its simultaneous bands.
The p column is the smallest Monte Carlo band-test p-value across the
three quantities; sampling warnings do not change the band verdict.
Each NUTS case used four physical cores; SMC used one.

| Scenario | Slurm job | Replications | Rank verdict | Min p | Longer runs | Sampling warnings |
|---|---:|---:|---|---:|---:|---:|
| Automatic non-centring, funnel | 61049_0 | 128 | Pass | 0.13914 | 5 | 110 |
| Enumerated discrete mixture | 61073 | 128 | Pass | 0.34395 | 0 | 1 |
| Recurrence | 61049_2 | 128 | Pass | 0.51849 | 0 | 0 |
| Tempered SMC | 61074 | 128 | Pass | 0.11461 | 0 | 0 |
| Sparse observation | 61075 | 128 | Fail | 0.01526 | 0 | 0 |
| Sparse observation, independent seed | 61076 | 1,024 | Pass | 0.42121 | 0 | 0 |
| Quantiles prior | 61049_4 | 128 | Pass | 0.14964 | 0 | 0 |

The funnel's ranks passed, but the prevalence of sampling warnings makes
that result weak evidence of reliable inference. The sparse failure was one
ECDF crossing for the missing value. The independent follow-up used seed
14946732777670503523 and had no crossings. The exact Gaussian
probability integral transform for that missing value also stayed within
bands in both batches (p = 0.25034 and 0.38960); the original crossing
remains in the record.

The first mixture run (61049_1) falsely failed on the joint likelihood:
different arithmetic for the truth and posterior split exact discrete
ties and produced four crossings (p = 0.00012). The corrected harness
ranks both with the same independent likelihood and separately checks
the engine likelihood on every lane. The rerun changed neither
parameter-rank histogram. SMC's initial run (61050) already passed; the
corrected tie handling preserves that verdict. No engine defect was
established by these runs.
