# Rat proving ground

Build with the configured Cargo wrapper: cargo build --release -p rat-proving.
The private binary has three subcommands. See [the measured results](REPORT.md).

| Command | Evidence |
|---|---|
| rat-proving conformance POSTERIORDB [CASE] | Every reference parameter's mean, standard deviation, and 5th, 50th, and 95th percentiles within four combined MCSE. |
| rat-proving sbc [CASE\|all] [REPLICATES] [SEED] | Randomized ranks against simultaneous ECDF bands for six independent generators. |
| rat-proving timing POSTERIORDB [CASE\|hamden] | Conformance plus scalar gradient throughput and end-to-end seconds per worst bulk effective draw; Hamden forward wall time. |

POSTERIORDB is the unpacked repository at the revision in
[posteriors/manifest.json](posteriors/manifest.json). The archive and its draws
stay under the ignored references/ directory. The imported fixtures and
transformations are documented in [posteriors](posteriors/README.md).

Conformance uses four chains, 1,500 warmup draws and 2,500 retained draws per
chain. Reference chain boundaries are retained. The standard deviation MCSE
is the mean MCSE of squared deviations divided by twice the sample standard
deviation. Quantile MCSE uses rank-effective sample size. The combined MCSE
is the quadrature sum of the two sources' errors. Any crossing fails the
case; convergence or importance warnings and the sampling rung for each
chain are printed separately.

SBC uses 16 posterior draws per replication. NUTS takes four evenly spaced
draws from each of four chains, with randomized offsets. A replication with
bulk or tail ESS below 32 in any test quantity moves to the predeclared
longer run. The output counts inadequate ESS, divergences and low E-BFMI
separately after that check.
SMC takes one draw per independently initialized particle population.
Truth generators are independent of Rat. Each case tests two parameter
quantities and the joint log likelihood; tied ranks are randomized. The
two-sided binomial ECDF bands use 8,192 simulated uniform trajectories
(Säilynoja et al., § 2.2) with a per-quantity error rate of 5%/3.

Launch measured or sustained runs only under Slurm. A NUTS invocation uses
four physical cores in one task; the SMC SBC case uses one core. Use one
hardware thread per physical core, and bind the native srun step. Time
measurements begin after reference input loading; gradients use 4,096
allocation-free evaluations at one finite coordinate, independently of
the full inference timing. Hamden uses 11 complete forward runs of 16,384
draws and reports median and range. The normal gate checks fixtures without
running inference.
