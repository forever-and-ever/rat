use std::{ops::Range, thread};

use crate::{
    check::{Expr, Graph, NodeId, NodeKind},
    infer::{self, InferenceError, LogDensity, LogParts, NutsSettings, Position, TemperedTarget},
    program::{Axis, Binary, Input, Value, Workspace},
    readout::{self, ReadoutError, SuspectReason},
};

use super::{
    Ensemble, Error, Route, Settings,
    assembly::{
        Assembly, Binding, Density, Dimensions, Mode, ModelFamily, Space, assemble, event_axis,
        sum_factors,
    },
    enumeration::{Contraction, Enumeration, finite},
    expression::{Layout, Lower, axis, dependencies},
    kernels::Dominance,
    unsigned,
};

const BATCH: usize = 256;
const SEGMENT: usize = 2048;

pub(super) fn plan(graph: &Graph, evidence: bool) -> Result<(Route, Option<Assembly>), Error> {
    if !evidence && graph.conditioned.is_empty() {
        return Ok((Route::Forward, None));
    }
    if !evidence {
        let nuts = finite(graph)
            .and_then(|finite| assemble(graph, Mode::Density(Route::Nuts), &finite, 0, None));
        match nuts {
            Ok(nuts) => return Ok((Route::Nuts, Some(nuts))),
            Err(
                Error::IntractableEnumeration | Error::Program(crate::program::Fault::SizeOverflow),
            ) => {}
            Err(error) => return Err(error),
        }
    }
    Ok((Route::Smc, None))
}

/// An allocation-free gradient evaluator can be created for each worker.
pub struct GradientProgram {
    assembly: Assembly,
    density: Value,
}

impl GradientProgram {
    pub fn evaluator(&self) -> impl LogDensity + '_ {
        Target::new(&self.assembly, self.density)
    }
}

/// Compiles the scalar marginalized gradient without initializing chains.
///
/// # Errors
/// Rejects a graph that cannot be lowered. Returns no evaluator on routes
/// that do not use gradients.
pub fn gradient_program(graph: &Graph) -> Result<Option<GradientProgram>, Error> {
    let (_, assembly) = plan(graph, false)?;
    let Some(assembly) = assembly else {
        return Ok(None);
    };
    let Some(Density::Marginal(contraction)) = &assembly.density else {
        return Err(Error::InvalidGraph("missing marginal gradient"));
    };
    let density = contraction.density;
    Ok(Some(GradientProgram { assembly, density }))
}

/// Selects a route without drawing from it.
///
/// # Errors
/// Rejects graphs that cannot be lowered.
pub fn plan_route(graph: &Graph, evidence: bool) -> Result<Route, Error> {
    Ok(plan(graph, evidence)?.0)
}

/// Evaluates a checked graph and returns aligned physical draws.
///
/// # Errors
/// Rejects invalid settings, unrepresentable programs, numerical failures or
/// graphs with no usable posterior support.
pub fn infer(graph: &Graph, settings: Settings) -> Result<Ensemble, Error> {
    let (route, nuts) = plan(graph, settings.evidence)?;
    let mut chain_ends = Vec::new();
    let mut chain_tuning = Vec::new();
    let mut suspect = Vec::new();
    let mut log_evidence = None;
    let mut positions = Vec::new();
    let draws = match route {
        Route::Forward => settings.forward_draws,
        Route::Nuts => {
            let density = nuts.ok_or(Error::InvalidGraph("missing marginal density"))?;
            let Density::Marginal(contraction) = density
                .density
                .as_ref()
                .ok_or(Error::InvalidGraph("missing marginal contraction"))?
            else {
                return Err(Error::InvalidGraph("NUTS received a split density"));
            };
            let chain_len =
                usize::try_from(settings.draws).map_err(|_| InferenceError::InvalidSchedule)?;
            let draws = settings
                .chains
                .checked_mul(chain_len)
                .filter(|&n| n != 0)
                .ok_or(InferenceError::InvalidSchedule)?;
            let mut recovery = density.program.workspace();
            let mut states = contraction.recovery();
            if density.dimensions.continuous == 0 {
                recovery.forward();
                if !recovery.value(contraction.density)?[0].is_finite() {
                    return Err(InferenceError::ImpossibleLikelihood.into());
                }
                for draw in 0..draws {
                    let mut position = position(&density.dimensions);
                    recover(
                        graph,
                        contraction,
                        &recovery,
                        &mut states,
                        &mut position,
                        settings.seed,
                        draw,
                    )?;
                    positions.push(position);
                }
            } else {
                let prior = prior(graph, Route::Nuts, settings.seed, 32)?;
                let fallback = prior
                    .into_iter()
                    .filter_map(|p| {
                        p.continuous
                            .iter()
                            .all(|v| v.is_finite())
                            .then_some(p.continuous)
                    })
                    .collect::<Vec<_>>();
                let run = infer::nuts(
                    || Target::new(&density, contraction.density),
                    NutsSettings {
                        chains: settings.chains,
                        tune: settings.tune,
                        draws: settings.draws,
                        seed: settings.seed,
                    },
                    &fallback,
                )?;
                suspect.extend(run.pathfinder_tail.suspect_reason());
                let mut energies = Vec::with_capacity(draws);
                let mut divergent = Vec::with_capacity(draws);
                for chain in run.chains {
                    chain_tuning.push(chain.tuning);
                    for draw in chain.draws {
                        let mut position = Position {
                            continuous: draw.position,
                            discrete: vec![0; density.dimensions.discrete].into(),
                        };
                        if !position.discrete.is_empty() {
                            install(
                                &mut recovery,
                                &density.inputs,
                                std::slice::from_ref(&position),
                                1,
                            )?;
                            recovery.forward();
                            recover(
                                graph,
                                contraction,
                                &recovery,
                                &mut states,
                                &mut position,
                                settings.seed,
                                positions.len(),
                            )?;
                        }
                        positions.push(position);
                        energies.push(draw.energy);
                        divergent.push(draw.divergent);
                    }
                    chain_ends.push(positions.len());
                }
                if chain_len < 2 {
                    for (chain, divergent) in divergent.into_iter().enumerate() {
                        if divergent {
                            suspect.push(SuspectReason::Divergences { chain, count: 1 });
                        }
                        suspect.push(SuspectReason::EnergyBfmiUnavailable { chain });
                    }
                } else {
                    for (chain, diagnostic) in
                        readout::nuts_diagnostics(&energies, &divergent, &chain_ends)?
                            .into_iter()
                            .enumerate()
                    {
                        suspect.extend(diagnostic.suspect_reasons(chain));
                    }
                }
            }
            draws
        }
        Route::Smc => {
            let prior = prior(graph, Route::Smc, settings.seed, settings.particles)?;
            let density = assemble(
                graph,
                Mode::Density(Route::Smc),
                &Enumeration::new(),
                settings.seed,
                None,
            )?;
            let Some(Density::Split {
                prior: log_prior,
                likelihood,
            }) = density.density
            else {
                return Err(Error::InvalidGraph("SMC received a marginal density"));
            };
            let target = Tempered {
                inputs: &density.inputs,
                workspace: density.program.workspace(),
                prior: log_prior,
                likelihood,
            };
            let run = infer::smc(target, prior, settings.seed)?;
            log_evidence = Some(run.log_evidence);
            positions = run
                .particles
                .into_iter()
                .map(|particle| particle.position)
                .collect();
            positions.len()
        }
    };
    if draws == 0 {
        return Err(InferenceError::InvalidSchedule.into());
    }

    let mode = if route == Route::Forward {
        Mode::Forward
    } else {
        Mode::Posterior
    };
    let lanes = draws.min(BATCH);
    let assembly = assemble(graph, mode, &Enumeration::new(), settings.seed, Some(lanes))?;
    let layouts = graph
        .nodes
        .iter()
        .enumerate()
        .map(|(i, node)| Layout::node(&assembly.program, NodeId(i), node))
        .collect::<Result<Vec<_>, _>>()?;
    let Samples {
        columns,
        prior,
        likelihood,
    } = materialize(&assembly, &layouts, &positions, draws, lanes)?;
    if !chain_ends.is_empty() {
        diagnose(graph, &columns, draws, &chain_ends, &mut suspect)?;
    }
    Ok(Ensemble {
        columns,
        draws,
        chain_ends,
        chain_tuning,
        seed: settings.seed,
        route,
        log_prior: prior,
        log_likelihood: likelihood,
        log_evidence,
        suspect,
    })
}

fn diagnose(
    graph: &Graph,
    columns: &[Box<[f64]>],
    draws: usize,
    chain_ends: &[usize],
    suspect: &mut Vec<SuspectReason>,
) -> Result<(), Error> {
    // The stored reasons need not duplicate one failure across a plate.
    let (mut rhat, mut bulks, mut tails) = (1.01_f64, 400.0_f64, 400.0_f64);
    let mut unavailable = false;
    for (node, column) in graph.nodes.iter().zip(columns) {
        let fixed = match &node.kind {
            NodeKind::Constant(_)
            | NodeKind::Observed {
                observations: crate::check::Observations::Dense(_),
                ..
            } => continue,
            NodeKind::Observed {
                observations: crate::check::Observations::Sparse(data),
                ..
            } => data
                .keys()
                .map(|offsets| {
                    node.plates
                        .iter()
                        .zip(offsets)
                        .fold(0, |element, (&plate, &i)| {
                            element * graph.plates[plate.0].extent + i
                        })
                })
                .collect::<std::collections::BTreeSet<_>>(),
            _ => std::collections::BTreeSet::new(),
        };
        let packed_event = if let crate::check::Support::Correlation(plate) = node.support {
            Some(super::expression::lower_triangle(
                graph.plates[plate.0].extent,
            )?)
        } else {
            None
        };
        for (element, values) in column.chunks_exact(draws).enumerate() {
            if fixed.contains(&element)
                || packed_event.is_some_and(|width| element % width == 0)
                || matches!(node.kind, NodeKind::Computed(_))
                    && values.iter().all(|x| x.total_cmp(&values[0]).is_eq())
            {
                continue;
            }
            let metrics = match readout::diagnose(values, chain_ends) {
                Ok(metrics) => metrics,
                Err(ReadoutError::ShortChain { .. }) => {
                    unavailable = true;
                    continue;
                }
                Err(error) => return Err(error.into()),
            };
            if let Some(value) = metrics.r_hat {
                rhat = rhat.max(value);
            } else {
                unavailable = true;
            }
            bulks = bulks.min(metrics.bulk_ess);
            tails = tails.min(metrics.tail_ess);
        }
    }
    suspect.extend((rhat > 1.01).then_some(SuspectReason::RHat(rhat)));
    suspect.extend(unavailable.then_some(SuspectReason::RHatUnavailable));
    suspect.extend((bulks < 400.0).then_some(SuspectReason::BulkEss(bulks)));
    suspect.extend((tails < 400.0).then_some(SuspectReason::TailEss(tails)));
    Ok(())
}

fn position(dimensions: &Dimensions) -> Position {
    Position {
        continuous: vec![0.0; dimensions.continuous].into(),
        discrete: vec![0; dimensions.discrete].into(),
    }
}

fn prior(graph: &Graph, route: Route, seed: u64, draws: usize) -> Result<Vec<Position>, Error> {
    if draws == 0 {
        return Err(InferenceError::InvalidSchedule.into());
    }
    let lanes = draws.min(BATCH);
    let prior = assemble(
        graph,
        Mode::Prior(route),
        &Enumeration::new(),
        seed,
        Some(lanes),
    )?;
    let mut workspace = prior.program.workspace();
    let mut positions = (0..draws)
        .map(|_| position(&prior.dimensions))
        .collect::<Vec<_>>();
    for (batch, output) in positions.chunks_mut(lanes).enumerate() {
        workspace.seek((batch * lanes) as u64);
        workspace.forward();
        for binding in &prior.prior_coordinates {
            let values = workspace.value(binding.register)?;
            for (lane, output) in output.iter_mut().enumerate() {
                for (i, coordinate) in binding.range.clone().enumerate() {
                    let x = values[i * lanes + lane];
                    match binding.space {
                        Space::Continuous => output.continuous[coordinate] = x,
                        Space::Discrete => {
                            output.discrete[coordinate] =
                                unsigned(x).ok_or(InferenceError::InvalidInitialPositions)?;
                        }
                    }
                }
            }
        }
    }
    Ok(positions)
}

fn recover(
    graph: &Graph,
    contraction: &Contraction,
    workspace: &Workspace<'_>,
    states: &mut [Box<[usize]>],
    position: &mut Position,
    seed: u64,
    draw: usize,
) -> Result<(), Error> {
    contraction.draw(
        graph,
        workspace,
        states,
        &mut position.discrete,
        seed,
        draw as u64,
    )
}

pub(super) struct Target<'a> {
    inputs: &'a [Binding<Input>],
    workspace: Workspace<'a>,
    dimension: usize,
    density: Value,
}

impl<'a> Target<'a> {
    pub(super) fn new(assembly: &'a Assembly, density: Value) -> Self {
        Self {
            inputs: &assembly.inputs,
            workspace: assembly.program.workspace(),
            dimension: assembly.dimensions.continuous,
            density,
        }
    }

    fn logp(&mut self, position: &[f64], gradient: Option<&mut [f64]>) -> Result<f64, Error> {
        for binding in self.inputs {
            self.workspace
                .input_mut(binding.register)?
                .copy_from_slice(&position[binding.range.clone()]);
        }
        self.workspace.forward();
        let lp = self.workspace.value(self.density)?[0];
        if let Some(gradient) = gradient
            && lp.is_finite()
        {
            self.workspace.reverse(self.density)?;
            for binding in self.inputs {
                gradient[binding.range.clone()]
                    .copy_from_slice(self.workspace.gradient(binding.register.value())?);
            }
        }
        Ok(lp)
    }
}

impl LogDensity for Target<'_> {
    fn dimension(&self) -> usize {
        self.dimension
    }

    fn evaluate(&mut self, position: &[f64], gradient: Option<&mut [f64]>) -> f64 {
        self.logp(position, gradient).unwrap_or(f64::NAN)
    }
}

struct Tempered<'a> {
    inputs: &'a [Binding<Input>],
    workspace: Workspace<'a>,
    prior: Value,
    likelihood: Value,
}

impl Tempered<'_> {
    fn logs(&mut self, position: &Position) -> Result<LogParts, Error> {
        install(
            &mut self.workspace,
            self.inputs,
            std::slice::from_ref(position),
            1,
        )?;
        self.workspace.forward();
        Ok(LogParts {
            prior: self.workspace.value(self.prior)?[0],
            likelihood: self.workspace.value(self.likelihood)?[0],
        })
    }
}

impl TemperedTarget for Tempered<'_> {
    fn evaluate(&mut self, position: &Position) -> LogParts {
        self.logs(position).unwrap_or(LogParts {
            likelihood: f64::NAN,
            prior: f64::NAN,
        })
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "the numeric kernels reject any proposal above the exact discrete integer domain"
)]
fn install(
    workspace: &mut Workspace<'_>,
    bindings: &[Binding<Input>],
    positions: &[Position],
    lanes: usize,
) -> Result<(), Error> {
    for binding in bindings {
        let input = workspace.input_mut(binding.register)?;
        for (cell, coordinate) in input.chunks_exact_mut(lanes).zip(binding.range.clone()) {
            for (x, position) in cell.iter_mut().zip(positions) {
                *x = match binding.space {
                    Space::Continuous => position.continuous[coordinate],
                    Space::Discrete => position.discrete[coordinate] as f64,
                };
            }
        }
    }
    Ok(())
}

struct Samples {
    columns: Vec<Box<[f64]>>,
    prior: Option<Box<[f64]>>,
    likelihood: Option<Box<[f64]>>,
}

impl Samples {
    fn new(layouts: &[Layout], draws: usize, density: bool) -> Result<Self, Error> {
        let columns = layouts
            .iter()
            .map(|layout| {
                let len = draws
                    .checked_mul(layout.native_indices.len())
                    .filter(|&len| len <= isize::MAX as usize / size_of::<f64>())
                    .ok_or(crate::program::Fault::SizeOverflow)?;
                Ok(vec![0.0; len].into())
            })
            .collect::<Result<Vec<_>, Error>>()?;
        Ok(Self {
            columns,
            prior: density.then(|| vec![0.0; draws].into()),
            likelihood: density.then(|| vec![0.0; draws].into()),
        })
    }

    fn write(
        &mut self,
        assembly: &Assembly,
        layouts: &[Layout],
        workspace: &Workspace<'_>,
        offset: usize,
        batch: Range<usize>,
        size: usize,
        lanes: usize,
    ) -> Result<(), Error> {
        for (id, ((value, layout), target)) in assembly
            .columns
            .iter()
            .zip(layouts)
            .zip(&mut self.columns)
            .enumerate()
        {
            let value = value.ok_or(Error::InvalidGraph("missing output column"))?;
            let source = workspace.value(value)?;
            for (element, (&index, chunk)) in layout
                .native_indices
                .iter()
                .zip(target.chunks_exact_mut(size))
                .enumerate()
            {
                let values = &source[index * lanes..index * lanes + batch.len()];
                if let Some(local) = values.iter().position(|value| !value.is_finite()) {
                    return Err(Error::NonfiniteColumn {
                        node: NodeId(id),
                        element,
                        draw: offset + batch.start + local,
                    });
                }
                chunk[batch.clone()].copy_from_slice(values);
            }
        }
        if let Some(Density::Split { prior, likelihood }) = assembly.density
            && let (Some(priors), Some(likelihoods)) = (&mut self.prior, &mut self.likelihood)
        {
            priors[batch.clone()].copy_from_slice(&workspace.value(prior)?[..batch.len()]);
            likelihoods[batch.clone()]
                .copy_from_slice(&workspace.value(likelihood)?[..batch.len()]);
        }
        Ok(())
    }

    fn join(&mut self, draws: usize, offset: usize, size: usize, part: Self) {
        for (column, segment) in self.columns.iter_mut().zip(part.columns) {
            for (target, source) in column
                .chunks_exact_mut(draws)
                .zip(segment.chunks_exact(size))
            {
                target[offset..offset + size].copy_from_slice(source);
            }
        }
        if let (Some(target), Some(segment)) = (&mut self.prior, part.prior) {
            target[offset..offset + size].copy_from_slice(&segment);
        }
        if let (Some(target), Some(segment)) = (&mut self.likelihood, part.likelihood) {
            target[offset..offset + size].copy_from_slice(&segment);
        }
    }
}

fn materialize(
    assembly: &Assembly,
    layouts: &[Layout],
    positions: &[Position],
    draws: usize,
    lanes: usize,
) -> Result<Samples, Error> {
    let parallelism = thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    let workers = parallelism.min(draws.div_ceil(SEGMENT));
    let density = assembly.density.is_some();
    if workers <= 1 {
        return materialize_segment(assembly, layouts, positions, 0, draws, lanes, density);
    }
    let segment = draws.div_ceil(workers);
    let mut samples = Samples::new(layouts, draws, density)?;
    thread::scope(|scope| {
        let handles = (0..draws)
            .step_by(segment)
            .map(|offset| {
                let size = segment.min(draws - offset);
                scope.spawn(move || {
                    let part = materialize_segment(
                        assembly, layouts, positions, offset, size, lanes, density,
                    )?;
                    Ok::<_, Error>((offset, size, part))
                })
            })
            .collect::<Vec<_>>();
        for worker in handles {
            let (offset, size, part) = worker
                .join()
                .map_err(|_| InferenceError::WorkerPanicked)??;
            samples.join(draws, offset, size, part);
        }
        Ok::<_, Error>(())
    })?;
    Ok(samples)
}

fn materialize_segment(
    assembly: &Assembly,
    layouts: &[Layout],
    positions: &[Position],
    offset: usize,
    size: usize,
    lanes: usize,
    density: bool,
) -> Result<Samples, Error> {
    let mut output = Samples::new(layouts, size, density)?;
    let mut workspace = assembly.program.workspace();
    for local in (0..size).step_by(lanes) {
        let end = (local + lanes).min(size);
        if !positions.is_empty() {
            install(
                &mut workspace,
                &assembly.inputs,
                &positions[offset + local..offset + end],
                lanes,
            )?;
        }
        workspace.seek((offset + local) as u64);
        workspace.forward();
        output.write(
            assembly,
            layouts,
            &workspace,
            offset,
            local..end,
            size,
            lanes,
        )?;
    }
    Ok(output)
}

type ColumnBinding = (NodeId, Input, Layout);

fn input_column(lower: &mut Lower<'_>, id: NodeId) -> Result<ColumnBinding, Error> {
    let layout = Layout::node(&lower.program, id, &lower.graph.nodes[id.0])?;
    let mut axes = layout.axes.to_vec();
    axes.push(Axis::Draw);
    let input = lower.program.input(&axes)?;
    lower.nodes[id.0] = Some(input.value());
    Ok((id, input, layout))
}

fn batch_columns(
    lower: &Lower<'_>,
    bindings: &[ColumnBinding],
    ensemble: &Ensemble,
    lanes: usize,
    result: Value,
    support: &[Value],
) -> Result<Box<[f64]>, Error> {
    for (id, _, layout) in bindings {
        if ensemble.columns.get(id.0).map(|x| x.len())
            != layout.native_indices.len().checked_mul(ensemble.draws)
        {
            return Err(Error::InvalidEnsemble);
        }
    }
    let mut workspace = lower.program.workspace();
    let mut output = vec![0.0; ensemble.draws];
    for start in (0..ensemble.draws).step_by(lanes) {
        let end = (start + lanes).min(ensemble.draws);
        for (id, register, layout) in bindings {
            let input = workspace.input_mut(*register)?;
            for (&i, source) in layout
                .native_indices
                .iter()
                .zip(ensemble.columns[id.0].chunks_exact(ensemble.draws))
            {
                input[i * lanes..i * lanes + end - start].copy_from_slice(&source[start..end]);
            }
        }
        workspace.forward();
        for &test in support {
            if workspace.value(test)?.contains(&0.0) {
                return Err(Error::ReweightNotDominated);
            }
        }
        output[start..end].copy_from_slice(&workspace.value(result)?[..end - start]);
    }
    Ok(output.into())
}

/// Evaluates a checked scalar query expression over the supplied draws.
/// Out-of-domain values are returned for the caller's condition mask to handle.
///
/// # Errors
/// Rejects an unrepresentable expression or incompatible Ensemble columns.
pub fn evaluate_query(
    graph: &Graph,
    ensemble: &Ensemble,
    expr: &Expr,
) -> Result<Box<[f64]>, Error> {
    let lanes = ensemble.draws.clamp(1, BATCH);
    let mut lower = Lower::new(graph, Some(lanes))?;
    let bindings = dependencies(expr)
        .into_iter()
        .map(|id| input_column(&mut lower, id))
        .collect::<Result<Vec<_>, _>>()?;
    let value = lower.expr(expr)?;
    let result = lower.program.broadcast(value, &[Axis::Draw])?;
    if lower.program.axes(result)? != [Axis::Draw] {
        return Err(Error::InvalidGraph(
            "a query must gather or reduce every plate",
        ));
    }
    batch_columns(&lower, &bindings, ensemble, lanes, result, &[])
}

/// Evaluates physical prior ratios for changed parentless random nodes.
/// Candidate parameters must be absolutely continuous with respect to base
/// parameters at every plate element.
///
/// # Errors
/// Rejects incompatible graphs, non-root changes and unproved support inclusion.
pub fn log_prior_ratio(
    base: &Graph,
    modified: &Graph,
    ensemble: &Ensemble,
) -> Result<Box<[f64]>, Error> {
    if base.nodes.len() != modified.nodes.len()
        || base.plates != modified.plates
        || base.levels != modified.levels
    {
        return Err(Error::ReweightNotDominated);
    }
    let lanes = ensemble.draws.clamp(1, BATCH);
    let mut lower = Lower::new(base, Some(lanes))?;
    let zero = lower.program.scalar(0.0)?;
    let mut bindings = Vec::new();
    let mut factors = Vec::new();
    let mut support = Vec::new();
    for (index, (from, to)) in base.nodes.iter().zip(&modified.nodes).enumerate() {
        if from.kind == to.kind {
            continue;
        }
        let id = NodeId(index);
        let (
            NodeKind::Random {
                distribution: base, ..
            },
            NodeKind::Random {
                distribution: candidate,
                ..
            },
        ) = (&from.kind, &to.kind)
        else {
            return Err(Error::ReweightNotDominated);
        };
        if from.name != to.name
            || from.plates != to.plates
            || from.value_type != to.value_type
            || from.recurrence.is_some()
            || to.recurrence.is_some()
            || !from.dependencies.is_empty()
            || !to.dependencies.is_empty()
        {
            return Err(Error::ReweightNotDominated);
        }
        lower.reset_scope();
        let binding = input_column(&mut lower, id)?;
        let value = binding.1.value();
        bindings.push(binding);
        let base = ModelFamily::new(&mut lower, id, from, base)?;
        let candidate = ModelFamily::new(&mut lower, id, to, candidate)?;
        let event = event_axis(id, from);
        let outer = from
            .plates
            .iter()
            .filter(|&&p| Some(p) != from.support.event_plate())
            .copied()
            .map(axis)
            .collect::<Vec<_>>();
        support.push(Dominance::check(
            &mut lower.program,
            &base,
            &candidate,
            &outer,
        )?);
        if event != event_axis(id, to) {
            return Err(Error::ReweightNotDominated);
        }
        let old = base.physical_density(&mut lower.program, value, &outer)?;
        let new = candidate.physical_density(&mut lower.program, value, &outer)?;
        factors.push(lower.program.binary(Binary::Sub, new, old)?);
    }
    let ratio = sum_factors(&mut lower.program, &factors, zero)?;
    let ratio = lower.program.broadcast(ratio, &[Axis::Draw])?;
    batch_columns(&lower, &bindings, ensemble, lanes, ratio, &support)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{check, syntax};

    fn graph(source: &str, attachments: &check::Attachments) -> Result<Graph, Error> {
        let model = syntax::parse(source).map_err(Error::Check)?;
        check::check(&model, attachments).map_err(Error::Check)
    }

    #[test]
    fn forward_draws_preserve_keyed_recurrences_and_are_batch_invariant() -> Result<(), Error> {
        let graph = graph(
            include_str!("../../fixtures/hamden.rat"),
            &check::Attachments::new(),
        )?;
        let seed = 61;
        let short = infer(
            &graph,
            Settings {
                seed,
                forward_draws: 73,
                ..Settings::default()
            },
        )?;
        let long = infer(
            &graph,
            Settings {
                seed,
                forward_draws: 4100,
                ..Settings::default()
            },
        )?;
        for (a, b) in short.columns.iter().zip(&long.columns) {
            for (a, b) in a.chunks_exact(short.draws).zip(b.chunks_exact(long.draws)) {
                assert_eq!(a, &b[..short.draws]);
            }
        }
        let expr = syntax::parse_expression("value[3]").map_err(Error::Check)?;
        let checked = check::check_read_expression(&graph, &expr).map_err(Error::Check)?;
        let selected = evaluate_query(&graph, &short, &checked)?;
        let id = graph
            .nodes
            .iter()
            .position(|node| node.name == "value")
            .ok_or(Error::InvalidGraph("value fixture"))?;
        assert_eq!(selected.as_ref(), &short.columns[id][2 * short.draws..]);
        Ok(())
    }

    #[test]
    fn plated_enumeration_recovers_the_joint_and_masks_observed_cells() -> Result<(), Error> {
        let graph = graph(
            r#"
question "Recover the joint discrete posterior"
plate trial = 1 ..= 3
global ~ Bernoulli(p: 0.25)
  gloss "Shared regime"
  because "One quarter in the alternate regime" judgment by owner
local[trial] ~ Bernoulli(p: if global { 0.8 } else { 0.2 })
  gloss "Local regime"
  because "There are two regimes" judgment by owner
report[trial] ~ Bernoulli(p: if local[trial] { 0.9 } else { 0.1 }) = { [1]: true, [3]: true }
  gloss "Reported result"
  because "Two positive reports" data by owner
  source "Reports one and three"
target global
target local
"#,
            &check::Attachments::new(),
        )?;
        let (route, density) = plan(&graph, false)?;
        assert_eq!(route, Route::Nuts);
        let density = density.ok_or(Error::InvalidGraph("enumerated fixture"))?;
        let Some(Density::Marginal(contraction)) = density.density else {
            return Err(Error::InvalidGraph("enumerated fixture"));
        };
        let low = 0.26_f64;
        let high = 0.74_f64;
        let evidence = 0.25 * high.powi(2) + 0.75 * low.powi(2);
        let mut w = density.program.workspace();
        w.forward();
        assert!((w.value(contraction.density)?[0] - evidence.ln()).abs() < 1e-13);
        let sample = infer(
            &graph,
            Settings {
                seed: 952,
                chains: 1,
                draws: 8192,
                ..Settings::default()
            },
        )?;
        let posterior = 0.25 * high.powi(2) / evidence;
        let marginal = sample.columns[0].iter().sum::<f64>() / super::super::count(sample.draws);
        let observed_cells = sample.columns[2]
            .chunks_exact(sample.draws)
            .collect::<Vec<_>>();
        assert!((marginal - posterior).abs() < 0.025);
        assert!(
            observed_cells[0]
                .iter()
                .chain(observed_cells[2])
                .all(|&x| x >= 1.0)
        );
        assert!(observed_cells[1].iter().any(|&x| x < 1.0));
        let joint = sample.columns[0]
            .iter()
            .zip(sample.columns[1].iter())
            .map(|(x, y)| x * y)
            .sum::<f64>()
            / super::super::count(sample.draws);
        assert!((joint - posterior * 0.8 * 0.9 / high).abs() < 0.025);
        Ok(())
    }

    #[test]
    fn joint_families_and_evidence_use_event_and_draw_axes() -> Result<(), Error> {
        let families = graph(
            include_str!("../../fixtures/families.rat"),
            &check::Attachments::new(),
        )?;
        let forward = infer(
            &families,
            Settings {
                seed: 36,
                forward_draws: 129,
                ..Settings::default()
            },
        )?;
        assert_eq!(forward.route, Route::Forward);
        assert_eq!(forward.columns.len(), families.nodes.len());

        let observed = graph(
            r#"
question "Does adaptive tempering recover evidence?"
p ~ Beta(alpha: 1, beta: 1)
  gloss "Chance"
answer ~ Bernoulli(p: p) = true
  gloss "Observation"
  because "One observed success" data by owner
  source "Trial record"
target p
"#,
            &check::Attachments::new(),
        )?;
        let sample = infer(
            &observed,
            Settings {
                seed: 619,
                particles: 2048,
                evidence: true,
                ..Settings::default()
            },
        )?;
        assert_eq!(sample.route, Route::Smc);
        let evidence = sample
            .log_evidence
            .ok_or(Error::InvalidGraph("missing evidence"))?;
        assert!((evidence.exp() - 0.5).abs() < 0.04);
        let average = sample.columns[0].iter().sum::<f64>() / super::super::count(sample.draws);
        assert!((average - 2.0 / 3.0).abs() < 0.045);
        Ok(())
    }
}
