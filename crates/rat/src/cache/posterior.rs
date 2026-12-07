use std::io;

use rat_engine::{
    check::{Graph, Node, Type},
    compile::{CACHE_EPOCH, Ensemble, Settings, infer},
};

use crate::{Fault, Result};

use super::{
    Cache, Claim, DensityColumns, Diagnostics, Ensemble as StoredEnsemble, Inputs, Layout,
    NodeColumn, Origin, StoredNutsTuning, StoredSuspectReason,
};

impl Cache {
    /// Read cached draws or sample a checked graph under the key's claim.
    ///
    /// The graph must be the checked model and Gambit recorded in the inputs.
    /// Runs synchronously; call outside the GUI thread.
    ///
    /// # Errors
    /// Returns a fault on invalid inputs, failed reads, or an engine failure.
    pub fn infer(&self, graph: &Graph, origin: Origin, inputs: Inputs) -> Result<Ensemble> {
        let settings = settings(&inputs)?;
        let mut claim = self.claim(inputs)?;
        if let Some(ensemble) = read_cached(&mut claim, origin.clone(), graph, settings.seed)? {
            return Ok(ensemble);
        }
        let ensemble = infer(graph, settings).map_err(engine_error)?;
        let layout = layout(graph, &ensemble)?;
        let values = ensemble
            .columns
            .iter()
            .map(AsRef::as_ref)
            .chain(ensemble.log_prior.as_deref())
            .chain(ensemble.log_likelihood.as_deref())
            .flatten()
            .copied();
        match claim.publish(origin, layout, values) {
            Ok(()) | Err(Fault::CacheFull) => {}
            Err(fault) => eprintln!("rat: Ensemble not cached: {fault}"),
        }
        Ok(ensemble)
    }

    /// Restore cached draws, or wait for a producer holding the key's claim.
    ///
    /// # Errors
    /// Returns a fault on storage failure or unsupported inputs.
    pub fn cached(
        &self,
        graph: &Graph,
        origin: Origin,
        inputs: Inputs,
    ) -> Result<Option<Ensemble>> {
        let seed = settings(&inputs)?.seed;
        read_cached(&mut self.claim(inputs)?, origin, graph, seed)
    }
}

fn settings(inputs: &Inputs) -> Result<Settings> {
    if inputs.epoch != CACHE_EPOCH {
        return Err(Fault::Input(format!(
            "unsupported engine epoch {}",
            inputs.epoch
        )));
    }
    let settings = &inputs.settings;
    Ok(Settings {
        seed: inputs.seed.get(),
        forward_draws: usize::try_from(settings.forward_draws).map_err(engine_error)?,
        chains: usize::try_from(settings.chains).map_err(engine_error)?,
        tune: u64::from(settings.tune),
        draws: u64::from(settings.draws),
        particles: usize::try_from(settings.particles).map_err(engine_error)?,
        evidence: false,
    })
}

fn read_cached(
    claim: &mut Claim<'_>,
    origin: Origin,
    graph: &Graph,
    seed: u64,
) -> Result<Option<Ensemble>> {
    match claim.read(origin) {
        Ok(Some(mut entry)) => match decode(&mut entry, graph, seed) {
            Ok(ensemble) => return Ok(Some(ensemble)),
            Err(error) => {
                eprintln!("rat: discarding cached Ensemble: {error}");
            }
        },
        Ok(None) => return Ok(None),
        Err(Fault::Corrupt { .. } | Fault::Format { .. }) => {}
        Err(error) => return Err(error),
    }
    claim.discard()?;
    Ok(None)
}

fn layout(graph: &Graph, ensemble: &Ensemble) -> Result<Layout> {
    let mut offset = 0;
    let draws = u32::try_from(ensemble.draws).map_err(engine_error)?;
    let mut nodes = Vec::with_capacity(graph.nodes.len());
    for (index, node) in graph.nodes.iter().enumerate() {
        let (plates, extents) = shape(graph, node)?;
        let column = ensemble.columns.get(index).ok_or_else(invalid_layout)?;
        let expected = length(&extents, ensemble.draws).ok_or_else(invalid_layout)?;
        if expected != column.len() {
            return Err(invalid_layout());
        }
        nodes.push(NodeColumn {
            node: node.name.clone(),
            plates,
            extents,
            offset,
        });
        offset = offset
            .checked_add(u64::try_from(column.len()).map_err(engine_error)?)
            .ok_or_else(invalid_layout)?;
    }
    let chain_boundaries = if ensemble.chain_ends.is_empty() {
        Vec::new()
    } else {
        std::iter::once(Ok(0))
            .chain(ensemble.chain_ends.iter().map(|&n| u32::try_from(n)))
            .collect::<std::result::Result<_, _>>()
            .map_err(engine_error)?
    };
    let densities = match (&ensemble.log_prior, &ensemble.log_likelihood) {
        (Some(prior), Some(likelihood))
            if prior.len() == ensemble.draws && likelihood.len() == ensemble.draws =>
        {
            Some(DensityColumns {
                log_prior: offset,
                log_likelihood: offset
                    .checked_add(u64::from(draws))
                    .ok_or_else(invalid_layout)?,
            })
        }
        (None, None) => None,
        _ => return Err(invalid_layout()),
    };
    let suspect = ensemble
        .suspect
        .iter()
        .copied()
        .map(StoredSuspectReason)
        .collect();
    Ok(Layout {
        route: ensemble.route,
        draws,
        chain_boundaries,
        chain_tuning: ensemble
            .chain_tuning
            .iter()
            .copied()
            .map(StoredNutsTuning)
            .collect(),
        nodes,
        diagnostics: Diagnostics { suspect },
        densities,
        log_evidence: ensemble.log_evidence,
    })
}

fn decode(entry: &mut StoredEnsemble<'_>, graph: &Graph, seed: u64) -> Result<Ensemble> {
    let layout = entry.manifest.layout.clone();
    let draws = usize::try_from(layout.draws).map_err(engine_error)?;
    if layout.nodes.len() != graph.nodes.len() {
        return Err(invalid_layout());
    }
    for (column, node) in layout.nodes.iter().zip(&graph.nodes) {
        let (plates, extents) = shape(graph, node)?;
        if column.node != node.name || column.plates != plates || column.extents != extents {
            return Err(invalid_layout());
        }
    }
    let mut values = entry.values();
    let mut read = |count| {
        let values = values
            .by_ref()
            .take(count)
            .collect::<io::Result<Vec<_>>>()
            .map_err(engine_error)?;
        if values.len() != count {
            return Err(invalid_layout());
        }
        Ok(values.into_boxed_slice())
    };
    let columns = layout
        .nodes
        .iter()
        .map(|node| read(length(&node.extents, draws).ok_or_else(invalid_layout)?))
        .collect::<Result<Vec<_>>>()?;
    let (log_prior, log_likelihood) = if layout.densities.is_some() {
        (Some(read(draws)?), Some(read(draws)?))
    } else {
        (None, None)
    };
    let chain_ends = layout
        .chain_boundaries
        .into_iter()
        .skip(1)
        .map(usize::try_from)
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(engine_error)?;
    Ok(Ensemble {
        columns,
        draws,
        chain_ends,
        chain_tuning: layout
            .chain_tuning
            .into_iter()
            .map(|entry| entry.0)
            .collect(),
        seed,
        route: layout.route,
        log_prior,
        log_likelihood,
        log_evidence: layout.log_evidence,
        suspect: layout
            .diagnostics
            .suspect
            .into_iter()
            .map(|entry| entry.0)
            .collect(),
    })
}

fn shape(graph: &Graph, node: &Node) -> Result<(Vec<String>, Vec<u32>)> {
    let mut plates = Vec::new();
    let mut extents = Vec::new();
    for &id in &node.plates {
        let plate = graph.plates.get(id.0).ok_or_else(invalid_layout)?;
        plates.push(plate.name.clone());
        let size = if matches!(node.value_type, Type::Correlation(event) if event == id) {
            plate
                .extent
                .checked_add(1)
                .and_then(|tail| plate.extent.checked_mul(tail))
                .ok_or_else(invalid_layout)?
                / 2
        } else {
            plate.extent
        };
        extents.push(u32::try_from(size).map_err(engine_error)?);
    }
    Ok((plates, extents))
}

fn length(extents: &[u32], draws: usize) -> Option<usize> {
    extents.iter().try_fold(draws, |size, extent| {
        size.checked_mul(usize::try_from(*extent).ok()?)
    })
}

fn invalid_layout() -> Fault {
    Fault::Inference("cached or sampled columns do not match the checked graph".into())
}

fn engine_error(error: impl std::fmt::Display) -> Fault {
    Fault::Inference(error.to_string())
}
