use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
};

use crate::{
    check::{Constant, Graph, NodeId, NodeKind, Observations, Support, Type},
    numeric::UniformStream,
    program::{Axis, Binary, Program, Reduction, Value, Workspace},
};

use super::{
    Error,
    assembly::literal,
    count,
    expression::{Layout, Lower, axis, dependencies},
    unsigned,
};

pub(super) const MAX_ENUM_CELLS: usize = 1 << 23;

pub(super) type Enumeration = BTreeMap<NodeId, Box<[f64]>>;

pub(super) fn finite(graph: &Graph) -> Result<Enumeration, Error> {
    let mut result = Enumeration::new();
    let mut product = 1_usize;
    let mut constants = None;
    for &id in &graph.conditioned {
        let node = &graph.nodes[id.0];
        if !matches!(node.value_type, Type::Count | Type::Bool | Type::Level(_)) {
            continue;
        }
        match node.kind {
            NodeKind::Observed {
                observations: Observations::Sparse(ref data),
                ..
            } => {
                let cells = node
                    .plates
                    .iter()
                    .try_fold(1_usize, |n, p| n.checked_mul(graph.plates[p.0].extent));
                if cells == Some(data.len()) {
                    continue;
                }
            }
            NodeKind::Random { .. } => {}
            _ => continue,
        }
        if node.recurrence.is_some() {
            return Err(Error::IntractableEnumeration);
        }
        let states: Box<[f64]> = match &node.support {
            Support::Bool => Box::new([0.0, 1.0]),
            Support::Categorical => {
                let Type::Level(levels) = &node.value_type else {
                    return Err(Error::IntractableEnumeration);
                };
                levels.iter().map(|id| count(id.0)).collect()
            }
            Support::Count { upper: Some(upper) } => {
                if constants.is_none() {
                    constants = Some(constant_graph(graph)?);
                }
                let Some(lower) = &mut constants else {
                    return Err(Error::IntractableEnumeration);
                };
                if dependencies(upper)
                    .iter()
                    .any(|id| lower.nodes[id.0].is_none())
                {
                    return Err(Error::IntractableEnumeration);
                }
                lower.reset_scope();
                let maximum = lower.expr(upper)?;
                let mut workspace = lower.program.workspace();
                workspace.forward();
                let n = workspace.value(maximum)?.iter().try_fold(0, |max, &x| {
                    unsigned(x)
                        .map(|x| x.max(max))
                        .ok_or(Error::IntractableEnumeration)
                })?;
                let size = usize::try_from(n + 1).map_err(|_| Error::IntractableEnumeration)?;
                if node.plates.is_empty() && size > 4096 / product {
                    return Err(Error::IntractableEnumeration);
                }
                // Avoid materializing an unaddressable enumeration even before
                // its interacting factors would overflow the arena.
                let cells = node
                    .plates
                    .iter()
                    .try_fold(size, |n, p| n.checked_mul(graph.plates[p.0].extent));
                if cells.is_none_or(|n| n > MAX_ENUM_CELLS) {
                    return Err(Error::IntractableEnumeration);
                }
                (0..size).map(count).collect()
            }
            _ => return Err(Error::IntractableEnumeration),
        };
        if node.plates.is_empty() {
            product = product
                .checked_mul(states.len())
                .filter(|&n| n <= 4096)
                .ok_or(Error::IntractableEnumeration)?;
        }
        result.insert(id, states);
    }
    Ok(result)
}

fn constant_graph(graph: &Graph) -> Result<Lower<'_>, Error> {
    let mut lower = Lower::new(graph, None)?;
    for &id in &graph.order {
        let node = &graph.nodes[id.0];
        let value = match &node.kind {
            NodeKind::Constant(Constant::Data(data)) => {
                literal(&mut lower.program, id, node, data)?
            }
            NodeKind::Computed(expr) | NodeKind::Constant(Constant::Expression(expr))
                if node
                    .dependencies
                    .iter()
                    .all(|dep| lower.nodes[dep.0].is_some()) =>
            {
                lower.reset_scope();
                if let Some(recurrence) = &node.recurrence {
                    lower.previous = Some(lower.expr(&recurrence.initial)?);
                    let mut steps = Vec::new();
                    for i in 0..graph.plates[recurrence.plate.0].extent {
                        lower.fixed.insert(recurrence.plate, i);
                        lower.reset_scope();
                        let step = lower.expr(expr)?;
                        let axes = node
                            .plates
                            .iter()
                            .filter(|&&p| p != recurrence.plate)
                            .copied()
                            .map(axis)
                            .collect::<Vec<_>>();
                        let step = lower.program.broadcast(step, &axes)?;
                        lower.previous = Some(step);
                        steps.push(step);
                    }
                    lower.fixed.clear();
                    lower.previous = None;
                    lower.program.stack(axis(recurrence.plate), &steps)?
                } else {
                    lower.expr(expr)?
                }
            }
            _ => continue,
        };
        let axes = node.plates.iter().copied().map(axis).collect::<Vec<_>>();
        lower.nodes[id.0] = Some(lower.program.broadcast(value, &axes)?);
    }
    Ok(lower)
}

#[derive(Debug)]
pub(super) struct Eliminated {
    pub id: NodeId,
    pub axis: Axis,
    pub plates: Box<[Axis]>,
    pub states: Box<[f64]>,
    pub range: Range<usize>,
    pub rows: Option<Box<[Option<usize>]>>,
}

pub(super) struct Contraction {
    pub density: Value,
    reverse: Vec<Recovery>,
}

struct Recovery {
    variable: Eliminated,
    logits: Value,
    cells: usize,
    state_stride: usize,
    base: Box<[usize]>,
    parents: Vec<Parent>,
}

struct Parent {
    slot: usize,
    stride: usize,
    rows: Box<[usize]>,
}

pub(super) fn contract(
    program: &mut Program,
    mut factors: Vec<Value>,
    mut variables: Vec<Eliminated>,
    zero: Value,
) -> Result<Contraction, Error> {
    // Descend from maximal plate scopes. Each factor drops its surplus plates
    // before it is added to its bucket, so the prior is not replicated.
    variables.sort_by_key(|variable| (std::cmp::Reverse(variable.plates.len()), variable.axis));
    let mut reverse = Vec::with_capacity(variables.len());
    for (slot, variable) in variables.iter().enumerate() {
        let mut rest = Vec::new();
        let mut bucket = Vec::new();
        for factor in factors {
            let axes = program.axes(factor)?;
            if axes.contains(&variable.axis) {
                for parent in &variables[slot + 1..] {
                    if axes.contains(&parent.axis)
                        && parent
                            .plates
                            .iter()
                            .any(|axis| !variable.plates.contains(axis))
                    {
                        return Err(Error::IntractableEnumeration);
                    }
                }
                let surplus = axes
                    .iter()
                    .filter(|axis| {
                        matches!(axis, Axis::Plate(_)) && !variable.plates.contains(axis)
                    })
                    .copied()
                    .collect::<Vec<_>>();
                let mut value = factor;
                for axis in surplus {
                    value = program.reduce(Reduction::Sum, value, axis)?;
                }
                bucket.push(value);
            } else {
                rest.push(factor);
            }
        }
        let mut required = variable.plates.to_vec();
        required.push(variable.axis);
        let mut logits = program.broadcast(zero, &required)?;
        for factor in bucket {
            logits = program.binary(Binary::Add, logits, factor)?;
        }
        let axes = program.axes(logits)?.to_vec();
        let native = native_layout(program, &axes)?;
        let cells = Layout::new(program, &variable.plates)?.native_indices.len();
        let model = native_layout(program, &variable.plates)?;
        let cell_offset = |row, target: &BTreeMap<Axis, (usize, usize)>| {
            model
                .iter()
                .filter_map(|(axis, &(extent, stride))| {
                    target
                        .get(axis)
                        .map(|&(_, other)| row / stride % extent * other)
                })
                .sum()
        };
        let base = (0..cells).map(|row| cell_offset(row, &native)).collect();
        let mut parents = Vec::new();
        for (slot, parent) in variables.iter().enumerate().skip(slot + 1) {
            if let Some(&(_, stride)) = native.get(&parent.axis) {
                let parent_layout = native_layout(program, &parent.plates)?;
                let rows = (0..cells)
                    .map(|row| cell_offset(row, &parent_layout))
                    .collect();
                parents.push(Parent { slot, stride, rows });
            }
        }
        rest.push(program.reduce(Reduction::LogSumExp, logits, variable.axis)?);
        factors = rest;
        reverse.push((logits, cells, native[&variable.axis].1, base, parents));
    }
    let density = super::assembly::sum_factors(program, &factors, zero)?;
    let reverse = variables
        .into_iter()
        .zip(reverse)
        .map(
            |(variable, (logits, cells, state_stride, base, parents))| Recovery {
                variable,
                logits,
                cells,
                state_stride,
                base,
                parents,
            },
        )
        .collect();
    Ok(Contraction { density, reverse })
}

fn native_layout(
    program: &Program,
    axes: &[Axis],
) -> Result<BTreeMap<Axis, (usize, usize)>, Error> {
    let axes = axes.iter().copied().collect::<BTreeSet<_>>();
    let mut stride = 1_usize;
    let mut result = BTreeMap::new();
    for axis in axes.into_iter().rev() {
        let extent = program
            .extent(axis)
            .ok_or(crate::program::Fault::UnregisteredAxis(axis))?;
        result.insert(axis, (extent, stride));
        stride = stride
            .checked_mul(extent)
            .ok_or(crate::program::Fault::SizeOverflow)?;
    }
    Ok(result)
}

impl Contraction {
    pub(super) fn recovery(&self) -> Vec<Box<[usize]>> {
        self.reverse
            .iter()
            .map(|variable| vec![0; variable.cells].into())
            .collect()
    }

    pub(super) fn draw(
        &self,
        graph: &Graph,
        workspace: &Workspace<'_>,
        states: &mut [Box<[usize]>],
        out: &mut [u64],
        seed: u64,
        draw: u64,
    ) -> Result<(), Error> {
        for (slot, recovery) in self.reverse.iter().enumerate().rev() {
            let logits = workspace.value(recovery.logits)?;
            let support = &recovery.variable.states;
            let stream = UniformStream::new(seed, &graph.nodes[recovery.variable.id.0].name);
            let (assigned, parents) = states.split_at_mut(slot + 1);
            for (row, state) in assigned[slot].iter_mut().enumerate() {
                let base = recovery.base[row]
                    + recovery
                        .parents
                        .iter()
                        .map(|parent| {
                            parents[parent.slot - slot - 1][parent.rows[row]] * parent.stride
                        })
                        .sum::<usize>();
                let log = |i| logits[base + i * recovery.state_stride];
                let max = (0..support.len())
                    .map(log)
                    .fold(f64::NEG_INFINITY, f64::max);
                if !max.is_finite() {
                    return Err(Error::Sampler(
                        crate::infer::InferenceError::ImpossibleLikelihood,
                    ));
                }
                let mass = |i| (log(i) - max).exp();
                let threshold =
                    stream.at(row as u64, draw, 0) * (0..support.len()).map(mass).sum::<f64>();
                let mut total = 0.0;
                let mut selected = 0;
                for (i, weight) in (0..support.len()).map(mass).enumerate() {
                    if weight != 0.0 {
                        selected = i;
                    }
                    total += weight;
                    if threshold < total {
                        break;
                    }
                }
                *state = selected;
            }
            let value = |row: usize| {
                unsigned(support[assigned[slot][row]])
                    .ok_or(Error::InvalidGraph("invalid discrete state"))
            };
            for (i, x) in out[recovery.variable.range.clone()].iter_mut().enumerate() {
                let row = recovery
                    .variable
                    .rows
                    .as_ref()
                    .map_or(Some(i), |rows| rows[i])
                    .ok_or(Error::InvalidGraph("missing recovered index"))?;
                *x = value(row)?;
            }
        }
        Ok(())
    }
}
