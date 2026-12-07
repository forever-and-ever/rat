use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
};

use crate::{
    check::{
        Constant, Distribution, Expr, Family, Graph, Node, NodeId, NodeKind, Observations, Support,
        Type,
    },
    numeric::{UniformStream, transform::JointSupport},
    program::{Axis, Binary, Input, Program, Reduction, Unary, Value},
};

use super::{
    Error, Route, count,
    enumeration::{Contraction, Eliminated, Enumeration, MAX_ENUM_CELLS, contract},
    expression::{Layout, Lower, axis, dependencies, lane},
    kernels::{FamilySpec, Noncentred, Parametrization, Probability, Transform},
};

#[derive(Clone, Copy, Debug)]
pub(super) enum Mode {
    Forward,
    Prior(Route),
    Density(Route),
    Posterior,
}

impl Mode {
    const fn log_factors(self) -> bool {
        matches!(self, Self::Density(_) | Self::Posterior)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Space {
    Continuous,
    Discrete,
}

#[derive(Clone, Debug)]
pub(super) struct Binding<T> {
    pub space: Space,
    pub range: Range<usize>,
    pub register: T,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Dimensions {
    pub continuous: usize,
    pub discrete: usize,
}

impl Dimensions {
    fn allocate(&mut self, space: Space, len: usize) -> Result<Range<usize>, Error> {
        let cursor = match space {
            Space::Continuous => &mut self.continuous,
            Space::Discrete => &mut self.discrete,
        };
        let range = *cursor
            ..cursor
                .checked_add(len)
                .ok_or(crate::program::Fault::SizeOverflow)?;
        *cursor = range.end;
        Ok(range)
    }
}

pub(super) struct Assembly {
    pub program: Program,
    pub columns: Vec<Option<Value>>,
    pub dimensions: Dimensions,
    pub inputs: Vec<Binding<Input>>,
    pub prior_coordinates: Vec<Binding<Value>>,
    pub density: Option<Density>,
}

pub(super) enum Density {
    Split { prior: Value, likelihood: Value },
    Marginal(Contraction),
}

struct Builder<'a> {
    lower: Lower<'a>,
    mode: Mode,
    seed: u64,
    lanes: Option<usize>,
    dimensions: Dimensions,
    inputs: Vec<Binding<Input>>,
    prior_coordinates: Vec<Binding<Value>>,
    prior: Vec<Value>,
    likelihood: Vec<Value>,
    enumerated: Vec<Eliminated>,
    finite: &'a Enumeration,
    conditioned: BTreeSet<NodeId>,
    random_dependent: Vec<bool>,
    zero: Value,
    one: Value,
}

pub(super) fn assemble(
    graph: &Graph,
    mode: Mode,
    finite: &Enumeration,
    seed: u64,
    lanes: Option<usize>,
) -> Result<Assembly, Error> {
    let mut lower = Lower::new(graph, lanes)?;
    if !finite.is_empty() {
        lower.program.limit_cells(MAX_ENUM_CELLS);
    }
    let zero = lower.program.scalar(0.0)?;
    let one = lower.program.scalar(1.0)?;
    let conditioned = closure(graph);
    let random_dependent = random_dependencies(graph);
    let mut builder = Builder {
        lower,
        mode,
        seed,
        lanes,
        dimensions: Dimensions::default(),
        conditioned,
        random_dependent,
        inputs: Vec::new(),
        prior_coordinates: Vec::new(),
        prior: Vec::new(),
        likelihood: Vec::new(),
        enumerated: Vec::new(),
        finite,
        zero,
        one,
    };
    for &id in &graph.order {
        if matches!(mode, Mode::Forward | Mode::Posterior) || builder.conditioned.contains(&id) {
            builder.node(id)?;
        }
    }
    builder.finish()
}

impl Builder<'_> {
    fn finish(mut self) -> Result<Assembly, Error> {
        let density = match self.mode {
            Mode::Density(Route::Nuts) => Some(Density::Marginal(contract(
                &mut self.lower.program,
                self.prior.into_iter().chain(self.likelihood).collect(),
                self.enumerated,
                self.zero,
            )?)),
            Mode::Density(_) | Mode::Posterior => {
                let prior = sum_factors(&mut self.lower.program, &self.prior, self.zero)?;
                let likelihood = sum_factors(&mut self.lower.program, &self.likelihood, self.zero)?;
                let [prior, likelihood] = if self.lanes.is_some() {
                    [
                        self.lower.program.broadcast(prior, &[Axis::Draw])?,
                        self.lower.program.broadcast(likelihood, &[Axis::Draw])?,
                    ]
                } else {
                    [prior, likelihood]
                };
                Some(Density::Split { prior, likelihood })
            }
            Mode::Forward | Mode::Prior(_) => None,
        };
        if self.lanes.is_some() && matches!(self.mode, Mode::Forward | Mode::Posterior) {
            for value in self.lower.nodes.iter_mut().flatten() {
                *value = self.lower.program.broadcast(*value, &[Axis::Draw])?;
            }
        }
        Ok(Assembly {
            program: self.lower.program,
            dimensions: self.dimensions,
            columns: self.lower.nodes,
            inputs: self.inputs,
            prior_coordinates: self.prior_coordinates,
            density,
        })
    }

    fn node(&mut self, id: NodeId) -> Result<(), Error> {
        let node = &self.lower.graph.nodes[id.0];
        self.lower.reset_scope();
        let value = if let Some(recurrence) = &node.recurrence {
            self.lower.previous = Some(self.lower.expr(&recurrence.initial)?);
            let extent = self.lower.graph.plates[recurrence.plate.0].extent;
            let mut steps = Vec::with_capacity(extent);
            for i in 0..extent {
                self.lower.fixed.insert(recurrence.plate, i);
                self.lower.reset_scope();
                let step = self.site(id, node)?;
                self.lower.previous = Some(step);
                steps.push(step);
            }
            self.lower.fixed.remove(&recurrence.plate);
            self.lower.previous = None;
            self.lower.reset_scope();
            self.lower.program.stack(axis(recurrence.plate), &steps)?
        } else {
            self.site(id, node)?
        };
        self.lower.nodes[id.0] = Some(value);
        Ok(())
    }

    fn site(&mut self, id: NodeId, node: &Node) -> Result<Value, Error> {
        let outer = self.outer(node);
        let value = match &node.kind {
            NodeKind::Computed(expr) | NodeKind::Constant(Constant::Expression(expr)) => {
                self.lower.expr(expr)?
            }
            NodeKind::Constant(Constant::Data(data)) => {
                literal(&mut self.lower.program, id, node, data)?
            }
            NodeKind::Random {
                distribution,
                centred,
            } => self.random(id, node, distribution, *centred, None, &outer)?,
            NodeKind::Observed {
                distribution,
                observations: Observations::Dense(data),
            } => {
                let value = literal(&mut self.lower.program, id, node, data)?;
                if self.mode.log_factors() {
                    let distribution = ModelFamily::new(&mut self.lower, id, node, distribution)?;
                    let factor = self.physical_density(&distribution, value, &outer)?;
                    self.likelihood.push(factor);
                }
                value
            }
            NodeKind::Observed {
                distribution,
                observations: Observations::Sparse(data),
            } => {
                let mask = Mask::new(&mut self.lower, id, node, data)?;
                if mask.packed.is_none() {
                    if self.mode.log_factors() {
                        let family = ModelFamily::new(&mut self.lower, id, node, distribution)?;
                        let factor = self.physical_density(&family, mask.data, &outer)?;
                        self.likelihood.push(factor);
                    }
                    mask.data
                } else {
                    self.random(id, node, distribution, false, Some(&mask), &outer)?
                }
            }
        };
        let mut axes = outer;
        axes.extend(event_axis(id, node));
        Ok(self.lower.program.broadcast(value, &axes)?)
    }

    fn outer(&self, node: &Node) -> Vec<Axis> {
        let event = node.support.event_plate();
        node.plates
            .iter()
            .filter(|p| Some(**p) != event && !self.lower.fixed.contains_key(p))
            .copied()
            .map(axis)
            .collect()
    }

    fn random(
        &mut self,
        id: NodeId,
        node: &Node,
        distribution: &Distribution,
        centred: bool,
        mask: Option<&Mask>,
        outer: &[Axis],
    ) -> Result<Value, Error> {
        let mut family = ModelFamily::new(&mut self.lower, id, node, distribution)?;
        let conditioned = self.lower.graph.conditioned.contains(&id);
        if !conditioned || matches!(self.mode, Mode::Forward) {
            let (physical, uniform) = self.ancestral(id, node, &family, outer)?;
            if matches!(self.mode, Mode::Posterior) {
                let prior = self.physical_density_at(&family, physical, Some(uniform), outer)?;
                self.prior.push(prior);
            }
            return Ok(physical);
        }
        let space = if matches!(node.value_type, Type::Count | Type::Bool | Type::Level(_)) {
            Space::Discrete
        } else {
            Space::Continuous
        };
        let is_metalog = matches!(family, ModelFamily::Metalog(_));
        let noncentred = !centred
            && !node.plates.is_empty()
            && random_scale(distribution, &self.random_dependent);
        let parameter = if is_metalog {
            Parametrization::Interval
        } else if noncentred || space == Space::Discrete {
            Parametrization::Identity
        } else {
            parametrization(node, &family)
        };
        let shape = self.coordinate_shape(parameter, outer, mask)?;
        let width = shape
            .event
            .map_or(1, |axis| self.lower.program.extent(axis).unwrap_or(0));
        let cells = if shape.empty {
            0
        } else {
            let layout = Layout::new(&self.lower.program, &shape.axes)?;
            layout
                .native_indices
                .len()
                .checked_mul(width)
                .ok_or(crate::program::Fault::SizeOverflow)?
        };
        let range = self.dimensions.allocate(space, cells)?;
        let prior_route = match self.mode {
            Mode::Prior(route) => Some(route),
            _ => None,
        };

        let (physical, transformed_prior, unit) = if prior_route.is_some() {
            let (physical, coord) =
                self.prior_draw(id, node, &family, parameter, noncentred, shape.event, outer)?;
            let skip = space == Space::Discrete && prior_route == Some(Route::Nuts);
            if cells != 0 && !skip {
                let coord = coord.ok_or(Error::InvalidGraph("missing prior coordinate"))?;
                let coord = self.pack(coord, &shape, mask)?;
                let coord = if self.lanes.is_some() {
                    self.lower.program.broadcast(coord, &[Axis::Draw])?
                } else {
                    coord
                };
                self.prior_coordinates.push(Binding {
                    space,
                    range,
                    register: coord,
                });
            }
            (physical, self.zero, None)
        } else {
            let raw = if space == Space::Discrete && matches!(self.mode, Mode::Density(Route::Nuts))
            {
                Some(self.enumerate(id, node, mask, range.clone(), outer)?)
            } else if cells != 0 {
                let mut axes = shape.axes.clone();
                axes.extend(shape.event);
                if self.lanes.is_some() {
                    axes.push(Axis::Draw);
                }
                let input = self.lower.program.input(&axes)?;
                self.inputs.push(Binding {
                    space,
                    range,
                    register: input,
                });
                Some(self.unpack(input.value(), outer, mask)?)
            } else if mask.is_some() {
                Some(self.zero)
            } else {
                None
            };
            let mut unit = None;
            let (physical, jacobian) = if noncentred {
                let raw = raw.ok_or(Error::InvalidGraph("missing non-centred coordinate"))?;
                self.noncentred(raw, &family, outer)?
            } else if is_metalog {
                let raw = raw.ok_or(Error::InvalidGraph("missing Quantiles coordinate"))?;
                let u = self.lower.program.unary(Unary::InvLogit, raw)?;
                unit = Some(u);
                let jacobian = self.logistic_density(raw)?;
                let physical = self.quantile(&family, u, None, event_axis(id, node), outer)?;
                (physical, jacobian)
            } else {
                self.constrain(
                    raw,
                    shape.event,
                    parameter,
                    &family,
                    event_axis(id, node),
                    outer,
                )?
            };
            let transformed_prior = if matches!(self.mode, Mode::Density(_)) {
                if noncentred {
                    let original = family.clone();
                    self.standardize(&mut family)?;
                    let density = self.physical_density(
                        &family,
                        raw.ok_or(Error::InvalidGraph("missing non-centred coordinate"))?,
                        outer,
                    )?;
                    family = original;
                    self.lower.program.binary(Binary::Add, density, jacobian)?
                } else if is_metalog {
                    let valid = self.lower.program.unary(Unary::Finite, physical)?;
                    let impossible = self.lower.program.scalar(f64::NEG_INFINITY)?;
                    self.lower.program.select(valid, jacobian, impossible)?
                } else {
                    let physical_density = self.physical_density(&family, physical, outer)?;
                    self.lower
                        .program
                        .binary(Binary::Add, physical_density, jacobian)?
                }
            } else {
                self.zero
            };
            (physical, transformed_prior, unit)
        };

        let physical = if let Some(mask) = mask {
            self.lower.program.select(mask.seen, mask.data, physical)?
        } else {
            physical
        };
        if self.mode.log_factors() {
            let posterior = matches!(self.mode, Mode::Posterior);
            let mut prior = if posterior {
                self.physical_density_at(&family, physical, unit.filter(|_| mask.is_none()), outer)?
            } else {
                transformed_prior
            };
            if let Some(mask) = mask {
                let likelihood = if posterior {
                    prior
                } else {
                    self.physical_density(&family, physical, outer)?
                };
                self.likelihood.push(
                    self.lower
                        .program
                        .select(mask.seen, likelihood, self.zero)?,
                );
                let observed_prior = if space == Space::Discrete
                    && matches!(self.mode, Mode::Density(Route::Nuts))
                {
                    let states = self.finite.get(&id).ok_or(Error::IntractableEnumeration)?;
                    let sentinel = self.lower.program.scalar(states[0])?;
                    let all_states = self
                        .enumerated
                        .last()
                        .ok_or(Error::IntractableEnumeration)?
                        .axis;
                    let enumerated = self.lower.program.literal(&[all_states], states.clone())?;
                    let matches = self
                        .lower
                        .program
                        .binary(Binary::Eq, enumerated, sentinel)?;
                    let impossible = self.lower.program.scalar(f64::NEG_INFINITY)?;
                    self.lower.program.select(matches, self.zero, impossible)?
                } else {
                    self.zero
                };
                prior = self
                    .lower
                    .program
                    .select(mask.seen, observed_prior, prior)?;
            }
            self.prior.push(prior);
        }
        Ok(physical)
    }

    fn coordinate_shape(
        &mut self,
        parameter: Parametrization,
        outer: &[Axis],
        mask: Option<&Mask>,
    ) -> Result<CoordinateShape, Error> {
        let mut axes = outer.to_vec();
        let mut empty = false;
        let event = if let Parametrization::Joint(joint) = parameter {
            let width = joint.unconstrained_len();
            empty = width == 0;
            if empty {
                None
            } else {
                Some(self.lower.event(width)?)
            }
        } else {
            None
        };
        if let Some(mask) = mask {
            empty = mask.packed.is_none();
            axes = mask.packed.into_iter().collect();
        }
        Ok(CoordinateShape { axes, event, empty })
    }

    fn pack(
        &mut self,
        value: Value,
        shape: &CoordinateShape,
        mask: Option<&Mask>,
    ) -> Result<Value, Error> {
        if let Some(mask) = mask {
            Ok(self
                .lower
                .program
                .remap(value, &shape.axes, mask.gather.clone())?)
        } else {
            Ok(value)
        }
    }

    fn unpack(
        &mut self,
        value: Value,
        outer: &[Axis],
        mask: Option<&Mask>,
    ) -> Result<Value, Error> {
        if let Some(mask) = mask {
            Ok(self
                .lower
                .program
                .remap(value, outer, mask.scatter.clone())?)
        } else {
            Ok(value)
        }
    }

    fn enumerate(
        &mut self,
        id: NodeId,
        node: &Node,
        mask: Option<&Mask>,
        range: Range<usize>,
        outer: &[Axis],
    ) -> Result<Value, Error> {
        if node.recurrence.is_some() {
            return Err(Error::IntractableEnumeration);
        }
        let states = self.finite.get(&id).ok_or(Error::IntractableEnumeration)?;
        let axis = Axis::Enumeration(id.0);
        self.lower.program.axis(axis, states.len())?;
        self.lower
            .enumeration
            .insert(id.0, node.plates.clone().into());
        let state = self.lower.program.enumerate(axis, states.clone())?;
        let state = self.lower.program.broadcast(state, outer)?;
        self.enumerated.push(Eliminated {
            id,
            axis,
            plates: outer.to_vec().into(),
            states: states.clone(),
            range,
            rows: mask.map(|m| m.gather.clone()),
        });
        Ok(state)
    }

    fn ancestral(
        &mut self,
        id: NodeId,
        node: &Node,
        family: &ModelFamily,
        outer: &[Axis],
    ) -> Result<(Value, Value), Error> {
        let (u, component) = self.uniform(id, node, family)?;
        Ok((
            self.quantile(family, u, component, event_axis(id, node), outer)?,
            u,
        ))
    }

    fn prior_draw(
        &mut self,
        id: NodeId,
        node: &Node,
        family: &ModelFamily,
        parameter: Parametrization,
        noncentred: bool,
        coordinate_event: Option<Axis>,
        outer: &[Axis],
    ) -> Result<(Value, Option<Value>), Error> {
        let (u, component) = self.uniform(id, node, family)?;
        let event = event_axis(id, node);
        if matches!(family, ModelFamily::Metalog(_)) {
            let physical = self.quantile(family, u, None, None, outer)?;
            return Ok((physical, Some(self.lower.program.unary(Unary::Logit, u)?)));
        }
        if noncentred {
            let mut standard = family.clone();
            self.standardize(&mut standard)?;
            let raw = self.quantile(&standard, u, None, None, outer)?;
            let (physical, _) = self.noncentred(raw, family, outer)?;
            return Ok((physical, Some(raw)));
        }
        let physical = self.quantile(family, u, component, event, outer)?;
        let coord = match parameter {
            Parametrization::Identity => Some(physical),
            Parametrization::Joint(joint) if joint.unconstrained_len() == 0 => None,
            _ => {
                let arguments = self.transform_args(Some(physical), event, parameter, family)?;
                Some(self.lower.program.map(
                    Transform::Unconstrain(parameter),
                    &arguments,
                    outer,
                    coordinate_event,
                )?)
            }
        };
        Ok((physical, coord))
    }

    fn uniform(
        &mut self,
        id: NodeId,
        node: &Node,
        family: &ModelFamily,
    ) -> Result<(Value, Option<Axis>), Error> {
        let component = family
            .joint()
            .and_then(|joint| {
                let len = joint.unconstrained_len();
                (len != 0).then_some(len)
            })
            .map(|len| self.lower.event(len))
            .transpose()?;
        let axes = node
            .plates
            .iter()
            .copied()
            .filter(|p| Some(*p) != node.support.event_plate())
            .map(|plate| (axis(plate), self.lower.fixed.get(&plate).copied()))
            .collect::<Vec<_>>();
        let stream = UniformStream::new(self.seed, &self.lower.graph.nodes[id.0].name);
        Ok((
            self.lower
                .program
                .uniform(stream, &axes, component, self.lanes.is_some())?,
            component,
        ))
    }

    fn quantile(
        &mut self,
        family: &ModelFamily,
        u: Value,
        component: Option<Axis>,
        event: Option<Axis>,
        outer: &[Axis],
    ) -> Result<Value, Error> {
        let uniform = (u, component);
        match family {
            ModelFamily::Metalog(fit) => Ok(self.lower.program.map(
                Probability::Metalog(fit.clone()),
                &[uniform],
                outer,
                event,
            )?),
            ModelFamily::Parametric {
                spec, parameters, ..
            } => {
                let innovations = spec.joint().map_or(1, JointSupport::unconstrained_len);
                let args = (innovations != 0)
                    .then_some(uniform)
                    .into_iter()
                    .chain(parameters.iter().copied())
                    .collect::<Vec<_>>();
                let mut axes = outer.to_vec();
                if self.lanes.is_some() {
                    axes.push(Axis::Draw);
                }
                Ok(self.lower.program.map(
                    Probability::Quantile {
                        spec: spec.clone(),
                        innovations,
                    },
                    &args,
                    &axes,
                    event,
                )?)
            }
        }
    }

    fn logarithmic_bounds(
        &self,
        family: &ModelFamily,
    ) -> Result<[(Value, Option<Axis>); 2], Error> {
        match family {
            ModelFamily::Parametric {
                spec, parameters, ..
            } => match spec.family {
                Family::Beta => Ok([(self.zero, None), (self.one, None)]),
                Family::Uniform => Ok([parameters[0], parameters[1]]),
                Family::Pert => Ok([parameters[2], parameters[3]]),
                _ => Err(Error::InvalidGraph("interval family has no bounds")),
            },
            ModelFamily::Metalog(_) => Ok([(self.zero, None), (self.one, None)]),
        }
    }

    fn transform_args(
        &self,
        raw: Option<Value>,
        coord_axis: Option<Axis>,
        parameter: Parametrization,
        family: &ModelFamily,
    ) -> Result<Vec<(Value, Option<Axis>)>, Error> {
        let mut args = raw
            .map(|value| (value, coord_axis))
            .into_iter()
            .collect::<Vec<_>>();
        if matches!(parameter, Parametrization::Interval) {
            args.extend(self.logarithmic_bounds(family)?);
        }
        Ok(args)
    }

    fn constrain(
        &mut self,
        raw: Option<Value>,
        coordinate: Option<Axis>,
        parameter: Parametrization,
        family: &ModelFamily,
        event: Option<Axis>,
        outer: &[Axis],
    ) -> Result<(Value, Value), Error> {
        if matches!(parameter, Parametrization::Identity) {
            return Ok((
                raw.ok_or(Error::InvalidGraph("missing identity coordinate"))?,
                self.zero,
            ));
        }
        let args = self.transform_args(raw, coordinate, parameter, family)?;
        let len = family.joint().map_or(1, JointSupport::constrained_len);
        self.two_outputs(Transform::Constrain(parameter), &args, outer, event, len)
    }

    fn two_outputs(
        &mut self,
        kernel: impl crate::program::Kernel + 'static,
        args: &[(Value, Option<Axis>)],
        outer: &[Axis],
        physical_axis: Option<Axis>,
        len: usize,
    ) -> Result<(Value, Value), Error> {
        let group = self.lower.event(len + 1)?;
        let all = self.lower.program.map(kernel, args, outer, Some(group))?;
        let jac = self.lower.program.gather(all, group, len)?;
        let physical = if let Some(event) = physical_axis {
            self.lower.program.event_slice(all, group, 0..len, event)?
        } else {
            self.lower.program.gather(all, group, 0)?
        };
        Ok((physical, jac))
    }

    fn noncentred(
        &mut self,
        raw: Value,
        family: &ModelFamily,
        outer: &[Axis],
    ) -> Result<(Value, Value), Error> {
        let ModelFamily::Parametric {
            spec, parameters, ..
        } = family
        else {
            return Err(Error::InvalidGraph(
                "non-centring requires a location-scale family",
            ));
        };
        let args = std::iter::once((raw, None))
            .chain(parameters.iter().copied())
            .collect::<Vec<_>>();
        self.two_outputs(Noncentred::new(spec), &args, outer, None, 1)
    }

    fn standardize(&self, family: &mut ModelFamily) -> Result<(), Error> {
        let ModelFamily::Parametric {
            spec, parameters, ..
        } = family
        else {
            return Err(Error::InvalidGraph(
                "non-centring requires a location-scale family",
            ));
        };
        *spec = Noncentred::new(spec).standardized();
        let offset = usize::from(spec.family == Family::StudentT);
        parameters[offset] = (self.zero, None);
        parameters[offset + 1] = (self.one, None);
        Ok(())
    }

    fn logistic_density(&mut self, raw: Value) -> Result<Value, Error> {
        let negative = self.lower.program.unary(Unary::Neg, raw)?;
        let a = self.lower.program.unary(Unary::Softplus, raw)?;
        let b = self.lower.program.unary(Unary::Softplus, negative)?;
        let sum = self.lower.program.binary(Binary::Add, a, b)?;
        Ok(self.lower.program.unary(Unary::Neg, sum)?)
    }

    fn physical_density_at(
        &mut self,
        family: &ModelFamily,
        value: Value,
        uniform: Option<Value>,
        outer: &[Axis],
    ) -> Result<Value, Error> {
        if let (ModelFamily::Metalog(fit), Some(u)) = (family, uniform) {
            return Ok(self.lower.program.map(
                Probability::MetalogUniformDensity(fit.clone()),
                &[(u, None)],
                outer,
                None,
            )?);
        }
        self.physical_density(family, value, outer)
    }

    fn physical_density(
        &mut self,
        family: &ModelFamily,
        value: Value,
        outer: &[Axis],
    ) -> Result<Value, Error> {
        family.physical_density(&mut self.lower.program, value, outer)
    }
}

struct CoordinateShape {
    axes: Vec<Axis>,
    event: Option<Axis>,
    empty: bool,
}

struct Mask {
    seen: Value,
    data: Value,
    packed: Option<Axis>,
    gather: Box<[Option<usize>]>,
    scatter: Box<[Option<usize>]>,
}

impl Mask {
    fn new(
        lower: &mut Lower<'_>,
        id: NodeId,
        node: &Node,
        data: &BTreeMap<Vec<usize>, crate::check::Value>,
    ) -> Result<Self, Error> {
        let layout = Layout::node(&lower.program, id, node)?;
        let count = layout.native_indices.len();
        let mut observed = vec![0.0; count];
        let mut given = vec![0.0; count];
        for (element, &value) in data {
            let i = layout.native_element(&lower.program, element)?;
            observed[i] = lane(value);
            given[i] = 1.0;
        }
        let mut gather = Vec::new();
        let mut scatter = Vec::with_capacity(count);
        for (i, &value) in given.iter().enumerate() {
            if value == 0.0 {
                scatter.push(Some(gather.len()));
                gather.push(Some(i));
            } else {
                scatter.push(None);
            }
        }
        let packed = if gather.is_empty() {
            None
        } else {
            Some(lower.event(gather.len())?)
        };
        Ok(Self {
            seen: lower.program.literal(&layout.axes, given.into())?,
            data: lower.program.literal(&layout.axes, observed.into())?,
            packed,
            gather: gather.into(),
            scatter: scatter.into(),
        })
    }
}

#[derive(Clone, Debug)]
pub(super) enum ModelFamily {
    Metalog(crate::metalog::Metalog),
    Parametric {
        spec: FamilySpec,
        parameters: Vec<(Value, Option<Axis>)>,
        event: Option<Axis>,
    },
}

impl ModelFamily {
    pub fn new(
        lower: &mut Lower<'_>,
        id: NodeId,
        node: &Node,
        distribution: &Distribution,
    ) -> Result<Self, Error> {
        match distribution {
            Distribution::Quantiles(fit) => Ok(Self::Metalog(fit.clone())),
            Distribution::Parametric { family, parameters } => {
                let event = node.support.event_plate();
                let spec = FamilySpec {
                    family: *family,
                    event: event.map_or(1, |p| lower.graph.plates[p.0].extent),
                    levels: if let Type::Level(levels) = &node.value_type {
                        levels.iter().map(|id| count(id.0)).collect()
                    } else {
                        Box::new([])
                    },
                };
                let mut args = Vec::with_capacity(parameters.len());
                for (i, expr) in parameters.iter().enumerate() {
                    let expr_value = lower.expr(expr)?;
                    let event = match family {
                        Family::Dirichlet => event.map(axis),
                        Family::MvNormal if i < 2 => event.map(axis),
                        Family::MvNormal => lower
                            .program
                            .axes(expr_value)?
                            .iter()
                            .copied()
                            .find(|axis| matches!(axis, Axis::Event(_))),
                        _ => None,
                    };
                    let expr_value = if let Some(event) = event {
                        lower.program.broadcast(expr_value, &[event])?
                    } else {
                        expr_value
                    };
                    args.push((expr_value, event));
                }
                if matches!(family, Family::Lkj | Family::Dirichlet | Family::MvNormal)
                    && event_axis(id, node).is_none()
                {
                    return Err(Error::InvalidGraph("joint family has no event axis"));
                }
                Ok(Self::Parametric {
                    spec,
                    parameters: args,
                    event: event_axis(id, node),
                })
            }
        }
    }

    pub fn physical_density(
        &self,
        program: &mut Program,
        value: Value,
        outer: &[Axis],
    ) -> Result<Value, Error> {
        match self {
            Self::Metalog(fit) => Ok(program.map(
                Probability::MetalogDensity(fit.clone()),
                &[(value, None)],
                outer,
                None,
            )?),
            Self::Parametric {
                spec,
                parameters,
                event,
            } => {
                let args = std::iter::once((value, *event))
                    .chain(parameters.iter().copied())
                    .collect::<Vec<_>>();
                Ok(program.map(Probability::Density(spec.clone()), &args, outer, None)?)
            }
        }
    }

    fn joint(&self) -> Option<JointSupport> {
        match self {
            Self::Metalog(_) => None,
            Self::Parametric { spec, .. } => spec.joint(),
        }
    }
}

pub(super) fn event_axis(id: NodeId, node: &Node) -> Option<Axis> {
    match node.support {
        Support::Correlation(_) => Some(Axis::Event(id.0)),
        Support::Simplex(plate) | Support::Multivariate(plate) => Some(axis(plate)),
        _ => None,
    }
}

pub(super) fn literal(
    program: &mut Program,
    id: NodeId,
    node: &Node,
    data: &[crate::check::Value],
) -> Result<Value, Error> {
    let layout = Layout::node(program, id, node)?;
    let data = data.iter().copied().map(lane).collect::<Vec<_>>();
    Ok(program.literal(&layout.axes, layout.reorder(&data, 0.0)?)?)
}

fn parametrization(node: &Node, family: &ModelFamily) -> Parametrization {
    if let Some(joint) = family.joint() {
        return Parametrization::Joint(joint);
    }
    match node.support {
        Support::Positive | Support::NonNegative => Parametrization::Positive,
        Support::Interval { .. } => Parametrization::Interval,
        _ => Parametrization::Identity,
    }
}

pub(super) fn sum_factors(
    program: &mut Program,
    factors: &[Value],
    zero: Value,
) -> Result<Value, Error> {
    let mut result = zero;
    for &factor in factors {
        let axes = program.axes(factor)?.to_vec();
        let mut scalar = factor;
        for axis in axes {
            if axis != Axis::Draw {
                scalar = program.reduce(Reduction::Sum, scalar, axis)?;
            }
        }
        result = program.binary(Binary::Add, result, scalar)?;
    }
    Ok(result)
}

fn closure(graph: &Graph) -> BTreeSet<NodeId> {
    let mut active = graph.conditioned.clone();
    for &id in graph.order.iter().rev() {
        if active.contains(&id) {
            active.extend(graph.nodes[id.0].dependencies.iter().copied());
        }
    }
    active
}

fn random_dependencies(graph: &Graph) -> Vec<bool> {
    let mut random_dependent = vec![false; graph.nodes.len()];
    for &id in &graph.order {
        let node = &graph.nodes[id.0];
        random_dependent[id.0] = match &node.kind {
            NodeKind::Constant(_)
            | NodeKind::Observed {
                observations: Observations::Dense(_),
                ..
            } => false,
            NodeKind::Random { .. } => true,
            NodeKind::Observed {
                observations: Observations::Sparse(data),
                ..
            } => {
                let count = node
                    .plates
                    .iter()
                    .try_fold(1_usize, |n, p| n.checked_mul(graph.plates[p.0].extent));
                count != Some(data.len())
            }
            NodeKind::Computed(_) => node
                .dependencies
                .iter()
                .any(|dependency| random_dependent[dependency.0]),
        };
    }
    random_dependent
}

fn random_scale(distribution: &Distribution, random_dependent: &[bool]) -> bool {
    let Distribution::Parametric { family, parameters } = distribution else {
        return false;
    };
    let scale: &Expr = match family {
        Family::Normal | Family::Cauchy | Family::LogNormal => &parameters[1],
        Family::StudentT => &parameters[2],
        _ => return false,
    };
    dependencies(scale)
        .into_iter()
        .any(|parent| random_dependent[parent.0])
}
