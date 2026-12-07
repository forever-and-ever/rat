//! Named-axis SSA. The draw axis is contiguous; index plans are shared by all draws.

mod kernel;

use kernel::Map;

pub(crate) use kernel::Kernel;

use crate::numeric::UniformStream;

use std::{
    collections::BTreeMap,
    error::Error,
    fmt::{self, Display, Formatter},
    ops::Range,
};

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Axis {
    Plate(usize),
    Enumeration(usize),
    Event(usize),
    Draw,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Value(usize);

#[derive(Clone, Copy, Debug)]
pub struct Input(Value);

#[derive(Clone, Copy, Debug)]
pub enum Index {
    On(Axis),
    At(usize),
    Slice(Axis, usize),
}

impl Input {
    pub fn value(self) -> Value {
        self.0
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Fault {
    InvalidAxis(Axis),
    DuplicateAxis(Axis),
    UnregisteredAxis(Axis),
    MissingAxis(Axis),
    InvalidValue,
    InvalidLength,
    SizeOverflow,
    IndexOutOfBounds,
    NotScalar,
}

impl Display for Fault {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidAxis(axis) => write!(f, "axis {axis:?} has zero extent"),
            Self::DuplicateAxis(axis) => write!(f, "axis {axis:?} occurs twice"),
            Self::UnregisteredAxis(axis) => write!(f, "axis {axis:?} is not registered"),
            Self::MissingAxis(axis) => write!(f, "value has no {axis:?} axis"),
            Self::InvalidValue => f.write_str("value does not belong to this program"),
            Self::InvalidLength => f.write_str("tensor and axis extents do not agree"),
            Self::SizeOverflow => f.write_str("tensor or arena exceeds the address space"),
            Self::IndexOutOfBounds => f.write_str("literal index exceeds the axis extent"),
            Self::NotScalar => f.write_str("reverse evaluation requires a scalar"),
        }
    }
}

impl Error for Fault {}

#[derive(Clone, Copy, Debug)]
pub enum Unary {
    Neg,
    Not,
    Exp,
    Log,
    Log1p,
    Expm1,
    Sqrt,
    Abs,
    Floor,
    Ceil,
    Logit,
    InvLogit,
    Softplus,
    Finite,
}

impl Unary {
    fn apply(self, x: f64) -> f64 {
        match self {
            Self::Neg => -x,
            Self::Finite => f64::from(x.is_finite()),
            Self::Not => f64::from(x == 0.0),
            Self::Exp => x.exp(),
            Self::Log => x.ln(),
            Self::Log1p => x.ln_1p(),
            Self::Expm1 => x.exp_m1(),
            Self::Sqrt => x.sqrt(),
            Self::Abs => x.abs(),
            Self::Floor => x.floor(),
            Self::Ceil => x.ceil(),
            Self::Logit => x.ln() - (-x).ln_1p(),
            Self::InvLogit => {
                let exp = (-x.abs()).exp();
                if x < 0.0 {
                    exp / (1.0 + exp)
                } else {
                    1.0 / (1.0 + exp)
                }
            }
            Self::Softplus => x.max(0.0) + (-x.abs()).exp().ln_1p(),
        }
    }

    fn slope(self, x: f64, y: f64) -> f64 {
        match self {
            Self::Neg => -1.0,
            Self::Not | Self::Floor | Self::Ceil | Self::Finite => 0.0,
            Self::Exp => y,
            Self::Log => x.recip(),
            Self::Log1p => (1.0 + x).recip(),
            Self::Expm1 => x.exp(),
            Self::Sqrt => 0.5 / y,
            Self::Abs => {
                if x == 0.0 {
                    0.0
                } else {
                    x.signum()
                }
            }
            Self::Logit => (x * (1.0 - x)).recip(),
            Self::InvLogit => {
                let exp = (-x.abs()).exp();
                exp / (1.0 + exp).powi(2)
            }
            Self::Softplus => Self::InvLogit.apply(x),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Binary {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Min,
    Max,
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
    And,
    Or,
}

impl Binary {
    #[expect(clippy::float_cmp, reason = "the language defines exact equality")]
    fn apply(self, x: f64, y: f64) -> f64 {
        match self {
            Self::Add => x + y,
            Self::Sub => x - y,
            Self::Mul => x * y,
            Self::Div => x / y,
            Self::Pow => x.powf(y),
            Self::Min => {
                if x.is_nan() {
                    x
                } else if y.is_nan() {
                    y
                } else {
                    x.min(y)
                }
            }
            Self::Max => {
                if x.is_nan() {
                    x
                } else if y.is_nan() {
                    y
                } else {
                    x.max(y)
                }
            }
            Self::Lt => f64::from(x < y),
            Self::Le => f64::from(x <= y),
            Self::Gt => f64::from(x > y),
            Self::Ge => f64::from(x >= y),
            Self::Eq => f64::from(x == y),
            Self::Ne => f64::from(x != y),
            Self::And => f64::from(x != 0.0 && y != 0.0),
            Self::Or => f64::from(x != 0.0 || y != 0.0),
        }
    }

    fn slopes(self, x: f64, y: f64, out: f64) -> [f64; 2] {
        match self {
            Self::Add => [1.0, 1.0],
            Self::Sub => [1.0, -1.0],
            Self::Mul => [y, x],
            Self::Div => [y.recip(), -out / y],
            Self::Pow => [
                if y == 0.0 { 0.0 } else { y * x.powf(y - 1.0) },
                if x == 0.0 && y > 0.0 {
                    0.0
                } else {
                    out * x.ln()
                },
            ],
            Self::Min | Self::Max => {
                let first = if matches!(self, Self::Min) {
                    x <= y
                } else {
                    x >= y
                };
                [f64::from(first), f64::from(!first)]
            }
            Self::Lt
            | Self::Le
            | Self::Gt
            | Self::Ge
            | Self::Eq
            | Self::Ne
            | Self::And
            | Self::Or => [0.0, 0.0],
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Reduction {
    Sum,
    Product,
    Mean,
    Min,
    Max,
    LogSumExp,
}

impl Reduction {
    fn apply(self, values: impl Iterator<Item = f64> + Clone, extent: usize) -> f64 {
        match self {
            Self::Sum => values.sum(),
            Self::Product => values.product(),
            Self::Mean => values.sum::<f64>() / extent_float(extent),
            Self::Min => values.fold(f64::INFINITY, |x, y| Binary::Min.apply(x, y)),
            Self::Max => values.fold(f64::NEG_INFINITY, |x, y| Binary::Max.apply(x, y)),
            Self::LogSumExp => {
                let (max, sum) = softmax_parts(values);
                max + sum.ln()
            }
        }
    }
}

fn softmax_parts(values: impl Iterator<Item = f64> + Clone) -> (f64, f64) {
    let max = values
        .clone()
        .fold(f64::NEG_INFINITY, |x, y| Binary::Max.apply(x, y));
    let sum = if max.is_finite() {
        values.map(|x| (x - max).exp()).sum()
    } else {
        1.0
    };
    (max, sum)
}

#[expect(
    clippy::cast_precision_loss,
    reason = "an arena cannot hold 2^53 f64 values on the supported machine"
)]
fn extent_float(extent: usize) -> f64 {
    extent as f64
}

#[derive(Clone, Debug)]
struct Shape {
    axes: Box<[Axis]>,
    strides: Box<[usize]>,
    lanes: usize,
    len: usize,
}

impl Shape {
    fn new(axes: Vec<Axis>, sizes: &BTreeMap<Axis, usize>) -> Result<Self, Fault> {
        let mut len = 1_usize;
        let mut strides = vec![0; axes.len()];
        for (&axis, stride) in axes.iter().zip(&mut strides).rev() {
            *stride = len;
            len = len.checked_mul(sizes[&axis]).ok_or(Fault::SizeOverflow)?;
        }
        if len > isize::MAX as usize / size_of::<f64>() {
            return Err(Fault::SizeOverflow);
        }
        Ok(Self {
            lanes: if axes.last() == Some(&Axis::Draw) {
                sizes[&Axis::Draw]
            } else {
                1
            },
            axes: axes.into(),
            strides: strides.into(),
            len,
        })
    }

    fn stride(&self, axis: Axis) -> Option<usize> {
        self.axes
            .binary_search(&axis)
            .ok()
            .map(|index| self.strides[index])
    }
}

#[derive(Debug)]
enum Offsets {
    Linear(usize),
    Indexed(Box<[usize]>),
}

impl Offsets {
    fn at(&self, row: usize) -> usize {
        match self {
            Self::Linear(stride) => row * stride,
            Self::Indexed(indices) => indices[row],
        }
    }
}

#[derive(Debug)]
struct Projection {
    base: usize,
    offsets: Offsets,
    lane_stride: usize,
}

impl Projection {
    fn new(source: &Slot, target: &Shape, sizes: &BTreeMap<Axis, usize>) -> Self {
        let lane_stride = usize::from(source.shape.axes.last() == Some(&Axis::Draw));
        let offsets = if source.shape.axes == target.axes {
            Offsets::Linear(target.lanes)
        } else if source.shape.len == 1 {
            Offsets::Linear(0)
        } else {
            let axes: Vec<_> = target
                .axes
                .iter()
                .zip(&target.strides)
                .filter(|&(&axis, _)| axis != Axis::Draw)
                .filter_map(|(&axis, &stride)| {
                    source
                        .shape
                        .stride(axis)
                        .map(|source| (sizes[&axis], stride, source))
                })
                .collect();
            let offsets = (0..target.len / target.lanes)
                .map(|row| {
                    let index = row * target.lanes;
                    axes.iter()
                        .map(|&(size, stride, source)| index / stride % size * source)
                        .sum()
                })
                .collect();
            Offsets::Indexed(offsets)
        };
        Self {
            base: source.offset,
            offsets,
            lane_stride,
        }
    }

    fn row(&self, index: usize) -> usize {
        self.base + self.offsets.at(index)
    }
}

#[derive(Debug)]
struct Slot {
    shape: Shape,
    offset: usize,
}

impl Slot {
    fn range(&self) -> Range<usize> {
        self.offset..self.offset + self.shape.len
    }
}

struct Stream(UniformStream);

impl fmt::Debug for Stream {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str("UniformStream")
    }
}

#[derive(Debug)]
enum Op {
    Input,
    Literal(Box<[f64]>),
    Unary(Unary, usize),
    Binary(Binary, [Projection; 2]),
    Select([Projection; 3]),
    Broadcast(Projection),
    Map(Box<Map>),
    Remap {
        source: usize,
        rows: Box<[Option<usize>]>,
        stride: usize,
    },

    Uniform {
        stream: Stream,
        elements: Box<[u64]>,
        component: Option<(usize, usize)>,
    },
    Stack {
        items: Box<[Projection]>,
        inner: usize,
        sub_lanes: usize,
    },
    Reduce {
        source: Projection,
        kind: Reduction,
        stride: usize,
        extent: usize,
    },
}

#[derive(Debug)]
struct Instruction {
    output: Slot,
    op: Op,
}

#[derive(Debug, Default)]
pub struct Program {
    axes: BTreeMap<Axis, usize>,
    instructions: Vec<Instruction>,
    len: usize,
    scratch_len: usize,
    cell_limit: Option<usize>,
}

impl Program {
    pub(crate) fn limit_cells(&mut self, limit: usize) {
        self.cell_limit = Some(limit);
    }

    fn checked_shape(&self, axes: Vec<Axis>) -> Result<Shape, Fault> {
        let shape = Shape::new(axes, &self.axes)?;
        if self.cell_limit.is_some_and(|limit| shape.len > limit) {
            return Err(Fault::SizeOverflow);
        }
        Ok(shape)
    }

    /// Registers one nonempty axis before use.
    ///
    /// # Errors
    /// Rejects zero extents and duplicate identities.
    pub fn axis(&mut self, axis: Axis, extent: usize) -> Result<(), Fault> {
        if extent == 0 {
            return Err(Fault::InvalidAxis(axis));
        }
        if self.axes.contains_key(&axis) {
            return Err(Fault::DuplicateAxis(axis));
        }
        self.axes.insert(axis, extent);
        Ok(())
    }

    /// # Errors
    /// Rejects unpublished values.
    pub fn axes(&self, value: Value) -> Result<&[Axis], Fault> {
        Ok(&self.slot(value)?.shape.axes)
    }

    pub fn extent(&self, axis: Axis) -> Option<usize> {
        self.axes.get(&axis).copied()
    }

    /// Issues an input. Shape is canonicalized to ascending axes, with draw
    /// last. Flat input and literal slices use this row-major order.
    ///
    /// # Errors
    /// Rejects invalid axes and overflow.
    pub fn input(&mut self, axes: &[Axis]) -> Result<Input, Fault> {
        let shape = self.shape(axes)?;
        self.emit(shape, Op::Input).map(Input)
    }

    /// # Errors
    /// Rejects invalid axes, incompatible lengths and overflow.
    pub fn literal(&mut self, axes: &[Axis], data: Box<[f64]>) -> Result<Value, Fault> {
        let shape = self.shape(axes)?;
        if shape.len != data.len() {
            return Err(Fault::InvalidLength);
        }
        self.emit(shape, Op::Literal(data))
    }

    /// # Errors
    /// Rejects overflow.
    pub fn scalar(&mut self, value: f64) -> Result<Value, Fault> {
        self.literal(&[], Box::new([value]))
    }

    /// # Errors
    /// Rejects unpublished operands and overflow.
    pub fn unary(&mut self, kind: Unary, value: Value) -> Result<Value, Fault> {
        let slot = self.slot(value)?;
        self.emit(slot.shape.clone(), Op::Unary(kind, slot.offset))
    }

    /// # Errors
    /// Rejects unpublished operands and overflow.
    pub fn binary(&mut self, kind: Binary, left: Value, right: Value) -> Result<Value, Fault> {
        let (shape, projections) = self.elementwise([left, right])?;
        self.emit(shape, Op::Binary(kind, projections))
    }

    /// # Errors
    /// Rejects unpublished operands and overflow.
    pub fn select(&mut self, predicate: Value, yes: Value, no: Value) -> Result<Value, Fault> {
        let (shape, projections) = self.elementwise([predicate, yes, no])?;
        self.emit(shape, Op::Select(projections))
    }

    /// Adds axes without changing the values at their coordinates.
    ///
    /// # Errors
    /// Rejects invalid axes, unpublished operands and overflow.
    pub fn broadcast(&mut self, value: Value, axes: &[Axis]) -> Result<Value, Fault> {
        let slot = self.slot(value)?;
        let requested = self.shape(axes)?;
        let shape = self.union([&slot.shape, &requested])?;
        if shape.axes == slot.shape.axes {
            return Ok(value);
        }
        let plan = Projection::new(slot, &shape, &self.axes);
        self.emit(shape, Op::Broadcast(plan))
    }

    /// Introduces an enumeration axis with one distinct support value per index.
    ///
    /// # Errors
    /// Rejects unregistered axes, incompatible support lengths and overflow.
    pub fn enumerate(&mut self, axis: Axis, support: Box<[f64]>) -> Result<Value, Fault> {
        self.literal(&[axis], support)
    }

    /// # Errors
    /// Rejects unpublished operands, absent axes, out-of-range indices and overflow.
    pub fn gather(&mut self, value: Value, axis: Axis, index: usize) -> Result<Value, Fault> {
        let slot = self.slot(value)?;
        if slot.shape.stride(axis).is_none() {
            return Err(Fault::MissingAxis(axis));
        }
        let indices = slot
            .shape
            .axes
            .iter()
            .map(|&a| {
                if a == axis {
                    Index::At(index)
                } else {
                    Index::On(a)
                }
            })
            .collect::<Vec<_>>();
        self.index(value, &indices)
    }

    /// Substitutes a literal or another axis for each source axis in
    /// canonical order. Mapping two axes to one selects the diagonal.
    ///
    /// # Errors
    /// Rejects unpublished operands, incompatible axes, out-of-range indices
    /// and overflow.
    pub fn index(&mut self, value: Value, indices: &[Index]) -> Result<Value, Fault> {
        let source = self.slot(value)?;
        if source.shape.axes.len() != indices.len() {
            return Err(Fault::InvalidLength);
        }
        let mut base = source.offset;
        let mut mappings = BTreeMap::new();
        for ((&axis, &stride), &index) in source
            .shape
            .axes
            .iter()
            .zip(&source.shape.strides)
            .zip(indices)
        {
            let extent = self.axes[&axis];
            match index {
                Index::At(i) => {
                    if i >= extent {
                        return Err(Fault::IndexOutOfBounds);
                    }
                    base += stride * i;
                }
                Index::On(to) | Index::Slice(to, _) => {
                    let other = self.extent(to).ok_or(Fault::UnregisteredAxis(to))?;
                    let start = match index {
                        Index::Slice(_, start) if extent.saturating_sub(start) >= other => start,
                        Index::On(_) if extent == other => 0,
                        _ => return Err(Fault::InvalidLength),
                    };
                    base += start * stride;
                    *mappings.entry(to).or_insert(0) += stride;
                }
            }
        }
        if indices
            .iter()
            .zip(&source.shape.axes)
            .all(|(index, axis)| matches!(index, Index::On(a) if a == axis))
        {
            return Ok(value);
        }
        let shape = self.checked_shape(mappings.keys().copied().collect())?;
        let lane_stride = mappings.remove(&Axis::Draw).unwrap_or(0);
        let axes = shape
            .axes
            .iter()
            .zip(&shape.strides)
            .filter_map(|(&axis, &stride)| {
                mappings
                    .get(&axis)
                    .map(|&mapped| (self.axes[&axis], stride, mapped))
            })
            .collect::<Vec<_>>();
        let offsets = if axes.is_empty() {
            Offsets::Linear(0)
        } else {
            Offsets::Indexed(
                (0..shape.len / shape.lanes)
                    .map(|row| {
                        let index = row * shape.lanes;
                        axes.iter()
                            .map(|&(size, stride, mapped)| index / stride % size * mapped)
                            .sum()
                    })
                    .collect(),
            )
        };
        self.emit(
            shape,
            Op::Broadcast(Projection {
                base,
                offsets,
                lane_stride,
            }),
        )
    }

    /// Stacks values along a new axis, broadcasting other axes by name.
    ///
    /// # Errors
    /// Rejects invalid axes, unpublished operands, incompatible lengths and overflow.
    pub fn stack(&mut self, axis: Axis, items: &[Value]) -> Result<Value, Fault> {
        let extent = self.extent(axis).ok_or(Fault::UnregisteredAxis(axis))?;
        if items.len() != extent {
            return Err(Fault::InvalidLength);
        }
        let slots = items
            .iter()
            .map(|&value| self.slot(value))
            .collect::<Result<Vec<_>, _>>()?;
        if slots.iter().any(|slot| slot.shape.stride(axis).is_some()) {
            return Err(Fault::DuplicateAxis(axis));
        }
        let sub = self.union(slots.iter().map(|slot| &slot.shape))?;
        let shape = self.union([&sub, &self.shape(&[axis])?])?;
        let inner = shape.stride(axis).ok_or(Fault::MissingAxis(axis))?;
        let items = slots
            .iter()
            .map(|slot| Projection::new(slot, &sub, &self.axes))
            .collect();
        self.emit(
            shape,
            Op::Stack {
                items,
                inner,
                sub_lanes: sub.lanes,
            },
        )
    }

    /// # Errors
    /// Rejects unpublished operands, absent axes and overflow.
    pub fn reduce(&mut self, kind: Reduction, value: Value, axis: Axis) -> Result<Value, Fault> {
        let slot = self.slot(value)?;
        let stride = slot.shape.stride(axis).ok_or(Fault::MissingAxis(axis))?;
        let extent = self.axes[&axis];
        let shape = self.without_axis(&slot.shape, axis)?;
        let source = Projection::new(slot, &shape, &self.axes);
        self.emit(
            shape,
            Op::Reduce {
                source,
                kind,
                stride,
                extent,
            },
        )
    }

    pub(crate) fn remap(
        &mut self,
        value: Value,
        outer_axes: &[Axis],
        rows: Box<[Option<usize>]>,
    ) -> Result<Value, Fault> {
        let slot = self.slot(value)?;
        let mut output = outer_axes.to_vec();
        if slot.shape.axes.last() == Some(&Axis::Draw) {
            output.push(Axis::Draw);
        }
        let shape = self.shape(&output)?;
        if rows.len() != shape.len / shape.lanes
            || rows
                .iter()
                .flatten()
                .any(|&index| index >= slot.shape.len / slot.shape.lanes)
        {
            return Err(Fault::InvalidLength);
        }
        let source = slot.offset;
        let stride = slot.shape.lanes;
        self.emit(
            shape,
            Op::Remap {
                source,
                rows,
                stride,
            },
        )
    }

    pub(crate) fn map(
        &mut self,
        kernel: impl Kernel + 'static,
        parameters: &[(Value, Option<Axis>)],
        outer_axes: &[Axis],
        result_axis: Option<Axis>,
    ) -> Result<Value, Fault> {
        let mut slots = Vec::with_capacity(parameters.len());
        let mut shapes = vec![self.shape(outer_axes)?];
        for &(value, event) in parameters {
            let slot = self.slot(value)?;
            let shape = if let Some(axis) = event {
                if slot.shape.stride(axis).is_none() {
                    return Err(Fault::MissingAxis(axis));
                }
                self.without_axis(&slot.shape, axis)?
            } else {
                slot.shape.clone()
            };
            shapes.push(shape);
            slots.push((
                Slot {
                    shape: slot.shape.clone(),
                    offset: slot.offset,
                },
                event,
            ));
        }
        let outer = self.union(&shapes)?;
        let shape = if let Some(axis) = result_axis {
            if outer.stride(axis).is_some() {
                return Err(Fault::DuplicateAxis(axis));
            }
            self.union([&outer, &self.shape(&[axis])?])?
        } else {
            outer.clone()
        };
        let map = Map::new(
            Box::new(kernel),
            &outer,
            slots,
            (
                &Slot {
                    shape: shape.clone(),
                    offset: 0,
                },
                result_axis,
            ),
            &self.axes,
        )?;
        self.scratch_len = self.scratch_len.max(map.scratch_len());
        self.emit(shape, Op::Map(Box::new(map)))
    }

    pub(crate) fn event_slice(
        &mut self,
        value: Value,
        axis: Axis,
        slice: Range<usize>,
        target: Axis,
    ) -> Result<Value, Fault> {
        let slot = self.slot(value)?;
        if slot.shape.stride(axis).is_none() {
            return Err(Fault::MissingAxis(axis));
        }
        let target_extent = self.extent(target).ok_or(Fault::UnregisteredAxis(target))?;
        if slice.end > self.axes[&axis] || slice.len() != target_extent {
            return Err(Fault::InvalidLength);
        }
        let indices = slot
            .shape
            .axes
            .iter()
            .map(|&a| {
                if a == axis {
                    Index::Slice(target, slice.start)
                } else {
                    Index::On(a)
                }
            })
            .collect::<Vec<_>>();
        self.index(value, &indices)
    }

    pub(crate) fn uniform(
        &mut self,
        stream: UniformStream,
        axes: &[(Axis, Option<usize>)],
        component: Option<Axis>,
        draws: bool,
    ) -> Result<Value, Fault> {
        let mut live = axes
            .iter()
            .filter_map(|&(axis, fixed)| fixed.is_none().then_some(axis))
            .collect::<Vec<_>>();
        live.extend(component);
        if draws {
            live.push(Axis::Draw);
        }
        let shape = self.shape(&live)?;
        let component = component.map(|axis| (shape.stride(axis).unwrap_or(1), self.axes[&axis]));
        let mut radices = Vec::with_capacity(axes.len());
        for &(axis, fixed) in axes {
            let extent = self.extent(axis).ok_or(Fault::UnregisteredAxis(axis))?;
            if fixed.is_some_and(|i| i >= extent) {
                return Err(Fault::IndexOutOfBounds);
            }
            radices.push((extent, fixed, shape.stride(axis).unwrap_or(1)));
        }
        let elements = (0..shape.len / shape.lanes)
            .map(|row| {
                let flat = row * shape.lanes;
                radices
                    .iter()
                    .try_fold(0_usize, |element, &(extent, fixed, stride)| {
                        element
                            .checked_mul(extent)
                            .and_then(|prefix| {
                                prefix.checked_add(fixed.unwrap_or(flat / stride % extent))
                            })
                            .ok_or(Fault::SizeOverflow)
                    })
                    .map(|i| i as u64)
            })
            .collect::<Result<_, _>>()?;
        self.emit(
            shape,
            Op::Uniform {
                stream: Stream(stream),
                elements,
                component,
            },
        )
    }

    pub fn workspace(&self) -> Workspace<'_> {
        Workspace {
            program: self,
            values: vec![0.0; self.len],
            adjoints: vec![0.0; self.len],
            scratch: vec![0.0; self.scratch_len],
            draw_offset: 0,
        }
    }

    fn slot(&self, value: Value) -> Result<&Slot, Fault> {
        self.instructions
            .get(value.0)
            .map(|i| &i.output)
            .ok_or(Fault::InvalidValue)
    }

    fn shape(&self, axes: &[Axis]) -> Result<Shape, Fault> {
        let mut ordered = axes.to_vec();
        ordered.sort_unstable();
        for pair in ordered.windows(2) {
            if pair[0] == pair[1] {
                return Err(Fault::DuplicateAxis(pair[0]));
            }
        }
        for &axis in &ordered {
            if !self.axes.contains_key(&axis) {
                return Err(Fault::UnregisteredAxis(axis));
            }
        }
        self.checked_shape(ordered)
    }

    fn union<'a>(&self, shapes: impl IntoIterator<Item = &'a Shape>) -> Result<Shape, Fault> {
        let mut axes: Vec<_> = shapes
            .into_iter()
            .flat_map(|shape| shape.axes.iter().copied())
            .collect();
        axes.sort_unstable();
        axes.dedup();
        self.checked_shape(axes)
    }

    fn without_axis(&self, shape: &Shape, axis: Axis) -> Result<Shape, Fault> {
        self.checked_shape(shape.axes.iter().copied().filter(|&a| a != axis).collect())
    }

    fn elementwise<const N: usize>(
        &self,
        values: [Value; N],
    ) -> Result<(Shape, [Projection; N]), Fault> {
        for value in values {
            self.slot(value)?;
        }
        let slots = values.map(|value| &self.instructions[value.0].output);
        let shape = self.union(slots.map(|slot| &slot.shape))?;
        let projections = slots.map(|slot| Projection::new(slot, &shape, &self.axes));
        Ok((shape, projections))
    }

    fn emit(&mut self, shape: Shape, op: Op) -> Result<Value, Fault> {
        let offset = self.len;
        self.len = offset
            .checked_add(shape.len)
            .filter(|&len| len <= isize::MAX as usize / size_of::<f64>())
            .filter(|&len| self.cell_limit.is_none_or(|limit| len <= limit))
            .ok_or(Fault::SizeOverflow)?;
        let id = Value(self.instructions.len());
        self.instructions.push(Instruction {
            output: Slot { shape, offset },
            op,
        });
        Ok(id)
    }
}

pub struct Workspace<'a> {
    program: &'a Program,
    values: Vec<f64>,
    adjoints: Vec<f64>,
    scratch: Vec<f64>,
    draw_offset: u64,
}

impl Workspace<'_> {
    /// # Errors
    /// Rejects unpublished inputs or instructions that are not inputs.
    pub fn input_mut(&mut self, input: Input) -> Result<&mut [f64], Fault> {
        let instruction = self
            .program
            .instructions
            .get(input.0.0)
            .ok_or(Fault::InvalidValue)?;
        if !matches!(instruction.op, Op::Input) {
            return Err(Fault::InvalidValue);
        }
        Ok(&mut self.values[instruction.output.range()])
    }

    /// # Errors
    /// Rejects unpublished values.
    pub fn value(&self, value: Value) -> Result<&[f64], Fault> {
        Ok(&self.values[self.program.slot(value)?.range()])
    }

    /// # Errors
    /// Rejects unpublished values.
    pub fn gradient(&self, value: Value) -> Result<&[f64], Fault> {
        Ok(&self.adjoints[self.program.slot(value)?.range()])
    }

    pub(crate) fn seek(&mut self, draw_offset: u64) {
        self.draw_offset = draw_offset;
    }

    pub fn forward(&mut self) {
        for instruction in &self.program.instructions {
            let (values, rest) = self.values.split_at_mut(instruction.output.offset);
            let out = &mut rest[..instruction.output.shape.len];
            instruction.forward(values, out, &mut self.scratch, self.draw_offset);
        }
    }

    /// Seeds the adjoint of one axis-free result.
    ///
    /// # Errors
    /// Rejects unpublished values and nonscalar seeds.
    pub fn reverse(&mut self, scalar: Value) -> Result<(), Fault> {
        let slot = self.program.slot(scalar)?;
        if !slot.shape.axes.is_empty() {
            return Err(Fault::NotScalar);
        }
        self.adjoints.fill(0.0);
        self.adjoints[slot.offset] = 1.0;
        for instruction in self.program.instructions[..=scalar.0].iter().rev() {
            let (previous, tail) = self.adjoints.split_at_mut(instruction.output.offset);
            let adjoints = &tail[..instruction.output.shape.len];
            instruction.reverse(&self.values, previous, adjoints, &mut self.scratch);
        }
        Ok(())
    }
}

impl Instruction {
    fn forward(&self, previous: &[f64], out: &mut [f64], scratch: &mut [f64], draw_offset: u64) {
        let lanes = self.output.shape.lanes;
        match &self.op {
            Op::Input => {}
            Op::Map(map) => map.forward(previous, out, scratch),
            Op::Uniform {
                stream,
                elements,
                component,
            } => {
                for (row, (chunk, &element)) in
                    out.chunks_exact_mut(lanes).zip(elements).enumerate()
                {
                    let component =
                        component.map_or(0, |(stride, size)| row * lanes / stride % size);
                    for (lane, x) in chunk.iter_mut().enumerate() {
                        *x = stream.0.at(
                            element,
                            draw_offset.wrapping_add(lane as u64),
                            component as u64,
                        );
                    }
                }
            }
            Op::Literal(data) => out.copy_from_slice(data),
            Op::Unary(kind, start) => {
                for (output, &x) in out.iter_mut().zip(&previous[*start..]) {
                    *output = kind.apply(x);
                }
            }
            Op::Binary(kind, sources) => {
                for (row, chunk) in out.chunks_exact_mut(lanes).enumerate() {
                    let [left, right] = sources.each_ref().map(|src| src.row(row));
                    let [ls, rs] = sources.each_ref().map(|src| src.lane_stride);
                    for (lane, output) in chunk.iter_mut().enumerate() {
                        *output =
                            kind.apply(previous[left + lane * ls], previous[right + lane * rs]);
                    }
                }
            }
            Op::Select(sources) => {
                for (row, chunk) in out.chunks_exact_mut(lanes).enumerate() {
                    let base = sources.each_ref().map(|src| src.row(row));
                    let stride = sources.each_ref().map(|src| src.lane_stride);
                    for (lane, output) in chunk.iter_mut().enumerate() {
                        let selected = 1 + usize::from(previous[base[0] + lane * stride[0]] == 0.0);
                        *output = previous[base[selected] + lane * stride[selected]];
                    }
                }
            }
            Op::Remap {
                source,
                rows,
                stride,
            } => {
                for (chunk, row) in out.chunks_exact_mut(lanes).zip(rows) {
                    if let Some(row) = row {
                        let origin = source + row * stride;
                        chunk.copy_from_slice(&previous[origin..origin + lanes]);
                    } else {
                        chunk.fill(0.0);
                    }
                }
            }

            Op::Broadcast(source) => {
                for (row, chunk) in out.chunks_exact_mut(lanes).enumerate() {
                    let base = source.row(row);
                    match source.lane_stride {
                        0 => chunk.fill(previous[base]),
                        1 => chunk.copy_from_slice(&previous[base..base + lanes]),
                        stride => {
                            for (lane, output) in chunk.iter_mut().enumerate() {
                                *output = previous[base + lane * stride];
                            }
                        }
                    }
                }
            }
            Op::Stack {
                items,
                inner,
                sub_lanes,
            } => {
                for (index, output) in out.iter_mut().enumerate() {
                    *output = previous[stacked(items, *inner, *sub_lanes, index)];
                }
            }
            Op::Reduce {
                source,
                kind,
                stride,
                extent,
            } => {
                for (row, chunk) in out.chunks_exact_mut(lanes).enumerate() {
                    let base = source.row(row);
                    for (lane, output) in chunk.iter_mut().enumerate() {
                        let origin = base + lane * source.lane_stride;
                        *output = kind
                            .apply((0..*extent).map(|i| previous[origin + i * stride]), *extent);
                    }
                }
            }
        }
    }

    fn reverse(&self, values: &[f64], previous: &mut [f64], adjoints: &[f64], scratch: &mut [f64]) {
        let lanes = self.output.shape.lanes;
        let out = &values[self.output.range()];
        match &self.op {
            Op::Input | Op::Literal(_) | Op::Uniform { .. } => {}
            Op::Map(map) => map.reverse(values, out, previous, adjoints, scratch),
            Op::Unary(kind, start) => {
                for (index, (&slope, &y)) in adjoints.iter().zip(out).enumerate() {
                    if slope != 0.0 {
                        let source = start + index;
                        previous[source] += slope * kind.slope(values[source], y);
                    }
                }
            }
            Op::Binary(kind, sources) => {
                for (row, chunk) in adjoints.chunks_exact(lanes).enumerate() {
                    let [left, right] = sources.each_ref().map(|src| src.row(row));
                    let [ls, rs] = sources.each_ref().map(|src| src.lane_stride);
                    for (lane, &slope) in chunk.iter().enumerate() {
                        if slope != 0.0 {
                            let x = left + lane * ls;
                            let y = right + lane * rs;
                            let [dx, dy] =
                                kind.slopes(values[x], values[y], out[row * lanes + lane]);
                            previous[x] += slope * dx;
                            previous[y] += slope * dy;
                        }
                    }
                }
            }
            Op::Select(sources) => {
                for (row, chunk) in adjoints.chunks_exact(lanes).enumerate() {
                    let base = sources.each_ref().map(|src| src.row(row));
                    let stride = sources.each_ref().map(|src| src.lane_stride);
                    for (lane, &slope) in chunk.iter().enumerate() {
                        let selected = 1 + usize::from(values[base[0] + lane * stride[0]] == 0.0);
                        previous[base[selected] + lane * stride[selected]] += slope;
                    }
                }
            }
            Op::Remap {
                source,
                rows,
                stride,
            } => {
                for (chunk, row) in adjoints.chunks_exact(lanes).zip(rows) {
                    if let Some(row) = row {
                        let origin = source + row * stride;
                        for (gradient, &upstream) in
                            previous[origin..origin + lanes].iter_mut().zip(chunk)
                        {
                            *gradient += upstream;
                        }
                    }
                }
            }

            Op::Broadcast(source) => {
                for (row, chunk) in adjoints.chunks_exact(lanes).enumerate() {
                    let base = source.row(row);
                    match source.lane_stride {
                        0 => previous[base] += chunk.iter().sum::<f64>(),
                        1 => {
                            for (destination, slope) in
                                previous[base..base + lanes].iter_mut().zip(chunk)
                            {
                                *destination += slope;
                            }
                        }
                        stride => {
                            for (lane, slope) in chunk.iter().enumerate() {
                                previous[base + lane * stride] += slope;
                            }
                        }
                    }
                }
            }
            Op::Stack {
                items,
                inner,
                sub_lanes,
            } => {
                for (index, slope) in adjoints.iter().enumerate() {
                    previous[stacked(items, *inner, *sub_lanes, index)] += slope;
                }
            }
            Op::Reduce {
                source,
                kind,
                stride,
                extent,
            } => {
                for (row, chunk) in adjoints.chunks_exact(lanes).enumerate() {
                    let base = source.row(row);
                    for (lane, &slope) in chunk.iter().enumerate() {
                        if slope != 0.0 {
                            let origin = base + lane * source.lane_stride;
                            reduce_adjoint(
                                *kind,
                                values,
                                previous,
                                origin,
                                *stride,
                                *extent,
                                out[row * lanes + lane],
                                slope,
                            );
                        }
                    }
                }
            }
        }
    }
}

fn stacked(items: &[Projection], inner: usize, sub_lanes: usize, index: usize) -> usize {
    let (outer, within) = (index / inner, index % inner);
    let source = &items[outer % items.len()];
    let flat = outer / items.len() * inner + within;
    source.row(flat / sub_lanes) + flat % sub_lanes * source.lane_stride
}

#[expect(
    clippy::float_cmp,
    reason = "the reduction adjoint must select its exact first extremum"
)]
fn reduce_adjoint(
    kind: Reduction,
    values: &[f64],
    previous: &mut [f64],
    origin: usize,
    stride: usize,
    extent: usize,
    out: f64,
    slope: f64,
) {
    let indices = (0..extent).map(|i| origin + i * stride);
    match kind {
        Reduction::Sum | Reduction::Mean => {
            let adjoint = if matches!(kind, Reduction::Mean) {
                slope / extent_float(extent)
            } else {
                slope
            };
            for i in indices {
                previous[i] += adjoint;
            }
        }
        Reduction::Product => {
            if out == 0.0 {
                let mut zeroes = indices.clone().filter(|&i| values[i] == 0.0);
                if let Some(zero) = zeroes.next() {
                    if zeroes.next().is_none() {
                        previous[zero] += slope
                            * indices
                                .filter(|&i| i != zero)
                                .map(|i| values[i])
                                .product::<f64>();
                    }
                } else {
                    // A product can round to zero while its partials do not.
                    let log_product: f64 = indices.clone().map(|i| values[i].abs().ln()).sum();
                    for i in indices {
                        let sign = if out.is_sign_negative() == values[i].is_sign_negative() {
                            1.0
                        } else {
                            -1.0
                        };
                        previous[i] += slope * sign * (log_product - values[i].abs().ln()).exp();
                    }
                }
                return;
            }
            for i in indices {
                previous[i] += slope * out / values[i];
            }
        }
        Reduction::Min | Reduction::Max => {
            if let Some(i) = indices.into_iter().find(|&i| values[i] == out) {
                previous[i] += slope;
            }
        }
        Reduction::LogSumExp => {
            // The log normalizer may round to the maximum for large offsets.
            let (max, sum) = softmax_parts(indices.clone().map(|i| values[i]));
            if max.is_finite() {
                for i in indices {
                    previous[i] += slope * ((values[i] - max).exp() / sum);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounded_normalizer_does_not_distort_contraction_adjoint() -> Result<(), Fault> {
        let mut program = Program::default();
        let state = Axis::Enumeration(0);
        program.axis(state, 2)?;
        let logits = program.input(&[state])?;
        let density = program.reduce(Reduction::LogSumExp, logits.value(), state)?;
        let mut workspace = program.workspace();
        workspace.input_mut(logits)?.fill(-1e300);
        workspace.forward();
        workspace.reverse(density)?;
        assert!(
            workspace
                .gradient(logits.value())?
                .iter()
                .all(|&x| (x - 0.5).abs() < 1e-15)
        );
        Ok(())
    }

    #[test]
    fn plated_contraction_agrees_with_scalar_value_and_finite_differences() -> Result<(), Fault> {
        let mut p = Program::default();
        let plate = Axis::Plate(0);
        let other = Axis::Plate(1);
        let hidden = Axis::Enumeration(0);
        p.axis(plate, 2)?;
        p.axis(other, 3)?;
        p.axis(hidden, 2)?;
        p.axis(Axis::Draw, 4)?;

        let input = p.input(&[other, Axis::Draw])?;
        let gamma = p.input(&[])?;
        let repeated = p.stack(plate, &[gamma.value(), input.value()])?;
        let reindexed = p.index(
            repeated,
            &[Index::On(plate), Index::On(other), Index::At(2)],
        )?;
        let enum_value = p.enumerate(hidden, Box::new([-1.0, 2.0]))?;
        let score = p.binary(Binary::Mul, reindexed, enum_value)?;
        let score = p.reduce(Reduction::LogSumExp, score, hidden)?;
        let score = p.reduce(Reduction::Sum, score, plate)?;
        let score = p.reduce(Reduction::Sum, score, other)?;
        let mut w = p.workspace();
        let values = [0.2, 0.1, 2.0, 3.0, 1.0, -4.5, -1.5, 0.8, 0.4, 0.5, 0.6, 0.7];
        let constant: f64 = 0.4;
        w.input_mut(input)?.copy_from_slice(&values);
        w.input_mut(gamma)?[0] = constant;
        w.forward();
        let one = |x: f64| ((-x).exp() + (2.0 * x).exp()).ln();
        let direct = values[2..]
            .iter()
            .step_by(4)
            .copied()
            .map(|x| one(x) + one(constant))
            .sum::<f64>();
        assert!((w.value(score)?[0] - direct).abs() < 2e-14);
        w.reverse(score)?;
        let adjoints = w.gradient(input.value())?.to_vec();
        let gamma_adjoint = w.gradient(gamma.value())?[0];
        let step = 1e-5;
        for (index, derivative) in adjoints.into_iter().enumerate() {
            w.input_mut(input)?[index] = values[index] + step;
            w.forward();
            let above = w.value(score)?[0];
            w.input_mut(input)?[index] = values[index] - step;
            w.forward();
            let below = w.value(score)?[0];
            w.input_mut(input)?[index] = values[index];
            assert!((derivative - (above - below) / (2.0 * step)).abs() < 1e-8);
        }
        w.input_mut(gamma)?[0] = constant + step;
        w.forward();
        let above = w.value(score)?[0];
        w.input_mut(gamma)?[0] = constant - step;
        w.forward();
        assert!((gamma_adjoint - (above - w.value(score)?[0]) / (2.0 * step)).abs() < 1e-8);
        Ok(())
    }
}
