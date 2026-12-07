use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::{
    check::{
        self, Expr, Expression, Function, Graph, Index as GraphIndex, NodeId, PlateId,
        Reduction as GraphReduction, Reference, Type, Value,
    },
    program::{Axis, Binary, Program, Reduction, Unary, Value as Register},
    syntax,
};

use super::{Error, count, integer};

pub(super) struct Lower<'a> {
    pub graph: &'a Graph,
    pub program: Program,
    pub nodes: Vec<Option<Register>>,
    pub fixed: BTreeMap<PlateId, usize>,
    pub previous: Option<Register>,
    pub enumeration: BTreeMap<usize, Box<[PlateId]>>,
    indices: Vec<Option<Register>>,
    memo: HashMap<*const Expr, Register>,
    next_event: usize,
}

impl<'a> Lower<'a> {
    pub fn new(graph: &'a Graph, lanes: Option<usize>) -> Result<Self, Error> {
        let mut program = Program::default();
        for (i, plate) in graph.plates.iter().enumerate() {
            program.axis(Axis::Plate(i), plate.extent)?;
        }
        for (i, node) in graph.nodes.iter().enumerate() {
            if let Type::Correlation(event) = node.value_type {
                let k = graph.plates[event.0].extent;
                program.axis(Axis::Event(i), lower_triangle(k)?)?;
            }
        }
        if let Some(lanes) = lanes {
            program.axis(Axis::Draw, lanes)?;
        }
        Ok(Self {
            graph,
            program,
            nodes: vec![None; graph.nodes.len()],
            fixed: BTreeMap::new(),
            previous: None,
            enumeration: BTreeMap::new(),
            indices: vec![None; graph.plates.len()],
            memo: HashMap::new(),
            next_event: graph.nodes.len(),
        })
    }

    pub fn event(&mut self, len: usize) -> Result<Axis, Error> {
        let axis = Axis::Event(self.next_event);
        self.next_event += 1;
        self.program.axis(axis, len)?;
        Ok(axis)
    }

    pub fn reset_scope(&mut self) {
        self.memo.clear();
    }

    pub fn reference(&mut self, reference: &Reference) -> Result<Register, Error> {
        if reference
            .indices
            .iter()
            .any(|index| matches!(index, GraphIndex::Previous(_)))
        {
            return self
                .previous
                .ok_or(Error::InvalidGraph("missing recurrence predecessor"));
        }
        let mut value =
            self.nodes[reference.node.0].ok_or(Error::InvalidGraph("missing node dependency"))?;
        let mut axes = self.graph.nodes[reference.node.0].plates.as_slice();
        if matches!(
            self.graph.nodes[reference.node.0].value_type,
            Type::Correlation(_)
        ) {
            axes = &axes[..axes.len() - 1];
        }
        for (&plate, &index) in axes.iter().zip(&reference.indices) {
            let at = match index {
                GraphIndex::Offset(at) => Some(at),
                GraphIndex::Plate(plate) => self.fixed.get(&plate).copied(),
                GraphIndex::Previous(_) => None,
            };
            if let Some(at) = at {
                self.check_plate_contraction(value, plate)?;
                value = self.program.gather(value, axis(plate), at)?;
            }
        }
        Ok(value)
    }

    pub fn check_plate_contraction(&self, value: Register, plate: PlateId) -> Result<(), Error> {
        for &a in self.program.axes(value)? {
            if let Axis::Enumeration(id) = a
                && self.enumeration[&id].contains(&plate)
                && self.graph.plates[plate.0].extent > 1
            {
                return Err(Error::IntractableEnumeration);
            }
        }
        Ok(())
    }

    fn plate_index(&mut self, plate: PlateId) -> Result<Register, Error> {
        let domain = &self.graph.plates[plate.0];
        let index = |offset| {
            domain
                .index(offset)
                .map(integer)
                .ok_or(Error::InvalidGraph("invalid plate index"))
        };
        if let Some(&offset) = self.fixed.get(&plate) {
            return Ok(self.program.scalar(index(offset)?)?);
        }
        if let Some(value) = self.indices[plate.0] {
            return Ok(value);
        }
        let data = (0..domain.extent).map(index).collect::<Result<_, _>>()?;
        let value = self.program.literal(&[axis(plate)], data)?;
        self.indices[plate.0] = Some(value);
        Ok(value)
    }

    pub fn expr(&mut self, expr: &Expr) -> Result<Register, Error> {
        match &expr.kind {
            Expression::Value(value) => Ok(self.program.scalar(lane(*value))?),
            Expression::PlateIndex(plate) => self.plate_index(*plate),
            Expression::Reference(reference) | Expression::Correlation(reference) => {
                self.reference(reference)
            }
            Expression::Unary(operator, argument) => {
                let value = self.expr(argument)?;
                Ok(self.program.unary(
                    match operator {
                        syntax::Unary::Negate => Unary::Neg,
                        syntax::Unary::Not => Unary::Not,
                    },
                    value,
                )?)
            }
            Expression::Binary(operator, left, right) => {
                let left = self.shared(left)?;
                let right = self.shared(right)?;
                Ok(self.program.binary(binary(*operator), left, right)?)
            }
            Expression::Call(function, arguments) => self.call(*function, arguments),
            Expression::Reduce(operator, plate, expr) => {
                let value = self.expr(expr)?;
                self.check_plate_contraction(value, *plate)?;
                let p = axis(*plate);
                let value = self.program.broadcast(value, &[p])?;
                let reduction = match operator {
                    GraphReduction::Sum => Reduction::Sum,
                    GraphReduction::Prod => Reduction::Product,
                    GraphReduction::Mean => Reduction::Mean,
                    GraphReduction::Min => Reduction::Min,
                    GraphReduction::Max => Reduction::Max,
                };
                Ok(self.program.reduce(reduction, value, p)?)
            }
            Expression::If(test, yes, no) => {
                let [test, yes, no] = [test, yes, no].map(|part| self.expr(part));
                Ok(self.program.select(test?, yes?, no?)?)
            }
            Expression::Match(discriminant, arms) => {
                let value = self.expr(discriminant)?;
                // A NaN discriminant cannot be a level, including the final arm.
                let mut branch = self.program.scalar(f64::NAN)?;
                for (level, rhs) in arms.iter().rev() {
                    let key = self.program.scalar(count(level.0))?;
                    let cond = self.program.binary(Binary::Eq, value, key)?;
                    let rhs = self.expr(rhs)?;
                    branch = self.program.select(cond, rhs, branch)?;
                }
                Ok(branch)
            }
        }
    }

    fn shared(&mut self, value: &Expr) -> Result<Register, Error> {
        let key = std::ptr::from_ref(value);
        if let Some(&existing) = self.memo.get(&key) {
            return Ok(existing);
        }
        let register = self.expr(value)?;
        self.memo.insert(key, register);
        Ok(register)
    }

    fn call(&mut self, function: Function, args: &[Expr]) -> Result<Register, Error> {
        let first = self.expr(&args[0])?;
        let unary = match function {
            Function::Exp => Unary::Exp,
            Function::Log => Unary::Log,
            Function::Log1p => Unary::Log1p,
            Function::Expm1 => Unary::Expm1,
            Function::Sqrt => Unary::Sqrt,
            Function::Abs => Unary::Abs,
            Function::Floor => Unary::Floor,
            Function::Ceil => Unary::Ceil,
            Function::Logit => Unary::Logit,
            Function::InvLogit => Unary::InvLogit,
            Function::Min | Function::Max | Function::Clamp => {
                let second = self.expr(&args[1])?;
                if matches!(function, Function::Clamp) {
                    let third = self.expr(&args[2])?;
                    let lower = self.program.binary(Binary::Max, first, second)?;
                    return Ok(self.program.binary(Binary::Min, lower, third)?);
                }
                let binary = if function == Function::Min {
                    Binary::Min
                } else {
                    Binary::Max
                };
                return Ok(self.program.binary(binary, first, second)?);
            }
        };
        Ok(self.program.unary(unary, first)?)
    }
}

pub(super) fn dependencies(expr: &Expr) -> BTreeSet<NodeId> {
    fn collect(expr: &Expr, seen: &mut BTreeSet<NodeId>) {
        match &expr.kind {
            Expression::Value(_) | Expression::PlateIndex(_) => {}
            Expression::Reference(reference) | Expression::Correlation(reference) => {
                seen.insert(reference.node);
            }
            Expression::Unary(_, arg) | Expression::Reduce(_, _, arg) => collect(arg, seen),
            Expression::Binary(_, left, right) => {
                collect(left, seen);
                collect(right, seen);
            }
            Expression::Call(_, args) => args.iter().for_each(|arg| collect(arg, seen)),
            Expression::If(test, yes, no) => [test, yes, no]
                .into_iter()
                .for_each(|arg| collect(arg, seen)),
            Expression::Match(test, arms) => {
                collect(test, seen);
                for (_, arg) in arms {
                    collect(arg, seen);
                }
            }
        }
    }
    let mut seen = BTreeSet::new();
    collect(expr, &mut seen);
    seen
}

pub(super) fn lane(value: Value) -> f64 {
    match value {
        Value::Real(x) => x,
        Value::Count(x) => integer(x),
        Value::Bool(x) => f64::from(x),
        Value::Level(x) => count(x.0),
    }
}

pub(super) fn axis(plate: PlateId) -> Axis {
    Axis::Plate(plate.0)
}

pub(super) fn lower_triangle(k: usize) -> Result<usize, Error> {
    k.checked_add(1)
        .and_then(|n| k.checked_mul(n))
        .map(|x| x / 2)
        .ok_or(Error::Program(crate::program::Fault::SizeOverflow))
}

fn binary(op: syntax::Binary) -> Binary {
    match op {
        syntax::Binary::Power => Binary::Pow,
        syntax::Binary::Multiply => Binary::Mul,
        syntax::Binary::Divide => Binary::Div,
        syntax::Binary::Add => Binary::Add,
        syntax::Binary::Subtract => Binary::Sub,
        syntax::Binary::Less => Binary::Lt,
        syntax::Binary::LessEqual => Binary::Le,
        syntax::Binary::Greater => Binary::Gt,
        syntax::Binary::GreaterEqual => Binary::Ge,
        syntax::Binary::Equal => Binary::Eq,
        syntax::Binary::NotEqual => Binary::Ne,
        syntax::Binary::And => Binary::And,
        syntax::Binary::Or => Binary::Or,
    }
}

pub(super) struct Layout {
    pub axes: Box<[Axis]>,
    pub native_indices: Box<[usize]>,
}

impl Layout {
    pub fn node(program: &Program, id: NodeId, node: &check::Node) -> Result<Self, Error> {
        let mut axes: Vec<_> = node.plates.iter().copied().map(axis).collect();
        if matches!(node.value_type, Type::Correlation(_)) {
            axes.pop();
            axes.push(Axis::Event(id.0));
        }
        Self::new(program, &axes)
    }

    pub fn new(program: &Program, axes: &[Axis]) -> Result<Self, Error> {
        let mut sizes = Vec::with_capacity(axes.len());
        let mut len = 1_usize;
        for &axis in axes.iter().rev() {
            let size = program
                .extent(axis)
                .ok_or(crate::program::Fault::UnregisteredAxis(axis))?;
            sizes.push((axis, size, len));
            len = len
                .checked_mul(size)
                .filter(|&n| n <= isize::MAX as usize / size_of::<f64>())
                .ok_or(crate::program::Fault::SizeOverflow)?;
        }
        sizes.sort_unstable_by_key(|&(axis, _, _)| axis);
        let native_indices = (0..len)
            .map(|source| {
                sizes.iter().fold(0, |register, &(_, extent, stride)| {
                    register * extent + source / stride % extent
                })
            })
            .collect();
        Ok(Self {
            axes: axes.into(),
            native_indices,
        })
    }

    pub fn reorder<T: Copy>(&self, values: &[T], default: T) -> Result<Box<[T]>, Error> {
        if values.len() != self.native_indices.len() {
            return Err(Error::InvalidGraph("incompatible data and plate extents"));
        }
        let mut result = vec![default; values.len()];
        for (&index, &x) in self.native_indices.iter().zip(values) {
            result[index] = x;
        }
        Ok(result.into())
    }

    pub fn native_element(&self, program: &Program, offsets: &[usize]) -> Result<usize, Error> {
        let source = self
            .axes
            .iter()
            .zip(offsets)
            .try_fold(0, |flat, (&axis, &offset)| {
                let extent = program
                    .extent(axis)
                    .ok_or(crate::program::Fault::UnregisteredAxis(axis))?;
                if offset >= extent {
                    return Err(crate::program::Fault::IndexOutOfBounds);
                }
                Ok(flat * extent + offset)
            })?;
        self.native_indices
            .get(source)
            .copied()
            .ok_or(Error::InvalidGraph("invalid observed element"))
    }
}
