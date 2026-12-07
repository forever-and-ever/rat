//! Allocation-free per-element kernels with optional input and output events.

use std::{collections::BTreeMap, fmt::Debug};

use super::{Axis, Fault, Projection, Shape, Slot};

pub(crate) trait Kernel: Debug + Send + Sync {
    fn scratch(&self) -> usize {
        0
    }

    fn forward(&self, arguments: &[f64], out: &mut [f64], scratch: &mut [f64]);

    fn reverse(&self, _: &[f64], _: &[f64], _: &[f64], gradient: &mut [f64], _: &mut [f64]) {
        gradient.fill(0.0);
    }
}

#[derive(Debug)]
struct Event {
    projection: Projection,
    width: usize,
    stride: usize,
}

impl Event {
    fn new(
        slot: &Slot,
        outer: &Shape,
        event: Option<Axis>,
        sizes: &BTreeMap<Axis, usize>,
    ) -> Result<Self, Fault> {
        let (width, stride) = if let Some(axis) = event {
            (
                sizes[&axis],
                slot.shape.stride(axis).ok_or(Fault::MissingAxis(axis))?,
            )
        } else {
            (1, 0)
        };
        let projection = Projection::new(slot, outer, sizes);
        Ok(Self {
            projection,
            width,
            stride,
        })
    }

    fn indices(&self, row: usize, lane: usize) -> impl Iterator<Item = usize> {
        let base = self.projection.row(row) + self.projection.lane_stride * lane;
        (0..self.width).map(move |i| base + i * self.stride)
    }
}

#[derive(Debug)]
pub(super) struct Map {
    kernel: Box<dyn Kernel>,
    inputs: Vec<Event>,
    output: Event,
    lanes: usize,
    rows: usize,
    inputs_len: usize,
    scratch_len: usize,
}

impl Map {
    pub(super) fn new(
        kernel: Box<dyn Kernel>,
        outer: &Shape,
        inputs: impl IntoIterator<Item = (Slot, Option<Axis>)>,
        output: (&Slot, Option<Axis>),
        sizes: &BTreeMap<Axis, usize>,
    ) -> Result<Self, Fault> {
        let inputs: Vec<_> = inputs
            .into_iter()
            .map(|(slot, axis)| Event::new(&slot, outer, axis, sizes))
            .collect::<Result<_, _>>()?;
        let output = Event::new(output.0, outer, output.1, sizes)?;
        let inputs_len = inputs
            .iter()
            .try_fold(0_usize, |total, event| total.checked_add(event.width))
            .ok_or(Fault::SizeOverflow)?;
        let scratch_len = inputs_len
            .checked_add(output.width)
            .and_then(|n| n.checked_mul(2))
            .and_then(|n| n.checked_add(kernel.scratch()))
            .filter(|&n| n <= isize::MAX as usize / size_of::<f64>())
            .ok_or(Fault::SizeOverflow)?;
        Ok(Self {
            kernel,
            inputs,
            output,
            lanes: outer.lanes,
            rows: outer.len / outer.lanes,
            inputs_len,
            scratch_len,
        })
    }

    pub(super) fn scratch_len(&self) -> usize {
        self.scratch_len
    }

    fn arguments(&self, values: &[f64], arguments: &mut [f64], row: usize, lane: usize) {
        for (arg, i) in arguments.iter_mut().zip(
            self.inputs
                .iter()
                .flat_map(|event| event.indices(row, lane)),
        ) {
            *arg = values[i];
        }
    }

    pub(super) fn forward(&self, values: &[f64], out: &mut [f64], scratch: &mut [f64]) {
        let (arguments, scratch) = scratch.split_at_mut(self.inputs_len);
        let (output, scratch) = scratch.split_at_mut(self.output.width);
        for row in 0..self.rows {
            for lane in 0..self.lanes {
                self.arguments(values, arguments, row, lane);
                self.kernel.forward(arguments, output, scratch);
                for (i, &v) in self.output.indices(row, lane).zip(output.iter()) {
                    out[i] = v;
                }
            }
        }
    }

    pub(super) fn reverse(
        &self,
        values: &[f64],
        out: &[f64],
        previous: &mut [f64],
        adjoints: &[f64],
        scratch: &mut [f64],
    ) {
        let (arguments, scratch) = scratch.split_at_mut(self.inputs_len);
        let (gradient, scratch) = scratch.split_at_mut(self.inputs_len);
        let (output, scratch) = scratch.split_at_mut(self.output.width);
        let (upstream, scratch) = scratch.split_at_mut(self.output.width);
        for row in 0..self.rows {
            for lane in 0..self.lanes {
                let output_indices = self.output.indices(row, lane);
                for ((value, slope), i) in output
                    .iter_mut()
                    .zip(upstream.iter_mut())
                    .zip(output_indices)
                {
                    *value = out[i];
                    *slope = adjoints[i];
                }
                if upstream.iter().all(|&slope| slope == 0.0) {
                    continue;
                }
                self.arguments(values, arguments, row, lane);
                self.kernel
                    .reverse(arguments, output, upstream, gradient, scratch);
                for (i, &v) in self
                    .inputs
                    .iter()
                    .flat_map(|event| event.indices(row, lane))
                    .zip(gradient.iter())
                {
                    previous[i] += v;
                }
            }
        }
    }
}
