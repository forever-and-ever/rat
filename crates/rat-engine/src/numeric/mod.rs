//! Allocation-free probability kernels for canonical parameters.

mod beta;
mod joint;
mod scalar;
mod uniform;

pub mod special;
pub mod transform;

pub use joint::JointFamily;
pub use scalar::{ScalarFamily, ScalarSupport};
pub use uniform::UniformStream;

#[derive(Clone, Copy, Debug)]
pub enum Family<'a> {
    Scalar(ScalarFamily<'a>),
    Joint(JointFamily<'a>),
}

#[inline]
fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.0
}

#[inline]
fn probability(p: f64) -> bool {
    (0.0..=1.0).contains(&p)
}

#[cfg(test)]
#[path = "../../tests/numeric/checks.rs"]
mod tests;
