use std::hash::Hasher;

use siphasher::sip::SipHasher24;

/// The SipHash-2-4 state after absorbing the address of a node.
#[derive(Clone, Copy)]
pub struct UniformStream(SipHasher24);

impl UniformStream {
    pub fn new(seed: u64, node: &str) -> Self {
        let mut state = SipHasher24::new_with_keys(seed, seed.rotate_left(32));
        state.write(b"rat.forward\0");
        state.write(&(node.len() as u64).to_le_bytes());
        state.write(node.as_bytes());
        Self(state)
    }

    /// Scalar events use component zero. Joint events number their innovations
    /// in event order, independent of the plate element's address.
    #[inline]
    #[expect(
        clippy::cast_precision_loss,
        reason = "the high 52 bits convert exactly"
    )]
    pub fn at(self, element: u64, draw: u64, component: u64) -> f64 {
        let mut state = self.0;
        state.write(&element.to_le_bytes());
        state.write(&draw.to_le_bytes());
        state.write(&component.to_le_bytes());
        ((state.finish() >> 12) as f64 + 0.5) * (1.0 / 4_503_599_627_370_496.0)
    }
}
