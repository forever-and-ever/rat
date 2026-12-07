use std::collections::BTreeMap;

use super::UnitId;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rational {
    numerator: i128,
    denominator: i128,
}

impl Rational {
    pub fn new(numerator: i128, denominator: i128) -> Option<Self> {
        if denominator == 0 {
            return None;
        }
        let gcd = i128::try_from(gcd(numerator.unsigned_abs(), denominator.unsigned_abs())).ok()?;
        let (n, d) = (numerator / gcd, denominator / gcd);
        if d < 0 {
            Some(Self {
                numerator: n.checked_neg()?,
                denominator: d.checked_neg()?,
            })
        } else {
            Some(Self {
                numerator: n,
                denominator: d,
            })
        }
    }

    pub const fn integer(numerator: i128) -> Self {
        Self {
            numerator,
            denominator: 1,
        }
    }

    pub const fn numerator(self) -> i128 {
        self.numerator
    }
    pub const fn denominator(self) -> i128 {
        self.denominator
    }

    pub(super) fn decimal(value: f64) -> Option<Self> {
        let decimal = value.to_string();
        let Some((integer, fraction)) = decimal.split_once('.') else {
            return decimal.parse().ok().map(Self::integer);
        };
        let num = format!("{integer}{fraction}").parse().ok()?;
        Self::new(num, 10i128.checked_pow(fraction.len().try_into().ok()?)?)
    }

    pub(super) fn plus(self, other: Self) -> Option<Self> {
        let shared = i128::try_from(gcd(
            self.denominator.unsigned_abs(),
            other.denominator.unsigned_abs(),
        ))
        .ok()?;
        let right = other.denominator / shared;
        let left = self.denominator / shared;
        Self::new(
            self.numerator
                .checked_mul(right)?
                .checked_add(other.numerator.checked_mul(left)?)?,
            self.denominator.checked_mul(right)?,
        )
    }

    pub(super) fn negate(self) -> Option<Self> {
        Some(Self {
            numerator: self.numerator.checked_neg()?,
            ..self
        })
    }

    pub(super) fn times(self, other: Self) -> Option<Self> {
        let left = Self::new(self.numerator, other.denominator)?;
        let right = Self::new(other.numerator, self.denominator)?;
        Self::new(
            left.numerator.checked_mul(right.numerator)?,
            left.denominator.checked_mul(right.denominator)?,
        )
    }

    pub(super) fn inverse(self) -> Option<Self> {
        Self::new(self.denominator, self.numerator)
    }

    pub(super) fn power(self, exponent: Self) -> Option<Self> {
        if exponent.denominator != 1 {
            return None;
        }
        let e = u32::try_from(exponent.numerator.unsigned_abs()).ok()?;
        let base = if exponent.numerator < 0 {
            self.inverse()?
        } else {
            self
        };
        Self::new(
            base.numerator.checked_pow(e)?,
            base.denominator.checked_pow(e)?,
        )
    }
}

fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Dimension(BTreeMap<UnitId, Rational>);

impl Dimension {
    pub fn exponents(&self) -> &BTreeMap<UnitId, Rational> {
        &self.0
    }

    pub fn dimensionless(&self) -> bool {
        self.0.is_empty()
    }

    pub(super) fn base(unit: UnitId) -> Self {
        Self(BTreeMap::from([(unit, Rational::integer(1))]))
    }

    pub(super) fn product(&self, other: &Self) -> Option<Self> {
        let mut dim = self.0.clone();
        for (&unit, &exp) in &other.0 {
            let exponent = dim
                .get(&unit)
                .copied()
                .map_or(Some(exp), |old| old.plus(exp))?;
            if exponent.numerator == 0 {
                dim.remove(&unit);
            } else {
                dim.insert(unit, exponent);
            }
        }
        Some(Self(dim))
    }

    pub(super) fn power(&self, exp: Rational) -> Option<Self> {
        if exp.numerator == 0 {
            return Some(Self::default());
        }
        self.0
            .iter()
            .map(|(&unit, &old)| Some((unit, old.times(exp)?)))
            .collect::<Option<_>>()
            .map(Self)
    }
}
