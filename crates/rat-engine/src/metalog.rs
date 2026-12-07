//! Three- to five-term metalog interpolation (Keelin 2016, §§3–4).

use std::cmp::Ordering;
use std::f64::consts::E;
use std::fmt::{self, Display, Formatter};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Bounds {
    #[default]
    Unbounded,
    Lower(f64),
    Upper(f64),
    Both {
        low: f64,
        high: f64,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Metalog {
    coefficients: [f64; 5],
    terms: usize,
    bounds: Bounds,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FitError {
    Count,
    Order,
    Bounds,
    Singular,
    NonMonotone,
    Unresolved,
}

impl Display for FitError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Count => "expected three to five quantiles",
            Self::Order => "probabilities and quantiles must strictly increase",
            Self::Bounds => "quantiles must lie strictly inside finite stated bounds",
            Self::Singular => "quantile interpolation is numerically singular",
            Self::NonMonotone => "fitted quantile function is not strictly increasing",
            Self::Unresolved => {
                "cannot certify that the fitted quantile function is strictly increasing"
            }
        })
    }
}

impl std::error::Error for FitError {}

impl Metalog {
    /// Fits ordered (probability, value) pairs by interpolation.
    ///
    /// # Errors
    /// Refuses invalid assessments, singular interpolation and any fit whose
    /// derivative cannot be certified positive over (0, 1).
    pub fn fit(points: &[(f64, f64)], bounds: Bounds) -> Result<Self, FitError> {
        let terms = points.len();
        if !(3..=5).contains(&terms) {
            return Err(FitError::Count);
        }
        if points
            .iter()
            .any(|&(p, x)| !(p > 0.0 && p < 1.0 && x.is_finite()))
            || points
                .windows(2)
                .any(|pair| pair[0].0 >= pair[1].0 || pair[0].1 >= pair[1].1)
        {
            return Err(FitError::Order);
        }
        let mut matrix = [[0.0; 6]; 5];
        for (row, &(p, x)) in matrix.iter_mut().zip(points) {
            let z = p - 0.5;
            let logit = logit(p);
            row[..5].copy_from_slice(&[1.0, logit, z * logit, z, z * z]);
            row[5] = bounds.link(x).ok_or(FitError::Bounds)?;
        }
        let coefficients = solve(matrix, terms).ok_or(FitError::Singular)?;
        certify(coefficients)?;
        Ok(Self {
            coefficients,
            terms,
            bounds,
        })
    }

    pub fn coefficients(&self) -> &[f64] {
        &self.coefficients[..self.terms]
    }

    pub const fn bounds(&self) -> Bounds {
        self.bounds
    }

    /// Evaluates the quantile and its derivative on the open probability interval.
    pub fn evaluate(&self, p: f64) -> Option<(f64, f64)> {
        if !(p > 0.0 && p < 1.0) {
            return None;
        }
        let [location, logistic, skew, linear, quadratic] = self.coefficients;
        let z = p - 0.5;
        let logit = logit(p);
        let q = (logistic + skew * z).mul_add(logit, location + z * (linear + z * quadratic));
        let pq = p * (1.0 - p);
        let normalized =
            (skew * logit + linear + 2.0 * quadratic * z).mul_add(pq, logistic + skew * z);
        let (value, log_scale) = self.bounds.inverse(q);
        let derivative = if log_scale == 0.0 {
            normalized / pq
        } else {
            (normalized.ln() - pq.ln() + log_scale).exp()
        };
        Some((value, derivative))
    }

    pub fn quantile(&self, p: f64) -> Option<f64> {
        self.evaluate(p).map(|(value, _)| value)
    }

    pub fn derivative(&self, p: f64) -> Option<f64> {
        self.evaluate(p).map(|(_, derivative)| derivative)
    }
}

impl Bounds {
    fn link(self, x: f64) -> Option<f64> {
        let z = match self {
            Self::Unbounded => x,
            Self::Lower(low) if low.is_finite() && low < x => log_distance(x, low),
            Self::Upper(high) if high.is_finite() && x < high => -log_distance(high, x),
            Self::Both { low, high }
                if low.is_finite() && high.is_finite() && low < x && x < high =>
            {
                log_distance(x, low) - log_distance(high, x)
            }
            _ => return None,
        };
        z.is_finite().then_some(z)
    }

    fn inverse(self, z: f64) -> (f64, f64) {
        match self {
            Self::Unbounded => (z, 0.0),
            Self::Lower(low) => (low + z.exp(), z),
            Self::Upper(high) => (high - (-z).exp(), -z),
            Self::Both { low, high } => {
                let weight = (-z.abs()).exp();
                let tail = weight / (1.0 + weight);
                let (near, far) = if z.is_sign_negative() {
                    (low, high)
                } else {
                    (high, low)
                };
                let difference = far - near;
                let value = if difference.is_finite() {
                    difference.mul_add(tail, near)
                } else {
                    near.mul_add(1.0 - tail, far * tail)
                };
                (
                    value,
                    log_distance(high, low) - z.abs() - 2.0 * weight.ln_1p(),
                )
            }
        }
    }
}

fn log_distance(high: f64, low: f64) -> f64 {
    let distance = high - low;
    if distance.is_finite() {
        distance.ln()
    } else {
        (high * 0.5 - low * 0.5).ln() + std::f64::consts::LN_2
    }
}

fn logit(p: f64) -> f64 {
    p.ln() - (-p).ln_1p()
}

fn solve(mut rows: [[f64; 6]; 5], terms: usize) -> Option<[f64; 5]> {
    let center = rows[terms / 2][5];
    for row in &mut rows[..terms] {
        row[5] -= center;
    }
    for j in 0..terms {
        let pivot = (j..terms).max_by(|&a, &b| rows[a][j].abs().total_cmp(&rows[b][j].abs()))?;
        rows.swap(j, pivot);
        let divisor = rows[j][j];
        if divisor.abs() <= 8.0 * f64::EPSILON {
            return None;
        }
        for x in &mut rows[j][j..] {
            *x /= divisor;
        }
        let row = rows[j];
        for (i, target) in rows[..terms].iter_mut().enumerate() {
            if i != j {
                let scale = -target[j];
                for (x, y) in target[j..].iter_mut().zip(row[j..].iter()) {
                    *x = scale.mul_add(*y, *x);
                }
            }
        }
    }
    let mut result = [0.0; 5];
    for (coefficient, row) in result.iter_mut().zip(&rows[..terms]) {
        *coefficient = row[5];
    }
    result[0] += center;
    result.iter().all(|c| c.is_finite()).then_some(result)
}

fn certify([_, logistic, skew, linear, quadratic]: [f64; 5]) -> Result<(), FitError> {
    if logistic == 0.0 && skew == 0.0 {
        return if linear > 0.0 && linear >= quadratic.abs() {
            Ok(())
        } else {
            Err(FitError::NonMonotone)
        };
    }
    // With a zero leading tail coefficient the logarithmic correction is
    // negative at that tail, unless both logarithmic terms vanish.
    if logistic <= skew.abs() * 0.5 {
        return Err(FitError::NonMonotone);
    }
    let mut pending = vec![(0.0, 1.0, 0)];
    let mut visited = 0;
    while let Some((low, high, depth)) = pending.pop() {
        visited += 1;
        let p = Interval(low, high);
        let z = p.add(Interval::point(-0.5));
        let pq = probability_product(low, high);
        let g = if high <= 0.5 && low == 0.0 {
            Interval(-tail_log_bound(high), 0.0)
        } else if low >= 0.5 && high >= 1.0 {
            Interval(0.0, tail_log_bound(1.0 - low))
        } else if low == 0.0 || high >= 1.0 {
            let bound = E.recip().next_up();
            Interval(-bound, bound)
        } else {
            pq.mul(Interval(logit_enclosure(low).0, logit_enclosure(high).1))
        };
        let derivative = Interval::point(logistic)
            .add(Interval::point(skew).mul(z.add(g)))
            .add(
                Interval::point(linear)
                    .add(Interval::point(quadratic).mul(z).mul(Interval::point(2.0)))
                    .mul(pq),
            );
        if derivative.0 > 0.0 {
            continue;
        }
        if derivative.1 < 0.0 {
            return Err(FitError::NonMonotone);
        }
        if depth == 64 || visited == 65_536 {
            return Err(FitError::Unresolved);
        }
        let mid = f64::midpoint(low, high);
        if mid.total_cmp(&low) != Ordering::Greater || mid.total_cmp(&high) != Ordering::Less {
            return Err(FitError::Unresolved);
        }
        pending.extend([(low, mid, depth + 1), (mid, high, depth + 1)]);
    }
    Ok(())
}

fn tail_log_bound(p: f64) -> f64 {
    if p >= 0.36 {
        return E.recip().next_up();
    }
    Interval::point(-p).mul(log_enclosure(p)).1
}

fn logit_enclosure(p: f64) -> Interval {
    let q = Interval::point(1.0).add(Interval::point(-p));
    log_enclosure(p).add(Interval(-log_enclosure(q.1).1, -log_enclosure(q.0).0))
}

fn log_enclosure(x: f64) -> Interval {
    if x <= 0.0 {
        return Interval(f64::NEG_INFINITY, f64::NEG_INFINITY);
    }
    let (x, shift) = if x < f64::MIN_POSITIVE {
        (x * 4_503_599_627_370_496.0, 52)
    } else {
        (x, 0)
    };
    let bits = x.to_bits();
    let exponent = i32::try_from(bits >> 52)
        .ok()
        .map_or(0, |e| e - 1023 - shift);
    let mantissa = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1023u64 << 52));
    let m = Interval::point(mantissa);
    let z = m
        .add(Interval::point(-1.0))
        .mul(m.add(Interval::point(1.0)).reciprocal());
    let squared = z.mul(z);
    let mut series = Interval::point(0.0);
    for k in (0..24).rev() {
        let denominator = Interval::point(f64::from(2 * k + 1));
        series = series.mul(squared).add(denominator.reciprocal());
    }
    // 2 z^(49) / (49 (1 - z²)) bounds the omitted terms for 0 ≤ z ≤ 1/3.
    let fraction = Interval::point(2.0)
        .mul(z)
        .mul(series)
        .add(Interval(0.0, 1e-23));
    let log_two = std::f64::consts::LN_2;
    Interval::point(f64::from(exponent))
        .mul(Interval(log_two.next_down(), log_two.next_up()))
        .add(fraction)
}

fn probability_product(low: f64, high: f64) -> Interval {
    let at = |x| Interval::point(x).mul(Interval::point(1.0).add(Interval::point(-x)));
    let (a, b) = (at(low), at(high));
    Interval(
        a.0.min(b.0).max(0.0),
        if (low..=high).contains(&0.5) {
            0.25
        } else {
            a.1.max(b.1)
        },
    )
}

#[derive(Clone, Copy)]
struct Interval(f64, f64);

impl Interval {
    const fn point(x: f64) -> Self {
        Self(x, x)
    }

    fn add(self, other: Self) -> Self {
        Self((self.0 + other.0).next_down(), (self.1 + other.1).next_up())
    }

    fn reciprocal(self) -> Self {
        Self(self.1.recip().next_down(), self.0.recip().next_up())
    }

    fn mul(self, other: Self) -> Self {
        let products = [
            self.0 * other.0,
            self.0 * other.1,
            self.1 * other.0,
            self.1 * other.1,
        ];
        if products.iter().any(|value| value.is_nan()) {
            return Self(f64::NEG_INFINITY, f64::INFINITY);
        }
        Self(
            products
                .into_iter()
                .fold(f64::INFINITY, f64::min)
                .next_down(),
            products
                .into_iter()
                .fold(f64::NEG_INFINITY, f64::max)
                .next_up(),
        )
    }
}
