//! Multi-path variational initialization (Zhang et al., 2022).

use std::{collections::VecDeque, f64::consts::TAU, thread};

use nuts_rs::rand::{Rng, RngExt, SeedableRng, rngs::StdRng};

use crate::readout::{ParetoTail, psis};

use super::{InferenceError, LogDensity, axpy, count, dot, finite, normal, systematic};

const PATHS: usize = 4;
const HISTORY: usize = 6;
const ELBO_DRAWS: usize = 5;
const MAX_ITERATIONS: usize = 1000;
const RELATIVE_TOLERANCE: f64 = 1e-13;

pub(super) struct Starts {
    pub positions: Vec<Box<[f64]>>,
    pub tail: ParetoTail,
}

pub(super) fn starts<D: LogDensity>(
    make: &(impl Fn() -> D + Sync),
    fallback: &[Box<[f64]>],
    dimension: usize,
    chains: usize,
    rng: &mut impl Rng,
) -> Result<Starts, InferenceError> {
    let candidates_per_path = 64.max(chains);
    let mut paths = thread::scope(|scope| {
        let paths: Vec<_> = (0..PATHS)
            .map(|index| {
                let seed = rng.random();
                scope.spawn(move || {
                    let mut rng = StdRng::seed_from_u64(seed);
                    let mut target = make();
                    let first = initial(&mut target, dimension, fallback, index, &mut rng)?;
                    let fit = fit(&mut target, first, &mut rng)?;
                    Some(
                        (0..candidates_per_path)
                            .filter_map(|_| {
                                let (draw, log_q) = fit.draw(&mut rng)?;
                                let log_p = target.evaluate(&draw, None);
                                let log_weight = log_p - log_q;
                                log_weight.is_finite().then_some((draw, log_weight))
                            })
                            .collect::<Vec<_>>(),
                    )
                })
            })
            .collect();
        paths
            .into_iter()
            .map(|path| path.join().map_err(|_| InferenceError::WorkerPanicked))
            .collect::<Result<Vec<_>, _>>()
    })?
    .into_iter()
    .flatten()
    .flatten()
    .collect::<Vec<_>>();

    // The proposal label augments both the target and proposal. The density
    // in each importance ratio is that of the path that generated the draw.
    let mut target = make();
    let mut gradient = vec![0.0; dimension];
    let mut starts = Vec::with_capacity(chains);
    loop {
        let log_weights = paths.iter().map(|(_, weight)| *weight).collect::<Vec<_>>();
        let weights = psis(&log_weights, 1.0).map_err(|_| InferenceError::NoInitialPoints)?;
        for index in systematic(weights.weights(), chains - starts.len(), rng) {
            let (draw, weight) = &mut paths[index];
            if weight.is_finite() {
                if target.evaluate(draw, Some(&mut gradient)).is_finite() && finite(&gradient) {
                    starts.push(draw.clone());
                } else {
                    *weight = f64::NEG_INFINITY;
                }
            }
        }
        if starts.len() == chains {
            return Ok(Starts {
                positions: starts,
                tail: weights.tail(),
            });
        }
    }
}

struct Point {
    x: Box<[f64]>,
    g: Box<[f64]>,
    lp: f64,
}

impl Point {
    fn at(target: &mut impl LogDensity, x: Box<[f64]>) -> Option<Self> {
        let mut g = vec![0.0; x.len()].into_boxed_slice();
        let lp = target.evaluate(&x, Some(&mut g));
        (lp.is_finite() && finite(&g)).then_some(Self { x, g, lp })
    }
}

fn initial(
    target: &mut impl LogDensity,
    dimension: usize,
    fallback: &[Box<[f64]>],
    index: usize,
    rng: &mut impl Rng,
) -> Option<Point> {
    (0..16)
        .find_map(|_| {
            Point::at(
                target,
                (0..dimension)
                    .map(|_| rng.random_range(-2.0..2.0))
                    .collect(),
            )
        })
        .or_else(|| {
            fallback
                .iter()
                .cycle()
                .skip(index)
                .take(fallback.len())
                .find_map(|x| Point::at(target, x.clone()))
        })
}

struct Secant {
    s: Box<[f64]>,
    z: Box<[f64]>,
    curvature: f64,
}

impl Secant {
    fn between(a: &Point, b: &Point) -> Self {
        let s: Box<_> = b.x.iter().zip(&a.x).map(|(x, old)| x - old).collect();
        let z: Box<_> = a.g.iter().zip(&b.g).map(|(old, g)| old - g).collect();
        let curvature = dot(&s, &z);
        Self { s, z, curvature }
    }
}

fn inverse_product(
    history: &VecDeque<Secant>,
    diagonal: impl Fn(usize) -> f64,
    rhs: &[f64],
) -> Box<[f64]> {
    let mut acc = Box::from(rhs);
    let mut scales = [0.0; HISTORY];
    for (pair, scale) in history.iter().zip(&mut scales).rev() {
        *scale = dot(&acc, &pair.s) / pair.curvature;
        axpy(&mut acc, -*scale, &pair.z);
    }
    for (i, x) in acc.iter_mut().enumerate() {
        *x *= diagonal(i);
    }
    for (pair, alpha) in history.iter().zip(scales) {
        let beta = dot(&acc, &pair.z) / pair.curvature;
        axpy(&mut acc, alpha - beta, &pair.s);
    }
    acc
}

fn fit(target: &mut impl LogDensity, mut point: Point, rng: &mut impl Rng) -> Option<Gaussian> {
    let mut optimization = VecDeque::with_capacity(HISTORY);
    let mut recovery = VecDeque::with_capacity(HISTORY);
    let mut diagonal = vec![1.0; point.x.len()];
    let mut scale = 1.0;
    let mut best = None;
    let mut converged = false;
    for step in 0..=MAX_ITERATIONS {
        if let Some(model) = Gaussian::approximate(&point, &diagonal, &recovery) {
            let elbo = (0..ELBO_DRAWS).try_fold(0.0, |sum, _| {
                let (position, log_q) = model.draw(rng)?;
                let log_p = target.evaluate(&position, None);
                log_p.is_finite().then_some(sum + log_p - log_q)
            });
            if let Some(elbo) =
                elbo.filter(|e| e.is_finite() && best.as_ref().is_none_or(|(score, _)| e > score))
            {
                best = Some((elbo, model));
            }
        }
        if converged || step == MAX_ITERATIONS {
            break;
        }
        let direction = inverse_product(&optimization, |_| scale, &point.g);
        let Some(next) = line_search(target, &point, &direction) else {
            break;
        };
        let relative_gain = (next.lp - point.lp) / point.lp.abs().max(1.0);
        let secant = Secant::between(&point, &next);
        point = next;
        let norm_sq = dot(&secant.z, &secant.z);
        if secant.curvature.is_finite() && norm_sq.is_finite() {
            if secant.curvature > 1e-12 * norm_sq && update_diagonal(&mut diagonal, &secant) {
                remember(
                    &mut recovery,
                    Secant {
                        s: secant.s.clone(),
                        z: secant.z.clone(),
                        curvature: secant.curvature,
                    },
                );
            }
            if norm_sq > 0.0 && secant.curvature > f64::EPSILON * norm_sq.sqrt() {
                scale = secant.curvature / norm_sq;
                remember(&mut optimization, secant);
            }
        }
        converged = relative_gain <= RELATIVE_TOLERANCE;
    }
    best.map(|(_, model)| model)
}

fn remember(history: &mut VecDeque<Secant>, secant: Secant) {
    if history.len() == HISTORY {
        history.pop_front();
    }
    history.push_back(secant);
}

fn update_diagonal(diagonal: &mut Vec<f64>, secant: &Secant) -> bool {
    let Secant { s, z, curvature: b } = secant;
    let a: f64 = z.iter().zip(diagonal.iter()).map(|(z, d)| z * z * d).sum();
    let c: f64 = s.iter().zip(diagonal.iter()).map(|(s, d)| s * s / d).sum();
    let next = diagonal
        .iter()
        .zip(s.iter().zip(z.iter()))
        .map(|(&d, (&s, &z))| (a / (b * d) + z * z / b - a * (s / d).powi(2) / (b * c)).recip())
        .collect::<Vec<_>>();
    if next.iter().all(|d| d.is_finite() && *d > 0.0) {
        *diagonal = next;
        true
    } else {
        false
    }
}

fn line_search(target: &mut impl LogDensity, point: &Point, direction: &[f64]) -> Option<Point> {
    let ascent = dot(direction, &point.g);
    if !ascent.is_finite() || ascent <= 0.0 {
        return None;
    }
    let (mut lower, mut upper, mut step) = (0.0, f64::INFINITY, 1.0);
    for _ in 0..50 {
        let mut x = point.x.clone();
        axpy(&mut x, step, direction);
        if let Some(next) = Point::at(target, x)
            && next.lp >= point.lp + 1e-4 * step * ascent
            && next.lp > point.lp
        {
            if dot(direction, &next.g) <= 0.9 * ascent {
                return Some(next);
            }
            lower = step;
        } else {
            upper = step;
        }
        step = if upper.is_finite() {
            lower.midpoint(upper)
        } else {
            step * 2.0
        };
    }
    None
}

struct Update {
    s: Box<[f64]>,
    z: Box<[f64]>,
    curvature: f64,
    bs: Box<[f64]>,
    sbs: f64,
}

struct Gaussian {
    mean: Box<[f64]>,
    diagonal: Box<[f64]>,
    updates: Vec<Update>,
    log_determinant: f64,
}

impl Gaussian {
    fn approximate(point: &Point, diagonal: &[f64], history: &VecDeque<Secant>) -> Option<Self> {
        let mut log_determinant: f64 = diagonal.iter().map(|d| d.ln()).sum();
        let mut updates: Vec<Update> = Vec::new();
        for Secant { s, z, curvature } in history {
            let mut bs: Box<_> = s.iter().zip(diagonal).map(|(s, d)| s / d).collect();
            for update in &updates {
                axpy(&mut bs, -dot(&update.bs, s) / update.sbs, &update.bs);
                axpy(&mut bs, dot(&update.z, s) / update.curvature, &update.z);
            }
            let sbs = dot(s, &bs);
            if !sbs.is_finite() || sbs <= 0.0 {
                return None;
            }
            log_determinant += sbs.ln() - curvature.ln();
            updates.push(Update {
                s: s.clone(),
                z: z.clone(),
                curvature: *curvature,
                bs,
                sbs,
            });
        }
        let mut mean = point.x.clone();
        axpy(
            &mut mean,
            1.0,
            &inverse_product(history, |i| diagonal[i], &point.g),
        );
        finite(&mean).then_some(Self {
            mean,
            diagonal: diagonal.into(),
            updates,
            log_determinant,
        })
    }

    fn draw(&self, rng: &mut impl Rng) -> Option<(Box<[f64]>, f64)> {
        let mut displacement: Box<_> = self
            .diagonal
            .iter()
            .map(|d| d.sqrt() * normal(rng))
            .collect();
        // Each inverse-BFGS update is an affine map with independent,
        // rank-one Gaussian noise; the direct BFGS updates give its precision.
        for update in &self.updates {
            let rho = update.curvature.recip();
            let coefficient = rho.sqrt() * normal(rng) - rho * dot(&update.z, &displacement);
            axpy(&mut displacement, coefficient, &update.s);
        }
        let mut quadratic: f64 = displacement
            .iter()
            .zip(&self.diagonal)
            .map(|(x, d)| x * x / d)
            .sum();
        for update in &self.updates {
            quadratic += dot(&update.z, &displacement).powi(2) / update.curvature
                - dot(&update.bs, &displacement).powi(2) / update.sbs;
        }
        if !quadratic.is_finite() || quadratic < 0.0 {
            return None;
        }
        let log_q = -0.5 * (count(self.mean.len()) * TAU.ln() + self.log_determinant + quadratic);
        axpy(&mut displacement, 1.0, &self.mean);
        (finite(&displacement) && log_q.is_finite()).then_some((displacement, log_q))
    }
}
