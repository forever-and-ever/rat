//! The scope: the selected node's beliefs on a second tube beneath the
//! diagram. One numeric value is a strip of nested quantile bands on one
//! axis; a value over a plate is a fan of bands over the plate's index; a
//! Bool or a Level is a bar per outcome. The Gambit's beliefs stand beside
//! the posterior's in a second phosphor.

use brass_poolrooms::chrome::{Pen, Phosphor, Screen, Sweep, Tube, TypeRole, Weight};
use egui::{Align2, Pos2, Rect, Sense, Ui, Vec2, pos2, vec2};

use super::board::{Vertex, View};
use crate::{
    inference::{Answer, AnswerValue, Belief},
    presentation::figure,
};

/// The scope's height in points.
pub(super) const HEIGHT: f32 = 176.0;
const POSTERIOR: Phosphor = Phosphor::Jade;
const GAMBIT: Phosphor = Phosphor::Azure;

/// Points of an ellipse, enough that no chord is longer than three points.
pub(super) fn ellipse(centre: Pos2, radii: Vec2) -> Vec<Pos2> {
    let reach = radii.x.max(radii.y).max(1.0);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a vertex count is a small positive whole number"
    )]
    let count = (std::f32::consts::TAU * reach / 3.0)
        .ceil()
        .clamp(16.0, 256.0) as usize;
    (0..count)
        .map(|index| {
            #[expect(clippy::cast_precision_loss, reason = "a vertex index is small")]
            let turn = std::f32::consts::TAU * index as f32 / count as f32;
            let (sin, cos) = turn.sin_cos();
            centre + vec2(radii.x * cos, radii.y * sin)
        })
        .collect()
}

/// The outcome a probability query asks about: the level after `==`, or
/// `true` for a Bool.
pub(super) fn level(query: &str) -> &str {
    query
        .rsplit_once("== ")
        .map_or("true", |(_, level)| level.trim_end_matches(')'))
}

/// The plate index a query reads, from its last bracket.
fn index(query: &str) -> &str {
    query
        .rsplit_once(['[', ','])
        .map_or(query, |(_, rest)| rest.trim().trim_end_matches(']'))
}

/// The least of 1, 2 or 5 times a power of ten that divides `span` into at
/// most `most` parts.
fn stride(span: f64, most: f64) -> f64 {
    let rough = span / most;
    let decade = 10.0_f64.powf(rough.log10().floor());
    [1.0, 2.0, 5.0, 10.0]
        .into_iter()
        .map(|step| step * decade)
        .find(|step| *step >= rough)
        .unwrap_or(10.0 * decade)
}

struct Summary {
    p: [f64; 5],
}

fn summaries(answers: &[&Answer]) -> Vec<Summary> {
    answers
        .iter()
        .filter_map(|answer| match answer.value {
            AnswerValue::Summary {
                p5,
                p25,
                p50,
                p75,
                p95,
                ..
            } => Some(Summary {
                p: [p5, p25, p50, p75, p95],
            }),
            _ => None,
        })
        .collect()
}

/// One axis of values mapped onto a run of points.
#[derive(Clone, Copy)]
struct Axis {
    low: f64,
    high: f64,
    from: f32,
    to: f32,
}

impl Axis {
    fn spanning(values: impl Iterator<Item = f64>, from: f32, to: f32) -> Option<Self> {
        let (low, high) = values
            .filter(|value| value.is_finite())
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), value| {
                (low.min(value), high.max(value))
            });
        if !low.is_finite() {
            return None;
        }
        let pad = if high > low {
            0.06 * (high - low)
        } else {
            low.abs().max(1.0) * 0.1
        };
        Some(Self {
            low: low - pad,
            high: high + pad,
            from,
            to,
        })
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "screen coordinates are single precision"
    )]
    fn at(self, value: f64) -> f32 {
        let share = ((value - self.low) / (self.high - self.low)).clamp(0.0, 1.0);
        self.from + (self.to - self.from) * share as f32
    }

    fn value(self, at: f32) -> f64 {
        self.low + (self.high - self.low) * f64::from((at - self.from) / (self.to - self.from))
    }

    fn ticks(self) -> impl Iterator<Item = f64> {
        let step = stride(self.high - self.low, 5.0);
        let first = (self.low / step).ceil();
        let last = (self.high / step).floor();
        #[expect(
            clippy::cast_possible_truncation,
            reason = "an axis has a handful of ticks"
        )]
        let count = (last - first).max(-1.0) as i64 + 1;
        (0..count).map(move |tick| {
            #[expect(clippy::cast_precision_loss, reason = "a tick count is small")]
            let tick = tick as f64;
            (first + tick) * step
        })
    }
}

pub(super) fn show(ui: &mut Ui, view: &View<'_>) {
    let width = ui.available_width();
    let (rect, response) = ui.allocate_exact_size(vec2(width, HEIGHT), Sense::hover());
    let pointer = response.hover_pos();
    Tube::new(view.picture.rotate_left(17)).show(ui, rect, |screen| {
        status(screen, view);
        let Some(node) = view.selected() else {
            screen.write(
                rect.center(),
                Align2::CENTER_CENTER,
                "Select a node to read its beliefs",
                TypeRole::Annotation,
                Pen::new(Phosphor::Legend, Weight::Plain),
            );
            return;
        };
        title(screen, node);
        let plot = Rect::from_min_max(rect.min + vec2(74.0, 34.0), rect.max - vec2(28.0, 26.0));
        let rows: Vec<(Phosphor, &str, Vec<&Answer>)> = [
            (POSTERIOR, "posterior", view.belief),
            (GAMBIT, "what-if", view.gambit),
        ]
        .into_iter()
        .filter_map(|(phosphor, name, belief)| {
            let belief: &Belief = belief?;
            Some((phosphor, name, View::answers(belief, node)))
        })
        .filter(|(_, _, answers)| !answers.is_empty())
        .collect();
        let Some((_, _, first)) = rows.first() else {
            screen.write(
                plot.center(),
                Align2::CENTER_CENTER,
                "Estimating",
                TypeRole::Annotation,
                Pen::new(Phosphor::Legend, Weight::Plain),
            );
            return;
        };
        match &first[0].value {
            AnswerValue::Summary { .. } if first.len() > 1 => fan(screen, plot, &rows, pointer),
            AnswerValue::Summary { .. } => strip(screen, plot, &rows, pointer),
            AnswerValue::Scalar { .. } => bars(screen, plot, &rows),
            AnswerValue::Quantiles { .. } => {}
            AnswerValue::NoEstimate { reason } => screen.write(
                plot.center(),
                Align2::CENTER_CENTER,
                *reason,
                TypeRole::Annotation,
                Pen::new(Phosphor::Rose, Weight::Plain),
            ),
        }
    });
}

fn status(screen: &mut Screen<'_>, view: &View<'_>) {
    let face = screen.rect();
    let mut at = face.right_top() + vec2(-12.0, 8.0);
    for (name, belief) in [("posterior", view.belief), ("what-if", view.gambit)] {
        let Some(belief) = belief else { continue };
        let (text, phosphor) = if belief.suspect.is_empty() {
            (
                format!("{name} · {:?}", belief.route).to_lowercase(),
                Phosphor::Legend,
            )
        } else {
            (
                format!("{name} suspect · {}", belief.suspect.join("; ")),
                Phosphor::Rose,
            )
        };
        let galley = screen.letter(
            text,
            TypeRole::Annotation,
            Pen::new(phosphor, Weight::Plain),
        );
        let size = galley.size();
        screen.place(at - vec2(size.x, 0.0), galley);
        at.y += size.y + 2.0;
    }
}

fn title(screen: &mut Screen<'_>, node: &Vertex) {
    let corner = screen.rect().left_top() + vec2(12.0, 8.0);
    let name = screen.letter(
        node.name(),
        TypeRole::Label,
        Pen::new(Phosphor::Amber, Weight::Plain),
    );
    let width = name.size().x;
    screen.place(corner, name);
    if let Some(gloss) = &node.source.annotations.gloss {
        screen.write(
            corner + vec2(width + 10.0, 2.0),
            Align2::LEFT_TOP,
            &gloss.value,
            TypeRole::Annotation,
            Pen::new(Phosphor::Legend, Weight::Plain),
        );
    }
}

fn unit(rows: &[(Phosphor, &str, Vec<&Answer>)]) -> Option<String> {
    rows.first()?.2.first()?.unit.clone()
}

/// Rulings at the axis's ticks across `plot`, figures under them, and the
/// unit at the right end.
fn horizontal(screen: &mut Screen<'_>, plot: Rect, axis: Axis, unit: Option<String>) {
    let legend = Pen::new(Phosphor::Legend, Weight::Plain);
    for tick in axis.ticks() {
        let x = axis.at(tick);
        screen.ruling(pos2(x, plot.top()), pos2(x, plot.bottom()));
        screen.write(
            pos2(x, plot.bottom() + 5.0),
            Align2::CENTER_TOP,
            figure(tick),
            TypeRole::Annotation,
            legend,
        );
    }
    if let Some(unit) = unit {
        screen.write(
            plot.right_bottom() + vec2(4.0, 5.0),
            Align2::LEFT_TOP,
            unit,
            TypeRole::Annotation,
            legend,
        );
    }
    screen.border(plot);
}

/// One value: per row, its 5–95 % band, 25–75 % band and median on one axis.
fn strip(
    screen: &mut Screen<'_>,
    plot: Rect,
    rows: &[(Phosphor, &str, Vec<&Answer>)],
    pointer: Option<Pos2>,
) {
    let values: Vec<(Phosphor, &str, Summary)> = rows
        .iter()
        .filter_map(|(phosphor, name, answers)| {
            summaries(answers)
                .into_iter()
                .next()
                .map(|summary| (*phosphor, *name, summary))
        })
        .collect();
    let Some(axis) = Axis::spanning(
        values.iter().flat_map(|(_, _, s)| [s.p[0], s.p[4]]),
        plot.left(),
        plot.right(),
    ) else {
        return;
    };
    horizontal(screen, plot, axis, unit(rows));
    #[expect(clippy::cast_precision_loss, reason = "a strip has one or two rows")]
    let pitch = plot.height() / values.len().max(1) as f32;
    for (row, (phosphor, name, summary)) in values.iter().enumerate() {
        #[expect(clippy::cast_precision_loss, reason = "a strip has one or two rows")]
        let middle = plot.top() + pitch * (row as f32 + 0.5);
        let band = |low: f64, high: f64, half: f32| {
            let [left, right] = [axis.at(low), axis.at(high)];
            vec![
                pos2(left, middle - half),
                pos2(right, middle - half),
                pos2(right, middle + half),
                pos2(left, middle + half),
            ]
        };
        let p = summary.p;
        screen.flood(band(p[0], p[4], 12.0), *phosphor, 0.08);
        screen.flood(band(p[1], p[3], 12.0), *phosphor, 0.16);
        let faint = Pen::new(*phosphor, Weight::Faint);
        for edge in [p[0], p[4]] {
            let x = axis.at(edge);
            screen.dashed(
                &[pos2(x, middle - 12.0), pos2(x, middle + 12.0)],
                faint,
                3.0,
                3.0,
            );
        }
        let x = axis.at(p[2]);
        screen.line(
            &[pos2(x, middle - 14.0), pos2(x, middle + 14.0)],
            Pen::new(*phosphor, Weight::Bright),
        );
        screen.write(
            pos2(plot.left() - 8.0, middle),
            Align2::RIGHT_CENTER,
            *name,
            TypeRole::Annotation,
            Pen::new(*phosphor, Weight::Plain),
        );
        screen.write(
            pos2(x + 6.0, middle - 14.0),
            Align2::LEFT_BOTTOM,
            figure(p[2]),
            TypeRole::Annotation,
            Pen::new(Phosphor::Pale, Weight::Plain),
        );
    }
    if let Some(pointer) = pointer.filter(|pointer| plot.contains(*pointer)) {
        screen.hairline(pointer.x, plot);
        let reading = screen.letter(
            figure(axis.value(pointer.x)),
            TypeRole::Label,
            Pen::new(Phosphor::Pale, Weight::Plain),
        );
        let corner = screen.card(pointer.x, pointer.y, plot, reading.size());
        screen.place(corner, reading);
    }
}

/// A value over a plate: per row, a trace of its bands over the index.
fn fan(
    screen: &mut Screen<'_>,
    plot: Rect,
    rows: &[(Phosphor, &str, Vec<&Answer>)],
    pointer: Option<Pos2>,
) {
    let columns: Vec<(Phosphor, Vec<Summary>)> = rows
        .iter()
        .map(|(phosphor, _, answers)| (*phosphor, summaries(answers)))
        .collect();
    let Some(axis) = Axis::spanning(
        columns
            .iter()
            .flat_map(|(_, column)| column.iter().flat_map(|s| [s.p[0], s.p[4]])),
        plot.bottom(),
        plot.top(),
    ) else {
        return;
    };
    let legend = Pen::new(Phosphor::Legend, Weight::Plain);
    for tick in axis.ticks() {
        let y = axis.at(tick);
        screen.ruling(pos2(plot.left(), y), pos2(plot.right(), y));
        screen.write(
            pos2(plot.left() - 8.0, y),
            Align2::RIGHT_CENTER,
            figure(tick),
            TypeRole::Annotation,
            legend,
        );
    }
    if let Some(unit) = unit(rows) {
        screen.write(
            plot.left_top() + vec2(-8.0, -6.0),
            Align2::RIGHT_BOTTOM,
            unit,
            TypeRole::Annotation,
            legend,
        );
    }
    screen.border(plot);
    let answers = &rows[0].2;
    let count = answers.len();
    #[expect(clippy::cast_precision_loss, reason = "a fan has at most 64 elements")]
    let x = |column: usize| plot.left() + plot.width() * (column as f32 + 0.5) / count as f32;
    for (column, answer) in answers.iter().enumerate() {
        screen.write(
            pos2(x(column), plot.bottom() + 5.0),
            Align2::CENTER_TOP,
            index(&answer.query),
            TypeRole::Annotation,
            legend,
        );
    }
    for (phosphor, column) in &columns {
        let edge = |level: usize| -> Vec<Pos2> {
            column
                .iter()
                .enumerate()
                .map(|(at, s)| pos2(x(at), axis.at(s.p[level])))
                .collect()
        };
        let [outer_low, inner_low, median, inner_high, outer_high] = [0, 1, 2, 3, 4].map(edge);
        screen.sweep(&Sweep {
            phosphor: *phosphor,
            intensity: 1.0,
            line: &median,
            inner: Some([&inner_low, &inner_high]),
            outer: Some([&outer_low, &outer_high]),
        });
    }
    if let Some(pointer) = pointer.filter(|pointer| plot.contains(*pointer)) {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss,
            reason = "a column index is small and the share is clamped"
        )]
        let at =
            (((pointer.x - plot.left()) / plot.width()).clamp(0.0, 0.999) * count as f32) as usize;
        screen.hairline(x(at), plot);
        let mut lines = Vec::new();
        lines.push(screen.letter(
            answers[at].query.clone(),
            TypeRole::Label,
            Pen::new(Phosphor::Pale, Weight::Plain),
        ));
        for (phosphor, column) in &columns {
            if let Some(s) = column.get(at) {
                screen.bead(pos2(x(at), axis.at(s.p[2])), *phosphor);
                lines.push(screen.letter(
                    format!("{} · {}–{}", figure(s.p[2]), figure(s.p[0]), figure(s.p[4])),
                    TypeRole::Label,
                    Pen::new(*phosphor, Weight::Plain),
                ));
            }
        }
        let pitch = lines.iter().map(|line| line.size().y).fold(0.0, f32::max) + 3.0;
        let width = lines.iter().map(|line| line.size().x).fold(0.0, f32::max);
        #[expect(clippy::cast_precision_loss, reason = "a card has a few lines")]
        let mut corner = screen.card(
            x(at),
            pointer.y,
            plot,
            vec2(width, pitch * lines.len() as f32),
        );
        for line in lines {
            screen.place(corner, line);
            corner.y += pitch;
        }
    }
}

/// A Bool or a Level: per outcome, a bar as long as its probability.
fn bars(screen: &mut Screen<'_>, plot: Rect, rows: &[(Phosphor, &str, Vec<&Answer>)]) {
    let outcomes = rows[0].2.len();
    #[expect(clippy::cast_precision_loss, reason = "a node has a few levels")]
    let pitch = (plot.height() / outcomes.max(1) as f32).min(34.0);
    #[expect(clippy::cast_precision_loss, reason = "one or two rows")]
    let thickness = (pitch - 8.0).max(4.0) / rows.len() as f32;
    for outcome in 0..outcomes {
        #[expect(clippy::cast_precision_loss, reason = "a node has a few levels")]
        let top = plot.top() + pitch * outcome as f32;
        screen.write(
            pos2(plot.left() - 8.0, top + pitch / 2.0 - 3.0),
            Align2::RIGHT_CENTER,
            level(&rows[0].2[outcome].query),
            TypeRole::Annotation,
            Pen::new(Phosphor::Legend, Weight::Plain),
        );
        for (row, (phosphor, _, answers)) in rows.iter().enumerate() {
            let Some(AnswerValue::Scalar { value, .. }) =
                answers.get(outcome).map(|answer| &answer.value)
            else {
                continue;
            };
            #[expect(clippy::cast_precision_loss, reason = "one or two rows")]
            let y = top + thickness * row as f32;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "a share of the plot's width"
            )]
            let right = plot.left() + plot.width() * 0.85 * value.clamp(0.0, 1.0) as f32;
            screen.flood(
                vec![
                    pos2(plot.left(), y),
                    pos2(right, y),
                    pos2(right, y + thickness - 2.0),
                    pos2(plot.left(), y + thickness - 2.0),
                ],
                *phosphor,
                0.42,
            );
            screen.write(
                pos2(right + 6.0, y + (thickness - 2.0) / 2.0),
                Align2::LEFT_CENTER,
                format!("{:.0}%", 100.0 * value),
                TypeRole::Annotation,
                Pen::new(*phosphor, Weight::Plain),
            );
        }
    }
}
