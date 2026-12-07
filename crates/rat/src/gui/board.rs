use std::collections::{BTreeMap, BTreeSet};

use brass_poolrooms::chrome::{self, TypeRole};
use egui::{Align2, Pos2, Rect, Sense, Stroke, StrokeKind, Ui, Vec2, vec2};
use eternalist_apps::witness::anchor;
use rat_engine::{
    check::{Graph, NodeKind, PlateDomain, Type},
    syntax::{Basis, Item, Model, Node},
};

use crate::{
    inference::{Answer, AnswerValue, Belief},
    layout::{self, Cluster, Edge, Layout, Point},
    mailbox::Flare,
    state::SandtableSight,
};

pub(super) struct Diagram {
    pub question: String,
    pub nodes: Vec<Vertex>,
    pub plates: BTreeMap<String, String>,
    pub layout: Layout,
}

pub(super) struct Vertex {
    pub source: Node,
    pub kind: Kind,
    pub target: bool,
    pub queries: Vec<String>,
}

#[derive(Clone, Copy)]
pub(super) enum Kind {
    Random,
    Observed,
    Computed,
    Constant,
}

impl Vertex {
    pub fn name(&self) -> &str {
        &self.source.name.value
    }
}

impl Diagram {
    pub fn arrange(
        graph: &Graph,
        source: Model,
        previous: Option<&Self>,
    ) -> Result<Self, layout::LayoutError> {
        let mut question = String::new();
        let mut statements = BTreeMap::new();
        for item in source.items {
            match item.value {
                Item::Question(text) => question = text.value,
                Item::Node(node) => {
                    statements.insert(node.name.value.clone(), *node);
                }
                _ => {}
            }
        }
        let mut paths = BTreeMap::new();
        let mut plates = BTreeMap::new();
        let mut membership = BTreeMap::new();
        let mut edges = Vec::new();
        let mut nodes = Vec::new();
        let targets: BTreeSet<_> = graph.targets.iter().map(|target| target.node.0).collect();
        for (index, node) in graph.nodes.iter().enumerate() {
            let Some(source) = statements.remove(&node.name) else {
                return Err(layout::LayoutError::UnknownNode(node.name.clone()));
            };
            // A plate repeats under each incompatible prefix; all copies retain its label.
            let mut parent: Option<String> = None;
            let mut coordinate = Vec::new();
            for id in &node.plates {
                let plate = &graph.plates[id.0];
                let path = parent.as_deref().map_or_else(
                    || plate.name.clone(),
                    |prefix| format!("{prefix}/{}", plate.name),
                );
                let bounds = match &plate.domain {
                    PlateDomain::Range { first, last } => format!("{first}…{last}"),
                    PlateDomain::Rows { .. } => format!("1…{}", plate.extent),
                };
                plates
                    .entry(path.clone())
                    .or_insert_with(|| format!("{} ∈ {bounds}", plate.name));
                paths.entry(path.clone()).or_insert(parent);
                parent = Some(path);
                if let Some(first) = plate.index(0) {
                    coordinate.push(first.to_string());
                }
            }
            membership.insert(node.name.as_str(), parent);
            for dependency in &node.dependencies {
                edges.push(Edge {
                    from: &graph.nodes[dependency.0].name,
                    to: &node.name,
                });
            }
            if node.recurrence.is_some()
                && !node
                    .dependencies
                    .iter()
                    .any(|dependency| dependency.0 == index)
            {
                edges.push(Edge {
                    from: &node.name,
                    to: &node.name,
                });
            }
            let kind = match node.kind {
                NodeKind::Random { .. } => Kind::Random,
                NodeKind::Observed { .. } => Kind::Observed,
                NodeKind::Computed(_) => Kind::Computed,
                NodeKind::Constant(_) => Kind::Constant,
            };
            let query = if coordinate.is_empty() {
                node.name.clone()
            } else {
                format!("{}[{}]", node.name, coordinate.join(", "))
            };
            let queries = match &node.value_type {
                Type::Real | Type::Count => vec![query],
                Type::Bool => vec![format!("P({query})")],
                Type::Level(levels) => levels
                    .iter()
                    .map(|level| format!("P({query} == {})", graph.levels[level.0]))
                    .collect(),
                Type::Correlation(_) => Vec::new(),
            };
            nodes.push(Vertex {
                source,
                kind,
                target: targets.contains(&index),
                queries,
            });
        }
        let clusters: Vec<_> = paths
            .iter()
            .map(|(id, parent)| Cluster {
                id,
                parent: parent.as_deref(),
            })
            .collect();
        let footprints: Vec<_> = nodes
            .iter()
            .map(|node| layout::Node {
                id: node.name(),
                width: 200.0,
                height: 74.0,
                cluster: membership[node.name()].as_deref(),
            })
            .collect();
        let layout = layout::arrange(
            &footprints,
            &edges,
            &clusters,
            previous.map(|diagram| &diagram.layout),
        )?;
        Ok(Self {
            question,
            nodes,
            plates,
            layout,
        })
    }

    pub fn node(&self, name: &str) -> Option<&Vertex> {
        self.nodes.iter().find(|node| node.name() == name)
    }
}

pub(super) struct View<'a> {
    pub diagram: &'a Diagram,
    pub selection: &'a [String],
    pub fresh: &'a BTreeSet<String>,
    pub flare: Option<&'a Flare>,
    pub marked: &'a BTreeSet<&'a str>,
    pub belief: Option<&'a Belief>,
    pub gambit: Option<&'a Belief>,
}

impl View<'_> {
    fn summaries<'a>(belief: &'a Belief, node: &'a Vertex) -> impl Iterator<Item = &'a Answer> {
        belief
            .answers
            .iter()
            .filter(|answer| node.queries.contains(&answer.query))
    }
}

#[derive(Clone, Copy)]
struct Camera {
    origin: Pos2,
    zoom: f32,
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "egui projects diagram and persisted view coordinates to points"
)]
fn point(x: f64, y: f64) -> Vec2 {
    vec2(x as f32, y as f32)
}

impl Camera {
    fn from_sight(arena: Rect, sight: &SandtableSight) -> Self {
        Self {
            origin: arena.left_top() + vec2(28.0, 22.0) + point(sight.pan[0], sight.pan[1]),
            zoom: point(sight.zoom.clamp(0.2, 4.0), 0.0).x,
        }
    }

    fn project(self, p: Point) -> Pos2 {
        self.origin + self.zoom * point(p.x, p.y)
    }

    fn frame(self, r: layout::Rect) -> Rect {
        Rect::from_min_max(self.project(r.min), self.project(r.max))
    }
}

pub(super) enum Action {
    Select(String),
    Clear,
}

pub(super) fn show(ui: &mut Ui, view: &View<'_>, sight: &mut SandtableSight) -> Option<Action> {
    let _question = ui.label(TypeRole::Title.text(&view.diagram.question));
    let room = ui.available_size_before_wrap();
    let (arena, response) = ui.allocate_exact_size(
        vec2(room.x, (room.y - 125.0).max(0.0)),
        Sense::click_and_drag(),
    );
    if response.dragged() {
        let drift = response.drag_delta();
        sight.pan[0] += f64::from(drift.x);
        sight.pan[1] += f64::from(drift.y);
    }
    if response.hovered()
        && let Some(pointer) = response.hover_pos()
    {
        let (wheel, pinch) = ui.input(|input| (input.smooth_scroll_delta(), input.zoom_delta()));
        let scale = f64::from(pinch * (wheel.y * 0.0025).exp());
        if (scale - 1.0).abs() > f64::EPSILON {
            let camera = Camera::from_sight(arena, sight);
            let zoom = (sight.zoom * scale).clamp(0.2, 4.0);
            let shift = pointer - camera.origin;
            let translation = 1.0 - zoom / sight.zoom;
            sight.pan[0] += f64::from(shift.x) * translation;
            sight.pan[1] += f64::from(shift.y) * translation;
            sight.zoom = zoom;
        }
        sight.pan[0] += f64::from(wheel.x);
    }

    let camera = Camera::from_sight(arena, sight);
    let selection = if response.clicked() {
        let hit = response.interact_pointer_pos().and_then(|pointer| {
            view.diagram.nodes.iter().rev().find(|node| {
                view.diagram
                    .layout
                    .node(node.name())
                    .is_some_and(|rect| camera.frame(rect).contains(pointer))
            })
        });
        Some(hit.map_or(Action::Clear, |node| Action::Select(node.name().to_owned())))
    } else {
        None
    };
    for node in &view.diagram.nodes {
        if let Some(rect) = view.diagram.layout.node(node.name()) {
            let hit = camera.frame(rect).intersect(arena);
            if hit.is_positive() {
                anchor(ui, rat_contract::node(node.name()), hit);
            }
        }
    }
    paint(ui, arena, camera, view);
    selection
}

fn paint(ui: &mut Ui, arena: Rect, camera: Camera, view: &View<'_>) {
    let painter = ui.painter_at(arena);
    let label = TypeRole::Label.proportional(ui.style());
    let note = TypeRole::Label.proportional(ui.style());
    let _area = painter.rect_filled(arena, 0, chrome::SURFACE);
    let dim = Stroke::new(1.0, chrome::EDGE_STRONG);
    for (id, title) in &view.diagram.plates {
        if let Some(rect) = view.diagram.layout.cluster(id) {
            let rect = camera.frame(rect);
            painter.rect_stroke(rect, 3, dim, StrokeKind::Inside);
            painter.text(
                rect.min + vec2(5.0, 3.0),
                Align2::LEFT_TOP,
                title,
                note.clone(),
                chrome::TEXT,
            );
        }
    }
    for edge in view.diagram.layout.edges() {
        for segment in edge.points.windows(2) {
            painter.line_segment(
                [camera.project(segment[0]), camera.project(segment[1])],
                dim,
            );
        }
        if let [.., from, to] = edge.points.as_slice() {
            let end = camera.project(*to);
            let direction = (end - camera.project(*from)).normalized();
            painter.line_segment([end, end - 8.0 * direction + 4.0 * direction.rot90()], dim);
            painter.line_segment([end, end - 8.0 * direction - 4.0 * direction.rot90()], dim);
            if edge.from == edge.to {
                painter.text(
                    camera.project(*from),
                    Align2::RIGHT_BOTTOM,
                    "t−1",
                    note.clone(),
                    chrome::TEXT,
                );
            }
        }
    }
    let pulse = view.flare.map_or(0.0, |_| {
        ui.ctx()
            .request_repaint_after(std::time::Duration::from_millis(70));
        #[expect(
            clippy::cast_possible_truncation,
            reason = "pulse opacity is bounded to 0…1"
        )]
        let opacity = (0.65 + 0.35 * (ui.input(|input| input.time) * 8.0).sin()) as f32;
        opacity
    });
    for node in &view.diagram.nodes {
        let Some(rect) = view
            .diagram
            .layout
            .node(node.name())
            .map(|rect| camera.frame(rect))
        else {
            continue;
        };
        if !rect.intersects(arena) {
            continue;
        }
        let annotations = &node.source.annotations;
        let base = match annotations.because.as_ref().map(|warrant| warrant.basis) {
            Some(Basis::Data) => chrome::TEXT,
            Some(Basis::Reference) => chrome::TEXT.gamma_multiply(0.8),
            _ => chrome::TEXT.gamma_multiply(0.60),
        };
        let selected = view.selection.iter().any(|name| name == node.name());
        let color = if view
            .flare
            .is_some_and(|flare| flare.nodes.iter().any(|name| name == node.name()))
        {
            chrome::HOT.gamma_multiply(pulse)
        } else if selected || view.fresh.contains(node.name()) {
            chrome::HOT
        } else {
            base
        };
        let stroke = Stroke::new(if node.target || selected { 2.0 } else { 1.0 }, color);
        let fill = if matches!(node.kind, Kind::Observed) {
            chrome::PAGE
        } else {
            chrome::SURFACE
        };
        if matches!(node.kind, Kind::Constant) {
            painter.rect(rect, 0, fill, stroke, StrokeKind::Inside);
        } else {
            painter.add(egui::epaint::EllipseShape {
                center: rect.center(),
                angle: 0.0,
                radius: rect.size() * 0.5,
                fill,
                stroke,
            });
            if matches!(node.kind, Kind::Computed) {
                painter.add(egui::epaint::EllipseShape {
                    center: rect.center(),
                    angle: 0.0,
                    radius: rect.shrink(4.0).size() * 0.5,
                    fill: egui::Color32::TRANSPARENT,
                    stroke,
                });
            }
        }
        if rect.width() > 60.0 {
            let mark = if view.marked.contains(node.name()) {
                " •"
            } else {
                ""
            };
            let text = format!("{}{mark}", node.name());
            let region = painter.with_clip_rect(arena.intersect(rect.shrink(4.0)));
            region.text(
                rect.center(),
                Align2::CENTER_BOTTOM,
                text,
                label.clone(),
                color,
            );
            if let Some(gloss) = &annotations.gloss {
                region.text(
                    rect.center(),
                    Align2::CENTER_TOP,
                    &gloss.value,
                    note.clone(),
                    color,
                );
            }
            if let Some(belief) = view.belief
                && let Some(answer) = View::summaries(belief, node).next()
                && let Some(value) = match answer.value {
                    AnswerValue::Summary { p50, .. } => Some(format!("Median {p50:.3}")),
                    AnswerValue::Scalar { value, .. } => Some(format!("{:.1}%", 100.0 * value)),
                    _ => None,
                }
            {
                region.text(
                    rect.center() + vec2(0.0, 15.0),
                    Align2::CENTER_TOP,
                    value,
                    note.clone(),
                    color,
                );
            }
        }
    }
    if let Some(flare) = view.flare {
        painter.text(
            arena.left_bottom() + vec2(6.0, -6.0),
            Align2::LEFT_BOTTOM,
            flare.note.as_str(),
            label,
            chrome::HOT,
        );
    }
    for (label, belief) in [("Posterior", view.belief), ("Gambit", view.gambit)] {
        if let Some(belief) = belief {
            let route = format!("{:?}", belief.route);
            let diagnostics = if belief.suspect.is_empty() {
                format!("{label} · {route}")
            } else {
                format!("{label} · {route} · Suspect: {}", belief.suspect.join("; "))
            };
            let _route = ui.label(chrome::muted(diagnostics));
            if let Some(node) = view
                .selection
                .first()
                .and_then(|name| view.diagram.node(name))
            {
                for answer in View::summaries(belief, node) {
                    let text = match &answer.value {
                        AnswerValue::Summary {
                            mean,
                            sd,
                            p5,
                            p25,
                            p50,
                            p75,
                            p95,
                        } => {
                            format!(
                                "Mean {mean:.4} · SD {sd:.4} · p5 {p5:.4} · p25 {p25:.4} · p50 {p50:.4} · p75 {p75:.4} · p95 {p95:.4}"
                            )
                        }
                        AnswerValue::Scalar { value, .. } => {
                            format!("{} = {:.1}%", answer.query, 100.0 * value)
                        }
                        AnswerValue::Quantiles { quantiles } => quantiles
                            .iter()
                            .map(|quantile| {
                                format!("p{} {:.4}", 100.0 * quantile.probability, quantile.value)
                            })
                            .collect::<Vec<_>>()
                            .join(" · "),
                        AnswerValue::NoEstimate { reason } => format!("{}: {reason}", answer.query),
                    };
                    let text = answer
                        .unit
                        .as_ref()
                        .map_or_else(|| text.clone(), |unit| format!("{text} {unit}"));
                    let _statistics = ui.label(TypeRole::Body.text(text));
                }
            }
        }
    }
}
