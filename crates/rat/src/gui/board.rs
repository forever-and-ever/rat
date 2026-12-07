use std::collections::{BTreeMap, BTreeSet};

use brass_poolrooms::chrome::{Pen, Phosphor, Screen, Tube, TypeRole, Weight};
use egui::{Align2, Pos2, Rect, Sense, Ui, Vec2, pos2, vec2};
use eternalist_apps::witness::anchor;
use rat_engine::{
    check::{Graph, NodeKind, PlateDomain, Type},
    syntax::{Basis, Item, Model, Node},
};

use super::scope;
use crate::{
    inference::{Answer, AnswerValue, Belief},
    layout::{self, Cluster, Edge, Layout, Point},
    mailbox::Flare,
    presentation::figure,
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

/// The most elements of a node's last plate the scope reads.
const FAN_MOST: usize = 64;
/// Approximate advances of the tube's lettering, in points per character,
/// at the Label and Annotation roles.
const LABEL_ADVANCE: f32 = 7.4;
const ANNOTATION_ADVANCE: f32 = 6.3;
/// The characters a node's figure is given room for.
const FIGURE_ROOM: usize = 9;
/// The characters of gloss written on one line beneath a node.
const GLOSS_ROOM: usize = 26;
const GLOSS_PITCH: f32 = 13.0;
const OVAL_HEIGHT: f32 = 44.0;
/// Below this zoom the tube writes no lettering on the diagram.
const LEGIBLE_ZOOM: f32 = 0.7;

impl Vertex {
    pub fn name(&self) -> &str {
        &self.source.name.value
    }

    fn gloss(&self) -> Vec<String> {
        self.source
            .annotations
            .gloss
            .as_ref()
            .map_or_else(Vec::new, |gloss| wrap(&gloss.value, GLOSS_ROOM))
    }

    /// The width of the node's oval, which holds its name and its figure.
    #[expect(clippy::cast_precision_loss, reason = "a name is short")]
    fn oval_width(&self) -> f32 {
        let characters = self.name().chars().count().max(FIGURE_ROOM) as f32;
        characters.mul_add(LABEL_ADVANCE * 1.3, 24.0).max(96.0)
    }

    /// The node's whole footprint: its oval with its gloss written beneath.
    #[expect(clippy::cast_precision_loss, reason = "a gloss has a few short lines")]
    fn footprint(&self) -> Vec2 {
        let gloss = self.gloss();
        let widest = gloss
            .iter()
            .map(|line| line.chars().count())
            .max()
            .unwrap_or(0) as f32;
        vec2(
            self.oval_width().max(widest * ANNOTATION_ADVANCE) + 8.0,
            (gloss.len() as f32).mul_add(GLOSS_PITCH, OVAL_HEIGHT + 6.0),
        )
    }
}

/// `text` broken at spaces into lines of at most `room` characters; a word
/// longer than `room` stands on a line of its own.
fn wrap(text: &str, room: usize) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    for word in text.split_whitespace() {
        match lines.last_mut() {
            Some(line) if line.chars().count() + 1 + word.chars().count() <= room => {
                line.push(' ');
                line.push_str(word);
            }
            _ => lines.push(word.to_owned()),
        }
    }
    lines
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
                coordinate.push(plate);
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
            let at = |last: Option<i64>| -> String {
                let Some((final_plate, outer)) = coordinate.split_last() else {
                    return node.name.clone();
                };
                let indices: Vec<String> = outer
                    .iter()
                    .filter_map(|plate| plate.index(0))
                    .chain(last.or_else(|| final_plate.index(0)))
                    .map(|index| index.to_string())
                    .collect();
                format!("{}[{}]", node.name, indices.join(", "))
            };
            let query = at(None);
            let queries = match &node.value_type {
                Type::Real | Type::Count => coordinate.last().map_or_else(
                    || vec![query.clone()],
                    |plate| {
                        (0..plate.extent.min(FAN_MOST))
                            .filter_map(|offset| plate.index(offset))
                            .map(|index| at(Some(index)))
                            .collect()
                    },
                ),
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
                width: node.footprint().x,
                height: node.footprint().y,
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

    /// The centre of everything the diagram draws, in layout coordinates.
    fn centre(&self) -> Point {
        let rects = self
            .nodes
            .iter()
            .filter_map(|node| self.layout.node(node.name()))
            .chain(self.plates.keys().filter_map(|id| self.layout.cluster(id)));
        let [low_x, low_y, high_x, high_y] = rects.fold(
            [
                f64::INFINITY,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
            ],
            |[low_x, low_y, high_x, high_y], rect| {
                [
                    low_x.min(rect.min.x),
                    low_y.min(rect.min.y),
                    high_x.max(rect.max.x),
                    high_y.max(rect.max.y),
                ]
            },
        );
        if low_x.is_finite() {
            Point {
                x: f64::midpoint(low_x, high_x),
                y: f64::midpoint(low_y, high_y),
            }
        } else {
            Point { x: 0.0, y: 0.0 }
        }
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
    /// The beam's overdrive on fresh nodes, from `afterglow`.
    pub glow: f32,
    /// Changes exactly when the numbers drawn change; seeds the tube's grain.
    pub picture: u64,
}

impl View<'_> {
    /// The node's answers in the order of its queries.
    pub(super) fn answers<'a>(belief: &'a Belief, node: &'a Vertex) -> Vec<&'a Answer> {
        node.queries
            .iter()
            .filter_map(|query| belief.answers.iter().find(|answer| &answer.query == query))
            .collect()
    }

    pub(super) fn selected(&self) -> Option<&Vertex> {
        self.selection
            .first()
            .and_then(|name| self.diagram.node(name))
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
    /// The camera a Sight's pan and zoom set: with no pan, the diagram's
    /// centre stands at the arena's centre.
    fn from_sight(arena: Rect, sight: &SandtableSight, diagram: &Diagram) -> Self {
        let zoom = point(sight.zoom.clamp(0.2, 4.0), 0.0).x;
        let centre = diagram.centre();
        Self {
            origin: arena.center() - zoom * point(centre.x, centre.y)
                + point(sight.pan[0], sight.pan[1]),
            zoom,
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
        vec2(room.x, (room.y - scope::HEIGHT - 8.0).max(0.0)),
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
            let camera = Camera::from_sight(arena, sight, view.diagram);
            let zoom = (sight.zoom * scale).clamp(0.2, 4.0);
            let shift = pointer - camera.origin;
            let translation = 1.0 - zoom / sight.zoom;
            sight.pan[0] += f64::from(shift.x) * translation;
            sight.pan[1] += f64::from(shift.y) * translation;
            sight.zoom = zoom;
        }
        sight.pan[0] += f64::from(wheel.x);
    }

    let camera = Camera::from_sight(arena, sight, view.diagram);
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
    ui.add_space(8.0);
    scope::show(ui, view);
    selection
}

/// What a node's oval says beneath its name.
fn caption(belief: &Belief, node: &Vertex) -> Option<String> {
    let answers = View::answers(belief, node);
    match &answers.last()?.value {
        AnswerValue::Summary { p50, .. } => Some(figure(*p50)),
        AnswerValue::Scalar { .. } => answers
            .iter()
            .filter_map(|answer| match answer.value {
                AnswerValue::Scalar { value, .. } => Some((answer, value)),
                _ => None,
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(answer, value)| {
                let level = scope::level(&answer.query);
                format!("{level} {:.0}%", 100.0 * value)
            }),
        AnswerValue::Quantiles { .. } | AnswerValue::NoEstimate { .. } => None,
    }
}

/// How bright a node's beam runs for the evidence behind its numbers: data
/// bright, a reference class less so, judgment dim. A random node without a
/// warrant is as dim as judgment.
fn evidence(node: &Vertex) -> f32 {
    match node
        .source
        .annotations
        .because
        .as_ref()
        .map(|warrant| warrant.basis)
    {
        Some(Basis::Data) => 1.0,
        Some(Basis::Reference) => 0.78,
        Some(Basis::Judgment) => 0.55,
        None if matches!(node.kind, Kind::Random | Kind::Observed) => 0.55,
        None => 0.85,
    }
}

fn paint(ui: &Ui, arena: Rect, camera: Camera, view: &View<'_>) {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a pulse phase needs no precision"
    )]
    let time = ui.input(|input| input.time) as f32;
    if view.flare.is_some() {
        ui.ctx()
            .request_repaint_after(std::time::Duration::from_millis(40));
    }
    let pulse = 1.35 + 0.65 * (time * 5.0).sin();
    let legible = camera.zoom >= LEGIBLE_ZOOM;
    Tube::new(view.picture).show(ui, arena, |screen| {
        plates(screen, camera, view, legible);
        edges(screen, camera, view, legible);
        for node in &view.diagram.nodes {
            let Some(rect) = view.diagram.layout.node(node.name()) else {
                continue;
            };
            let rect = camera.frame(rect);
            if !rect.intersects(arena) {
                continue;
            }
            let flared = view
                .flare
                .is_some_and(|flare| flare.nodes.iter().any(|name| name == node.name()));
            let selected = view.selection.iter().any(|name| name == node.name());
            let mut intensity = evidence(node);
            if view.fresh.contains(node.name()) {
                intensity *= view.glow;
            }
            if flared {
                intensity = intensity.max(1.0) * pulse;
            }
            let phosphor = if selected || flared {
                Phosphor::Amber
            } else {
                Phosphor::Jade
            };
            let weight = if node.target {
                Weight::Bright
            } else {
                Weight::Plain
            };
            let pen = Pen::new(phosphor, weight).intensity(intensity);
            let oval = Rect::from_center_size(
                pos2(
                    rect.center().x,
                    rect.top() + camera.zoom * OVAL_HEIGHT / 2.0,
                ),
                camera.zoom * vec2(node.oval_width(), OVAL_HEIGHT),
            );
            figure_node(screen, node, oval, pen, camera.zoom);
            if view.marked.contains(node.name()) {
                screen.bead(
                    oval.center() + vec2(0.36 * oval.width(), -0.36 * oval.height()),
                    Phosphor::Rose,
                );
            }
            if legible {
                letter_node(screen, view, node, oval, phosphor, intensity);
            }
        }
        if let Some(flare) = view.flare {
            screen.write(
                arena.left_bottom() + vec2(10.0, -8.0),
                Align2::LEFT_BOTTOM,
                flare.note.as_str(),
                TypeRole::Label,
                Pen::new(Phosphor::Amber, Weight::Plain),
            );
        }
    });
}

fn plates(screen: &mut Screen<'_>, camera: Camera, view: &View<'_>, legible: bool) {
    let rim = Pen::new(Phosphor::Legend, Weight::Faint).intensity(1.3);
    for (id, title) in &view.diagram.plates {
        if let Some(rect) = view.diagram.layout.cluster(id) {
            let rect = camera.frame(rect);
            screen.rounded(rect, 10.0 * camera.zoom, rim);
            if legible {
                screen.write(
                    rect.left_top() + vec2(9.0, 6.0),
                    Align2::LEFT_TOP,
                    title,
                    TypeRole::Annotation,
                    Pen::new(Phosphor::Legend, Weight::Plain),
                );
            }
        }
    }
}

fn edges(screen: &mut Screen<'_>, camera: Camera, view: &View<'_>, legible: bool) {
    let wire = Pen::new(Phosphor::Jade, Weight::Faint).intensity(1.1);
    let head = Pen::new(Phosphor::Jade, Weight::Plain).intensity(0.8);
    for edge in view.diagram.layout.edges() {
        let points: Vec<Pos2> = edge
            .points
            .iter()
            .map(|point| camera.project(*point))
            .collect();
        screen.line(&points, wire);
        if let [.., from, to] = points.as_slice() {
            screen.arrowhead(*to, *to - *from, 7.0 * camera.zoom.max(0.6), head);
        }
        if edge.from == edge.to
            && legible
            && let Some(first) = points.first()
        {
            screen.write(
                *first + vec2(-4.0, -2.0),
                Align2::RIGHT_BOTTOM,
                "t−1",
                TypeRole::Annotation,
                Pen::new(Phosphor::Legend, Weight::Plain),
            );
        }
    }
}

/// A node's figure by its kind: an oval for a random node, a flooded oval for
/// an observed one, a double oval for a computed one, a box for a constant.
fn figure_node(screen: &mut Screen<'_>, node: &Vertex, oval: Rect, pen: Pen, zoom: f32) {
    let radii = oval.size() / 2.0;
    match node.kind {
        Kind::Random => screen.ellipse(oval.center(), radii, pen),
        Kind::Observed => {
            screen.flood(
                scope::ellipse(oval.center(), radii),
                pen.phosphor,
                0.16 * pen.intensity,
            );
            screen.ellipse(oval.center(), radii, pen);
        }
        Kind::Computed => {
            screen.ellipse(oval.center(), radii, pen);
            screen.ellipse(oval.center(), radii - Vec2::splat(4.0 * zoom), pen);
        }
        Kind::Constant => screen.rounded(oval.shrink2(vec2(0.0, 4.0 * zoom)), 4.0 * zoom, pen),
    }
}

fn letter_node(
    screen: &mut Screen<'_>,
    view: &View<'_>,
    node: &Vertex,
    oval: Rect,
    phosphor: Phosphor,
    intensity: f32,
) {
    let name = Pen::new(phosphor, Weight::Plain).intensity(intensity.max(0.7));
    let figure = view.belief.and_then(|belief| caption(belief, node));
    let (name_at, align) = if figure.is_some() {
        (oval.center() + vec2(0.0, 1.0), Align2::CENTER_BOTTOM)
    } else {
        (oval.center(), Align2::CENTER_CENTER)
    };
    screen.write(name_at, align, node.name(), TypeRole::Label, name);
    if let Some(figure) = figure {
        screen.write(
            oval.center() + vec2(0.0, 2.0),
            Align2::CENTER_TOP,
            figure,
            TypeRole::Annotation,
            Pen::new(Phosphor::Pale, Weight::Plain).intensity(0.85 * intensity.max(0.7)),
        );
    }
    let gloss = Pen::new(Phosphor::Legend, Weight::Plain).intensity(intensity.max(0.6));
    for (row, line) in node.gloss().into_iter().enumerate() {
        #[expect(clippy::cast_precision_loss, reason = "a gloss has a few lines")]
        let down = (row as f32).mul_add(GLOSS_PITCH, 4.0);
        screen.write(
            pos2(oval.center().x, oval.bottom() + down),
            Align2::CENTER_TOP,
            line,
            TypeRole::Annotation,
            gloss,
        );
    }
}
