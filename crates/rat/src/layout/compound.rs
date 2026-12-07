use std::cmp::Ordering;

use super::{Arc, Graph, Layout, Span, rank};

#[derive(Clone, Copy)]
pub(super) enum Glyph {
    Node,
    Waypoint,
    Empty,
    Left(usize),
    Right(usize),
}

impl Glyph {}

struct Row {
    groups: Vec<usize>,
}

#[derive(Clone, Copy)]
enum Child {
    Glyph(usize),
    Group(usize),
}

struct Group {
    children: Vec<Child>,
    border: Option<(usize, usize)>,
}

pub(super) struct Layering {
    pub(super) ranks: Vec<Vec<usize>>,
    pub(super) rank_of: Vec<usize>,
    pub(super) spans: Vec<Span>,
    pub(super) ordinal: Vec<usize>,
    pub(super) glyphs: Vec<Glyph>,
    pub(super) paths: Vec<Vec<usize>>,
    pub(super) borders: Vec<(usize, usize)>,
    pub(super) above: Vec<Vec<usize>>,
    pub(super) below: Vec<Vec<usize>>,
}

impl Layering {
    pub(super) fn new(graph: &Graph<'_>, previous: Option<&Layout>) -> Self {
        let root = graph.root();
        let mut oriented: Vec<_> = graph
            .edges
            .iter()
            .copied()
            .filter(|arc| arc.from != arc.to)
            .collect();
        let mut rank_of = rank::assign(graph.nodes.len(), &mut oriented);
        let last = rank_of.iter().copied().max().unwrap_or(0);
        let mut glyphs = vec![Glyph::Node; graph.nodes.len()];
        let mut scopes: Vec<_> = graph.nodes.iter().map(|node| node.cluster).collect();

        let mut occupied = vec![false; root + 1];
        for &cluster in &scopes {
            occupied[cluster] = true;
        }
        for &cluster in graph.preorder.iter().rev() {
            occupied[graph.clusters[cluster].parent] = true;
            if !occupied[cluster] {
                glyphs.push(Glyph::Empty);
                rank_of.push(0);
                scopes.push(cluster);
            }
        }

        let mut oriented = oriented.into_iter();
        let mut paths = Vec::with_capacity(graph.edges.len());
        for &Arc {
            from: source,
            to: target,
        } in &graph.edges
        {
            if source == target {
                paths.push(vec![source]);
                continue;
            }
            let Some(Arc { from, to }) = oriented.next() else {
                unreachable!("ranking returns every non-loop edge");
            };
            let scope = graph.common_scope(scopes[from], scopes[to]);
            let mut path = vec![from];
            for rank in rank_of[from] + 1..rank_of[to] {
                path.push(glyphs.len());
                glyphs.push(Glyph::Waypoint);
                rank_of.push(rank);
                scopes.push(scope);
            }
            path.push(to);
            paths.push(path);
        }

        let mut spans = vec![
            Span {
                first: last,
                last: 0
            };
            root + 1
        ];
        for (&scope, &rank) in scopes.iter().zip(&rank_of) {
            extend(
                &mut spans[scope],
                Span {
                    first: rank,
                    last: rank,
                },
            );
        }
        for &cluster in graph.preorder.iter().rev() {
            let span = spans[cluster];
            extend(&mut spans[graph.clusters[cluster].parent], span);
        }
        spans[root] = Span { first: 0, last };

        let mut rows: Vec<_> = (0..=last).map(|_| Row { groups: Vec::new() }).collect();
        let mut groups: Vec<Group> = Vec::new();
        let mut offsets = vec![0; root + 1];
        let mut borders = vec![(0, 0); root];
        // Each active plate contributes two aligned border vertices per layer.
        for cluster in std::iter::once(root).chain(graph.preorder.iter().copied()) {
            let Span { first, last } = spans[cluster];
            offsets[cluster] = groups.len();
            for (rank, row) in rows.iter_mut().enumerate().take(last + 1).skip(first) {
                let id = groups.len();
                row.groups.push(id);
                let border = if cluster == root {
                    None
                } else {
                    let parent = graph.clusters[cluster].parent;
                    let group = offsets[parent] + rank - spans[parent].first;
                    groups[group].children.push(Child::Group(cluster));

                    let (left, right) = (glyphs.len(), glyphs.len() + 1);
                    glyphs.extend([Glyph::Left(cluster), Glyph::Right(cluster)]);
                    rank_of.extend([rank, rank]);
                    if rank == first {
                        borders[cluster] = (left, right);
                    }
                    Some((left, right))
                };
                groups.push(Group {
                    children: Vec::new(),
                    border,
                });
            }
        }
        for (glyph, &cluster) in scopes.iter().enumerate() {
            let group = offsets[cluster] + rank_of[glyph] - spans[cluster].first;
            groups[group].children.push(Child::Glyph(glyph));
        }

        let mut above = vec![Vec::new(); glyphs.len()];
        let mut below = vec![Vec::new(); glyphs.len()];
        for path in &paths {
            for pair in path.windows(2) {
                let (a, b) = (pair[0], pair[1]);
                above[b].push(a);
                below[a].push(b);
            }
        }
        let ranks = vec![Vec::new(); last + 1];
        let ordinal = vec![0; root];

        let mut layering = Self {
            ranks,
            rank_of,
            spans,
            ordinal,
            glyphs,
            paths,
            borders,
            above,
            below,
        };
        Crossing {
            graph,
            rows,
            groups,
            offsets,
            seed: previous,
        }
        .reduce(&mut layering);
        layering
    }
}

fn extend(dst: &mut Span, src: Span) {
    dst.first = dst.first.min(src.first);
    dst.last = dst.last.max(src.last);
}

// Count rank-pair inversions, omitting edges that share an endpoint.
fn crossing_count(layout: &Layering, positions: &[usize], counts: &mut Vec<usize>) -> usize {
    let mut crossings = 0;
    for pair in layout.ranks.windows(2) {
        counts.clear();
        counts.resize(pair[1].len() + 1, 0);
        let mut seen = 0;
        for &glyph in &pair[0] {
            for &neighbor in &layout.below[glyph] {
                let mut index = positions[neighbor] + 1;
                let mut not_crossed = 0;
                while index > 0 {
                    not_crossed += counts[index];
                    index &= index - 1;
                }
                crossings += seen - not_crossed;
            }
            for &neighbor in &layout.below[glyph] {
                let mut index = positions[neighbor] + 1;
                while index < counts.len() {
                    counts[index] += 1;
                    index += index.isolate_lowest_one();
                }
                seen += 1;
            }
        }
    }
    crossings
}

struct Crossing<'a, 'b> {
    graph: &'a Graph<'b>,
    rows: Vec<Row>,
    groups: Vec<Group>,
    offsets: Vec<usize>,
    seed: Option<&'a Layout>,
}

#[derive(Clone, Copy, Default)]
struct Barycentre {
    sum: f64,
    count: f64,
}

impl Barycentre {
    fn push(&mut self, value: f64) {
        self.sum += value;
        self.count += 1.0;
    }

    fn extend(&mut self, other: Self) {
        self.sum += other.sum;
        self.count += other.count;
    }

    fn average(self, fallback: f64) -> f64 {
        if self.count == 0.0 {
            fallback
        } else {
            self.sum / self.count
        }
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "a rank cannot hold more than 2^53 in-memory glyphs"
)]
fn position_value(index: usize) -> f64 {
    index as f64
}

#[derive(Clone, Copy)]
struct Anchor {
    slot: usize,
    x: f64,
}

impl Anchor {
    fn compare(self, other: Self) -> Ordering {
        self.slot
            .cmp(&other.slot)
            .then_with(|| self.x.total_cmp(&other.x))
    }
}

impl Crossing<'_, '_> {
    fn reduce(mut self, layout: &mut Layering) {
        let mut positions = vec![0; layout.glyphs.len()];
        let mut stack = Vec::new();
        for rank in 0..layout.ranks.len() {
            self.flatten(layout, rank, &mut positions, &mut stack);
        }

        self.plate_order(layout, &positions);
        let anchors = self.anchors(layout);
        let mut barycentres = vec![Barycentre::default(); self.groups.len()];
        let mut sorted = Vec::new();
        let mut pinned = Vec::new();
        let mut best = (usize::MAX, Vec::new());
        let mut fenwick = Vec::new();

        for pass in 0..7 {
            let ascending = pass % 2 == 1;
            let last = layout.ranks.len() - 1;
            for step in 0..=last {
                let rank = if ascending { step } else { last - step };
                for &group in self.rows[rank].groups.iter().rev() {
                    let mut combined = Barycentre::default();
                    let rank_group =
                        |cluster: usize| self.offsets[cluster] + rank - layout.spans[cluster].first;
                    sorted.clear();
                    for (index, &child) in self.groups[group].children.iter().enumerate() {
                        let (weight, anchor) = match child {
                            Child::Glyph(glyph) => {
                                let mut weight = Barycentre::default();
                                let adjacent = if ascending {
                                    &layout.above
                                } else {
                                    &layout.below
                                };
                                if pass != 0 {
                                    for &neighbor in &adjacent[glyph] {
                                        weight.push(position_value(positions[neighbor]));
                                    }
                                }
                                if weight.count == 0.0 {
                                    weight.push(position_value(positions[glyph]));
                                }
                                (weight, anchors[glyph])
                            }
                            Child::Group(cluster) => (
                                barycentres[rank_group(cluster)],
                                Some(Anchor {
                                    slot: 2 * layout.ordinal[cluster] - 1,
                                    x: 0.0,
                                }),
                            ),
                        };
                        let score = weight.average(position_value(index));
                        combined.extend(weight);
                        sorted.push((score, index, child, anchor));
                    }
                    barycentres[group] = combined;
                    sorted.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                    pinned.clear();
                    pinned.extend(sorted.iter().filter_map(|&(_, index, child, anchor)| {
                        anchor.map(|anchor| (anchor, index, child))
                    }));
                    pinned.sort_unstable_by(|a, b| a.0.compare(b.0).then(a.1.cmp(&b.1)));
                    let mut anchored = pinned.iter().map(|(_, _, child)| *child);
                    for (slot, &(_, _, child, anchor)) in
                        self.groups[group].children.iter_mut().zip(&sorted)
                    {
                        *slot = if anchor.is_some() {
                            anchored.next().unwrap_or(child)
                        } else {
                            child
                        };
                    }
                }
                self.flatten(layout, rank, &mut positions, &mut stack);
            }
            let cost = crossing_count(layout, &positions, &mut fenwick);
            if cost < best.0 {
                best = (cost, layout.ranks.clone());
                if cost == 0 {
                    break;
                }
            }
        }
        layout.ranks = best.1;
    }

    fn plate_order(&self, layout: &mut Layering, positions: &[usize]) {
        let mut weights = vec![Barycentre::default(); self.graph.root() + 1];
        for &glyph in layout.ranks.iter().flatten() {
            let ScopeGlyph { scope, neighbors } = self.scope_glyph(layout, glyph);
            if let Some(scope) = scope {
                let mut score = Barycentre::default();
                for neighbor in neighbors {
                    score.push(position_value(positions[*neighbor]));
                }
                weights[scope].push(score.average(position_value(positions[glyph])));
            }
        }
        for &cluster in self.graph.preorder.iter().rev() {
            let weight = weights[cluster];
            weights[self.graph.clusters[cluster].parent].extend(weight);
        }

        let mut desired = Vec::new();
        let mut anchors = Vec::new();
        for (parent, children) in self.graph.children.iter().enumerate() {
            desired.clear();
            desired.extend(children.iter().copied());
            desired.sort_unstable_by(|&a, &b| {
                weights[a]
                    .average(0.0)
                    .total_cmp(&weights[b].average(0.0))
                    .then(a.cmp(&b))
            });
            let old_order = |id: usize| {
                let cluster = &self.graph.clusters[id];
                self.seed?
                    .clusters
                    .get(cluster.id)
                    .filter(|old| old.parent.as_deref() == self.graph.scope_id(parent))
                    .map(|old| old.ordinal)
            };
            anchors.clear();
            anchors.extend(
                desired
                    .iter()
                    .filter_map(|&id| old_order(id).map(|ord| (ord, id))),
            );
            anchors.sort_unstable();
            let mut anchored = anchors.iter().map(|&(_, id)| id);
            for (slot, &id) in desired.iter().enumerate() {
                let id = if old_order(id).is_some() {
                    anchored.next().unwrap_or(id)
                } else {
                    id
                };
                layout.ordinal[id] = slot + 1;
            }
        }
    }

    fn scope_glyph<'a>(&self, layout: &'a Layering, glyph: usize) -> ScopeGlyph<'a> {
        ScopeGlyph {
            scope: match layout.glyphs[glyph] {
                Glyph::Node => Some(self.graph.nodes[glyph].cluster),
                Glyph::Left(scope) => Some(scope),
                _ => None,
            },
            neighbors: layout.above[glyph].iter().chain(&layout.below[glyph]),
        }
    }

    fn anchors(&self, layout: &Layering) -> Vec<Option<Anchor>> {
        let mut anchors = vec![None; layout.glyphs.len()];
        if let Some(seed) = self.seed {
            for (glyph, node) in self.graph.nodes.iter().enumerate() {
                let cluster = self.graph.scope_id(node.cluster);
                let Some(old) = seed
                    .nodes
                    .get(node.id)
                    .filter(|old| old.cluster.as_deref() == cluster)
                else {
                    continue;
                };
                let left = self.graph.children[node.cluster]
                    .iter()
                    .copied()
                    .filter(|&group| {
                        seed.clusters
                            .get(self.graph.clusters[group].id)
                            .is_some_and(|placement| {
                                placement.parent.as_deref() == cluster
                                    && placement.span.contains(old.rank)
                                    && placement.rect.max.x < old.rect.min.x
                            })
                    })
                    .map(|group| layout.ordinal[group])
                    .max()
                    .unwrap_or(0);
                anchors[glyph] = Some(Anchor {
                    slot: 2 * left,
                    x: old.rect.min.x,
                });
            }
        }
        anchors
    }

    fn flatten(
        &self,
        layout: &mut Layering,
        rank: usize,
        positions: &mut [usize],
        stack: &mut Vec<Child>,
    ) {
        let root = self.graph.root();
        let row = &mut layout.ranks[rank];
        row.clear();
        stack.push(Child::Group(root));
        while let Some(child) = stack.pop() {
            match child {
                Child::Glyph(glyph) => {
                    positions[glyph] = row.len();
                    row.push(glyph);
                }
                Child::Group(cluster) => {
                    let group =
                        &self.groups[self.offsets[cluster] + rank - layout.spans[cluster].first];
                    if let Some((left, right)) = group.border {
                        positions[left] = row.len();
                        row.push(left);
                        stack.push(Child::Glyph(right));
                    }
                    stack.extend(group.children.iter().rev().copied());
                }
            }
        }
    }
}

type Neighbors<'a> = std::iter::Chain<std::slice::Iter<'a, usize>, std::slice::Iter<'a, usize>>;

struct ScopeGlyph<'a> {
    scope: Option<usize>,
    neighbors: Neighbors<'a>,
}
