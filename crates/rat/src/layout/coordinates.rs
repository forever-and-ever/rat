use std::cmp::Ordering;

use super::compound::{Glyph, Layering};
use super::{
    ClusterPlacement, EdgeRoute, Graph, LOOP_WIDTH, Layout, PLATE_FOOTER, PLATE_HEADER, Placement,
    Point, ROW_GAP, Rect, Span,
};

const SIDE_MARGIN: f64 = 16.0;

pub(super) struct Coordinates {
    x: Vec<f64>,
    rows: Vec<Band>,
    windows: Vec<(f64, f64)>,
}

#[derive(Clone, Copy, Default)]
struct Band {
    top: f64,
    center: f64,
    bottom: f64,
}

#[derive(Clone, Copy, Default)]
struct Footprint {
    left: f64,
    right: f64,
}

impl Coordinates {
    pub(super) fn new(layering: &Layering, graph: &Graph<'_>) -> Self {
        let (rows, windows) = vertical(layering, graph);
        let footprints: Vec<_> = layering
            .glyphs
            .iter()
            .enumerate()
            .map(|(id, glyph)| match glyph {
                Glyph::Node => {
                    let node = &graph.nodes[id];
                    Footprint {
                        left: node.half_width,
                        right: node.half_width + if node.recurrent { LOOP_WIDTH } else { 0.0 },
                    }
                }
                Glyph::Empty => Footprint {
                    left: 8.0,
                    right: 8.0,
                },
                _ => Footprint::default(),
            })
            .collect();

        let mut positions = vec![0; layering.glyphs.len()];
        for rank in &layering.ranks {
            for (index, &glyph) in rank.iter().enumerate() {
                positions[glyph] = index;
            }
        }
        let passes: [(Vec<f64>, Bounds, bool); 4] = std::array::from_fn(|pass| {
            let upward = pass >= 2;
            let leftward = pass % 2 == 0;
            let blocks = align(layering, &positions, upward, leftward);
            let x = compact(layering, &footprints, &blocks, leftward);
            let bounds = Bounds::find(&x, &footprints);
            (x, bounds, leftward)
        });
        let mut narrowest = passes[0].1;
        for (_, bounds, _) in &passes[1..] {
            if bounds.width() < narrowest.width() {
                narrowest = *bounds;
            }
        }
        let x = (0..layering.glyphs.len())
            .map(|glyph| {
                let marks: [f64; 4] = std::array::from_fn(|pass| {
                    let (x, bounds, leftward) = &passes[pass];
                    let shift = if *leftward {
                        narrowest.left - bounds.left
                    } else {
                        narrowest.right - bounds.right
                    };
                    x[glyph] + shift - narrowest.left
                });
                let mut marks = marks;
                marks.sort_unstable_by(f64::total_cmp);
                f64::midpoint(marks[1], marks[2])
            })
            .collect();

        Self { x, rows, windows }
    }

    pub(super) fn finish(
        self,
        layering: &Layering,
        graph: &Graph<'_>,
        previous: Option<&Layout>,
    ) -> Layout {
        let mut dx = Vec::new();
        let mut dy = Vec::new();
        if let Some(previous) = previous {
            for (id, node) in graph.nodes.iter().enumerate() {
                if let Some(old) = previous.nodes.get(node.id) {
                    let center = old.rect.center();
                    dx.push(center.x - self.x[id]);
                    dy.push(center.y - self.rows[layering.rank_of[id]].center);
                }
            }
        }
        let (dx, dy) = (median(&mut dx), median(&mut dy));
        let shift = |x, y| Point {
            x: x + dx,
            y: y + dy,
        };
        let nodes = graph
            .nodes
            .iter()
            .enumerate()
            .map(|(id, node)| {
                let rank = layering.rank_of[id];
                let x = self.x[id];
                let y = self.rows[rank].center;
                let rect = Rect {
                    min: shift(x - node.half_width, y - node.half_height),
                    max: shift(x + node.half_width, y + node.half_height),
                };
                (
                    node.id.into(),
                    Placement {
                        rect,
                        rank,
                        cluster: graph.scope_id(node.cluster).map(str::to_owned),
                    },
                )
            })
            .collect();
        let clusters = graph
            .clusters
            .iter()
            .enumerate()
            .map(|(id, cluster)| {
                let (left, right) = layering.borders[id];
                let (top, bottom) = self.windows[id];
                let rect = Rect {
                    min: shift(self.x[left], top),
                    max: shift(self.x[right], bottom),
                };
                (
                    cluster.id.into(),
                    ClusterPlacement {
                        rect,
                        parent: graph.scope_id(cluster.parent).map(str::to_owned),
                        ordinal: layering.ordinal[id],
                        span: layering.spans[id],
                    },
                )
            })
            .collect();

        let edges = graph
            .edges
            .iter()
            .zip(&layering.paths)
            .map(|(edge, path)| {
                let first = path[0];
                let first_y = self.rows[layering.rank_of[first]].center;
                let node = &graph.nodes[first];
                let points = if path.len() == 1 {
                    let x = self.x[first] + node.half_width;
                    let reach = x + LOOP_WIDTH;
                    let top = first_y - node.half_height / 2.0;
                    let bottom = first_y + node.half_height / 2.0;
                    vec![
                        shift(x, top),
                        shift(reach, top),
                        shift(reach, bottom),
                        shift(x, bottom),
                    ]
                } else {
                    let last = path[path.len() - 1];
                    let last_y = self.rows[layering.rank_of[last]].center;
                    let mut points = Vec::new();
                    push_point(
                        &mut points,
                        shift(self.x[first], first_y + node.half_height),
                    );
                    for &glyph in path {
                        let band = self.rows[layering.rank_of[glyph]];
                        if glyph != first {
                            push_point(&mut points, shift(self.x[glyph], band.top));
                        }
                        if glyph != last {
                            push_point(&mut points, shift(self.x[glyph], band.bottom));
                        }
                    }
                    push_point(
                        &mut points,
                        shift(self.x[last], last_y - graph.nodes[last].half_height),
                    );
                    if first != edge.from {
                        points.reverse();
                    }
                    points
                };
                EdgeRoute {
                    from: graph.nodes[edge.from].id.into(),
                    to: graph.nodes[edge.to].id.into(),
                    points,
                }
            })
            .collect();
        Layout {
            nodes,
            clusters,
            edges,
        }
    }
}

fn median(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_unstable_by(f64::total_cmp);
    f64::midpoint(values[(values.len() - 1) / 2], values[values.len() / 2])
}

fn push_point(points: &mut Vec<Point>, point: Point) {
    let same = |a: f64, b: f64| a.total_cmp(&b) == Ordering::Equal;
    if let [.., a, b] = points.as_mut_slice()
        && ((same(a.x, b.x) && same(b.x, point.x)) || (same(a.y, b.y) && same(b.y, point.y)))
    {
        *b = point;
        return;
    }
    if points.last() != Some(&point) {
        points.push(point);
    }
}

fn vertical(layering: &Layering, graph: &Graph<'_>) -> (Vec<Band>, Vec<(f64, f64)>) {
    let root = graph.root();
    let mut up = vec![PLATE_HEADER; root];
    let mut down = vec![PLATE_FOOTER; root];
    let mut tops = vec![0.0_f64; layering.ranks.len()];
    let mut bottoms = tops.clone();
    let mut heights = tops.clone();
    for &id in graph.preorder.iter().rev() {
        let parent = graph.clusters[id].parent;
        let Span { first, last } = layering.spans[id];
        if parent != root {
            if layering.spans[parent].first == first {
                up[parent] = up[parent].max(up[id] + PLATE_HEADER);
            }
            if layering.spans[parent].last == last {
                down[parent] = down[parent].max(down[id] + PLATE_FOOTER);
            }
        }
        tops[first] = tops[first].max(up[id]);
        bottoms[last] = bottoms[last].max(down[id]);
    }
    for (id, glyph) in layering.glyphs.iter().enumerate() {
        let half_height = match glyph {
            Glyph::Node => graph.nodes[id].half_height,
            Glyph::Empty => 8.0,
            _ => 0.0,
        };
        let height = &mut heights[layering.rank_of[id]];
        *height = (*height).max(half_height);
    }

    let mut y = 0.0;
    let rows: Vec<_> = heights
        .into_iter()
        .zip(tops)
        .zip(bottoms)
        .map(|((height, top), bottom)| {
            let upper = y + top;
            let band = Band {
                top: upper,
                center: upper + height,
                bottom: upper + 2.0 * height,
            };
            y = band.bottom + bottom + ROW_GAP;
            band
        })
        .collect();
    let windows = layering.spans[..root]
        .iter()
        .enumerate()
        .map(|(cluster, &Span { first, last })| {
            (
                rows[first].top - up[cluster],
                rows[last].bottom + down[cluster],
            )
        })
        .collect();
    (rows, windows)
}

#[derive(Clone, Copy)]
struct Bounds {
    left: f64,
    right: f64,
}

impl Bounds {
    fn find(x: &[f64], sizes: &[Footprint]) -> Self {
        x.iter().zip(sizes).fold(
            Self {
                left: 0.0,
                right: 0.0,
            },
            |bounds, (&x, s)| Self {
                left: bounds.left.min(x - s.left),
                right: bounds.right.max(x + s.right),
            },
        )
    }

    fn width(self) -> f64 {
        self.right - self.left
    }
}

// Mandatory plate borders and accepted inner segments partition each pair
// of layers. Median candidates cannot cross a partition boundary.
fn align(layout: &Layering, position: &[usize], upward: bool, leftward: bool) -> Vec<usize> {
    let count = layout.glyphs.len();
    let mut blocks: Vec<_> = (0..count)
        .map(|glyph| match layout.glyphs[glyph] {
            Glyph::Left(cluster) => layout.borders[cluster].0,
            Glyph::Right(cluster) => layout.borders[cluster].1,
            _ => glyph,
        })
        .collect();
    let mut partition = vec![0; count];
    let mut inner = vec![None; count];
    let mut matches = vec![false; count];
    let mut candidates = Vec::new();
    let levels = layout.ranks.len();

    for step in 1..levels {
        let (rank, reference_rank, adjacency) = if upward {
            (levels - 1 - step, levels - step, &layout.below)
        } else {
            (step, step - 1, &layout.above)
        };
        let current = &layout.ranks[rank];
        let reference = &layout.ranks[reference_rank];
        let current_order = ordered(current, leftward);
        let reference_order = ordered(reference, leftward);
        let index = |glyph: usize| {
            if leftward {
                position[glyph]
            } else {
                reference.len() - 1 - position[glyph]
            }
        };
        let shared_border = |glyph, other_rank| match layout.glyphs[glyph] {
            Glyph::Left(cluster) | Glyph::Right(cluster) => {
                layout.spans[cluster].contains(other_rank)
            }
            _ => false,
        };
        for (order, other_rank) in [
            (current_order.clone(), reference_rank),
            (reference_order.clone(), rank),
        ] {
            let mut region = 0;
            for glyph in order {
                region += usize::from(shared_border(glyph, other_rank));
                partition[glyph] = region;
                matches[glyph] = false;
                inner[glyph] = None;
            }
        }

        let mut next = 0;
        for glyph in current_order.clone() {
            if matches!(layout.glyphs[glyph], Glyph::Waypoint)
                && let Some(&neighbor) = adjacency[glyph].first()
                && matches!(layout.glyphs[neighbor], Glyph::Waypoint)
                && partition[glyph] == partition[neighbor]
                && index(neighbor) >= next
            {
                next = index(neighbor) + 1;
                inner[glyph] = Some(neighbor);
                matches[glyph] = true;
                matches[neighbor] = true;
                blocks[glyph] = blocks[neighbor];
            }
        }

        for (order, other_rank) in [
            (current_order.clone(), reference_rank),
            (reference_order, rank),
        ] {
            let mut region = 0;
            for glyph in order {
                region += usize::from(matches[glyph] || shared_border(glyph, other_rank));
                partition[glyph] = region;
            }
        }

        let mut next = 0;
        for glyph in current_order {
            if let Some(neighbor) = inner[glyph] {
                next = index(neighbor) + 1;
                continue;
            }
            if adjacency[glyph].is_empty() {
                continue;
            }
            candidates.clear();
            candidates.extend(adjacency[glyph].iter().copied());
            candidates.sort_unstable_by_key(|&neighbor| index(neighbor));
            let (a, b) = ((candidates.len() - 1) / 2, candidates.len() / 2);
            for &neighbor in &candidates[a..=b] {
                if !matches[neighbor]
                    && partition[neighbor] == partition[glyph]
                    && index(neighbor) >= next
                {
                    blocks[glyph] = blocks[neighbor];
                    next = index(neighbor) + 1;
                    break;
                }
            }
        }
    }
    blocks
}

fn ordered(row: &[usize], leftward: bool) -> impl Iterator<Item = usize> + Clone + '_ {
    (0..row.len()).map(move |i| row[if leftward { i } else { row.len() - 1 - i }])
}

// Longest paths in the block DAG enforce all intra-rank gaps, including
// those between blocks that meet again after crossing several ranks.
fn compact(layout: &Layering, sizes: &[Footprint], block: &[usize], leftward: bool) -> Vec<f64> {
    let count = block.len();
    let mut dependencies = vec![Vec::new(); count];
    let mut indegree = vec![0; count];
    for layer in &layout.ranks {
        for pair in layer.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            let gap = match (layout.glyphs[a], layout.glyphs[b]) {
                (Glyph::Left(_), _) | (_, Glyph::Right(_)) => SIDE_MARGIN,
                (Glyph::Right(_), _) | (_, Glyph::Left(_)) => 8.0,
                (Glyph::Waypoint, _) | (_, Glyph::Waypoint) => 9.0,
                _ => 24.0,
            };
            let distance = sizes[a].right + sizes[b].left + gap;
            let (predecessor, successor) = if leftward {
                (block[a], block[b])
            } else {
                (block[b], block[a])
            };
            dependencies[predecessor].push((successor, distance));
            indegree[successor] += 1;
        }
    }
    let mut ready: Vec<_> = (0..count).filter(|&id| indegree[id] == 0).collect();
    let mut positions = vec![0.0_f64; count];
    while let Some(predecessor) = ready.pop() {
        for &(id, distance) in &dependencies[predecessor] {
            positions[id] = positions[id].max(positions[predecessor] + distance);
            indegree[id] -= 1;
            if indegree[id] == 0 {
                ready.push(id);
            }
        }
    }
    assert!(
        indegree.into_iter().all(|count| count == 0),
        "noncrossing alignments must yield an acyclic block graph"
    );
    let sign = if leftward { 1.0 } else { -1.0 };
    block.iter().map(|&id| sign * positions[id]).collect()
}
