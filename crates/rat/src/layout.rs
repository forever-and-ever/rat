//! Layered plate-diagram geometry in diagram units, with y increasing downwards.
//!
//! The caller supplies a forest of clusters. Model plates with overlapping
//! membership can appear under multiple cluster paths, with distinct IDs and
//! the same label. This module does not infer paths from model indices.
//!
//! Ranking minimizes total edge span by network simplex (Gansner et al.,
//! 1993). Feedback edges are reversed for ranking and restored in the output.
//! Cluster intervals stay contiguous and sibling clusters have one order
//! across ranks (Sander, 1996; Forster, 2002). Four directional alignments
//! compact blocks around the fixed borders of those intervals (Brandes and
//! Köpf, 2001); each edge then runs through the gaps between node bands.

mod compound;
mod coordinates;
mod rank;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt::{self, Display, Formatter};

use self::compound::Layering;
use self::coordinates::Coordinates;

const ROW_GAP: f64 = 42.0;
const PLATE_HEADER: f64 = 28.0;
const PLATE_FOOTER: f64 = 16.0;
const LOOP_WIDTH: f64 = 16.0;

/// A point in diagram space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

/// A rectangle whose extrema are inclusive.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rect {
    pub min: Point,
    pub max: Point,
}

impl Rect {
    pub fn center(self) -> Point {
        Point {
            x: f64::midpoint(self.min.x, self.max.x),
            y: f64::midpoint(self.min.y, self.max.y),
        }
    }
}

/// A node and its allocation, including text and other marks.
#[derive(Clone, Copy, Debug)]
pub struct Node<'a> {
    pub id: &'a str,
    pub width: f32,
    pub height: f32,
    pub cluster: Option<&'a str>,
}

/// A cluster contains its direct nodes and child clusters.
#[derive(Clone, Copy, Debug)]
pub struct Cluster<'a> {
    pub id: &'a str,
    pub parent: Option<&'a str>,
}

/// A directed dependency. A self-edge denotes a recurrence.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Edge<'a> {
    pub from: &'a str,
    pub to: &'a str,
}

/// A polyline from source boundary to destination boundary.
#[derive(Clone, Debug, PartialEq)]
pub struct EdgeRoute {
    pub from: String,
    pub to: String,
    pub points: Vec<Point>,
}

/// Geometry and the ordering state needed to lay out the next revision.
#[derive(Clone, Debug, PartialEq)]
pub struct Layout {
    nodes: BTreeMap<String, Placement>,
    clusters: BTreeMap<String, ClusterPlacement>,
    edges: Vec<EdgeRoute>,
}

impl Layout {
    pub fn node(&self, id: &str) -> Option<Rect> {
        self.nodes.get(id).map(|node| node.rect)
    }

    pub fn cluster(&self, id: &str) -> Option<Rect> {
        self.clusters.get(id).map(|cluster| cluster.rect)
    }

    pub fn edges(&self) -> &[EdgeRoute] {
        &self.edges
    }
}

/// Why a diagram cannot be laid out.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LayoutError {
    DuplicateNode(String),
    DuplicateCluster(String),
    InvalidSize(String),
    UnknownNode(String),
    UnknownCluster(String),
    ClusterCycle(String),
    DuplicateEdge { from: String, to: String },
}

impl Display for LayoutError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateNode(id) => write!(f, "duplicate diagram node {id:?}"),
            Self::DuplicateCluster(id) => write!(f, "duplicate diagram cluster {id:?}"),
            Self::InvalidSize(id) => write!(f, "invalid size for diagram node {id:?}"),
            Self::UnknownNode(id) => write!(f, "unknown diagram node {id:?}"),
            Self::UnknownCluster(id) => write!(f, "unknown diagram cluster {id:?}"),
            Self::ClusterCycle(id) => write!(f, "diagram cluster {id:?} has a cyclic ancestry"),
            Self::DuplicateEdge { from, to } => {
                write!(f, "duplicate diagram edge {from:?} → {to:?}")
            }
        }
    }
}

impl Error for LayoutError {}

/// Lay out a graph. Seed successive revisions with the last returned layout.
///
/// Input slice order does not affect geometry. Nodes that share a rank in both
/// revisions and keep their cluster paths retain their relative left-to-right
/// order. If ranks or paths change, the new constraints take precedence.
/// Unrelated rectangles are disjoint. Each cluster reserves at least 16 units
/// on the sides and bottom and 28 at the top; callers may use the top for a
/// label. All edge points lie on or outside the node rectangles.
///
/// # Errors
///
/// Rejects duplicate IDs within a namespace, duplicate edges, unknown IDs,
/// cyclic cluster ancestry and dimensions outside [0.001, 1 000 000] units.
pub fn arrange(
    nodes: &[Node<'_>],
    edges: &[Edge<'_>],
    clusters: &[Cluster<'_>],
    previous: Option<&Layout>,
) -> Result<Layout, LayoutError> {
    let graph = Graph::new(nodes, edges, clusters)?;
    let layering = Layering::new(&graph, previous);
    let coordinates = Coordinates::new(&layering, &graph);
    Ok(coordinates.finish(&layering, &graph, previous))
}

#[derive(Clone, Debug, PartialEq)]
struct Placement {
    rect: Rect,
    rank: usize,
    cluster: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
struct ClusterPlacement {
    rect: Rect,
    parent: Option<String>,
    ordinal: usize,
    span: Span,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Span {
    first: usize,
    last: usize,
}

impl Span {
    fn contains(self, rank: usize) -> bool {
        self.first <= rank && rank <= self.last
    }
}

#[derive(Clone, Copy)]
struct Arc {
    from: usize,
    to: usize,
}

struct Graph<'a> {
    nodes: Vec<Vertex<'a>>,
    edges: Vec<Arc>,
    clusters: Vec<Scope<'a>>,
    preorder: Vec<usize>,
    children: Vec<Vec<usize>>,
}

struct Vertex<'a> {
    id: &'a str,
    cluster: usize,
    half_width: f64,
    half_height: f64,
    recurrent: bool,
}

struct Scope<'a> {
    id: &'a str,
    parent: usize,
    depth: usize,
}

impl<'a> Graph<'a> {
    fn root(&self) -> usize {
        self.clusters.len()
    }

    fn scope_id(&self, scope: usize) -> Option<&'a str> {
        self.clusters.get(scope).map(|scope| scope.id)
    }

    fn new(
        nodes: &[Node<'a>],
        edges: &[Edge<'_>],
        clusters: &[Cluster<'a>],
    ) -> Result<Self, LayoutError> {
        let mut nodes = nodes.to_vec();
        nodes.sort_unstable_by_key(|node| node.id);
        let mut clusters = clusters.to_vec();
        clusters.sort_unstable_by_key(|cluster| cluster.id);
        let root = clusters.len();
        let mut children = vec![Vec::new(); root + 1];

        let mut scopes: Vec<_> = clusters
            .iter()
            .enumerate()
            .map(|(id, cluster)| {
                if id > 0 && clusters[id - 1].id == cluster.id {
                    return Err(LayoutError::DuplicateCluster(cluster.id.into()));
                }
                let parent = lookup_cluster(&clusters, cluster.parent)?;
                children[parent].push(id);
                Ok(Scope {
                    id: cluster.id,
                    parent,
                    depth: 0,
                })
            })
            .collect::<Result<_, _>>()?;

        let mut preorder = Vec::with_capacity(root);
        let mut stack: Vec<_> = children[root].clone();
        while let Some(id) = stack.pop() {
            let parent = scopes[id].parent;
            scopes[id].depth = scopes.get(parent).map_or(1, |scope| scope.depth + 1);
            preorder.push(id);
            stack.extend(children[id].iter().rev());
        }
        if let Some(scope) = scopes.iter().find(|scope| scope.depth == 0) {
            return Err(LayoutError::ClusterCycle(scope.id.into()));
        }

        let mut vertices: Vec<_> = nodes
            .iter()
            .enumerate()
            .map(|(id, node)| {
                if id > 0 && nodes[id - 1].id == node.id {
                    return Err(LayoutError::DuplicateNode(node.id.into()));
                }
                let valid = |value| (0.001..=1_000_000.0).contains(&value);
                if !valid(node.width) || !valid(node.height) {
                    return Err(LayoutError::InvalidSize(node.id.into()));
                }
                Ok(Vertex {
                    id: node.id,
                    cluster: lookup_cluster(&clusters, node.cluster)?,
                    half_width: f64::from(node.width) / 2.0,
                    half_height: f64::from(node.height) / 2.0,
                    recurrent: false,
                })
            })
            .collect::<Result<_, _>>()?;

        let mut seen = BTreeSet::new();
        let mut arcs = Vec::with_capacity(edges.len());
        let node_id = |name: &str| {
            nodes
                .binary_search_by_key(&name, |node| node.id)
                .map_err(|_| LayoutError::UnknownNode(name.into()))
        };
        for &Edge { from, to } in edges {
            let a = node_id(from)?;
            let b = node_id(to)?;
            if !seen.insert((a, b)) {
                return Err(LayoutError::DuplicateEdge {
                    from: from.into(),
                    to: to.into(),
                });
            }
            vertices[a].recurrent |= a == b;
            arcs.push(Arc { from: a, to: b });
        }
        arcs.sort_unstable_by_key(|arc| (arc.from, arc.to));

        Ok(Self {
            nodes: vertices,
            edges: arcs,
            clusters: scopes,
            preorder,
            children,
        })
    }

    fn common_scope(&self, mut a: usize, mut b: usize) -> usize {
        while a != b {
            let left = self.clusters.get(a);
            let right = self.clusters.get(b);
            if left.is_some_and(|scope| scope.depth >= right.map_or(0, |scope| scope.depth)) {
                if let Some(scope) = left {
                    a = scope.parent;
                }
            } else if let Some(scope) = right {
                b = scope.parent;
            }
        }
        a
    }
}

fn lookup_cluster(clusters: &[Cluster<'_>], name: Option<&str>) -> Result<usize, LayoutError> {
    name.map_or(Ok(clusters.len()), |name| {
        clusters
            .binary_search_by_key(&name, |cluster| cluster.id)
            .map_err(|_| LayoutError::UnknownCluster(name.into()))
    })
}
