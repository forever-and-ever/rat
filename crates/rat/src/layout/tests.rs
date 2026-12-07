use super::{Cluster, Edge, Layout, Node, Point, Rect, arrange};

struct Noise(u64);

impl Noise {
    fn below(&mut self, bound: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        usize::try_from(self.0 >> 40).unwrap_or_default() % bound
    }
}

#[test]
fn compound_layout_laws_hold_across_revisions() {
    let names: Vec<_> = (0..42).map(|i| i.to_string()).collect();
    let cluster_names: Vec<_> = (0..8).map(|i| format!("C{i}")).collect();
    for seed in 0..96 {
        let mut noise = Noise(seed);
        let cluster_count = noise.below(cluster_names.len()) + 1;
        let clusters: Vec<_> = (0..cluster_count)
            .map(|id| Cluster {
                id: &cluster_names[id],
                parent: noise
                    .below(id + 1)
                    .checked_sub(1)
                    .map(|parent| cluster_names[parent].as_str()),
            })
            .collect();
        let count = noise.below(names.len() - 1) + 1;
        let nodes: Vec<_> = (0..=count)
            .map(|id| Node {
                id: &names[id],
                width: f32::from(u16::try_from(noise.below(180)).unwrap_or_default()) + 0.125,
                height: f32::from(u16::try_from(noise.below(70)).unwrap_or_default()) + 3.875,
                cluster: noise
                    .below(cluster_count + 1)
                    .checked_sub(1)
                    .map(|cluster| clusters[cluster].id),
            })
            .collect();
        let mut edges = Vec::new();
        for from in 0..count {
            for to in from..count {
                if noise.below(9) == 0 {
                    let (from, to) = if seed % 3 == 0 && noise.below(3) == 0 {
                        (to, from)
                    } else {
                        (from, to)
                    };
                    edges.push(Edge {
                        from: &names[from],
                        to: &names[to],
                    });
                }
            }
        }

        let initial_nodes = &nodes[..count];
        let Ok(initial) = arrange(initial_nodes, &edges, &clusters, None) else {
            unreachable!("generated input is valid");
        };
        assert_geometry(&initial, initial_nodes, &clusters);

        let mut reverse_nodes = initial_nodes.to_vec();
        reverse_nodes.reverse();
        let mut reverse_edges = edges.clone();
        reverse_edges.reverse();
        let mut reverse_clusters = clusters.clone();
        reverse_clusters.reverse();
        assert_eq!(
            arrange(&reverse_nodes, &reverse_edges, &reverse_clusters, None),
            Ok(initial.clone()),
            "input permutation at seed {seed}"
        );

        let Ok(edited) = arrange(&nodes, &edges, &clusters, Some(&initial)) else {
            unreachable!("generated edit inserts an isolated node");
        };
        assert_geometry(&edited, &nodes, &clusters);
        for (a, left) in &initial.nodes {
            for (b, right) in &initial.nodes {
                if left.rank == right.rank && left.rect.min.x < right.rect.min.x {
                    assert!(
                        edited.nodes[a].rect.min.x < edited.nodes[b].rect.min.x,
                        "{seed}: {a} before {b}"
                    );
                }
            }
        }
    }
}

fn assert_geometry(layout: &Layout, nodes: &[Node<'_>], clusters: &[Cluster<'_>]) {
    let belongs = |mut scope, outer: &str| {
        while let Some(id) = scope {
            if id == outer {
                return true;
            }
            scope = clusters
                .iter()
                .find(|cluster| cluster.id == id)
                .and_then(|cluster| cluster.parent);
        }
        false
    };

    for (i, node) in nodes.iter().enumerate() {
        let bounds = layout.nodes[node.id].rect;
        assert!(bounds.min.x < bounds.max.x && bounds.min.y < bounds.max.y);
        for other in &nodes[i + 1..] {
            assert!(!overlap(bounds, layout.nodes[other.id].rect));
        }
        for cluster in clusters {
            let plate = layout.clusters[cluster.id].rect;
            if belongs(node.cluster, cluster.id) {
                assert!(contains_with_margin(plate, bounds));
            } else {
                assert!(!overlap(plate, bounds));
            }
        }
    }

    for (i, cluster) in clusters.iter().enumerate() {
        let a = layout.clusters[cluster.id].rect;
        assert!(a.min.x < a.max.x && a.min.y < a.max.y);
        for other in &clusters[i + 1..] {
            let b = layout.clusters[other.id].rect;
            if belongs(other.parent, cluster.id) {
                assert!(contains_with_margin(a, b));
            } else if belongs(cluster.parent, other.id) {
                assert!(contains_with_margin(b, a));
            } else {
                assert!(!overlap(a, b));
            }
        }
    }

    for route in &layout.edges {
        assert!(route.points.len() >= 2);
        assert!(on_boundary(layout.nodes[&route.from].rect, route.points[0]));
        assert!(on_boundary(
            layout.nodes[&route.to].rect,
            route.points[route.points.len() - 1]
        ));
        for points in route.points.windows(2) {
            for node in layout.nodes.values() {
                assert!(
                    !pierces(node.rect, points[0], points[1]),
                    "{route:?} pierces {:?}",
                    node.rect
                );
            }
        }
    }
}

fn on_boundary(rect: Rect, p: Point) -> bool {
    let near = |a: f64, b: f64| (a - b).abs() < 1e-9;
    ((near(p.x, rect.min.x) || near(p.x, rect.max.x)) && (rect.min.y..=rect.max.y).contains(&p.y))
        || ((near(p.y, rect.min.y) || near(p.y, rect.max.y))
            && (rect.min.x..=rect.max.x).contains(&p.x))
}

fn contains_with_margin(outer: Rect, inner: Rect) -> bool {
    outer.min.x + 15.999 < inner.min.x
        && inner.max.x + 15.999 < outer.max.x
        && outer.min.y + 27.999 < inner.min.y
        && inner.max.y + 15.999 < outer.max.y
}

fn overlap(a: Rect, b: Rect) -> bool {
    a.min.x < b.max.x && b.min.x < a.max.x && a.min.y < b.max.y && b.min.y < a.max.y
}

fn pierces(rect: Rect, a: Point, b: Point) -> bool {
    let axis = |low: f64, high: f64, p: f64, q: f64| {
        if (p - q).abs() < 1e-9 {
            if low < p && p < high {
                (0.0, 1.0)
            } else {
                (1.0, 0.0)
            }
        } else {
            let (enter, exit) = ((low - p) / (q - p), (high - p) / (q - p));
            (enter.min(exit), enter.max(exit))
        }
    };
    let (u0, u1) = axis(rect.min.x, rect.max.x, a.x, b.x);
    let (v0, v1) = axis(rect.min.y, rect.max.y, a.y, b.y);
    u0.max(v0).max(0.0) < u1.min(v1).min(1.0) - 1e-9
}
