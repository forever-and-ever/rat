use super::Arc;

#[derive(Clone, Copy)]
struct Constraint {
    arc: Arc,
    span: isize,
}

impl Constraint {
    fn slack(self, ranks: &[isize]) -> isize {
        ranks[self.arc.to] - ranks[self.arc.from] - self.span
    }
}

/// Orient feedback edges in DFS finish order, then minimize total edge span.
pub(super) fn assign(count: usize, arcs: &mut [Arc]) -> Vec<usize> {
    if count == 0 {
        return Vec::new();
    }

    let mut successors = vec![Vec::new(); count];
    for arc in arcs.iter() {
        successors[arc.from].push(arc.to);
    }
    let mut state = vec![false; count];
    let mut finish = Vec::with_capacity(count);
    let mut stack = Vec::new();
    for start in 0..count {
        if !state[start] {
            state[start] = true;
            stack.push((start, 0));
        }
        while let Some((node, next)) = stack.last_mut() {
            if let Some(&child) = successors[*node].get(*next) {
                *next += 1;
                if !state[child] {
                    state[child] = true;
                    stack.push((child, 0));
                }
            } else {
                finish.push(*node);
                stack.pop();
            }
        }
    }

    let mut order = vec![0; count];
    for (index, &node) in finish.iter().rev().enumerate() {
        order[node] = index;
    }
    for arc in arcs.iter_mut() {
        if order[arc.from] > order[arc.to] {
            std::mem::swap(&mut arc.from, &mut arc.to);
        }
    }

    let root = count;
    let mut incident = vec![Vec::new(); count + 1];
    let mut flow = vec![0; count + 1];
    let mut indegree = vec![0; count];
    let mut constraints: Vec<_> = arcs
        .iter()
        .map(|&arc| {
            flow[arc.from] -= 1;
            flow[arc.to] += 1;
            indegree[arc.to] += 1;
            Constraint { arc, span: 1 }
        })
        .collect();
    constraints.extend(
        (0..count)
            .filter(|&node| indegree[node] == 0)
            .map(|to| Constraint {
                arc: Arc { from: root, to },
                span: 0,
            }),
    );
    for (id, &Constraint { arc, .. }) in constraints.iter().enumerate() {
        incident[arc.from].push((arc.to, id));
        incident[arc.to].push((arc.from, id));
    }

    let mut ranks = vec![0; count + 1];
    for &from in finish.iter().rev() {
        for &(to, id) in &incident[from] {
            let edge = constraints[id];
            if edge.arc.from == from {
                ranks[to] = ranks[to].max(ranks[from] + edge.span);
            }
        }
    }

    let tree = tight_tree(&constraints, &incident, root, &mut ranks);
    simplex(&constraints, &flow, root, &mut ranks, tree);
    let zero = ranks[root];
    ranks.pop();
    ranks
        .into_iter()
        .map(|rank| (rank - zero).cast_unsigned())
        .collect()
}

type Adjacency = Vec<Vec<(usize, usize)>>;

fn connect(tree: &mut Adjacency, id: usize, Arc { from, to }: Arc) {
    tree[from].push((to, id));
    tree[to].push((from, id));
}

fn tight_tree(
    edges: &[Constraint],
    incident: &Adjacency,
    root: usize,
    ranks: &mut [isize],
) -> Adjacency {
    let mut tree = vec![Vec::new(); ranks.len()];
    let mut inside = vec![false; ranks.len()];
    inside[root] = true;
    let mut traversal = vec![root];
    let mut pending = vec![root];

    loop {
        while let Some(node) = pending.pop() {
            for &(other, id) in &incident[node] {
                if !inside[other] && edges[id].slack(ranks) == 0 {
                    connect(&mut tree, id, edges[id].arc);
                    inside[other] = true;
                    traversal.push(other);
                    pending.push(other);
                }
            }
        }
        let entering = edges
            .iter()
            .enumerate()
            .filter(|(_, edge)| inside[edge.arc.from] != inside[edge.arc.to])
            .min_by_key(|(_, edge)| edge.slack(ranks));
        let Some((id, &edge)) = entering else {
            return tree;
        };
        let Arc { from, to } = edge.arc;
        let (outer, sign) = if inside[from] { (to, 1) } else { (from, -1) };
        let delta = sign * edge.slack(ranks);
        for &node in &traversal {
            ranks[node] += delta;
        }
        connect(&mut tree, id, edge.arc);
        inside[outer] = true;
        traversal.push(outer);
        pending.push(outer);
    }
}

#[derive(Clone, Copy, Default)]
struct Cut {
    first: usize,
    end: usize,
}

impl Cut {
    fn contains(self, position: usize) -> bool {
        self.first <= position && position < self.end
    }
}

// Tree cut values are subtree sums of incoming minus outgoing weights.
fn simplex(
    edges: &[Constraint],
    flow: &[isize],
    root: usize,
    ranks: &mut [isize],
    mut tree: Adjacency,
) {
    let count = ranks.len();
    let mut stack = Vec::with_capacity(count);
    let mut order = Vec::with_capacity(count);
    let mut branch = vec![Cut::default(); count];
    let mut sums = vec![0; count];

    loop {
        order.clear();
        stack.push((root, root, edges.len()));
        while let Some((node, parent, id)) = stack.pop() {
            branch[node] = Cut {
                first: order.len(),
                end: order.len() + 1,
            };
            order.push((node, parent, id));
            stack.extend(
                tree[node]
                    .iter()
                    .copied()
                    .filter_map(|(child, edge)| (child != parent).then_some((child, node, edge))),
            );
        }

        let mut leaving: Option<(usize, usize, bool)> = None;
        sums.copy_from_slice(flow);
        for &(node, parent, id) in order[1..].iter().rev() {
            branch[parent].end = branch[parent].end.max(branch[node].end);
            sums[parent] += sums[node];
            let head_inside = edges[id].arc.to == node;
            let cut_value = if head_inside { sums[node] } else { -sums[node] };
            // Least-index pivots are Bland's rule on the dual flow basis.
            if cut_value < 0 && leaving.is_none_or(|(previous, ..)| id < previous) {
                leaving = Some((id, node, head_inside));
            }
        }
        let Some((id, node, head_inside)) = leaving else {
            return;
        };
        let cut = branch[node];
        let in_head = |v: usize| cut.contains(branch[v].first) == head_inside;
        let entering = edges
            .iter()
            .enumerate()
            .filter(|(_, edge)| in_head(edge.arc.from) && !in_head(edge.arc.to))
            .min_by_key(|(_, edge)| edge.slack(ranks));
        let Some((new_id, &edge)) = entering else {
            unreachable!("a negative cut needs an opposing positive-weight edge");
        };
        let delta = edge.slack(ranks) * if head_inside { 1 } else { -1 };
        for &(member, ..) in &order[cut.first..cut.end] {
            ranks[member] += delta;
        }
        let Arc { from, to } = edges[id].arc;
        tree[from].retain(|&(_, edge)| edge != id);
        tree[to].retain(|&(_, edge)| edge != id);
        connect(&mut tree, new_id, edge.arc);
    }
}
