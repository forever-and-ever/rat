//! Resolves model syntax into a graph for compilation.
//!
//! Identities index the corresponding graph tables. Nodes retain declaration
//! order; [`Graph::order`] gives dependency order, ignoring each recurrence's
//! one-step self edge. A node's axes are in source order, with the event axis
//! last for joint families. All fixed coordinates are zero-based offsets;
//! plate values and printed coordinates use the originating plate's domain.
//! A recurrence's initial expression is evaluated in the outer axes only.
//!
//! [`Distribution::Parametric`] parameters are expressions in the positional
//! order in docs/engine.md, including PERT's two interval endpoints after its
//! Beta parameters. `BaseRate` is lowered to Beta. Correlation references keep
//! the event axis intact and fix every outer coordinate.
//!
//! Observations contain row-major dense data or sparse coordinates over the
//! node's axes. A sparse observed node still draws its unobserved elements.
//! The conditioned set contains observed nodes and all their random
//! ancestors; the free set contains the other random nodes.

use std::borrow::Cow;

mod constant;
mod data;
mod dimension;
mod explanation;
mod expression;
mod family;
mod query;

pub use query::{Query, Statistic, check_query, check_read_expression};

use std::collections::{BTreeMap, BTreeSet, VecDeque};

pub use dimension::{Dimension, Rational};
pub use explanation::{Explanation, TextCap, explanation, text_violations};
pub use family::{Distribution, Family, Support};

use crate::syntax::{
    self, At, Binary, Code, Definition, Diagnostic, Diagnostics, Item, Model, Span, Unary,
};

macro_rules! identity {
    ($($name:ident),+ $(,)?) => {$(
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(pub usize);
    )+};
}

identity!(NodeId, PlateId, UnitId, LevelId);

pub type Attachments = BTreeMap<String, Vec<u8>>;

#[derive(Clone, Debug, PartialEq)]
pub struct Graph {
    pub nodes: Vec<Node>,
    pub plates: Vec<Plate>,
    pub units: Vec<String>,
    pub levels: Vec<String>,
    pub order: Vec<NodeId>,
    pub targets: Vec<Target>,
    pub conditioned: BTreeSet<NodeId>,
    pub free: BTreeSet<NodeId>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plate {
    pub name: String,
    pub domain: PlateDomain,
    pub extent: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlateDomain {
    Range { first: i64, last: i64 },
    Rows { attachment: String },
}

impl Plate {
    pub fn offset(&self, index: i64) -> Option<usize> {
        let first = match self.domain {
            PlateDomain::Range { first, .. } => first,
            PlateDomain::Rows { .. } => 1,
        };
        let offset = usize::try_from(i128::from(index) - i128::from(first)).ok()?;
        (offset < self.extent).then_some(offset)
    }

    pub fn index(&self, offset: usize) -> Option<i64> {
        if offset >= self.extent {
            return None;
        }
        let first = match self.domain {
            PlateDomain::Range { first, .. } => first,
            PlateDomain::Rows { .. } => 1,
        };
        i64::try_from(i128::from(first) + i128::try_from(offset).ok()?).ok()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    pub name: String,
    pub span: Span,
    pub plates: Vec<PlateId>,
    pub value_type: Type,
    pub dimension: Dimension,
    pub support: Support,
    pub kind: NodeKind,
    pub recurrence: Option<Recurrence>,
    pub dependencies: Vec<NodeId>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum NodeKind {
    Computed(Expr),
    Constant(Constant),
    Random {
        distribution: Distribution,
        centred: bool,
    },
    Observed {
        distribution: Distribution,
        observations: Observations,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub enum Constant {
    Expression(Expr),
    Data(Vec<Value>),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Observations {
    Dense(Vec<Value>),
    Sparse(BTreeMap<Vec<usize>, Value>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Recurrence {
    pub plate: PlateId,
    pub initial: Expr,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Type {
    Real,
    Count,
    Bool,
    Level(BTreeSet<LevelId>),
    Correlation(PlateId),
}

impl Type {
    pub const fn numeric(&self) -> bool {
        matches!(self, Self::Real | Self::Count)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Value {
    Real(f64),
    Count(i64),
    Bool(bool),
    Level(LevelId),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Expr {
    pub kind: Expression,
    pub value_type: Type,
    pub dimension: Dimension,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Expression {
    Value(Value),
    PlateIndex(PlateId),
    Reference(Reference),
    Correlation(Reference),
    Unary(Unary, Box<Expr>),
    Binary(Binary, std::sync::Arc<Expr>, std::sync::Arc<Expr>),
    Call(Function, Vec<Expr>),
    Reduce(Reduction, PlateId, Box<Expr>),
    If(Box<Expr>, Box<Expr>, Box<Expr>),
    Match(Box<Expr>, Vec<(LevelId, Expr)>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Function {
    Exp,
    Log,
    Log1p,
    Expm1,
    Sqrt,
    Abs,
    Floor,
    Ceil,
    Logit,
    InvLogit,
    Min,
    Max,
    Clamp,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reduction {
    Sum,
    Prod,
    Mean,
    Min,
    Max,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reference {
    pub node: NodeId,
    pub indices: Vec<Index>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Index {
    Offset(usize),
    Plate(PlateId),
    Previous(PlateId),
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Target {
    pub node: NodeId,
    pub element: Option<Vec<usize>>,
}

#[derive(Clone, Copy)]
enum Name {
    Node(NodeId),
    Plate(PlateId),
    Unit(UnitId),
    Level(LevelId),
}

struct Shell<'a> {
    syntax: &'a syntax::Node,
    plates: Vec<PlateId>,
    good_shape: bool,
    dependencies: Vec<NodeId>,
}

#[derive(Clone, Copy)]
struct Scope<'a> {
    node: Option<NodeId>,
    plates: &'a [PlateId],
    recurrence: Option<(PlateId, &'a Expr)>,
}

struct Checker<'a> {
    names: BTreeMap<&'a str, Name>,
    shells: Vec<Shell<'a>>,
    nodes: Vec<Option<Cow<'a, Node>>>,
    plates: Vec<Plate>,
    units: Vec<String>,
    levels: Vec<String>,
    csv: BTreeMap<&'a str, Result<data::Csv, String>>,
    attachments: &'a Attachments,
    errors: Diagnostics,
}

/// Checks a model using only the supplied in-memory CSV attachments.
///
/// # Errors
/// Returns diagnostics for independent violations in source order.
pub fn check(model: &Model, attachments: &Attachments) -> Result<Graph, Diagnostics> {
    let mut checker = Checker {
        names: BTreeMap::new(),
        shells: Vec::new(),
        nodes: Vec::new(),
        plates: Vec::new(),
        units: Vec::new(),
        levels: Vec::new(),
        csv: BTreeMap::new(),
        attachments,
        errors: explanation::model_violations(model),
    };
    checker.declare(model);
    checker.shape();
    let order = checker.order();
    for &id in &order {
        checker.nodes[id.0] = checker.node(id).map(Cow::Owned);
    }
    let targets = checker.targets(model);
    if !checker.errors.is_empty() {
        checker
            .errors
            .sort_by_key(|diagnostic| diagnostic.span.start);
        return Err(checker.errors);
    }
    let nodes: Vec<_> = checker
        .nodes
        .into_iter()
        .flatten()
        .map(Cow::into_owned)
        .collect();
    let (conditioned, free) = partition(&nodes, &order);
    Ok(Graph {
        nodes,
        plates: checker.plates,
        units: checker.units,
        levels: checker.levels,
        order,
        targets,
        conditioned,
        free,
    })
}

impl<'a> Checker<'a> {
    fn error(&mut self, span: Span, code: Code, message: impl Into<String>) {
        self.errors.push(Diagnostic::new(span, code, message));
    }

    fn refuse<T>(&mut self, span: Span, code: Code, message: impl Into<String>) -> Option<T> {
        self.error(span, code, message);
        None
    }

    fn declare(&mut self, model: &'a Model) {
        for item in &model.items {
            match &item.value {
                Item::Unit(name) => {
                    let id = UnitId(self.units.len());
                    self.declare_name(name, Name::Unit(id));
                    self.units.push(name.value.clone());
                }
                Item::Plate(plate) => {
                    let id = PlateId(self.plates.len());
                    self.declare_name(&plate.name, Name::Plate(id));
                    let (domain, extent) = self.plate_domain(&plate.domain, plate.name.span);
                    self.plates.push(Plate {
                        name: plate.name.value.clone(),
                        domain,
                        extent,
                    });
                }
                Item::Node(node) => {
                    let id = NodeId(self.shells.len());
                    self.declare_name(&node.name, Name::Node(id));
                    self.shells.push(Shell {
                        syntax: node,
                        plates: Vec::new(),
                        good_shape: true,
                        dependencies: Vec::new(),
                    });
                    self.nodes.push(None);
                }
                _ => {}
            }
        }
        for id in 0..self.shells.len() {
            let definition = &self.shells[id].syntax.definition;
            if let Definition::Random { family, .. } | Definition::Observed { family, .. } =
                definition
                && family.family.value == "Categorical"
            {
                for parameter in &family.parameters {
                    let level = &parameter.name;
                    if !matches!(self.names.get(level.value.as_str()), Some(Name::Level(_))) {
                        self.declare_name(level, Name::Level(LevelId(self.levels.len())));
                        self.levels.push(level.value.clone());
                    }
                }
            }
        }
    }

    fn declare_name(&mut self, name: &'a At<String>, referent: Name) {
        match self.names.entry(&name.value) {
            std::collections::btree_map::Entry::Vacant(entry) => {
                entry.insert(referent);
            }
            std::collections::btree_map::Entry::Occupied(_) => {
                self.error(
                    name.span,
                    Code::Duplicate,
                    format!("name already declared: {}", name.value),
                );
            }
        }
    }

    fn shape(&mut self) {
        for i in 0..self.shells.len() {
            let node = self.shells[i].syntax;
            let mut plates = Vec::new();
            for plate in &node.plates {
                if let Some(Name::Plate(id)) = self.names.get(plate.value.as_str()).copied() {
                    if plates.contains(&id) {
                        self.error(
                            plate.span,
                            Code::Duplicate,
                            format!("duplicate plate: {}", plate.value),
                        );
                    } else {
                        plates.push(id);
                    }
                } else {
                    self.error(
                        plate.span,
                        Code::Unknown,
                        format!("unknown plate: {}", plate.value),
                    );
                }
            }
            let mut dependencies = BTreeSet::new();
            definitions(&node.definition, |expr| {
                references(expr, &mut |reference| {
                    if let Some(Name::Node(id)) = self.names.get(reference.name.value.as_str())
                        && id.0 != i
                    {
                        dependencies.insert(*id);
                    }
                });
            });

            let shape_fits = plates.iter().any(|axis| self.plates[axis.0].extent == 0)
                || plates
                    .iter()
                    .try_fold(1usize, |size, axis| {
                        size.checked_mul(self.plates[axis.0].extent)
                    })
                    .is_some();
            if !shape_fits {
                self.error(
                    node.name.span,
                    Code::Shape,
                    "node shape exceeds the addressable element count",
                );
            }
            self.shells[i].good_shape = shape_fits && plates.len() == node.plates.len();
            self.shells[i].plates = plates;
            self.shells[i].dependencies = dependencies.into_iter().collect();
        }
    }

    fn order(&mut self) -> Vec<NodeId> {
        let mut in_degree = Vec::with_capacity(self.shells.len());
        let mut children = vec![Vec::new(); self.shells.len()];
        for (i, shell) in self.shells.iter().enumerate() {
            in_degree.push(shell.dependencies.len());
            for &parent in &shell.dependencies {
                children[parent.0].push(NodeId(i));
            }
        }
        let mut frontier: VecDeque<_> = in_degree
            .iter()
            .enumerate()
            .filter_map(|(i, &n)| (n == 0).then_some(NodeId(i)))
            .collect();
        let mut order = Vec::new();
        while let Some(id) = frontier.pop_front() {
            order.push(id);
            for &child in &children[id.0] {
                in_degree[child.0] -= 1;
                if in_degree[child.0] == 0 {
                    frontier.push_back(child);
                }
            }
        }
        for (i, &degree) in in_degree.iter().enumerate() {
            if degree != 0 {
                self.error(
                    self.shells[i].syntax.name.span,
                    Code::Cycle,
                    "dependency cycle or downstream of a cycle",
                );
            }
        }
        order
    }

    fn node(&mut self, id: NodeId) -> Option<Node> {
        let Shell {
            syntax,
            plates,
            good_shape,
            dependencies,
        } = &self.shells[id.0];
        let syntax = *syntax;
        let (plates, dependencies, good_shape) =
            (plates.clone(), dependencies.clone(), *good_shape);
        let span = syntax.name.span;
        let recurrence_result = self.recurrence(id, syntax, &plates).ok();
        let recurrence = recurrence_result.as_ref().and_then(Option::as_ref);
        let scope = Scope {
            node: Some(id),
            plates: &plates,
            recurrence: recurrence.map(|r| (r.plate, &r.initial)),
        };
        let (kind, value_type, dimension, support) = match &syntax.definition {
            Definition::Computed { expression, .. } => {
                let value = self.expr(scope, expression)?;
                let value_type = value.value_type.clone();
                let dimension = value.dimension.clone();
                let support = Support::Computed;
                let is_constant = dependencies.is_empty() && recurrence.is_none();
                let kind = if is_constant {
                    NodeKind::Constant(Constant::Expression(value))
                } else {
                    NodeKind::Computed(value)
                };
                (kind, value_type, dimension, support)
            }
            Definition::Constant(data) => {
                let data = self.dataset(&plates, data, None)?;
                let Observations::Dense(values) = data.values else {
                    return self.refuse(span, Code::Shape, "computed data must fill the node");
                };
                (
                    NodeKind::Constant(Constant::Data(values)),
                    data.value_type,
                    data.dimension,
                    Support::Computed,
                )
            }
            Definition::Random {
                family, centred, ..
            } => {
                let family = self.family(scope, family)?;
                (
                    NodeKind::Random {
                        distribution: family.distribution,
                        centred: *centred,
                    },
                    family.value_type,
                    family.dimension,
                    family.support,
                )
            }
            Definition::Observed { family, data } => {
                let checked_family = self.family(scope, family);
                let observations = self.dataset(&plates, data, checked_family.as_ref());
                let (family, data) = (checked_family?, observations?);
                self.observed(syntax, &family, &data);
                (
                    NodeKind::Observed {
                        distribution: family.distribution,
                        observations: data.values,
                    },
                    family.value_type,
                    family.dimension,
                    family.support,
                )
            }
        };
        let recurrence = recurrence_result?;
        if let Some(recurrence) = &recurrence {
            if recurrence.initial.value_type != value_type {
                self.error(
                    recurrence.initial.span,
                    Code::Type,
                    "initial value has the wrong type",
                );
            }
            if recurrence.initial.dimension != dimension {
                self.error(
                    recurrence.initial.span,
                    Code::Dimension,
                    "initial value has the wrong dimension",
                );
            }
            if matches!(
                support,
                Support::Simplex(_) | Support::Correlation(_) | Support::Multivariate(_)
            ) {
                self.error(span, Code::Recurrence, "a joint family cannot recur");
            }
        }
        good_shape.then(|| Node {
            name: syntax.name.value.clone(),
            span,
            plates,
            value_type,
            dimension,
            support,
            kind,
            recurrence,
            dependencies,
        })
    }

    fn recurrence(
        &mut self,
        id: NodeId,
        node: &syntax::Node,
        plates: &[PlateId],
    ) -> Result<Option<Recurrence>, ()> {
        let initial = match &node.definition {
            Definition::Computed { initial, .. } | Definition::Random { initial, .. } => {
                initial.as_ref()
            }
            _ => None,
        };
        let mut lag = None;
        let mut bad = false;
        definitions(&node.definition, |expr| {
            references(expr, &mut |reference| {
                if reference.name != node.name {
                    return;
                }
                let mut axis = None;
                let aligned = reference.indices.len() == plates.len()
                    && reference.indices.iter().zip(plates).all(|(index, &plate)| {
                        let name = &self.plates[plate.0].name;
                        match &index.value {
                            syntax::Index::Plate(p) => p == name,
                            syntax::Index::Previous(p)
                                if p == name
                                    && axis.is_none()
                                    && matches!(
                                        self.plates[plate.0].domain,
                                        PlateDomain::Range { .. }
                                    ) =>
                            {
                                axis = Some(plate);
                                true
                            }
                            _ => false,
                        }
                    });
                if let Some(axis) = axis
                    .filter(|axis| aligned && initial.is_some() && lag.is_none_or(|p| p == *axis))
                {
                    lag = Some(axis);
                } else {
                    bad = true;
                    self.error(
                        reference.name.span,
                        Code::Recurrence,
                        "self-reference must lag one range plate with an initial value",
                    );
                }
            });
        });
        if bad {
            return Err(());
        }
        match (initial, lag) {
            (None, None) => Ok(None),
            (Some(initial), Some(plate)) => {
                let outer: Vec<_> = plates
                    .iter()
                    .copied()
                    .filter(|&axis| axis != plate)
                    .collect();
                let scope = Scope {
                    node: Some(id),
                    plates: &outer,
                    recurrence: None,
                };
                let initial = self.expr(scope, initial).ok_or(())?;
                Ok(Some(Recurrence { plate, initial }))
            }
            (Some(initial), None) => {
                self.error(
                    initial.span,
                    Code::Recurrence,
                    "initial value requires a lagged self-reference",
                );
                Err(())
            }
            (None, Some(_)) => Err(()),
        }
    }

    fn targets(&mut self, model: &Model) -> Vec<Target> {
        let mut targets = Vec::new();
        let mut seen = BTreeSet::new();
        for item in &model.items {
            let Item::Target(reference) = &item.value else {
                continue;
            };
            let Some(Name::Node(node)) = self.names.get(reference.name.value.as_str()).copied()
            else {
                self.error(
                    reference.name.span,
                    Code::Unknown,
                    format!("unknown target: {}", reference.name.value),
                );
                continue;
            };

            if self.nodes[node.0]
                .as_ref()
                .is_some_and(|node| matches!(node.value_type, Type::Correlation(_)))
            {
                self.error(
                    reference.name.span,
                    Code::Type,
                    "an LKJ node is only an MvNormal corr argument",
                );
                continue;
            }
            let element = if reference.indices.is_empty() {
                None
            } else {
                let axes = self.shells[node.0].plates.clone();
                let coordinates = reference
                    .indices
                    .iter()
                    .map(|index| match index.value {
                        syntax::Index::At(n) => Some(At::new(index.span, n)),
                        _ => {
                            self.refuse(index.span, Code::Scope, "target indices must be integers")
                        }
                    })
                    .collect::<Option<Vec<_>>>();
                let Some(element) = coordinates
                    .and_then(|coord| self.coordinates(&axes, &coord, reference.name.span))
                else {
                    continue;
                };
                Some(element)
            };
            let target = Target { node, element };
            if seen.insert(target.clone()) {
                targets.push(target);
            } else {
                self.error(
                    reference.name.span,
                    Code::Duplicate,
                    format!("duplicate target: {reference}"),
                );
            }
        }
        targets
    }
}

fn partition(nodes: &[Node], order: &[NodeId]) -> (BTreeSet<NodeId>, BTreeSet<NodeId>) {
    let mut ancestors = BTreeSet::new();
    let mut conditioned = BTreeSet::new();
    let mut free = BTreeSet::new();
    for &id in order.iter().rev() {
        let node = &nodes[id.0];
        let observed = matches!(node.kind, NodeKind::Observed { .. });
        if observed || ancestors.contains(&id) {
            ancestors.extend(node.dependencies.iter().copied());
            if observed || matches!(node.kind, NodeKind::Random { .. }) {
                conditioned.insert(id);
            }
        } else if matches!(node.kind, NodeKind::Random { .. }) {
            free.insert(id);
        }
    }
    (conditioned, free)
}

fn definitions(definition: &Definition, mut visit: impl FnMut(&syntax::Expr)) {
    match definition {
        Definition::Computed {
            expression,
            initial,
        } => {
            visit(expression);
            if let Some(initial) = initial {
                visit(initial);
            }
        }
        Definition::Constant(data) => {
            if let Some(unit) = &data.value.unit {
                visit(unit);
            }
        }
        Definition::Random {
            family, initial, ..
        } => {
            for parameter in &family.parameters {
                visit(&parameter.expression);
            }
            if let Some(initial) = initial {
                visit(initial);
            }
        }
        Definition::Observed { family, data } => {
            for parameter in &family.parameters {
                visit(&parameter.expression);
            }
            if let Some(unit) = &data.value.unit {
                visit(unit);
            }
        }
    }
}

fn references(expr: &syntax::Expr, visit: &mut impl FnMut(&syntax::Reference)) {
    use syntax::Expression as E;
    match &expr.value {
        E::Reference(reference) => visit(reference),
        E::Unary(_, value) | E::Reduce(_, _, value) => references(value, visit),
        E::Binary(_, left, right) => {
            references(left, visit);
            references(right, visit);
        }
        E::Call(_, arguments) => {
            for argument in arguments {
                references(argument, visit);
            }
        }
        E::If(condition, yes, no) => {
            references(condition, visit);
            references(yes, visit);
            references(no, visit);
        }
        E::Match(subject, arms) => {
            references(subject, visit);
            for (_, arm) in arms {
                references(arm, visit);
            }
        }
        E::Literal(_) => {}
    }
}
