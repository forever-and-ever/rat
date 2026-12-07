use std::borrow::Cow;
use std::collections::BTreeMap;

use super::{Checker, Dimension, Expr, Graph, LevelId, Name, NodeId, PlateId, Scope, UnitId};
use crate::syntax::{self, At, Code, Diagnostic, Diagnostics, Span};

const ROOT: Scope<'static> = Scope {
    node: None,
    plates: &[],
    recurrence: None,
};

#[derive(Clone, Debug, PartialEq)]
pub struct Query {
    pub statistic: Statistic,
    pub condition: Option<Expr>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Statistic {
    Summary(Expr),
    Probability(Expr),
    Mean(Expr),
    Deviation(Expr),
    Quantile(Expr, Vec<f64>),
    Correlation(Expr, Expr),
}

impl Statistic {
    pub fn dimension(&self) -> Dimension {
        match self {
            Self::Summary(expr)
            | Self::Mean(expr)
            | Self::Deviation(expr)
            | Self::Quantile(expr, _) => expr.dimension.clone(),
            Self::Probability(_) | Self::Correlation(_, _) => Dimension::default(),
        }
    }
}

/// Resolves a query against a checked graph.
///
/// # Errors
/// Returns diagnostics for invalid expressions, indices and probabilities.
pub fn check_query(graph: &Graph, query: &syntax::Query) -> Result<Query, Diagnostics> {
    let attachments = BTreeMap::new();
    let mut checker = query_checker(graph, &attachments);
    let result = match query {
        syntax::Query::Reference(reference) => {
            let span = reference.name.span;
            let expression = At::new(span, syntax::Expression::Reference(reference.clone()));
            checker.query_number(&expression).map(|expr| Query {
                statistic: Statistic::Summary(expr),
                condition: None,
            })
        }
        syntax::Query::Statistic {
            statistic,
            condition,
        } => {
            let statistic = checker.query_statistic(statistic);
            let has_condition = condition.is_some();
            let condition = condition
                .as_ref()
                .and_then(|condition| checker.query_boolean(condition));
            statistic
                .filter(|_| !has_condition || condition.is_some())
                .map(|statistic| Query {
                    statistic,
                    condition,
                })
        }
    };
    finish(result, checker.errors)
}

/// Resolves a numeric scalar expression for a readout.
///
/// # Errors
/// Returns diagnostics for invalid or nonnumeric expressions.
pub fn check_read_expression(
    graph: &Graph,
    expression: &syntax::Expr,
) -> Result<Expr, Diagnostics> {
    let attachments = BTreeMap::new();
    let mut checker = query_checker(graph, &attachments);
    let result = checker.query_number(expression);
    finish(result, checker.errors)
}

fn finish<T>(result: Option<T>, mut issues: Diagnostics) -> Result<T, Diagnostics> {
    if issues.is_empty() {
        return result.ok_or_else(|| {
            vec![Diagnostic::new(
                Span::default(),
                Code::Type,
                "cannot resolve the readout expression",
            )]
        });
    }
    issues.sort_by_key(|issue| issue.span.start);
    Err(issues)
}

fn query_checker<'a>(graph: &'a Graph, attachments: &'a super::Attachments) -> Checker<'a> {
    let names = graph
        .nodes
        .iter()
        .enumerate()
        .map(|(i, node)| (node.name.as_str(), Name::Node(NodeId(i))))
        .chain(
            graph
                .plates
                .iter()
                .enumerate()
                .map(|(i, plate)| (plate.name.as_str(), Name::Plate(PlateId(i)))),
        )
        .chain(
            graph
                .units
                .iter()
                .enumerate()
                .map(|(i, name)| (name.as_str(), Name::Unit(UnitId(i)))),
        )
        .chain(
            graph
                .levels
                .iter()
                .enumerate()
                .map(|(i, name)| (name.as_str(), Name::Level(LevelId(i)))),
        )
        .collect();
    Checker {
        names,
        shells: Vec::new(),
        nodes: graph
            .nodes
            .iter()
            .map(|node| Some(Cow::Borrowed(node)))
            .collect(),
        plates: graph.plates.clone(),
        units: Vec::new(),
        levels: graph.levels.clone(),
        csv: BTreeMap::new(),
        attachments,
        errors: Vec::new(),
    }
}

impl Checker<'_> {
    fn query_number(&mut self, syntax: &syntax::Expr) -> Option<Expr> {
        let expr = self.expr(ROOT, syntax)?;
        self.numeric(&expr)?;
        Some(expr)
    }

    fn query_boolean(&mut self, syntax: &syntax::Expr) -> Option<Expr> {
        let expr = self.expr(ROOT, syntax)?;
        self.boolean(&expr)?;
        Some(expr)
    }

    fn query_statistic(&mut self, statistic: &syntax::Statistic) -> Option<Statistic> {
        match statistic {
            syntax::Statistic::Probability(expr) => {
                self.query_boolean(expr).map(Statistic::Probability)
            }
            syntax::Statistic::Mean(expr) => self.query_number(expr).map(Statistic::Mean),
            syntax::Statistic::Deviation(expr) => self.query_number(expr).map(Statistic::Deviation),
            syntax::Statistic::Correlation(x, y) => {
                let (x, y) = (self.query_number(x), self.query_number(y));
                Some(Statistic::Correlation(x?, y?))
            }
            syntax::Statistic::Quantile(expr, probabilities) => {
                let expr = self.query_number(expr);
                let probabilities: Vec<_> = probabilities
                    .iter()
                    .filter_map(|p| {
                        if (0.0..=1.0).contains(&p.value) {
                            Some(p.value)
                        } else {
                            self.refuse(p.span, Code::Support, "probability must lie in [0, 1]")
                        }
                    })
                    .collect();
                if probabilities.is_empty() {
                    return self.refuse(
                        Span::default(),
                        Code::Missing,
                        "quantile needs a probability",
                    );
                }
                Some(Statistic::Quantile(expr?, probabilities))
            }
        }
    }
}
