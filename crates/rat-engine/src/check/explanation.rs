use super::{At, Code, Definition, Diagnostic, Diagnostics, Item, Model, Span, definitions};
use crate::syntax::{Basis, DataValues, Expression, Literal, Node};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextCap {
    pub words: usize,
    pub required: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Explanation {
    Question,
    Gloss,
    Because,
    Source,
    Omission,
    Gambit,
}

impl Explanation {
    pub const fn cap(self) -> TextCap {
        let words = match self {
            Self::Question | Self::Because => 30,
            Self::Gloss | Self::Source => 12,
            Self::Omission | Self::Gambit => 15,
        };
        TextCap {
            words,
            required: true,
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Question => "question",
            Self::Gloss => "gloss",
            Self::Because => "because",
            Self::Source => "source label",
            Self::Omission => "omission",
            Self::Gambit => "Gambit description",
        }
    }
}

pub fn explanation(kind: Explanation, text: &str, span: Span) -> Diagnostics {
    text_violations(kind.cap(), text, kind.label(), span)
}

/// Returns every missing-text, word and character violation.
pub fn text_violations(cap: TextCap, text: &str, label: &str, span: Span) -> Diagnostics {
    let words = text.split_whitespace().count();
    let characters = text.chars().count();
    let max_chars = cap.words.saturating_mul(10);
    let mut violations = Vec::new();
    if cap.required && words == 0 {
        violations.push(Diagnostic::new(
            span,
            Code::Missing,
            format!("{label} is required"),
        ));
    }
    if words > cap.words {
        violations.push(Diagnostic::new(
            span,
            Code::ExplanationWords,
            format!("{label} has {words} words; limit {}", cap.words),
        ));
    }
    if characters > max_chars {
        violations.push(Diagnostic::new(
            span,
            Code::ExplanationCharacters,
            format!("{label} has {characters} characters; limit {max_chars}"),
        ));
    }
    violations
}

pub(super) fn model_violations(model: &Model) -> Diagnostics {
    let mut result = Vec::new();
    let mut questions = 0;
    let mut omissions = 0;
    let mut targets = 0;
    let mut nodes = 0;
    for item in &model.items {
        match &item.value {
            Item::Question(text) => {
                questions += 1;
                if questions > 1 {
                    result.push(Diagnostic::new(
                        text.span,
                        Code::Duplicate,
                        "one question is allowed",
                    ));
                }
                result.extend(explanation(Explanation::Question, &text.value, text.span));
            }
            Item::Node(node) => {
                nodes += 1;
                result.extend(node_violations(node));
            }
            Item::Omit(text) => {
                omissions += 1;
                result.extend(explanation(Explanation::Omission, &text.value, text.span));
                if omissions > 12 {
                    result.push(Diagnostic::new(
                        text.span,
                        Code::ExplanationCount,
                        "at most 12 omissions",
                    ));
                }
            }
            Item::Target(_) => targets += 1,
            _ => {}
        }
    }
    for (count, text) in [
        (questions, "question"),
        (nodes, "node"),
        (targets, "target"),
    ] {
        if count == 0 {
            result.push(Diagnostic::new(
                Span::default(),
                Code::Missing,
                format!("{text} is required"),
            ));
        }
    }
    result
}

fn node_violations(node: &Node) -> Diagnostics {
    let span = node.name.span;
    let explain = |kind, text: Option<&At<String>>| {
        explanation(
            kind,
            text.map_or("", |t| t.value.as_str()),
            text.map_or(span, |t| t.span),
        )
    };
    let mut result = explain(Explanation::Gloss, node.annotations.gloss.as_ref());
    let mut required = matches!(node.definition, Definition::Observed { .. });
    if let Definition::Constant(data) = &node.definition
        && let DataValues::List(values) = &data.value.values
    {
        required |= values.iter().any(|literal| nontrivial(&literal.value));
    }
    definitions(&node.definition, |expr| {
        required |= supplies_number(expr);
    });
    let because = node.annotations.because.as_ref();
    if required || because.is_some() {
        result.extend(explain(
            Explanation::Because,
            because.map(|because| &because.text),
        ));
    }
    let base_rate = matches!(&node.definition, Definition::Random { family, .. } | Definition::Observed { family, .. }
        if family.family.value == "BaseRate");
    if (base_rate || because.is_some_and(|b| matches!(b.basis, Basis::Data | Basis::Reference)))
        && node.annotations.sources.is_empty()
    {
        result.push(Diagnostic::new(
            span,
            Code::Missing,
            "data and reference classes require a source",
        ));
    }
    for (index, source) in node.annotations.sources.iter().enumerate() {
        result.extend(explain(Explanation::Source, Some(&source.label)));
        if index >= 5 {
            result.push(Diagnostic::new(
                source.label.span,
                Code::ExplanationCount,
                "at most 5 sources per node",
            ));
        }
    }
    result
}

fn nontrivial(literal: &Literal) -> bool {
    matches!(literal, Literal::Number(n) if n.abs().to_bits() != 0 && n.to_bits() != 1.0f64.to_bits())
}

fn supplies_number(expr: &crate::syntax::Expr) -> bool {
    match &expr.value {
        Expression::Literal(literal) => nontrivial(literal),
        Expression::Reference(_) => false,
        Expression::Unary(crate::syntax::Unary::Negate, child) => {
            matches!(child.value, Expression::Literal(Literal::Number(n)) if n.to_bits() == 1.0f64.to_bits())
                || supplies_number(child)
        }
        Expression::Unary(_, child) | Expression::Reduce(_, _, child) => supplies_number(child),
        Expression::Binary(_, left, right) => supplies_number(left) || supplies_number(right),
        Expression::Call(_, args) => args.iter().any(supplies_number),
        Expression::If(condition, yes, no) => {
            supplies_number(condition) || supplies_number(yes) || supplies_number(no)
        }
        Expression::Match(subject, arms) => {
            supplies_number(subject) || arms.iter().any(|(_, arm)| supplies_number(arm))
        }
    }
}
