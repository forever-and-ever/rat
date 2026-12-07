//! Source syntax, canonical text and pure model edits.
//!
//! Spans index the input that supplied a construct. Edits preserve those
//! spans; printing and reparsing the result rebases them onto one source.

mod edit;
mod lex;
mod parse;
mod print;

use std::fmt::{self, Display, Formatter};

pub use edit::{Edit, adopt, apply, edit};
pub use parse::{
    parse, parse_expression, parse_node, parse_operation, parse_operations, parse_plate,
    parse_query, parse_reference,
};
pub use print::print;

/// Byte interval and one-based line and Unicode-scalar column of its start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
    pub line: usize,
    pub column: usize,
}

impl Default for Span {
    fn default() -> Self {
        Self {
            start: 0,
            end: 0,
            line: 1,
            column: 1,
        }
    }
}

impl Span {
    fn through(self, last: Self) -> Self {
        Self {
            end: last.end,
            ..self
        }
    }
}

#[derive(Clone, Debug)]
pub struct At<T> {
    pub span: Span,
    pub value: T,
}

impl<T: PartialEq> PartialEq for At<T> {
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
    }
}

impl<T: Eq> Eq for At<T> {}

impl<T> At<T> {
    pub const fn new(span: Span, value: T) -> Self {
        Self { span, value }
    }

    pub fn map<U>(self, f: impl FnOnce(T) -> U) -> At<U> {
        At::new(self.span, f(self.value))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Code {
    Token,
    Syntax,
    Number,
    Edit,
    Missing,
    Duplicate,
    Unknown,
    ExplanationWords,
    ExplanationCharacters,
    ExplanationCount,
    Type,
    Dimension,
    Shape,
    Scope,
    Cycle,
    Recurrence,
    Family,
    Parameter,
    Support,
    Attachment,
    Quantiles,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diagnostic {
    pub span: Span,
    pub code: Code,
    pub message: String,
}

impl Diagnostic {
    pub fn new(span: Span, code: Code, message: impl Into<String>) -> Self {
        Self {
            span,
            code,
            message: message.into(),
        }
    }
}

impl Display for Diagnostic {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}:{}: {}",
            self.span.line, self.span.column, self.message
        )
    }
}

impl std::error::Error for Diagnostic {}

pub type Diagnostics = Vec<Diagnostic>;

#[derive(Clone, Debug, Default)]
pub struct Model {
    pub items: Vec<At<Item>>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Item {
    Question(At<String>),
    Unit(At<String>),
    Plate(Plate),
    Node(Box<Node>),
    Target(Reference),
    Omit(At<String>),
}

impl Item {
    const fn rank(&self) -> u8 {
        match self {
            Self::Question(_) => 0,
            Self::Unit(_) => 1,
            Self::Plate(_) => 2,
            Self::Node(_) => 3,
            Self::Target(_) => 4,
            Self::Omit(_) => 5,
        }
    }
}

impl PartialEq for Model {
    fn eq(&self, other: &Self) -> bool {
        (0..6).all(|rank| {
            self.items
                .iter()
                .filter(|item| item.value.rank() == rank)
                .eq(other.items.iter().filter(|item| item.value.rank() == rank))
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plate {
    pub name: At<String>,
    pub domain: PlateDomain,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlateDomain {
    Range { first: i64, last: i64 },
    Rows(At<String>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    pub name: At<String>,
    pub plates: Vec<At<String>>,
    pub definition: Definition,
    pub annotations: Annotations,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Definition {
    Computed {
        expression: Expr,
        initial: Option<Expr>,
    },
    Constant(Data),
    Random {
        family: Distribution,
        centred: bool,
        initial: Option<Expr>,
    },
    Observed {
        family: Distribution,
        data: Data,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Distribution {
    pub family: At<String>,
    pub parameters: Vec<Parameter>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Parameter {
    pub name: At<String>,
    pub expression: Expr,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Annotations {
    pub gloss: Option<At<String>>,
    pub because: Option<Because>,
    pub sources: Vec<Source>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Because {
    pub text: At<String>,
    pub basis: Basis,
    pub author: Asserter,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Basis {
    Data,
    Reference,
    Judgment,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Asserter {
    Owner,
    Agent,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Source {
    pub label: At<String>,
    pub url: Option<At<String>>,
}

pub type Expr = At<Expression>;

#[derive(Clone, Debug, PartialEq)]
pub enum Expression {
    Literal(Literal),
    Reference(Reference),
    Unary(Unary, Box<Expr>),
    Binary(Binary, Box<Expr>, Box<Expr>),
    Call(At<String>, Vec<Expr>),
    Reduce(At<String>, At<String>, Box<Expr>),
    If(Box<Expr>, Box<Expr>, Box<Expr>),
    Match(Box<Expr>, Vec<(At<String>, Expr)>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unary {
    Negate,
    Not,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Binary {
    Power,
    Multiply,
    Divide,
    Add,
    Subtract,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
    Equal,
    NotEqual,
    And,
    Or,
}

impl Binary {
    const fn precedence(self) -> u8 {
        match self {
            Self::Power => 8,
            Self::Multiply | Self::Divide => 6,
            Self::Add | Self::Subtract => 5,
            Self::Less
            | Self::LessEqual
            | Self::Greater
            | Self::GreaterEqual
            | Self::Equal
            | Self::NotEqual => 4,
            Self::And => 3,
            Self::Or => 2,
        }
    }

    const fn comparison(self) -> bool {
        self.precedence() == 4
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reference {
    pub name: At<String>,
    pub indices: Vec<At<Index>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Index {
    At(i64),
    Plate(String),
    Previous(String),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Literal {
    Number(f64),
    Bool(bool),
    Level(String),
}

pub type Data = At<DataValue>;

#[derive(Clone, Debug, PartialEq)]
pub struct DataValue {
    pub values: DataValues,
    pub unit: Option<Expr>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum DataValues {
    Scalar(At<Literal>),
    List(Vec<At<Literal>>),
    Column {
        attachment: At<String>,
        column: At<String>,
    },
    Elements(Vec<(Vec<At<i64>>, At<Literal>)>),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Operation {
    Set(Reference, Expr),
    Prior(At<String>, Distribution),
    Observe(Reference, Data),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Query {
    Reference(Reference),
    Statistic {
        statistic: Box<Statistic>,
        condition: Option<Expr>,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub enum Statistic {
    Probability(Expr),
    Mean(Expr),
    Deviation(Expr),
    Quantile(Expr, Vec<At<f64>>),
    Correlation(Expr, Expr),
}
