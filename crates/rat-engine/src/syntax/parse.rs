use super::lex::{Punct, Token, lex, valid_name};
use super::{
    Annotations, Asserter, At, Basis, Because, Binary, Code, Data, DataValue, DataValues,
    Definition, Diagnostic, Diagnostics, Distribution, Expr, Expression, Index, Item, Literal,
    Model, Node, Operation, Parameter, Plate, PlateDomain, Query, Reference, Source, Span,
    Statistic, Unary,
};

type Parsed<T> = Result<T, Diagnostic>;

struct Parser<'a> {
    tokens: Vec<At<Token<'a>>>,
    cursor: usize,
    depth: u8,
    terms: usize,
}

/// Parses model items, leaving structural and semantic requirements to the checker.
///
/// # Errors
/// Returns lexical and syntax diagnostics in source order.
pub fn parse(source: &str) -> Result<Model, Diagnostics> {
    let (tokens, mut errors) = lex(source);
    let mut parser = Parser {
        tokens,
        cursor: 0,
        depth: 0,
        terms: 0,
    };
    let mut items = Vec::new();
    while !parser.end() {
        let start = parser.peek().span;
        let cursor = parser.cursor;
        match parser.item() {
            Ok(item) => items.push(At::new(start.through(parser.previous()), item)),
            Err(error) => {
                errors.push(error);
                if parser.cursor == cursor {
                    parser.bump();
                }
                parser.recover(start.line);
            }
        }
    }
    finish(errors, Model { items })
}

/// Parses one annotated node statement.
///
/// # Errors
/// Returns lexical or syntax diagnostics.
pub fn parse_node(source: &str) -> Result<At<Node>, Diagnostics> {
    single(source, |p| p.located(Parser::node))
}

/// Parses one plate statement, including its leading keyword.
///
/// # Errors
/// Returns lexical or syntax diagnostics.
pub fn parse_plate(source: &str) -> Result<At<Plate>, Diagnostics> {
    single(source, |p| p.located(Parser::plate))
}

/// Parses one reference.
///
/// # Errors
/// Returns lexical or syntax diagnostics.
pub fn parse_reference(source: &str) -> Result<Reference, Diagnostics> {
    single(source, Parser::reference)
}

/// Parses one expression.
///
/// # Errors
/// Returns lexical or syntax diagnostics.
pub fn parse_expression(source: &str) -> Result<Expr, Diagnostics> {
    single(source, Parser::expression)
}

/// Parses one Gambit operation.
///
/// # Errors
/// Returns lexical or syntax diagnostics.
pub fn parse_operation(source: &str) -> Result<At<Operation>, Diagnostics> {
    single(source, |p| p.located(Parser::operation))
}

/// Parses a whitespace-separated list of Gambit operations.
///
/// # Errors
/// Returns lexical or syntax diagnostics.
pub fn parse_operations(source: &str) -> Result<Vec<At<Operation>>, Diagnostics> {
    single(source, |p| {
        let mut operations = Vec::new();
        while !p.end() {
            operations.push(p.located(Parser::operation)?);
        }
        Ok(operations)
    })
}

/// Parses one query.
///
/// # Errors
/// Returns lexical or syntax diagnostics.
pub fn parse_query(source: &str) -> Result<Query, Diagnostics> {
    single(source, Parser::query)
}

fn single<'a, T>(
    source: &'a str,
    read: impl FnOnce(&mut Parser<'a>) -> Parsed<T>,
) -> Result<T, Diagnostics> {
    let (tokens, mut errors) = lex(source);
    let mut parser = Parser {
        tokens,
        cursor: 0,
        depth: 0,
        terms: 0,
    };
    match read(&mut parser) {
        Ok(value) => {
            if !parser.end() {
                errors.push(parser.error(Code::Syntax, "unexpected trailing token"));
            }
            finish(errors, value)
        }
        Err(error) => {
            errors.push(error);
            Err(ordered(errors))
        }
    }
}

fn finish<T>(errors: Diagnostics, value: T) -> Result<T, Diagnostics> {
    if errors.is_empty() {
        Ok(value)
    } else {
        Err(ordered(errors))
    }
}

fn ordered(mut errors: Diagnostics) -> Diagnostics {
    errors.sort_by_key(|error| error.span.start);
    errors
}

impl<'a> Parser<'a> {
    fn item(&mut self) -> Parsed<Item> {
        if self.word("question") {
            self.string().map(Item::Question)
        } else if self.word("unit") {
            self.name().map(Item::Unit)
        } else if self.at_word("plate") {
            self.plate().map(Item::Plate)
        } else if self.word("target") {
            self.reference().map(Item::Target)
        } else if self.word("omit") {
            self.string().map(Item::Omit)
        } else {
            self.node().map(|node| Item::Node(Box::new(node)))
        }
    }

    fn plate(&mut self) -> Parsed<Plate> {
        self.require_word("plate")?;
        let name = self.name()?;
        self.require(Punct::Assign)?;
        let domain = if self.word("rows") {
            self.require(Punct::LeftParen)?;
            let attachment = self.string()?;
            self.require(Punct::RightParen)?;
            PlateDomain::Rows(attachment)
        } else {
            let first = self.integer()?.value;
            self.require(Punct::Range)?;
            PlateDomain::Range {
                first,
                last: self.integer()?.value,
            }
        };
        Ok(Plate { name, domain })
    }

    fn node(&mut self) -> Parsed<Node> {
        let name = self.name()?;
        let plates = if self.take(Punct::LeftBracket) {
            self.list(Punct::RightBracket, false, Parser::name)?
        } else {
            Vec::new()
        };
        let definition = if self.take(Punct::Tilde) {
            let family = self.distribution()?;
            if self.take(Punct::Assign) {
                Definition::Observed {
                    family,
                    data: self.data()?,
                }
            } else {
                let centred = self.word("centred");
                let initial = self.initial()?;
                Definition::Random {
                    family,
                    centred,
                    initial,
                }
            }
        } else {
            self.require(Punct::Assign)?;
            if self.at(Punct::LeftBracket) || self.at_word("column") {
                Definition::Constant(self.data()?)
            } else {
                let expression = self.expression()?;
                let initial = self.initial()?;
                Definition::Computed {
                    expression,
                    initial,
                }
            }
        };
        let gloss = self.word("gloss").then(|| self.string()).transpose()?;
        let because = self.word("because").then(|| self.because()).transpose()?;
        let mut sources = Vec::new();
        while self.word("source") {
            let label = self.string()?;
            let url = matches!(self.peek().value, Token::String(_))
                .then(|| self.string())
                .transpose()?;
            sources.push(Source { label, url });
        }
        Ok(Node {
            name,
            plates,
            definition,
            annotations: Annotations {
                gloss,
                because,
                sources,
            },
        })
    }

    fn distribution(&mut self) -> Parsed<Distribution> {
        let span = self.peek().span;
        let Token::Family(word) = self.peek().value else {
            return Err(self.error(Code::Syntax, "expected a family"));
        };
        self.bump();
        self.require(Punct::LeftParen)?;
        let parameters = self.list(Punct::RightParen, true, |p| {
            let name = p.name()?;
            p.require(Punct::Colon)?;
            Ok(Parameter {
                name,
                expression: p.expression()?,
            })
        })?;
        Ok(Distribution {
            family: At::new(span, word.to_owned()),
            parameters,
        })
    }

    fn initial(&mut self) -> Parsed<Option<Expr>> {
        self.word("from").then(|| self.expression()).transpose()
    }

    fn because(&mut self) -> Parsed<Because> {
        let text = self.string()?;
        let basis = if self.word("data") {
            Basis::Data
        } else if self.word("reference") {
            Basis::Reference
        } else if self.word("judgment") {
            Basis::Judgment
        } else {
            return Err(self.error(Code::Syntax, "expected data, reference or judgment"));
        };
        self.require_word("by")?;
        let author = if self.word("owner") {
            Asserter::Owner
        } else if self.word("agent") {
            Asserter::Agent
        } else {
            return Err(self.error(Code::Syntax, "expected owner or agent"));
        };
        Ok(Because {
            text,
            basis,
            author,
        })
    }

    fn data(&mut self) -> Parsed<Data> {
        self.located(|p| {
            let values = if p.take(Punct::LeftBracket) {
                DataValues::List(p.list(Punct::RightBracket, false, Parser::literal)?)
            } else if p.take(Punct::LeftBrace) {
                DataValues::Elements(p.list(Punct::RightBrace, false, |p| {
                    p.require(Punct::LeftBracket)?;
                    let indices = p.list(Punct::RightBracket, false, Parser::integer)?;
                    p.require(Punct::Colon)?;
                    Ok((indices, p.literal()?))
                })?)
            } else if p.word("column") {
                p.require(Punct::LeftParen)?;
                let attachment = p.string()?;
                p.require(Punct::Comma)?;
                let column = p.string()?;
                p.require(Punct::RightParen)?;
                DataValues::Column { attachment, column }
            } else {
                DataValues::Scalar(p.literal()?)
            };
            let unit = p.take(Punct::Star).then(|| p.expression()).transpose()?;
            Ok(DataValue { values, unit })
        })
    }

    fn literal(&mut self) -> Parsed<At<Literal>> {
        self.located(|p| {
            if p.word("true") {
                Ok(Literal::Bool(true))
            } else if p.word("false") {
                Ok(Literal::Bool(false))
            } else if matches!(p.peek().value, Token::Number(_)) || p.at(Punct::Minus) {
                let sign = if p.take(Punct::Minus) { -1.0 } else { 1.0 };
                p.number().map(|n| Literal::Number(sign * n.value))
            } else {
                p.name().map(|name| Literal::Level(name.value))
            }
        })
    }

    fn expression(&mut self) -> Parsed<Expr> {
        self.pratt(0)
    }

    fn pratt(&mut self, minimum: u8) -> Parsed<Expr> {
        if self.depth >= 128 {
            return Err(self.error(Code::Syntax, "expression nesting exceeds 128"));
        }

        if self.depth == 0 {
            self.terms = 0;
        }
        self.terms += 1;
        if self.terms > 512 {
            return Err(self.error(Code::Syntax, "expression exceeds 512 terms"));
        }
        self.depth += 1;
        let result = self.pratt_inner(minimum);
        self.depth -= 1;
        result
    }

    fn pratt_inner(&mut self, minimum: u8) -> Parsed<Expr> {
        let mut left = if self.at(Punct::Minus) || self.at(Punct::Bang) {
            self.located(|p| {
                let op = if p.take(Punct::Minus) {
                    Unary::Negate
                } else {
                    p.bump();
                    Unary::Not
                };
                Ok(Expression::Unary(op, Box::new(p.pratt(7)?)))
            })?
        } else {
            self.atom()?
        };
        let mut comparison = false;
        while let Some(operator) = self.operator() {
            let precedence = operator.precedence();
            if precedence < minimum {
                break;
            }
            if operator.comparison() && comparison {
                return Err(self.error(Code::Syntax, "comparisons do not associate"));
            }
            self.bump();
            let right = self.pratt(precedence + u8::from(operator != Binary::Power))?;
            let span = left.span.through(right.span);
            left = At::new(
                span,
                Expression::Binary(operator, Box::new(left), Box::new(right)),
            );
            comparison = operator.comparison();
        }
        Ok(left)
    }

    fn operator(&self) -> Option<Binary> {
        let Token::Punct(punct) = self.peek().value else {
            return None;
        };
        Some(match punct {
            Punct::Caret => Binary::Power,
            Punct::Star => Binary::Multiply,
            Punct::Slash => Binary::Divide,
            Punct::Plus => Binary::Add,
            Punct::Minus => Binary::Subtract,
            Punct::Less => Binary::Less,
            Punct::LessEqual => Binary::LessEqual,
            Punct::Greater => Binary::Greater,
            Punct::GreaterEqual => Binary::GreaterEqual,
            Punct::Equal => Binary::Equal,
            Punct::NotEqual => Binary::NotEqual,
            Punct::And => Binary::And,
            Punct::Or => Binary::Or,
            _ => return None,
        })
    }

    fn atom(&mut self) -> Parsed<Expr> {
        self.located(|p| {
            if p.take(Punct::LeftParen) {
                let expression = p.expression()?;
                p.require(Punct::RightParen)?;
                Ok(expression.value)
            } else if p.word("if") {
                let condition = p.expression()?;
                let yes = p.block()?;
                p.require_word("else")?;
                let no = if p.at_word("if") {
                    p.pratt(9)?
                } else {
                    p.block()?
                };
                Ok(Expression::If(
                    Box::new(condition),
                    Box::new(yes),
                    Box::new(no),
                ))
            } else if p.word("match") {
                let subject = p.expression()?;
                p.require(Punct::LeftBrace)?;
                let arms = p.list(Punct::RightBrace, false, |p| {
                    let level = p.name()?;
                    p.require(Punct::Arrow)?;
                    Ok((level, p.expression()?))
                })?;
                Ok(Expression::Match(Box::new(subject), arms))
            } else if p.at_word("true")
                || p.at_word("false")
                || matches!(p.peek().value, Token::Number(_))
            {
                p.literal()
                    .map(|literal| Expression::Literal(literal.value))
            } else {
                let name = p.name()?;
                if p.take(Punct::LeftParen) {
                    if matches!(
                        p.tokens.get(p.cursor + 1).map(|t| &t.value),
                        Some(Token::Punct(Punct::Colon))
                    ) {
                        let plate = p.name()?;
                        p.require(Punct::Colon)?;
                        let body = p.expression()?;
                        p.require(Punct::RightParen)?;
                        Ok(Expression::Reduce(name, plate, Box::new(body)))
                    } else {
                        p.list(Punct::RightParen, true, Parser::expression)
                            .map(|args| Expression::Call(name, args))
                    }
                } else {
                    p.indices()
                        .map(|indices| Expression::Reference(Reference { name, indices }))
                }
            }
        })
    }

    fn block(&mut self) -> Parsed<Expr> {
        self.require(Punct::LeftBrace)?;
        let expression = self.expression()?;
        self.require(Punct::RightBrace)?;
        Ok(expression)
    }

    fn reference(&mut self) -> Parsed<Reference> {
        Ok(Reference {
            name: self.name()?,
            indices: self.indices()?,
        })
    }

    fn indices(&mut self) -> Parsed<Vec<At<Index>>> {
        if !self.take(Punct::LeftBracket) {
            return Ok(Vec::new());
        }
        self.list(Punct::RightBracket, false, |p| {
            p.located(|p| {
                if matches!(p.peek().value, Token::Number(_)) || p.at(Punct::Minus) {
                    return p.integer().map(|n| Index::At(n.value));
                }
                let plate = p.name()?.value;
                if p.take(Punct::Minus) {
                    let step = p.integer()?;
                    if step.value != 1 {
                        return Err(Diagnostic::new(
                            step.span,
                            Code::Syntax,
                            "expected a lag of one",
                        ));
                    }
                    Ok(Index::Previous(plate))
                } else {
                    Ok(Index::Plate(plate))
                }
            })
        })
    }

    fn operation(&mut self) -> Parsed<Operation> {
        if self.word("set") {
            let target = self.reference()?;
            self.require(Punct::Assign)?;
            Ok(Operation::Set(target, self.expression()?))
        } else if self.word("prior") {
            let name = self.name()?;
            self.require(Punct::Tilde)?;
            Ok(Operation::Prior(name, self.distribution()?))
        } else if self.word("observe") {
            let target = self.reference()?;
            self.require(Punct::Assign)?;
            Ok(Operation::Observe(target, self.data()?))
        } else {
            Err(self.error(Code::Syntax, "expected set, prior or observe"))
        }
    }

    fn query(&mut self) -> Parsed<Query> {
        let head = match self.peek().value {
            Token::Family("P") => "P",
            Token::Family("E") => "E",
            Token::Name(word @ ("sd" | "quantile" | "corr"))
                if matches!(
                    self.tokens.get(self.cursor + 1).map(|t| &t.value),
                    Some(Token::Punct(Punct::LeftParen))
                ) =>
            {
                word
            }
            _ => return self.reference().map(Query::Reference),
        };
        self.bump();
        self.require(Punct::LeftParen)?;
        let first = self.expression()?;
        let statistic = match head {
            "P" => Statistic::Probability(first),
            "E" => Statistic::Mean(first),
            "sd" => Statistic::Deviation(first),
            "corr" => {
                self.require(Punct::Comma)?;
                Statistic::Correlation(first, self.expression()?)
            }
            _ => {
                self.require(Punct::Comma)?;
                let mut probabilities = vec![self.probability()?];
                while self.take(Punct::Comma) {
                    probabilities.push(self.probability()?);
                }
                Statistic::Quantile(first, probabilities)
            }
        };
        let condition = self
            .take(Punct::Bar)
            .then(|| self.expression())
            .transpose()?;
        self.require(Punct::RightParen)?;
        Ok(Query::Statistic {
            statistic: Box::new(statistic),
            condition,
        })
    }

    fn probability(&mut self) -> Parsed<At<f64>> {
        let probability = self.number()?;
        if (0.0..=1.0).contains(&probability.value) {
            Ok(probability)
        } else {
            Err(Diagnostic::new(
                probability.span,
                Code::Support,
                "probability must lie in [0, 1]",
            ))
        }
    }

    fn integer(&mut self) -> Parsed<At<i64>> {
        self.located(|p| {
            let negative = p.take(Punct::Minus);
            let span = p.peek().span;
            let raw = p.numeric_text()?;
            let raw = if negative { format!("-{raw}") } else { raw };
            raw.parse().map_err(|_| {
                Diagnostic::new(span, Code::Number, "expected a signed 64-bit integer")
            })
        })
    }

    fn number(&mut self) -> Parsed<At<f64>> {
        self.located(|p| {
            let span = p.peek().span;
            let raw = p.numeric_text()?;
            raw.parse::<f64>()
                .ok()
                .filter(|n| n.is_finite())
                .ok_or_else(|| Diagnostic::new(span, Code::Number, "number must be finite"))
        })
    }

    fn numeric_text(&mut self) -> Parsed<String> {
        let Token::Number(text) = self.peek().value else {
            return Err(self.error(Code::Syntax, "expected a number"));
        };
        self.bump();
        Ok(text.replace('_', ""))
    }

    fn string(&mut self) -> Parsed<At<String>> {
        let At { span, value } = self.peek();
        let Token::String(text) = value else {
            return Err(self.error(Code::Syntax, "expected a string"));
        };
        let result = At::new(*span, text.clone());
        self.bump();
        Ok(result)
    }

    fn name(&mut self) -> Parsed<At<String>> {
        let span = self.peek().span;
        if let Token::Name(name) = self.peek().value
            && valid_name(name)
        {
            self.bump();
            Ok(At::new(span, name.to_owned()))
        } else {
            Err(self.error(Code::Syntax, "expected a name"))
        }
    }

    fn list<T>(
        &mut self,
        end: Punct,
        empty: bool,
        mut item: impl FnMut(&mut Self) -> Parsed<T>,
    ) -> Parsed<Vec<T>> {
        let mut values = Vec::new();
        if empty && self.take(end) {
            return Ok(values);
        }
        loop {
            values.push(item(self)?);
            if self.take(end) {
                return Ok(values);
            }
            self.require(Punct::Comma)?;
        }
    }

    fn located<T>(&mut self, read: impl FnOnce(&mut Self) -> Parsed<T>) -> Parsed<At<T>> {
        let start = self.peek().span;
        let value = read(self)?;
        Ok(At::new(start.through(self.previous()), value))
    }

    fn require(&mut self, punctuation: Punct) -> Parsed<()> {
        if self.take(punctuation) {
            Ok(())
        } else {
            Err(self.error(Code::Syntax, format!("expected {}", punctuation.text())))
        }
    }

    fn require_word(&mut self, word: &str) -> Parsed<()> {
        if self.word(word) {
            Ok(())
        } else {
            Err(self.error(Code::Syntax, format!("expected {word}")))
        }
    }

    fn take(&mut self, punctuation: Punct) -> bool {
        let yes = self.at(punctuation);
        if yes {
            self.bump();
        }
        yes
    }

    fn word(&mut self, word: &str) -> bool {
        let yes = self.at_word(word);
        if yes {
            self.bump();
        }
        yes
    }

    fn at(&self, punctuation: Punct) -> bool {
        matches!(self.peek().value, Token::Punct(p) if p == punctuation)
    }

    fn at_word(&self, word: &str) -> bool {
        matches!(self.peek().value, Token::Name(name) if name == word)
    }

    fn end(&self) -> bool {
        matches!(self.peek().value, Token::End)
    }

    fn peek(&self) -> &At<Token<'a>> {
        &self.tokens[self.cursor]
    }

    fn previous(&self) -> Span {
        self.tokens[self.cursor.saturating_sub(1)].span
    }

    fn bump(&mut self) {
        if !self.end() {
            self.cursor += 1;
        }
    }

    fn error(&self, code: Code, message: impl Into<String>) -> Diagnostic {
        Diagnostic::new(self.peek().span, code, message)
    }

    fn recover(&mut self, after: usize) {
        while !self.end() {
            let token = self.peek();
            if token.span.line > after
                && matches!(token.value, Token::Name(word)
                if valid_name(word) || matches!(word, "question" | "unit" | "plate" | "target" | "omit"))
            {
                return;
            }
            self.bump();
        }
    }
}
