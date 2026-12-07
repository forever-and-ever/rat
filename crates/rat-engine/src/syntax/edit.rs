use super::lex::valid_name;
use super::{
    Asserter, At, Basis, Because, Binary, Code, Data, DataValue, DataValues, Definition,
    Diagnostic, Diagnostics, Expr, Expression, Index, Item, Literal, Model, Node, Operation, Plate,
    PlateDomain, Reference, Span,
};

#[derive(Clone, Debug, PartialEq)]
pub enum Edit {
    Put(Box<At<Node>>),
    Drop(String),
    Rename { from: String, to: String },
    Plate(At<Plate>),
    DropPlate(String),
    Target(Reference),
    Untarget(Reference),
    Omit(String),
    Unomit(String),
    Question(String),
}

/// Applies syntax edits in order to a copy; callers check the result before saving.
///
/// # Errors
/// Returns all edit diagnostics. No edits are returned on failure.
pub fn edit(base: &Model, edits: &[Edit]) -> Result<Model, Diagnostics> {
    let mut model = base.clone();
    let errors: Diagnostics = edits
        .iter()
        .filter_map(|edit| mutate(&mut model, edit).err())
        .collect();
    if errors.is_empty() {
        Ok(model)
    } else {
        Err(errors)
    }
}

fn mutate(model: &mut Model, edit: &Edit) -> Result<(), Diagnostic> {
    match edit {
        Edit::Put(node) => put(
            model,
            (*node.clone()).map(|node| Item::Node(Box::new(node))),
            |item| matches!(item, Item::Node(existing) if existing.name == node.value.name),
        ),
        Edit::Plate(plate) => put(
            model,
            plate.clone().map(Item::Plate),
            |item| matches!(item, Item::Plate(existing) if existing.name == plate.value.name),
        ),
        Edit::Drop(name) => remove(
            model,
            |item| matches!(item, Item::Node(node) if node.name.value == *name),
            name,
        )?,
        Edit::DropPlate(name) => remove(
            model,
            |item| matches!(item, Item::Plate(plate) if plate.name.value == *name),
            name,
        )?,
        Edit::Target(target) => add(
            model,
            At::new(target.name.span, Item::Target(target.clone())),
        ),
        Edit::Untarget(target) => remove(
            model,
            |item| matches!(item, Item::Target(current) if current == target),
            &target.to_string(),
        )?,
        Edit::Omit(text) => {
            let text = oneline(text)?;
            add(model, At::new(text.span, Item::Omit(text)));
        }
        Edit::Unomit(text) => remove(
            model,
            |item| matches!(item, Item::Omit(current) if current.value == *text),
            text,
        )?,
        Edit::Question(text) => {
            let text = oneline(text)?;
            put(model, At::new(text.span, Item::Question(text)), |item| {
                matches!(item, Item::Question(_))
            });
        }
        Edit::Rename { from, to } => rename(model, from, to)?,
    }
    Ok(())
}

fn put(model: &mut Model, replacement: At<Item>, existing: impl Fn(&Item) -> bool) {
    if let Some(item) = model.items.iter_mut().find(|item| existing(&item.value)) {
        *item = replacement;
    } else {
        model.items.push(replacement);
    }
}

fn add(model: &mut Model, item: At<Item>) {
    if !model.items.contains(&item) {
        model.items.push(item);
    }
}

fn remove(
    model: &mut Model,
    matches: impl Fn(&Item) -> bool,
    label: &str,
) -> Result<(), Diagnostic> {
    let index = model
        .items
        .iter()
        .position(|item| matches(&item.value))
        .ok_or_else(|| fault(Span::default(), format!("no such item: {label}")))?;
    model.items.remove(index);
    Ok(())
}

fn oneline(text: &str) -> Result<At<String>, Diagnostic> {
    let span = Span::default();
    if text.contains(['\n', '\r']) {
        Err(fault(span, "text must fit on one line"))
    } else {
        Ok(At::new(span, text.to_owned()))
    }
}

fn rename(model: &mut Model, from: &str, to: &str) -> Result<(), Diagnostic> {
    let Some(node) = model.items.iter().find_map(|item| match &item.value {
        Item::Node(node) if node.name.value == from => Some(node),
        _ => None,
    }) else {
        return Err(fault(Span::default(), format!("no such node: {from}")));
    };
    if !valid_name(to) {
        return Err(fault(node.name.span, format!("invalid name: {to}")));
    }
    if from == to {
        return Ok(());
    }
    if model.items.iter().any(|item| match &item.value {
        Item::Unit(name) => name.value == to,
        Item::Plate(plate) => plate.name.value == to,
        Item::Node(node) => {
            node.name.value == to
                || distribution(&node.definition).is_some_and(|family| {
                    family.family.value == "Categorical"
                        && family.parameters.iter().any(|p| p.name.value == to)
                })
        }
        _ => false,
    }) {
        return Err(fault(node.name.span, format!("name already in use: {to}")));
    }
    let rename_reference = |reference: &mut Reference| {
        if reference.name.value == from {
            to.clone_into(&mut reference.name.value);
        }
    };
    for item in &mut model.items {
        match &mut item.value {
            Item::Node(node) => {
                if node.name.value == from {
                    to.clone_into(&mut node.name.value);
                }
                visit_definition(&mut node.definition, &mut |expr| {
                    if let Expression::Reference(reference) = &mut expr.value {
                        rename_reference(reference);
                    }
                });
            }
            Item::Target(reference) => rename_reference(reference),
            _ => {}
        }
    }
    Ok(())
}

fn distribution(definition: &Definition) -> Option<&super::Distribution> {
    match definition {
        Definition::Random { family, .. } | Definition::Observed { family, .. } => Some(family),
        _ => None,
    }
}

fn visit_definition(definition: &mut Definition, visit: &mut impl FnMut(&mut Expr)) {
    match definition {
        Definition::Computed {
            expression,
            initial,
        } => {
            walk(expression, visit);
            if let Some(initial) = initial {
                walk(initial, visit);
            }
        }
        Definition::Constant(data) => {
            if let Some(unit) = &mut data.value.unit {
                walk(unit, visit);
            }
        }
        Definition::Random {
            family, initial, ..
        } => {
            for parameter in &mut family.parameters {
                walk(&mut parameter.expression, visit);
            }
            if let Some(initial) = initial {
                walk(initial, visit);
            }
        }
        Definition::Observed { family, data } => {
            for parameter in &mut family.parameters {
                walk(&mut parameter.expression, visit);
            }
            if let Some(unit) = &mut data.value.unit {
                walk(unit, visit);
            }
        }
    }
}

fn walk(expr: &mut Expr, visit: &mut impl FnMut(&mut Expr)) {
    visit(expr);
    match &mut expr.value {
        Expression::Unary(_, value) | Expression::Reduce(_, _, value) => walk(value, visit),
        Expression::Binary(_, left, right) => {
            walk(left, visit);
            walk(right, visit);
        }
        Expression::Call(_, arguments) => {
            for argument in arguments {
                walk(argument, visit);
            }
        }
        Expression::If(condition, yes, no) => {
            walk(condition, visit);
            walk(yes, visit);
            walk(no, visit);
        }
        Expression::Match(subject, arms) => {
            walk(subject, visit);
            for (_, value) in arms {
                walk(value, visit);
            }
        }
        Expression::Literal(_) | Expression::Reference(_) => {}
    }
}

/// Applies a what-if without recording an owner's reason.
///
/// # Errors
/// Returns all operation diagnostics. Callers check the returned model.
pub fn apply(base: &Model, operations: &[At<Operation>]) -> Result<Model, Diagnostics> {
    rewrite(base, operations, None)
}

/// Rewrites a model with a Gambit's operations and the owner's reason.
///
/// # Errors
/// Returns operation diagnostics or a reason that cannot be written on one line.
pub fn adopt(
    base: &Model,
    operations: &[At<Operation>],
    description: &str,
    reason: Option<&str>,
) -> Result<Model, Diagnostics> {
    let reason = oneline(reason.unwrap_or(description)).map_err(|error| vec![error])?;
    rewrite(base, operations, Some(&reason))
}

fn rewrite(
    base: &Model,
    operations: &[At<Operation>],
    reason: Option<&At<String>>,
) -> Result<Model, Diagnostics> {
    let mut model = base.clone();
    let errors: Diagnostics = operations
        .iter()
        .filter_map(|operation| intervene(&mut model, operation, reason).err())
        .collect();
    if errors.is_empty() {
        Ok(model)
    } else {
        Err(errors)
    }
}

fn intervene(
    model: &mut Model,
    operation: &At<Operation>,
    reason: Option<&At<String>>,
) -> Result<(), Diagnostic> {
    let name = match &operation.value {
        Operation::Set(reference, _) | Operation::Observe(reference, _) => &reference.name,
        Operation::Prior(name, _) => name,
    };
    let Some((index, node)) = model
        .items
        .iter()
        .enumerate()
        .find_map(|(index, item)| match &item.value {
            Item::Node(node) if node.name.value == name.value => Some((index, &**node)),
            _ => None,
        })
    else {
        return Err(fault(name.span, format!("no such node: {}", name.value)));
    };
    let definition =
        match &operation.value {
            Operation::Set(target, expression) if target.indices.is_empty() => {
                set_node(node, expression)
            }
            Operation::Set(target, expression) => {
                let (original, initial) = computed(model, node)?;
                let (_, guard) = element(model, node, target, true)?;
                Definition::Computed {
                    expression: At::new(
                        operation.span,
                        Expression::If(
                            Box::new(guard.ok_or_else(|| {
                                fault(name.span, "expected an element coordinate")
                            })?),
                            Box::new(expression.clone()),
                            Box::new(original),
                        ),
                    ),
                    initial,
                }
            }
            Operation::Prior(_, replacement) => {
                let Definition::Random {
                    centred, initial, ..
                } = &node.definition
                else {
                    return Err(fault(name.span, "prior requires a random node"));
                };
                Definition::Random {
                    family: replacement.clone(),
                    centred: *centred,
                    initial: initial.clone(),
                }
            }
            Operation::Observe(target, data) => observed(model, node, target, data)?,
        };
    let Item::Node(node) = &mut model.items[index].value else {
        return Err(fault(name.span, "expected a node"));
    };
    node.definition = definition;
    if let Some(reason) = reason {
        node.annotations.because = Some(Because {
            text: reason.clone(),
            basis: Basis::Judgment,
            author: Asserter::Owner,
        });
    } else if node.annotations.because.is_none() {
        node.annotations.because = Some(Because {
            text: At::new(operation.span, "Hypothetical change".to_owned()),
            basis: Basis::Judgment,
            author: Asserter::Owner,
        });
    }
    Ok(())
}

fn set_node(node: &Node, expression: &Expr) -> Definition {
    let Some(mut family) = distribution(&node.definition)
        .filter(|d| d.family.value == "Categorical")
        .cloned()
    else {
        return Definition::Computed {
            expression: expression.clone(),
            initial: None,
        };
    };
    let selected = if let Expression::Reference(reference) = &expression.value
        && reference.indices.is_empty()
        && family.parameters.iter().any(|p| p.name == reference.name)
    {
        Some(&reference.name)
    } else {
        None
    };
    let span = expression.span;
    let number = |x| At::new(span, Expression::Literal(Literal::Number(x)));
    for parameter in &mut family.parameters {
        parameter.expression = if let Some(level) = selected {
            number(f64::from(*level == parameter.name))
        } else {
            let level = At::new(
                span,
                Expression::Reference(Reference {
                    name: parameter.name.clone(),
                    indices: Vec::new(),
                }),
            );
            let equal = binary(span, Binary::Equal, expression.clone(), level);
            At::new(
                span,
                Expression::If(
                    Box::new(equal),
                    Box::new(number(1.0)),
                    Box::new(number(0.0)),
                ),
            )
        };
    }
    Definition::Random {
        family,
        centred: false,
        initial: None,
    }
}

fn computed(model: &Model, node: &Node) -> Result<(Expr, Option<Expr>), Diagnostic> {
    match &node.definition {
        Definition::Computed {
            expression,
            initial,
        } => Ok((expression.clone(), initial.clone())),
        Definition::Constant(data)
            if let DataValues::List(values) = &data.value.values
                && let [axis] = node.plates.as_slice()
                && let Some(first) = model.items.iter().find_map(|item| match &item.value {
                    Item::Plate(plate)
                        if plate.name == *axis
                            && let PlateDomain::Range { first, .. } = plate.domain =>
                    {
                        Some(first)
                    }
                    _ => None,
                }) =>
        {
            let expression = select_literal(axis, first, values).ok_or_else(|| {
                fault(
                    data.span,
                    "cannot expand the constant list in its range plate",
                )
            })?;
            let expression = if let Some(unit) = &data.value.unit {
                binary(data.span, Binary::Multiply, expression, unit.clone())
            } else {
                expression
            };
            Ok((expression, None))
        }
        _ => Err(fault(
            node.name.span,
            "an element intervention requires a computed node over range plates",
        )),
    }
}

fn select_literal(axis: &At<String>, first: i64, values: &[At<Literal>]) -> Option<Expr> {
    if let [literal] = values {
        return Some(match &literal.value {
            Literal::Level(name) => At::new(
                literal.span,
                Expression::Reference(Reference {
                    name: At::new(literal.span, name.clone()),
                    indices: Vec::new(),
                }),
            ),
            Literal::Number(n) if n.is_sign_negative() => At::new(
                literal.span,
                Expression::Unary(
                    super::Unary::Negate,
                    Box::new(At::new(
                        literal.span,
                        Expression::Literal(Literal::Number(-n)),
                    )),
                ),
            ),
            value => At::new(literal.span, Expression::Literal(value.clone())),
        });
    }
    if values.is_empty() {
        return None;
    }
    let split = values.len() / 2;
    let mid = first.checked_add(i64::try_from(split).ok()?)?;
    let left = select_literal(axis, first, &values[..split])?;
    let right = select_literal(axis, mid, &values[split..])?;
    let span = axis.span;
    let index = At::new(
        span,
        Expression::Reference(Reference {
            name: axis.clone(),
            indices: Vec::new(),
        }),
    );
    let test = binary(span, Binary::Less, index, integer_expression(span, mid));
    Some(At::new(
        span,
        Expression::If(Box::new(test), Box::new(left), Box::new(right)),
    ))
}

fn observed(
    model: &Model,
    node: &Node,
    target: &Reference,
    data: &Data,
) -> Result<Definition, Diagnostic> {
    let (family, previous) = match &node.definition {
        Definition::Random {
            family,
            initial: None,
            ..
        } => (family, None),
        Definition::Observed { family, data }
            if matches!(data.value.values, DataValues::Elements(_)) =>
        {
            (family, Some(data))
        }
        Definition::Random {
            initial: Some(_), ..
        } => return Err(fault(target.name.span, "cannot observe a recurrent node")),
        _ => return Err(fault(target.name.span, "observe requires a random node")),
    };
    let mut data = data.clone();
    if !target.indices.is_empty() {
        let (indices, _) = element(model, node, target, false)?;
        let DataValues::Scalar(value) = data.value.values else {
            return Err(fault(data.span, "an element observation takes one literal"));
        };
        let mut elements = Vec::new();
        if let Some(previous) = previous
            && let DataValues::Elements(old) = &previous.value.values
        {
            if data.value.unit != previous.value.unit {
                return Err(fault(
                    data.span,
                    "element observations must use the same unit expression",
                ));
            }
            elements.extend(old.iter().filter(|(key, _)| *key != indices).cloned());
        }
        elements.push((indices, value));
        data.value = DataValue {
            values: DataValues::Elements(elements),
            unit: data.value.unit,
        };
    }
    Ok(Definition::Observed {
        family: family.clone(),
        data,
    })
}

fn element(
    model: &Model,
    node: &Node,
    target: &Reference,
    guard: bool,
) -> Result<(Vec<At<i64>>, Option<Expr>), Diagnostic> {
    if target.indices.len() != node.plates.len() {
        return Err(fault(target.name.span, "expected one integer per plate"));
    }
    let mut coordinate = Vec::new();
    let mut condition = None;
    for (index, plate) in target.indices.iter().zip(&node.plates) {
        let Index::At(value) = index.value else {
            return Err(fault(index.span, "expected an integer index"));
        };
        coordinate.push(At::new(index.span, value));
        if guard {
            if !model.items.iter().any(|item| matches!(&item.value, Item::Plate(candidate)
                if candidate.name == *plate && matches!(candidate.domain, PlateDomain::Range { first, last } if (first..=last).contains(&value))))
            {
                return Err(fault(index.span, "intervention index must lie in its range plate"));
            }
            let left = At::new(
                plate.span,
                Expression::Reference(Reference {
                    name: plate.clone(),
                    indices: Vec::new(),
                }),
            );
            let right = integer_expression(index.span, value);
            let test = binary(index.span, Binary::Equal, left, right);
            condition = Some(condition.map_or_else(
                || test.clone(),
                |old| binary(index.span, Binary::And, old, test.clone()),
            ));
        }
    }
    Ok((coordinate, condition))
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Range values use the engine's f64 representation"
)]
fn integer_expression(span: Span, value: i64) -> Expr {
    let number = At::new(
        span,
        Expression::Literal(Literal::Number(value.unsigned_abs() as f64)),
    );
    if value.is_negative() {
        At::new(
            span,
            Expression::Unary(super::Unary::Negate, Box::new(number)),
        )
    } else {
        number
    }
}

fn binary(span: Span, operator: Binary, lhs: Expr, rhs: Expr) -> Expr {
    At::new(
        span,
        Expression::Binary(operator, Box::new(lhs), Box::new(rhs)),
    )
}

fn fault(span: Span, text: impl Into<String>) -> Diagnostic {
    Diagnostic::new(span, Code::Edit, text)
}
