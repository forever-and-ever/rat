use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::{self, Display, Formatter},
};

use rat_engine::syntax::{self, Basis, Definition, Diagnostics, Edit, Item, Model, Node};
use serde_json::{Value, json};

use crate::{
    Fault, Result,
    data::{AttachmentName, CheckedRevision, Revision, Sandtable, StagedAttachment},
    model::{self, Bindings, Unpublished, collect_errors, diagnostics},
};

use super::args::{PatchOp, ReadView};

pub(super) struct PatchEdits {
    syntax: Vec<Edit>,
    indices: Vec<usize>,
    attachments: BTreeMap<AttachmentName, StagedAttachment>,
    intent: BTreeMap<Slot, usize>,
}

enum Op {
    Model(Edit),
    Attachment(AttachmentName, StagedAttachment),
}

impl PatchEdits {
    pub(super) fn read(ops: Vec<PatchOp>) -> Result<Self> {
        let mut patch = Self {
            syntax: Vec::new(),
            indices: Vec::new(),
            attachments: BTreeMap::new(),
            intent: BTreeMap::new(),
        };
        for (index, op) in collect_errors(ops.into_iter().enumerate().map(|(i, op)| {
            let index = i + 1;
            let label = operation_label(&op).to_owned();
            parse(op).map(|parsed| (index, parsed)).map_err(|error| {
                let message = error.to_string();
                Fault::Input(
                    message
                        .lines()
                        .map(|line| format!("op {index} {label}: {line}"))
                        .collect::<Vec<_>>()
                        .join("\n"),
                )
            })
        }))? {
            match op {
                Op::Model(edit) => {
                    patch.intent.extend(intent(&edit).map(|slot| (slot, index)));
                    patch.syntax.push(edit);
                    patch.indices.push(index);
                }
                Op::Attachment(name, attachment) => {
                    patch.intent.insert(Slot::Attachment(name.clone()), index);
                    patch.attachments.insert(name, attachment);
                }
            }
        }
        Ok(patch)
    }

    pub(super) fn stage(
        &self,
        table: &Sandtable,
        base: &Revision,
        head: &Revision,
    ) -> Result<CheckedRevision> {
        let base_model = model::model(base)?;
        let edited = self.apply(&base_model)?;
        let (attachments, pending) = self.bind(&head.attachments);
        if base.number == head.number {
            return model::checked(table, &edited, attachments, pending, |model, errors| {
                self.report(model, errors)
            });
        }

        let head_model = model::model(head)?;
        let mut concurrent = altered(&base_model, &head_model);
        concurrent.extend(
            changed(&base.attachments, &head.attachments)
                .cloned()
                .map(Slot::Attachment),
        );

        let mut ours: BTreeSet<_> = self.intent.keys().cloned().collect();
        ours.extend(altered(&base_model, &edited));
        refuse_overlap(&concurrent, &ours)?;
        let rebased = self.apply(&head_model)?;
        // A renamed node can have acquired new dependants since the base.
        ours.extend(altered(&head_model, &rebased));
        refuse_overlap(&concurrent, &ours)?;
        model::checked(table, &rebased, attachments, pending, |model, errors| {
            self.report(model, errors)
        })
    }

    fn apply(&self, base: &Model) -> Result<Model> {
        if let Ok(model) = syntax::edit(base, &self.syntax) {
            return Ok(model);
        }
        let mut model = base.clone();
        let mut errors = Vec::new();
        for (index, edit) in self.indices.iter().zip(&self.syntax) {
            match syntax::edit(&model, std::slice::from_ref(edit)) {
                Ok(edited) => model = edited,
                Err(diagnostics) => {
                    let label = intent(edit)
                        .next()
                        .map_or_else(|| "model".into(), |slot| slot.to_string());
                    errors.extend(
                        diagnostics
                            .into_iter()
                            .map(|fault| format!("op {index} {label}: {}", fault.message)),
                    );
                }
            }
        }
        Err(Fault::Input(errors.join("\n")))
    }

    fn report(&self, model: &Model, errors: Diagnostics) -> Fault {
        let messages = errors
            .into_iter()
            .map(|fault| {
                let slot = model
                    .items
                    .iter()
                    .find(|item| {
                        (item.span.start..item.span.end).contains(&fault.span.start)
                            && fault.span.end != 0
                    })
                    .map(|item| slot(&item.value));
                if let Some(slot) = slot {
                    if let Some(index) = self.intent.get(&slot) {
                        return format!("op {index} {slot}: {}", fault.message);
                    }
                    return format!("{slot}: {}", fault.message);
                }
                fault.message
            })
            .collect::<Vec<_>>();
        Fault::Input(messages.join("\n"))
    }

    fn bind(&self, bindings: &Bindings) -> (Bindings, Unpublished) {
        let mut bindings = bindings.clone();
        let mut pending = Unpublished::new();
        for (name, attachment) in &self.attachments {
            bindings.insert(name.clone(), attachment.hash.clone());
            pending
                .entry(attachment.hash.clone())
                .or_insert_with(|| attachment.bytes.clone());
        }
        (bindings, pending)
    }
}

fn operation_label(operation: &PatchOp) -> &str {
    match operation {
        PatchOp::Put { statement } => statement
            .trim_start()
            .split(|ch: char| !(ch.is_ascii_alphanumeric() || ch == '_'))
            .next()
            .filter(|name| !name.is_empty())
            .unwrap_or("put"),
        PatchOp::Drop { node } => node,
        PatchOp::Rename { from, .. } => from,
        PatchOp::Plate { .. } => "plate",
        PatchOp::DropPlate { name } => name,
        PatchOp::Attach { name, .. } => name.as_str(),
        PatchOp::Omit { .. } | PatchOp::Unomit { .. } => "omission",
        PatchOp::Target { reference } | PatchOp::Untarget { reference } => reference,
        PatchOp::Question { .. } => "question",
    }
}

fn parse(operation: PatchOp) -> Result<Op> {
    let edit = match operation {
        PatchOp::Put { statement } => Edit::Put(Box::new(
            syntax::parse_node(&statement).map_err(diagnostics)?,
        )),
        PatchOp::Drop { node } => Edit::Drop(node),
        PatchOp::Rename { from, to } => Edit::Rename { from, to },
        PatchOp::Plate { statement } => {
            Edit::Plate(syntax::parse_plate(&statement).map_err(diagnostics)?)
        }
        PatchOp::DropPlate { name } => Edit::DropPlate(name),
        PatchOp::Attach { name, csv_path } => {
            let path = libmcp::normalize_local_path(&csv_path, None)
                .map_err(|error| Fault::Input(error.to_string()))?;
            if !path.is_absolute() {
                return Err(Fault::Input(
                    "csv_path must be absolute or a local file URI".into(),
                ));
            }
            return Ok(Op::Attachment(name, StagedAttachment::read(&path)?));
        }
        PatchOp::Omit { text } => Edit::Omit(text),
        PatchOp::Unomit { text } => Edit::Unomit(text),
        PatchOp::Target { reference } => {
            Edit::Target(syntax::parse_reference(&reference).map_err(diagnostics)?)
        }
        PatchOp::Untarget { reference } => {
            Edit::Untarget(syntax::parse_reference(&reference).map_err(diagnostics)?)
        }
        PatchOp::Question { text } => Edit::Question(text),
    };
    Ok(Op::Model(edit))
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Slot {
    Name(String),
    Target(String),
    Attachment(AttachmentName),
    Omission(String),
    Question,
}

impl Display for Slot {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Name(name) => f.write_str(name),
            Self::Target(reference) => write!(f, "target {reference}"),
            Self::Attachment(name) => write!(f, "attachment {name}"),
            Self::Omission(text) => write!(f, "omission {text:?}"),
            Self::Question => f.write_str("question"),
        }
    }
}

fn intent(edit: &Edit) -> impl Iterator<Item = Slot> {
    let (a, b) = match edit {
        Edit::Put(node) => (Slot::Name(node.value.name.value.clone()), None),
        Edit::Plate(plate) => (Slot::Name(plate.value.name.value.clone()), None),
        Edit::Drop(node) | Edit::DropPlate(node) => (Slot::Name(node.clone()), None),
        Edit::Rename { from, to } => (Slot::Name(from.clone()), Some(Slot::Name(to.clone()))),
        Edit::Target(reference) | Edit::Untarget(reference) => {
            (Slot::Target(reference.to_string()), None)
        }
        Edit::Omit(text) | Edit::Unomit(text) => (Slot::Omission(text.clone()), None),
        Edit::Question(_) => (Slot::Question, None),
    };
    std::iter::once(a).chain(b)
}

fn footprint(model: &Model) -> BTreeMap<Slot, &Item> {
    model
        .items
        .iter()
        .map(|item| (slot(&item.value), &item.value))
        .collect()
}

fn slot(item: &Item) -> Slot {
    match item {
        Item::Node(node) => Slot::Name(node.name.value.clone()),
        Item::Plate(plate) => Slot::Name(plate.name.value.clone()),
        Item::Unit(unit) => Slot::Name(unit.value.clone()),
        Item::Target(reference) => Slot::Target(reference.to_string()),
        Item::Omit(text) => Slot::Omission(text.value.clone()),
        Item::Question(_) => Slot::Question,
    }
}

fn altered(base: &Model, head: &Model) -> BTreeSet<Slot> {
    changed(&footprint(base), &footprint(head))
        .cloned()
        .collect()
}

fn changed<'a, K: Ord, V: PartialEq>(
    base: &'a BTreeMap<K, V>,
    head: &'a BTreeMap<K, V>,
) -> impl Iterator<Item = &'a K> {
    base.keys()
        .chain(head.keys())
        .filter(|key| base.get(*key) != head.get(*key))
}

fn refuse_overlap(concurrent: &BTreeSet<Slot>, edits: &BTreeSet<Slot>) -> Result<()> {
    let conflict = concurrent
        .intersection(edits)
        .map(ToString::to_string)
        .collect::<Vec<_>>();
    if conflict.is_empty() {
        Ok(())
    } else {
        Err(Fault::Conflict(format!(
            "also changed since the base: {}",
            conflict.join(", ")
        )))
    }
}

pub(super) fn view(revision: &Revision, view: ReadView, nodes: Option<&[String]>) -> Result<Value> {
    if matches!(view, ReadView::Source) {
        if nodes.is_some() {
            return Err(Fault::Input(
                "nodes selection requires outline or nodes view".into(),
            ));
        }
        return Ok(json!({"source": revision.model, "attachments": revision.attachments}));
    }
    let model = model::model(revision)?;
    let selected = select_nodes(&model, nodes)?;
    if matches!(view, ReadView::Nodes) {
        let statements = selected
            .iter()
            .map(|node| json!({"node": node.name.value, "statement": node.to_string()}))
            .collect::<Vec<_>>();
        return Ok(json!({"nodes": statements}));
    }

    let mut question = None;
    let mut units = Vec::new();
    let mut plates = Vec::new();
    let mut targets = Vec::new();
    let mut omissions = Vec::new();
    for item in &model.items {
        match &item.value {
            Item::Question(text) => question = Some(&text.value),
            Item::Unit(unit) => units.push(&unit.value),
            Item::Plate(plate) => {
                plates.push(plate.to_string().trim_start_matches("plate ").to_owned());
            }
            Item::Target(reference) => targets.push(reference.to_string()),
            Item::Omit(text) => omissions.push(&text.value),
            Item::Node(_) => {}
        }
    }
    let nodes = selected
        .iter()
        .map(|node| {
        let (kind, family) = match &node.definition {
            Definition::Constant(_) => ("constant", None),
            Definition::Computed { .. } => ("computed", None),
            Definition::Random { family, .. } => ("random", Some(&family.family.value)),
            Definition::Observed { family, .. } => ("observed", Some(&family.family.value)),
            };
        let basis = node.annotations.because.as_ref().map(|warrant| match warrant.basis {
            Basis::Data => "data", Basis::Reference => "reference", Basis::Judgment => "judgment",
        });
            let plates = node
                .plates
                .iter()
                .map(|plate| &plate.value)
                .collect::<Vec<_>>();
            json!({
            "node": node.name.value, "kind": kind, "plates": plates, "basis": basis, "family": family,
                "gloss": node.annotations.gloss.as_ref().map(|gloss| &gloss.value),
            })
        })
        .collect::<Vec<_>>();
    Ok(json!({
        "question": question, "units": units, "plates": plates,
        "nodes": nodes, "targets": targets, "omissions": omissions,
    }))
}

pub(super) fn validate_nodes(revision: &Revision, selected: &[String]) -> Result<()> {
    select_nodes(&model::model(revision)?, Some(selected))?;
    Ok(())
}

fn select_nodes<'m>(model: &'m Model, selected: Option<&[String]>) -> Result<Vec<&'m Node>> {
    let nodes = model.items.iter().filter_map(|item| match &item.value {
        Item::Node(node) => Some(node.as_ref()),
        _ => None,
    });
    let Some(selected) = selected else {
        return Ok(nodes.collect());
    };
    let mut remaining: BTreeSet<_> = selected.iter().collect();
    let selected = nodes
        .filter(|node| remaining.remove(&node.name.value))
        .collect();
    if !remaining.is_empty() {
        let missing = remaining
            .into_iter()
            .map(String::as_str)
            .collect::<Vec<_>>()
            .join(", ");
        return Err(Fault::Missing(format!("no such nodes: {missing}")));
    }
    Ok(selected)
}

#[cfg(test)]
mod tests;
