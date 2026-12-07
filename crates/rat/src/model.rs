//! Checked model preparation for the store, GUI and inference.

use std::collections::BTreeMap;

use rat_engine::{
    check::{self, Attachments, Graph},
    syntax::{self, At, Diagnostics, Model, Operation},
};

use crate::{
    Fault, Result,
    data::{
        AttachmentName, Author, CheckedRevision, Commit, Hash, Revision, RevisionNo,
        RevisionReason, Sandtable,
    },
    state::Gambit,
};

pub(crate) type Bindings = BTreeMap<AttachmentName, Hash>;
pub(crate) type Unpublished = BTreeMap<Hash, Vec<u8>>;

/// Compile a saved Revision with optional Gambit operations applied to it.
///
/// # Errors
/// Returns a fault for invalid source, operations, or attachments.
pub fn check(table: &Sandtable, revision: &Revision, operations: &[String]) -> Result<Graph> {
    let source = model(revision)?;
    let ops = parse_operations(operations)?;
    let edited = if ops.is_empty() {
        source
    } else {
        syntax::apply(&source, &ops).map_err(diagnostics)?
    };
    check::check(
        &edited,
        &attachment_bytes(table, &revision.attachments, &Unpublished::new())?,
    )
    .map_err(diagnostics)
}

/// Publish an owner Revision by adopting a Gambit on the displayed head.
///
/// # Errors
/// Refuses an invalid Gambit or reason, an invalid resulting model, or a moved head.
pub fn adopt(
    table: &Sandtable,
    expected_head: RevisionNo,
    gambit: &Gambit,
    reason: Option<RevisionReason>,
) -> Result<Revision> {
    if gambit.base > expected_head {
        return Err(Fault::Conflict(
            "Gambit base is newer than the displayed head".into(),
        ));
    }
    let head = table.revision(expected_head)?;
    let source = model(&head)?;
    let ops = parse_operations(&gambit.ops)?;
    let edited = syntax::adopt(
        &source,
        &ops,
        gambit.description.as_str(),
        reason.as_ref().map(RevisionReason::as_str),
    )
    .map_err(diagnostics)?;
    let prepared = checked(
        table,
        &edited,
        head.attachments,
        Unpublished::new(),
        |_, errors| diagnostics(errors),
    )?;
    let reason = match reason {
        Some(reason) => reason,
        None => RevisionReason::admit(gambit.description.as_str().to_owned(), "Revision reason")?,
    };
    match table.commit(Some(expected_head), Author::Owner, reason, prepared)? {
        Commit::Published(revision) => Ok(revision),
        Commit::Moved(head) => Err(Fault::Conflict(format!(
            "head moved from {expected_head} to {head:?}"
        ))),
    }
}

pub(crate) fn draft(source: &str) -> Result<CheckedRevision> {
    let model = syntax::parse(source).map_err(diagnostics)?;
    check::check(&model, &Attachments::new()).map_err(diagnostics)?;
    Ok(CheckedRevision {
        model: syntax::print(&model),
        attachments: Bindings::new(),
        pending: Unpublished::new(),
    })
}

pub(crate) fn checked(
    table: &Sandtable,
    model: &Model,
    attachments: Bindings,
    pending: Unpublished,
    report: impl FnOnce(&Model, Diagnostics) -> Fault,
) -> Result<CheckedRevision> {
    let printed = syntax::print(model);
    let canonical = syntax::parse(&printed).map_err(diagnostics)?;
    check::check(
        &canonical,
        &attachment_bytes(table, &attachments, &pending)?,
    )
    .map_err(|errors| report(&canonical, errors))?;
    Ok(CheckedRevision {
        model: printed,
        attachments,
        pending,
    })
}

pub(crate) fn attachment_bytes(
    table: &Sandtable,
    bindings: &Bindings,
    pending: &Unpublished,
) -> Result<Attachments> {
    bindings
        .iter()
        .map(|(name, hash)| {
            let bytes = match pending.get(hash) {
                Some(bytes) => bytes.clone(),
                None => table.attachment(hash)?,
            };
            Ok((name.as_str().to_owned(), bytes))
        })
        .collect()
}

pub(crate) fn model(revision: &Revision) -> Result<Model> {
    syntax::parse(&revision.model).map_err(diagnostics)
}

pub(crate) fn canonical_operations(
    table: &Sandtable,
    revision: &Revision,
    operations: &[String],
) -> Result<Vec<String>> {
    let source = model(revision)?;
    let ops = parse_operations(operations)?;
    let edited = syntax::apply(&source, &ops).map_err(diagnostics)?;
    check::check(
        &edited,
        &attachment_bytes(table, &revision.attachments, &Unpublished::new())?,
    )
    .map_err(diagnostics)?;
    Ok(ops.iter().map(|op| op.value.to_string()).collect())
}

pub(crate) fn parse_operations<'a>(
    operations: impl IntoIterator<Item = &'a String>,
) -> Result<Vec<At<Operation>>> {
    collect_errors(operations.into_iter().enumerate().map(|(i, operation)| {
        syntax::parse_operation(operation).map_err(|diagnostics| {
            Fault::Input(format!(
                "operation {}:\n{}",
                i + 1,
                diagnostic_text(diagnostics)
            ))
        })
    }))
}

pub(crate) fn collect_errors<T>(items: impl IntoIterator<Item = Result<T>>) -> Result<Vec<T>> {
    let mut successes = Vec::new();
    let mut failures = Vec::new();
    for item in items {
        match item {
            Ok(item) => successes.push(item),
            Err(error) => failures.push(error.to_string()),
        }
    }
    if failures.is_empty() {
        Ok(successes)
    } else {
        Err(Fault::Input(failures.join("\n")))
    }
}

pub(crate) fn diagnostics(diagnostics: Diagnostics) -> Fault {
    Fault::Input(diagnostic_text(diagnostics))
}

fn diagnostic_text(diagnostics: Diagnostics) -> String {
    diagnostics
        .into_iter()
        .map(|diagnostic| diagnostic.to_string())
        .collect::<Vec<_>>()
        .join("\n")
}
