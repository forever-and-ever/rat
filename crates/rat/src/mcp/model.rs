use serde_json::{Value, json};

use crate::{
    Fault, Result,
    data::{CheckedRevision, Revision, Sandtable},
};

use super::args::{PatchOp, ReadView};

pub(super) fn draft(_: &str) -> Result<CheckedRevision> {
    Err(Fault::CheckerUnavailable)
}

pub(super) fn patch(
    _: &Sandtable,
    _: &Revision,
    _: &Revision,
    ops: &[PatchOp],
) -> Result<CheckedRevision> {
    for operation in ops {
        match operation {
            PatchOp::Put { statement } | PatchOp::Plate { statement } => {
                let _ = statement;
            }
            PatchOp::Drop { node } | PatchOp::DropPlate { name: node } => {
                let _ = node;
            }
            PatchOp::Rename { from, to } => {
                let _ = (from, to);
            }
            PatchOp::Attach { name, csv_path } => {
                let _ = (name, csv_path);
            }
            PatchOp::Omit { text } | PatchOp::Unomit { text } | PatchOp::Question { text } => {
                let _ = text;
            }
            PatchOp::Target { reference } | PatchOp::Untarget { reference } => {
                let _ = reference;
            }
        }
    }
    Err(Fault::CheckerUnavailable)
}

pub(super) fn view(revision: &Revision, view: ReadView, nodes: Option<&[String]>) -> Result<Value> {
    match view {
        ReadView::Source if nodes.is_none() => {
            Ok(json!({"source": revision.model, "attachments": revision.attachments}))
        }
        ReadView::Source => Err(Fault::Input(
            "nodes selection requires outline or nodes view".into(),
        )),
        ReadView::Outline | ReadView::Nodes => Err(Fault::CheckerUnavailable),
    }
}

pub(super) fn check_gambit(_: &Sandtable, _: &Revision, _: &[String]) -> Result<Vec<String>> {
    Err(Fault::CheckerUnavailable)
}
