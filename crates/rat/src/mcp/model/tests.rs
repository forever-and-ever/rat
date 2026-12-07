use crate::data::{Author, Commit, Data, RevisionNo, RevisionReason};

use super::{Fault, PatchEdits, PatchOp, Result, model};

#[test]
fn stale_patches_rebase_only_disjoint_writes() -> Result<()> {
    let root = tempfile::tempdir().map_err(anyhow::Error::from)?;
    let table = Data::new(root.path()).sandtable(&"proof".parse()?);
    let source = concat!(
        "question \"Which values?\"\n",
        "x = 1\n  gloss \"first value\"\n",
        "y = 0\n  gloss \"second value\"\n",
        "target x\n",
    );
    let revision = |receipt: Commit| match receipt {
        Commit::Published(revision) => Ok(revision),
        Commit::Moved(head) => Err(Fault::Conflict(format!("head moved to {head:?}"))),
    };
    let reason = RevisionReason::admit("Prove disjoint edits".into(), "Revision reason")?;
    let base =
        revision(table.commit(None, Author::Agent, reason.clone(), model::draft(source)?)?)?;
    let first = PatchEdits::read(vec![
        PatchOp::Put {
            statement: "y = 1\n  gloss \"second value\"".into(),
        },
        PatchOp::Put {
            statement: "z = x\n  gloss \"copy of first value\"".into(),
        },
    ])?;
    let prepared = first.stage(&table, &base, &base)?;
    let head =
        revision(table.commit(Some(base.number), Author::Agent, reason.clone(), prepared)?)?;

    let repeats_base = PatchEdits::read(vec![PatchOp::Put {
        statement: "y = 0\n  gloss \"second value\"".into(),
    }])?;
    assert!(
        matches!(repeats_base.stage(&table, &base, &head), Err(Fault::Conflict(error)) if error.ends_with('y'))
    );
    let rename = PatchEdits::read(vec![PatchOp::Rename {
        from: "x".into(),
        to: "xx".into(),
    }])?;
    assert!(
        matches!(rename.stage(&table, &base, &head), Err(Fault::Conflict(error)) if error.ends_with('z'))
    );

    let second = PatchEdits::read(vec![PatchOp::Put {
        statement: "x = 0\n  gloss \"first value\"".into(),
    }])?;
    let prepared = second.stage(&table, &base, &head)?;
    let receipt = table.commit(Some(head.number), Author::Agent, reason, prepared)?;
    let resulting = revision(receipt)?;
    assert_eq!(table.revision(RevisionNo::FIRST)?.model, base.model);
    assert_eq!(resulting.parent, Some(head.number));
    assert!(resulting.model.contains("x = 0"));
    assert!(resulting.model.contains("y = 1"));
    assert!(resulting.model.contains("z = x"));
    Ok(())
}
