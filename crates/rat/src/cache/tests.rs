use std::{collections::BTreeMap, iter::repeat_n};

use crate::configuration::InferenceSettings;
use crate::data::{Author, CheckedRevision, Commit, RevisionNo, RevisionReason};

use super::{
    Cache, Data, Diagnostics, Fault, Inputs, Layout, NodeColumn, Origin, Result, Route, Seed,
};

#[test]
fn retention_respects_live_claims_and_the_ceiling() -> Result<()> {
    let root = tempfile::tempdir().map_err(anyhow::Error::from)?;
    let data = Data::new(&root.path().join("data"));
    let slug = "holder".parse()?;
    let table = data.sandtable(&slug);
    let source = "question \"One value?\"\n\nx = 1\n  gloss \"one\"\n\ntarget x\n".to_owned();
    let draft = CheckedRevision {
        model: source.clone(),
        attachments: BTreeMap::new(),
        pending: BTreeMap::new(),
    };
    let published = table.commit(
        None,
        Author::Owner,
        RevisionReason::admit("Create model".into(), "reason")?,
        draft,
    )?;
    assert!(matches!(published, Commit::Published(_)));

    let cache = Cache::new(&root.path().join("cache"), data, 1);
    let origin = Origin {
        sandtable: slug.clone(),
        revision: RevisionNo::FIRST,
    };
    let inputs = Inputs {
        epoch: 1,
        model: source,
        attachments: BTreeMap::new(),
        gambit: Vec::new(),
        settings: InferenceSettings::default(),
        seed: Seed::sandtable(&slug),
    };
    let layout = Layout {
        route: Route::Forward,
        draws: 75_000,
        chain_boundaries: vec![0, 75_000],
        nodes: vec![NodeColumn {
            node: "x".into(),
            plates: Vec::new(),
            extents: Vec::new(),
            offset: 0,
        }],
        diagnostics: Diagnostics::default(),
        densities: None,
        log_evidence: None,
    };
    let first = cache.claim(inputs.clone())?;
    first.publish(origin.clone(), layout.clone(), repeat_n(1.0, 75_000))?;
    let mut ensemble = first
        .read(origin.clone())?
        .ok_or_else(|| Fault::Missing("test Ensemble".into()))?;
    assert_eq!(
        ensemble
            .values()
            .collect::<std::io::Result<Vec<_>>>()
            .map_err(anyhow::Error::from)?,
        vec![1.0; 75_000]
    );

    let next = cache.claim(Inputs {
        gambit: vec!["set x = 0".into()],
        ..inputs.clone()
    })?;
    assert!(matches!(
        next.publish(origin.clone(), layout.clone(), repeat_n(0.0, 75_000)),
        Err(Fault::CacheFull)
    ));
    drop(ensemble);
    drop(first);
    next.publish(origin.clone(), layout, repeat_n(0.0, 75_000))?;
    assert!(cache.claim(inputs)?.read(origin)?.is_none());
    Ok(())
}
