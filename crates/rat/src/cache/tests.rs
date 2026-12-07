use std::{collections::BTreeMap, iter::repeat_n};

use rat_engine::{compile::CACHE_EPOCH, infer::NutsTuning};

use crate::configuration::InferenceSettings;
use crate::data::{Author, CheckedRevision, Commit, RevisionNo, RevisionReason};

use super::{
    Cache, Data, DensityColumns, Diagnostics, Fault, Inputs, Layout, NodeColumn, Origin, Result,
    Route, Seed, StoredNutsTuning,
};

#[test]
fn retention_respects_live_claims_and_the_ceiling() -> Result<()> {
    let draws = 25_000_u16;
    let values = 3 * usize::from(draws);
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
        epoch: CACHE_EPOCH,
        model: source,
        attachments: BTreeMap::new(),
        gambit: Vec::new(),
        settings: InferenceSettings::default(),
        seed: Seed::sandtable(&slug),
    };
    let layout = Layout {
        route: Route::Nuts,
        draws: u32::from(draws),
        chain_boundaries: vec![0, u32::from(draws / 2), u32::from(draws)],
        chain_tuning: vec![
            StoredNutsTuning(NutsTuning::Fast),
            StoredNutsTuning(NutsTuning::Thorough),
        ],
        nodes: vec![NodeColumn {
            node: "x".into(),
            plates: Vec::new(),
            extents: Vec::new(),
            offset: 0,
        }],
        diagnostics: Diagnostics::default(),
        densities: Some(DensityColumns {
            log_prior: u64::from(draws),
            log_likelihood: 2 * u64::from(draws),
        }),
        log_evidence: None,
    };
    let first = cache.claim(inputs.clone())?;
    first.publish(origin.clone(), layout.clone(), repeat_n(1.0, values))?;
    let mut ensemble = first
        .read(origin.clone())?
        .ok_or_else(|| Fault::Missing("test Ensemble".into()))?;
    assert_eq!(ensemble.manifest.layout, layout);
    assert_eq!(
        ensemble
            .values()
            .collect::<std::io::Result<Vec<_>>>()
            .map_err(anyhow::Error::from)?,
        vec![1.0; values]
    );

    let next = cache.claim(Inputs {
        gambit: vec!["set x = 0".into()],
        ..inputs.clone()
    })?;
    assert!(matches!(
        next.publish(origin.clone(), layout.clone(), repeat_n(0.0, values)),
        Err(Fault::CacheFull)
    ));
    drop(ensemble);
    drop(first);
    next.publish(origin.clone(), layout, repeat_n(0.0, values))?;
    assert!(cache.claim(inputs)?.read(origin)?.is_none());
    Ok(())
}
