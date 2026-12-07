use std::{
    path::PathBuf,
    sync::{
        Arc,
        mpsc::{Receiver, channel},
    },
    thread::{Builder, JoinHandle},
    time::Duration,
};

use anyhow::Context as _;
use eternalist_apps::{
    NativeWake,
    responsiveness::{SupersedingSender, superseding_channel},
};

use crate::{
    Fault, Result,
    cache::Cache,
    configuration::{CacheSettings, InferenceSettings},
    data::{Data, RevisionNo, Slug},
    inference::{Belief, BeliefProgress, Inference, InferenceInput},
    state::Gambit,
};

use super::workspace::Table;

#[derive(Clone, PartialEq, Eq)]
pub(super) struct Key {
    pub slug: Slug,
    pub number: RevisionNo,
    pub gambit: Option<Gambit>,
    pub inference: InferenceSettings,
    pub cache: CacheSettings,
}

struct Demand {
    key: Key,
    table: Arc<Table>,
}

pub(super) struct Reading {
    pub key: Key,
    pub baseline: Result<BeliefProgress>,
    pub gambit: Option<Result<BeliefProgress>>,
}

impl Reading {
    pub fn ready(progress: Option<&Result<BeliefProgress>>) -> Option<&Belief> {
        match progress? {
            Ok(BeliefProgress::Ready { belief }) => Some(belief),
            _ => None,
        }
    }
}

pub(super) struct Reader {
    send: Option<SupersedingSender<Demand>>,
    pub receive: Receiver<Reading>,
    thread: Option<JoinHandle<()>>,
}

impl Reader {
    pub fn raise(
        data: Data,
        cache_path: PathBuf,
        ctx: &egui::Context,
        inference: impl Inference,
    ) -> Result<Self> {
        let wake = NativeWake::from_context(ctx);
        let (send, pending) = superseding_channel::<Demand>();
        let (publish, receive) = channel();
        let thread = Builder::new()
            .name("rat-beliefs".into())
            .spawn(move || {
                while let Ok(Demand { key, table }) = pending.recv() {
                    let store = data.sandtable(&key.slug);
                    let cache = Cache::new(&cache_path, data.clone(), key.cache.ceiling_mib);
                    let queries: Vec<_> = table
                        .diagram
                        .nodes
                        .iter()
                        .flat_map(|node| node.queries.iter().cloned())
                        .collect();
                    let ask = |gambit| {
                        inference.ask(
                            InferenceInput {
                                sandtable: &key.slug,
                                store: &store,
                                revision: &table.revision,
                                gambit,
                                settings: &key.inference,
                                cache: &cache,
                            },
                            &[],
                            &queries,
                            Duration::from_secs(15),
                        )
                    };
                    let baseline = ask(None);
                    let gambit = key.gambit.as_ref().map(|gambit| ask(Some(gambit)));
                    if publish
                        .send(Reading {
                            key,
                            baseline,
                            gambit,
                        })
                        .is_err()
                    {
                        break;
                    }
                    let _woken = wake.request_repaint();
                }
            })
            .context("start belief reader")?;
        Ok(Self {
            send: Some(send),
            receive,
            thread: Some(thread),
        })
    }

    pub fn ask(&self, key: Key, table: Arc<Table>) -> Result<()> {
        self.send
            .as_ref()
            .context("belief reader is retired")?
            .offer(Demand { key, table })
            .map_err(|_| Fault::Platform(anyhow::anyhow!("belief reader stopped")))?;
        Ok(())
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        drop(self.send.take());
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            eprintln!("rat: belief reader stopped unexpectedly");
        }
    }
}
