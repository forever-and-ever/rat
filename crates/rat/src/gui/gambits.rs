use std::{
    collections::{BTreeMap, BTreeSet},
    time::Duration,
};

use eternalist_apps::{ScribeOutcome, SettledScribe};

use crate::{
    Result,
    data::{Author, GambitDescription, GambitName, RevisionNo, Slug},
    mailbox::ProposalId,
    state::{Gambit, Gambits, State},
};

pub(super) struct Book {
    pub entries: Gambits,
    scribe: Option<SettledScribe<Gambits>>,
    proposals: BTreeMap<ProposalId, u64>,
    pending: Option<u64>,
}

impl Book {
    pub fn opened(entries: Gambits) -> Self {
        Self {
            entries,
            scribe: None,
            proposals: BTreeMap::new(),
            pending: None,
        }
    }

    pub fn draft(&self, head: RevisionNo) -> Result<Gambit> {
        let name = (1..=self.entries.len() + 1)
            .map(|number| format!("gambit-{number}").parse::<GambitName>())
            .find(|name| {
                name.as_ref()
                    .is_ok_and(|name| !self.entries.contains_key(name))
            })
            .transpose()?
            .ok_or_else(|| crate::Fault::Conflict("No free Gambit names".into()))?;
        let description = GambitDescription::admit(
            format!("Explore {}", name.as_str().replace('-', " ")),
            "Gambit description",
        )?;
        Ok(Gambit {
            name,
            description,
            author: Author::Owner,
            base: head,
            visible: true,
            ops: Vec::new(),
        })
    }

    pub fn propose(&mut self, id: ProposalId, mut gambit: Gambit) -> Result<bool> {
        if self.proposals.contains_key(&id) {
            return Ok(false);
        }
        gambit.author = Author::Agent;
        let stem = gambit.name.as_str().chars().take(35).collect::<String>();
        for number in 1.. {
            if let Some(old) = self.entries.get(&gambit.name) {
                if old == &gambit {
                    break;
                }
                gambit.name = format!("{stem}-{number}").parse()?;
            } else {
                self.entries.insert(gambit.name.clone(), gambit);
                break;
            }
        }
        self.proposals.insert(id, u64::MAX);
        Ok(true)
    }

    pub fn save(&mut self, state: &State, slug: &Slug, ctx: &egui::Context) -> Result<()> {
        let scribe = if let Some(scribe) = self.scribe.as_mut() {
            scribe
        } else {
            self.scribe
                .insert(state.gambit_scribe(slug, ctx, Duration::from_millis(240))?)
        };
        let sequence = scribe.submit(self.entries.clone())?;
        for target in self.proposals.values_mut() {
            *target = sequence;
        }
        self.pending = Some(sequence);
        Ok(())
    }

    pub fn absorb(&mut self) -> Result<BTreeSet<ProposalId>> {
        match self.scribe.as_ref().and_then(SettledScribe::take_outcome) {
            Some(ScribeOutcome::Saved { sequence }) => {
                let done: BTreeSet<_> = self
                    .proposals
                    .iter()
                    .filter_map(|(id, needed)| (*needed <= sequence).then_some(id.clone()))
                    .collect();
                self.proposals.retain(|id, _| !done.contains(id));
                if self.pending.is_some_and(|latest| latest <= sequence) {
                    self.pending = None;
                }
                Ok(done)
            }
            Some(ScribeOutcome::Fault { message, .. }) => {
                Err(crate::Fault::Platform(anyhow::Error::msg(message)))
            }
            None => Ok(BTreeSet::new()),
        }
    }

    pub fn flush(&mut self) -> Result<()> {
        if self.pending.is_some()
            && let Some(scribe) = &mut self.scribe
        {
            scribe.flush(self.entries.clone())?;
            self.pending = None;
        }
        Ok(())
    }
}
