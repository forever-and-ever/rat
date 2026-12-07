//! Ephemeral Flares and Proposals exchanged between the MCP and GUI.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use eternalist_apps::ApplicationPaths;
use serde::{Deserialize, Serialize};
use time::{Duration, OffsetDateTime};

use crate::{
    Fault, Result,
    data::{FlareNote, Hash, Slug},
    disk,
    state::Gambit,
};

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(transparent)]
pub struct SessionId(Hash);

impl SessionId {
    /// Allocate an independent Flare slot for one MCP session.
    ///
    /// # Errors
    /// Returns a fault if the operating system cannot supply randomness.
    pub fn new() -> Result<Self> {
        nonce().map(Self)
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ProposalId(Hash);

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Flare {
    pub sandtable: Slug,
    pub nodes: Vec<String>,
    pub note: FlareNote,
    #[serde(with = "time::serde::rfc3339")]
    pub expires: OffsetDateTime,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Proposal {
    pub sandtable: Slug,
    #[serde(flatten)]
    pub gambit: Gambit,
}

#[derive(Clone, Debug)]
pub struct Mailbox {
    root: PathBuf,
}

impl Mailbox {
    pub fn new(paths: &ApplicationPaths) -> Self {
        Self {
            root: paths
                .runtime
                .clone()
                .unwrap_or_else(|| paths.cache.join("mailbox")),
        }
    }

    pub(crate) fn root(&self) -> &Path {
        &self.root
    }

    /// Fire a Flare, superseding this session's previous Flare.
    ///
    /// # Errors
    /// Refuses an empty node list or an unsuccessful publication.
    pub fn fire(
        &self,
        session: &SessionId,
        sandtable: Slug,
        nodes: Vec<String>,
        note: FlareNote,
    ) -> Result<Flare> {
        if nodes.is_empty() {
            return Err(Fault::Input("a Flare must name at least one node".into()));
        }
        let now = OffsetDateTime::now_utc();
        let flare = Flare {
            sandtable,
            nodes,
            note,
            expires: now + Duration::minutes(10),
        };
        let tmp = self.root.join("tmp");
        let _writer = disk::scratch(&tmp)?;
        let dir = self.root.join("flares");
        for entry in disk::entries(&dir)? {
            let path = entry.path();
            if identifier(&path).is_some()
                && disk::read::<Flare>(&path)
                    .is_ok_and(|entry| entry.is_some_and(|past| past.expires <= now))
            {
                disk::remove(&path)?;
            }
        }
        disk::replace(&dir.join(format!("{}.toml", session.0)), &tmp, &flare)?;
        Ok(flare)
    }

    /// Read the newest unexpired Flare addressed to this Sandtable.
    ///
    /// # Errors
    /// Returns a fault if a Flare cannot be read.
    pub fn newest_flare(&self, sandtable: &Slug, now: OffsetDateTime) -> Result<Option<Flare>> {
        let mut newest: Option<Flare> = None;
        for entry in disk::entries(&self.root.join("flares"))? {
            let path = entry.path();
            if identifier(&path).is_some()
                && let Some(flare) = disk::read::<Flare>(&path)?
                && flare.sandtable == *sandtable
                && flare.expires > now
                && newest
                    .as_ref()
                    .is_none_or(|prior| prior.expires < flare.expires)
            {
                newest = Some(flare);
            }
        }
        Ok(newest)
    }

    /// Publish a Proposal for the GUI.
    ///
    /// # Errors
    /// Returns a fault if the mailbox cannot accept the Proposal.
    pub(crate) fn propose(&self, proposal: &Proposal) -> Result<ProposalId> {
        let tmp = self.root.join("tmp");
        let _writer = disk::scratch(&tmp)?;
        let file = disk::temporary(&tmp, disk::encode(proposal)?.as_bytes())?;
        let dir = self.root.join("proposals");
        loop {
            let id = ProposalId(nonce()?);
            if disk::link(&file, &dir.join(format!("{}.toml", id.0)))? {
                return Ok(id);
            }
        }
    }

    /// List pending Proposals without acknowledging them.
    ///
    /// # Errors
    /// Returns a fault if a Proposal cannot be read.
    pub fn proposals(&self) -> Result<BTreeMap<ProposalId, Proposal>> {
        let mut proposals = BTreeMap::new();
        for entry in disk::entries(&self.root.join("proposals"))? {
            let path = entry.path();
            if let Some(hash) = identifier(&path)
                && let Some(proposal) = disk::read(&path)?
            {
                proposals.insert(ProposalId(hash), proposal);
            }
        }
        Ok(proposals)
    }

    /// Delete a Proposal after its Gambit reaches state.
    ///
    /// # Errors
    /// Returns a fault if a Proposal cannot be removed.
    pub fn acknowledge(&self, id: &ProposalId) -> Result<()> {
        disk::remove(&self.root.join("proposals").join(format!("{}.toml", id.0)))
    }
}

fn identifier(path: &Path) -> Option<Hash> {
    path.file_name()?
        .to_str()?
        .strip_suffix(".toml")?
        .parse()
        .ok()
}

fn nonce() -> Result<Hash> {
    let mut bytes = [0; 32];
    getrandom::fill(&mut bytes).map_err(|e| Fault::Input(format!("mailbox nonce: {e}")))?;
    Ok(Hash::bytes(&bytes))
}
