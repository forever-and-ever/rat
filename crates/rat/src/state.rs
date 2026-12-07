//! GUI state, read-only to the MCP.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    time::Duration,
};

use eternalist_apps::SettledScribe;
use serde::{Deserialize, Serialize};

use crate::{
    Fault, Result,
    data::{Author, GambitDescription, GambitName, RevisionNo, Slug},
    disk,
};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Sight {
    pub open: Option<Slug>,
    pub follow: bool,
    pub inspector: Inspector,
    #[serde(default)]
    pub sandtables: BTreeMap<Slug, SandtableSight>,
}

impl Default for Sight {
    fn default() -> Self {
        Self {
            open: None,
            follow: true,
            inspector: Inspector::default(),
            sandtables: BTreeMap::new(),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Inspector {
    pub panel: InspectorPanel,
    pub scroll: f64,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InspectorPanel {
    #[default]
    Sandtables,
    Node,
    Gambits,
    Revisions,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SandtableSight {
    pub seen: Option<RevisionNo>,
    #[serde(default)]
    pub selected: Vec<String>,
    pub gambit: Option<GambitName>,
    pub pan: [f64; 2],
    pub zoom: f64,
}

impl Default for SandtableSight {
    fn default() -> Self {
        Self {
            seen: None,
            selected: Vec::new(),
            gambit: None,
            pan: [0.0; 2],
            zoom: 1.0,
        }
    }
}

impl Sight {
    fn validate(&self) -> Result<()> {
        if !self.inspector.scroll.is_finite() || self.inspector.scroll < 0.0 {
            return Err(Fault::Input(
                "Inspector scroll must be finite and nonnegative".into(),
            ));
        }
        for (slug, sight) in &self.sandtables {
            if !sight.zoom.is_finite()
                || sight.zoom <= 0.0
                || !sight
                    .pan
                    .iter()
                    .all(|displacement| displacement.is_finite())
            {
                return Err(Fault::Input(format!("invalid pan or zoom for {slug}")));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Gambit {
    pub name: GambitName,
    pub description: GambitDescription,
    pub author: Author,
    pub base: RevisionNo,
    pub visible: bool,
    pub ops: Vec<String>,
}

pub type Gambits = BTreeMap<GambitName, Gambit>;

#[derive(Debug, Clone)]
pub struct State {
    root: PathBuf,
}

impl State {
    pub fn new(root: &Path) -> Self {
        Self {
            root: root.to_owned(),
        }
    }

    /// Restore Sight; a missing file returns the unopened state.
    ///
    /// # Errors
    /// Returns a fault for invalid or unreadable state.
    pub fn sight(&self) -> Result<Sight> {
        let sight: Sight = disk::read(&self.root.join("sight.toml"))?.unwrap_or_default();
        sight.validate()?;
        Ok(sight)
    }

    fn gambit_dir(&self, slug: &Slug) -> PathBuf {
        self.root.join("gambits").join(slug.as_str())
    }

    /// Read the named Sandtable's saved Gambits.
    ///
    /// # Errors
    /// Returns a fault for invalid or unreadable Gambits.
    pub fn gambits(&self, slug: &Slug) -> Result<Gambits> {
        let dir = self.gambit_dir(slug);
        let mut gambits = Gambits::new();
        for entry in disk::entries(&dir)? {
            let filename = entry.file_name();
            if let Some(name) = filename
                .to_str()
                .and_then(|text| text.strip_suffix(".toml")?.parse::<GambitName>().ok())
                && let Some(gambit) = self.gambit(slug, &name)?
            {
                gambits.insert(name, gambit);
            }
        }
        Ok(gambits)
    }

    /// Read a saved Gambit by name.
    ///
    /// # Errors
    /// Returns a fault for an invalid or unreadable Gambit.
    pub fn gambit(&self, slug: &Slug, name: &GambitName) -> Result<Option<Gambit>> {
        let path = self.gambit_dir(slug).join(format!("{name}.toml"));
        let gambit: Option<Gambit> = disk::read(&path)?;
        if gambit.as_ref().is_some_and(|gambit| gambit.name != *name) {
            return Err(Fault::Corrupt {
                path,
                detail: "Gambit name differs from filename".into(),
            });
        }
        Ok(gambit)
    }

    /// Start the GUI's Sight writer. The host must hold its state lease.
    ///
    /// # Errors
    /// Returns a fault if the persistence worker cannot start.
    pub fn sight_scribe(
        &self,
        ctx: &egui::Context,
        settle: Duration,
    ) -> Result<SettledScribe<Sight>> {
        let state = self.clone();
        SettledScribe::spawn("rat-sight", ctx, settle, move |sight: Sight| {
            sight.validate()?;
            let tmp = state.root.join("tmp");
            let _writer = disk::scratch(&tmp)?;
            disk::replace(&state.root.join("sight.toml"), &tmp, &sight)?;
            disk::sync_dir(&state.root)?;
            Ok(())
        })
        .map_err(Fault::Platform)
    }

    /// Start the GUI's Gambit writer for one Sandtable. Each submission is its
    /// complete set of Gambits. The host must hold its state lease.
    ///
    /// # Errors
    /// Returns a fault if the persistence worker cannot start.
    pub fn gambit_scribe(
        &self,
        slug: &Slug,
        ctx: &egui::Context,
        settle: Duration,
    ) -> Result<SettledScribe<Gambits>> {
        let state = self.clone();
        let slug = slug.clone();
        SettledScribe::spawn("rat-gambits", ctx, settle, move |gambits: Gambits| {
            state.write_gambits(&slug, &gambits)?;
            Ok(())
        })
        .map_err(Fault::Platform)
    }

    fn write_gambits(&self, slug: &Slug, gambits: &Gambits) -> Result<()> {
        let tmp = self.root.join("tmp");
        let _writer = disk::scratch(&tmp)?;
        let dir = self.gambit_dir(slug);
        for (name, gambit) in gambits {
            if *name != gambit.name {
                return Err(Fault::Input(format!(
                    "Gambit under {name} is named {}",
                    gambit.name
                )));
            }
        }
        for (name, gambit) in gambits {
            disk::replace(&dir.join(format!("{name}.toml")), &tmp, gambit)?;
        }
        for name in self.gambits(slug)?.into_keys() {
            if !gambits.contains_key(&name) {
                disk::remove(&dir.join(format!("{name}.toml")))?;
            }
        }
        for root in dir.ancestors().take(3) {
            if root.is_dir() {
                disk::sync_dir(root)?;
            }
        }
        Ok(())
    }
}
