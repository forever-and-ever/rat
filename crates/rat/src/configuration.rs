//! Settings shared by the GUI and MCP.

use std::time::Duration;

use eternalist_apps::{
    ApplicationPaths,
    configuration::{Configuration as Admit, ConfigurationLedger},
};
use serde::{Deserialize, Serialize, de::Error as _};

use crate::{Fault, Result, disk::FORMAT};
use brass_poolrooms::chrome::FontScale;

#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Configuration {
    // The first revision must introduce the version even if every other field was defaulted.
    #[serde(skip_serializing_if = "Option::is_none", deserialize_with = "version")]
    format: Option<u32>,
    #[serde(default)]
    pub font_size: FontScale,
    #[serde(default)]
    pub inference: InferenceSettings,
    #[serde(default)]
    pub cache: CacheSettings,
}

fn version<'de, D: serde::Deserializer<'de>>(
    input: D,
) -> std::result::Result<Option<u32>, D::Error> {
    let version = u32::deserialize(input)?;
    if version == FORMAT {
        Ok(Some(version))
    } else {
        Err(D::Error::custom(format!("unsupported format {version}")))
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct InferenceSettings {
    pub forward_draws: u32,
    pub chains: u32,
    pub tune: u32,
    pub draws: u32,
    pub particles: u32,
}

impl Default for InferenceSettings {
    fn default() -> Self {
        Self {
            forward_draws: 16_384,
            chains: 4,
            tune: 1000,
            draws: 1000,
            particles: 4096,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct CacheSettings {
    pub ceiling_mib: u32,
}

impl Default for CacheSettings {
    fn default() -> Self {
        Self { ceiling_mib: 2048 }
    }
}

impl Admit for Configuration {
    fn validate(&self) -> std::result::Result<(), String> {
        let InferenceSettings {
            forward_draws,
            chains,
            draws,
            particles,
            ..
        } = self.inference;
        if [forward_draws, chains, draws, particles].contains(&0) {
            return Err("forward_draws, chains, draws and particles must be positive".into());
        }
        Ok(())
    }
}

/// Open the GUI's configuration ledger.
///
/// # Errors
/// Returns a fault if the writer cannot start. Inspect the ledger for file faults.
pub fn ledger(
    paths: &ApplicationPaths,
    ctx: &egui::Context,
    settle: Duration,
) -> Result<ConfigurationLedger<Configuration>> {
    ConfigurationLedger::raise("rat-config", ctx, paths.config.join("rat.toml"), settle)
        .map_err(Fault::Platform)
}

/// Revise the live settings, recording the active format on the first write.
///
/// # Errors
/// Returns a fault if the ledger refuses the revision.
pub fn revise(
    ledger: &mut ConfigurationLedger<Configuration>,
    edit: impl FnOnce(&mut Configuration),
) -> Result<bool> {
    ledger
        .revise(|config| {
            edit(config);
            config.format = Some(FORMAT);
        })
        .map_err(Fault::Platform)
}

pub(crate) fn read(paths: &ApplicationPaths) -> Result<Configuration> {
    let cfg = ledger(paths, &egui::Context::default(), Duration::from_millis(100))?;
    if let Some(fault) = cfg.fault() {
        return Err(Fault::Configuration(fault.to_string()));
    }
    Ok(cfg.live().clone())
}
