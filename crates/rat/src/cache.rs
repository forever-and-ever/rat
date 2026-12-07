//! Ensemble custody, publication and retention.

mod posterior;

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::{BufReader, BufWriter, Read as _, Write as _},
    path::{Path, PathBuf},
    time::SystemTime,
};

pub use rat_engine::compile::Route;
use rat_engine::{infer::NutsTuning, readout::SuspectReason};
use serde::{Deserialize, Serialize};

use crate::{
    Fault, Result,
    configuration::InferenceSettings,
    data::{AttachmentName, Data, Hash, RevisionNo, Slug},
    disk::{self, At as _, Lock},
};

const RECENT_REVISIONS: u32 = 8;
const DRAW_BYTES: u64 = 8;
const MANIFEST_FORMAT: u32 = 2;
const TUNING_EPOCH: u32 = 2;

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct EnsembleKey(Hash);

impl EnsembleKey {
    pub fn as_str(&self) -> &str {
        self.0.as_str()
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Inputs {
    pub epoch: u32,
    pub model: String,
    pub attachments: BTreeMap<AttachmentName, Hash>,
    pub gambit: Vec<String>,
    pub settings: InferenceSettings,
    pub seed: Seed,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Seed(u64);

impl Seed {
    pub fn sandtable(slug: &Slug) -> Self {
        use sha2::{Digest as _, Sha256};
        let digest = Sha256::digest(slug.as_str());
        let mut seed = [0; 8];
        seed.copy_from_slice(&digest[..8]);
        Self(u64::from_le_bytes(seed))
    }

    pub const fn get(self) -> u64 {
        self.0
    }
}

impl Serialize for Seed {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(&format!("{:016x}", self.0))
    }
}

impl<'de> Deserialize<'de> for Seed {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        use serde::de::Error as _;
        let text = String::deserialize(deserializer)?;
        if text.len() != 16
            || !text
                .bytes()
                .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
        {
            return Err(D::Error::custom(
                "a seed must be 16 lowercase hexadecimal digits",
            ));
        }
        u64::from_str_radix(&text, 16)
            .map(Self)
            .map_err(D::Error::custom)
    }
}

impl Inputs {
    /// Hash the canonical encoding of the inputs.
    ///
    /// # Errors
    /// Returns a fault if inputs cannot be encoded.
    pub fn key(&self) -> Result<EnsembleKey> {
        Ok(EnsembleKey(Hash::bytes(disk::encode(self)?.as_bytes())))
    }
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "Route", rename_all = "snake_case")]
pub(crate) enum RouteWire {
    Forward,
    Nuts,
    Smc,
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct Origin {
    pub sandtable: Slug,
    pub revision: RevisionNo,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct NodeColumn {
    pub node: String,
    pub plates: Vec<String>,
    pub extents: Vec<u32>,
    pub offset: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct DensityColumns {
    pub log_prior: u64,
    pub log_likelihood: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Diagnostics {
    pub suspect: Vec<StoredSuspectReason>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct StoredSuspectReason(#[serde(with = "SuspectRecord")] pub SuspectReason);

#[derive(Serialize, Deserialize)]
#[serde(
    remote = "SuspectReason",
    tag = "kind",
    content = "reading",
    rename_all = "snake_case"
)]
enum SuspectRecord {
    RHat(f64),
    RHatUnavailable,
    BulkEss(f64),
    TailEss(f64),
    Divergences { chain: usize, count: usize },
    EnergyBfmi { chain: usize, value: f64 },
    EnergyBfmiUnavailable { chain: usize },
    ParetoK(f64),
    ParetoKUnavailable,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct StoredNutsTuning(#[serde(with = "NutsTuningWire")] pub NutsTuning);

#[derive(Serialize, Deserialize)]
#[serde(remote = "NutsTuning", rename_all = "snake_case")]
enum NutsTuningWire {
    Fast,
    Careful,
    Thorough,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Layout {
    #[serde(with = "RouteWire")]
    pub route: Route,
    pub draws: u32,
    pub chain_boundaries: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub chain_tuning: Vec<StoredNutsTuning>,
    pub nodes: Vec<NodeColumn>,
    pub diagnostics: Diagnostics,
    pub densities: Option<DensityColumns>,
    pub log_evidence: Option<f64>,
}

impl Layout {
    fn value_count(&self, epoch: u32) -> Option<u64> {
        let chains = &self.chain_boundaries;
        let tuning_count = if epoch < TUNING_EPOCH {
            0
        } else {
            chains.len().saturating_sub(1)
        };
        if self.chain_tuning.len() != tuning_count
            || self.draws == 0
            || self.nodes.is_empty()
            || (!chains.is_empty()
                && (self.route != Route::Nuts
                    || chains.first() != Some(&0)
                    || chains.last() != Some(&self.draws)
                    || !chains.windows(2).all(|ends| ends[0] < ends[1])))
        {
            return None;
        }
        let draws = u64::from(self.draws);
        let mut cursor = 0_u64;
        let mut names = BTreeSet::new();
        for column in &self.nodes {
            if column.plates.len() != column.extents.len()
                || column.offset != cursor
                || !names.insert(&column.node)
                || column.extents.contains(&0)
            {
                return None;
            }
            let elements = column
                .extents
                .iter()
                .try_fold(1_u64, |count, extent| count.checked_mul(u64::from(*extent)))?;
            cursor = cursor.checked_add(elements.checked_mul(draws)?)?;
        }
        match (self.route, self.densities) {
            (Route::Forward, None) => Some(cursor),
            (Route::Nuts | Route::Smc, Some(columns))
                if columns.log_prior == cursor
                    && columns.log_likelihood == cursor.checked_add(draws)? =>
            {
                cursor.checked_add(2 * draws)
            }
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    pub key: EnsembleKey,
    pub inputs: Inputs,
    pub layout: Layout,
    pub origins: BTreeSet<Origin>,
}

pub struct Ensemble<'claim> {
    pub manifest: Manifest,
    draws: BufReader<File>,
    remaining: u64,
    _claim: &'claim Claim<'claim>,
}

impl Ensemble<'_> {
    /// Read the draw columns in manifest order.
    ///
    pub fn values(&mut self) -> impl Iterator<Item = std::io::Result<f64>> + '_ {
        std::iter::from_fn(|| {
            self.remaining = self.remaining.checked_sub(1)?;
            let mut bytes = [0; 8];
            if let Err(error) = self.draws.read_exact(&mut bytes) {
                self.remaining = 0;
                return Some(Err(error));
            }
            Some(Ok(f64::from_le_bytes(bytes)))
        })
    }
}

#[derive(Clone, Debug)]
pub struct Cache {
    root: PathBuf,
    data: Data,
    ceiling: u64,
}

impl Cache {
    pub fn new(root: &Path, data: Data, ceiling_mib: u32) -> Self {
        Self {
            root: root.to_owned(),
            data,
            ceiling: u64::from(ceiling_mib) << 20,
        }
    }

    /// Wait for exclusive custody of one Ensemble key.
    ///
    /// # Errors
    /// Returns a fault if a claim file cannot be locked or inputs cannot be encoded.
    pub fn claim(&self, inputs: Inputs) -> Result<Claim<'_>> {
        let key = inputs.key()?;
        let lock = Lock::acquire(&self.claim_path(&key))?;
        Ok(Claim {
            cache: self,
            key,
            inputs,
            _lock: lock,
        })
    }

    fn claim_path(&self, key: &EnsembleKey) -> PathBuf {
        self.root
            .join("claims")
            .join(format!("{}.lock", key.as_str()))
    }

    fn ensemble_dir(&self, key: &EnsembleKey) -> PathBuf {
        self.root.join("ensembles").join(key.as_str())
    }

    /// Reap unclaimed Ensembles outside the retention window or byte ceiling.
    ///
    /// # Errors
    /// Returns a fault if the store cannot be pruned. Busy claims are retained.
    pub fn prune(&self) -> Result<()> {
        let _publisher = Lock::acquire(&self.root.join("claims/retention.lock"))?;
        self.prune_locked(0, None).map(drop)
    }

    fn prune_locked(&self, reserve: u64, except: Option<&EnsembleKey>) -> Result<u64> {
        let mut heads = BTreeMap::new();
        let mut entries = Vec::new();
        let mut bytes = 0_u64;
        for entry in disk::entries(&self.root.join("ensembles"))? {
            let name = entry.file_name();
            let dir = entry.path();
            if name.to_str().is_some_and(|name| name.starts_with(".rat-")) {
                fs::remove_dir_all(&dir).at(&dir)?;
                continue;
            }
            let Some(key) = name
                .to_str()
                .and_then(|name| name.parse().ok())
                .map(EnsembleKey)
            else {
                continue;
            };
            if except == Some(&key) || !entry.file_type().at(&dir)?.is_dir() {
                continue;
            }
            let mut size = 0_u64;
            for file in disk::entries(&dir)? {
                size = size.saturating_add(file.metadata().at(&file.path())?.len());
            }
            bytes = bytes.saturating_add(size);
            let path = dir.join("manifest.toml");
            let manifest = disk::read_versions::<Manifest>(&path, 1..=MANIFEST_FORMAT);
            // A cache entry with an unreadable manifest is disposable.
            let recent = if let Ok(Some(manifest)) = manifest {
                let mut recent = false;
                for origin in manifest.origins {
                    let head = match heads.entry(origin.sandtable.clone()) {
                        std::collections::btree_map::Entry::Occupied(head) => *head.get(),
                        std::collections::btree_map::Entry::Vacant(head) => {
                            *head.insert(self.data.sandtable(&origin.sandtable).head()?)
                        }
                    };
                    if head
                        .and_then(|head| head.get().checked_sub(origin.revision.get()))
                        .is_some_and(|age| age < RECENT_REVISIONS)
                    {
                        recent = true;
                        break;
                    }
                }
                recent
            } else {
                false
            };
            let access = fs::metadata(&path)
                .and_then(|metadata| metadata.modified())
                .unwrap_or(SystemTime::UNIX_EPOCH);
            entries.push((recent, access, dir, size, key));
        }
        entries.sort_unstable_by(|a, b| (&a.0, &a.1, &a.2).cmp(&(&b.0, &b.1, &b.2)));
        for (recent, _, dir, size, key) in entries {
            if recent && bytes.saturating_add(reserve) <= self.ceiling {
                break;
            }
            if let Some(_claim) = Lock::try_acquire(&self.claim_path(&key))? {
                fs::remove_dir_all(&dir).at(&dir)?;
                bytes = bytes.saturating_sub(size);
            }
        }
        Ok(bytes)
    }
}

#[must_use = "the claim owns the Ensemble until it is released"]
pub struct Claim<'a> {
    cache: &'a Cache,
    key: EnsembleKey,
    inputs: Inputs,
    _lock: Lock,
}

impl Claim<'_> {
    pub fn key(&self) -> &EnsembleKey {
        &self.key
    }

    /// Read the Ensemble, updating its recency and retention origin.
    ///
    /// # Errors
    /// Returns a fault if an existing Ensemble is corrupt or cannot be read.
    pub fn read(&self, origin: Origin) -> Result<Option<Ensemble<'_>>> {
        let dir = self.cache.ensemble_dir(&self.key);
        let path = dir.join("manifest.toml");
        let Some(mut manifest) = disk::read_versions::<Manifest>(&path, 1..=MANIFEST_FORMAT)?
        else {
            if disk::absent(fs::metadata(&dir), &dir)?.is_some() {
                return Err(Fault::Corrupt {
                    path,
                    detail: "Ensemble directory has no manifest".into(),
                });
            }
            return Ok(None);
        };
        let invalid = || Fault::Corrupt {
            path: path.clone(),
            detail: "inconsistent Ensemble manifest or draws".into(),
        };
        let count = manifest
            .layout
            .value_count(self.inputs.epoch)
            .and_then(|n| n.checked_mul(DRAW_BYTES))
            .ok_or_else(invalid)?;
        let file = dir.join("draws.f64");
        let draws = disk::absent(File::open(&file), &file)?.ok_or_else(invalid)?;
        if draws.metadata().at(&file)?.len() != count
            || manifest.key != self.key
            || manifest.inputs != self.inputs
        {
            return Err(invalid());
        }
        let _publisher = Lock::acquire(&self.cache.root.join("claims/retention.lock"))?;
        if manifest.origins.insert(origin) {
            let text = self.cache.admit(&manifest, count, &self.key)?;
            let stage = disk::temporary(&dir, text.as_bytes())?;
            stage.persist(&path).map_err(|e| e.error).at(&path)?;
        } else {
            File::options()
                .write(true)
                .open(&path)
                .at(&path)?
                .set_modified(SystemTime::now())
                .at(&path)?;
        }
        Ok(Some(Ensemble {
            manifest,
            draws: BufReader::new(draws),
            remaining: count / DRAW_BYTES,
            _claim: self,
        }))
    }

    /// Evict the entry under this claim before recomputing it.
    ///
    /// # Errors
    /// Returns a fault if the cache entry cannot be removed.
    pub fn discard(&mut self) -> Result<()> {
        let _publisher = Lock::acquire(&self.cache.root.join("claims/retention.lock"))?;
        let dir = self.cache.ensemble_dir(&self.key);
        disk::absent(fs::remove_dir_all(&dir), &dir)?;
        Ok(())
    }

    /// Publish a complete Ensemble under this claim.
    ///
    /// # Errors
    /// Returns a fault on invalid layout, incorrect draw count, existing entry,
    /// storage failure or insufficient cache space.
    pub fn publish(
        &self,
        origin: Origin,
        layout: Layout,
        values: impl IntoIterator<Item = f64>,
    ) -> Result<()> {
        let count = layout
            .value_count(self.inputs.epoch)
            .ok_or_else(|| Fault::Input("invalid Ensemble layout".into()))?;
        let bytes = count.checked_mul(DRAW_BYTES).ok_or(Fault::CacheFull)?;
        let manifest = Manifest {
            key: self.key.clone(),
            inputs: self.inputs.clone(),
            layout,
            origins: BTreeSet::from([origin]),
        };
        let _publisher = Lock::acquire(&self.cache.root.join("claims/retention.lock"))?;
        let dir = self.cache.ensemble_dir(&self.key);
        if disk::absent(fs::metadata(&dir), &dir)?.is_some() {
            return Err(Fault::Conflict("Ensemble already exists".into()));
        }
        let text = self.cache.admit(&manifest, bytes, &self.key)?;
        let parent = disk::parent(&dir)?;
        fs::create_dir_all(parent).at(parent)?;
        let cell = tempfile::Builder::new()
            .prefix(".rat-")
            .tempdir_in(parent)
            .at(parent)?;
        let path = cell.path().join("draws.f64");
        let mut writer = BufWriter::new(File::create_new(&path).at(&path)?);
        let mut values = values.into_iter();
        for _ in 0..count {
            let value = values
                .next()
                .ok_or_else(|| Fault::Input("too few Ensemble values".into()))?;
            writer.write_all(&value.to_le_bytes()).at(&path)?;
        }
        if values.next().is_some() {
            return Err(Fault::Input("too many Ensemble values".into()));
        }
        writer.flush().at(&path)?;
        writer.get_ref().sync_all().at(&path)?;
        drop(writer);
        let path = cell.path().join("manifest.toml");
        let mut file = File::create_new(&path).at(&path)?;
        file.write_all(text.as_bytes()).at(&path)?;
        file.sync_all().at(&path)?;
        drop(file);
        disk::sync_dir(cell.path())?;
        fs::rename(cell.path(), &dir).at(&dir)?;
        disk::sync_dir(parent)
    }
}

impl Cache {
    fn admit(&self, manifest: &Manifest, draw_bytes: u64, key: &EnsembleKey) -> Result<String> {
        let text = disk::encode_versioned(manifest, MANIFEST_FORMAT)?;
        let bytes = draw_bytes.saturating_add(u64::try_from(text.len()).unwrap_or(u64::MAX));
        if bytes > self.ceiling
            || self.prune_locked(bytes, Some(key))?.saturating_add(bytes) > self.ceiling
        {
            return Err(Fault::CacheFull);
        }
        Ok(text)
    }
}

#[cfg(test)]
mod tests;
