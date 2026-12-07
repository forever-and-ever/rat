use std::{
    fs::{self, File, TryLockError},
    io::{self, Write as _},
    ops::RangeInclusive,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize, de::DeserializeOwned};
use tempfile::{Builder, NamedTempFile};
use thiserror::Error;

pub(crate) const FORMAT: u32 = 1;

pub type Result<T> = std::result::Result<T, Fault>;

#[derive(Debug, Error)]
pub enum Fault {
    #[error("{path}: {source}")]
    Io { path: PathBuf, source: io::Error },
    #[error("{path}: invalid contents: {detail}")]
    Corrupt { path: PathBuf, detail: String },
    #[error("{path}: format {format} is not supported")]
    Format { path: PathBuf, format: u32 },
    #[error("{0}")]
    Input(String),
    #[error("{0}")]
    Missing(String),
    #[error("{0}")]
    Conflict(String),
    #[error("inference: {0}")]
    Inference(String),
    #[error("two Ensemble computations are in flight; retry when one finishes")]
    InferenceBusy,
    #[error("no room for this Ensemble within the cache ceiling")]
    CacheFull,
    #[error("Rat is handling four requests; retry when a slot opens")]
    Busy,
    #[error("configuration: {0}")]
    Configuration(String),
    #[error(transparent)]
    Platform(#[from] anyhow::Error),
}

pub(crate) trait At<T> {
    fn at(self, path: &Path) -> Result<T>;
}

impl<T> At<T> for io::Result<T> {
    fn at(self, path: &Path) -> Result<T> {
        self.map_err(|source| Fault::Io {
            path: path.to_owned(),
            source,
        })
    }
}

#[derive(Serialize, Deserialize)]
struct Document<T> {
    format: u32,
    #[serde(flatten)]
    body: T,
}

pub(crate) fn encode(body: &impl Serialize) -> Result<String> {
    encode_versioned(body, FORMAT)
}

pub(crate) fn encode_versioned(body: &impl Serialize, format: u32) -> Result<String> {
    toml::to_string_pretty(&Document { format, body })
        .map_err(|err| Fault::Input(format!("encode TOML: {err}")))
}

pub(crate) fn read<T: DeserializeOwned>(path: &Path) -> Result<Option<T>> {
    read_versions(path, FORMAT..=FORMAT)
}

pub(crate) fn read_versions<T: DeserializeOwned>(
    path: &Path,
    supported: RangeInclusive<u32>,
) -> Result<Option<T>> {
    #[derive(Deserialize)]
    struct Version {
        format: u32,
    }
    let Some(source) = absent(fs::read_to_string(path), path)? else {
        return Ok(None);
    };
    let corrupt = |error: toml::de::Error| Fault::Corrupt {
        path: path.to_owned(),
        detail: error.to_string(),
    };
    let Version { format } = toml::from_str(&source).map_err(corrupt)?;
    if !supported.contains(&format) {
        return Err(Fault::Format {
            path: path.to_owned(),
            format,
        });
    }
    let document: Document<T> = toml::from_str(&source).map_err(corrupt)?;
    Ok(Some(document.body))
}

pub(crate) fn absent<T>(read: io::Result<T>, path: &Path) -> Result<Option<T>> {
    match read {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        result => result.at(path).map(Some),
    }
}

pub(crate) fn entries(path: &Path) -> Result<Vec<fs::DirEntry>> {
    absent(fs::read_dir(path), path)?
        .into_iter()
        .flatten()
        .map(|entry| entry.at(path))
        .collect()
}

pub(crate) fn parent(path: &Path) -> Result<&Path> {
    path.parent()
        .ok_or_else(|| Fault::Input(format!("{} has no parent", path.display())))
}

pub(crate) fn temporary(dir: &Path, bytes: &[u8]) -> Result<NamedTempFile> {
    fs::create_dir_all(dir).at(dir)?;
    let mut file = Builder::new().prefix(".rat-").tempfile_in(dir).at(dir)?;
    file.write_all(bytes).at(dir)?;
    file.as_file().sync_all().at(dir)?;
    Ok(file)
}

pub(crate) fn link(file: &NamedTempFile, path: &Path) -> Result<bool> {
    let dir = parent(path)?;
    fs::create_dir_all(dir).at(dir)?;
    match fs::hard_link(file.path(), path) {
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => Ok(false),
        result => result.at(path).map(|()| true),
    }
}

pub(crate) fn replace(path: &Path, tmp: &Path, value: &impl Serialize) -> Result<()> {
    let text = encode(value)?;
    fs::create_dir_all(parent(path)?).at(path)?;
    temporary(tmp, text.as_bytes())?
        .persist(path)
        .map_err(|e| e.error)
        .at(path)?;
    Ok(())
}

pub(crate) fn remove(path: &Path) -> Result<()> {
    absent(fs::remove_file(path), path)?;
    Ok(())
}

/// Sync a directory after publication; Windows offers no portable directory sync.
pub(crate) fn sync_dir(path: &Path) -> Result<()> {
    #[cfg(unix)]
    File::open(path).at(path)?.sync_all().at(path)?;
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

#[must_use = "dropping the guard releases the lock"]
pub(crate) struct Lock {
    _file: File,
}

impl Lock {
    fn open(path: &Path) -> Result<File> {
        fs::create_dir_all(parent(path)?).at(path)?;
        File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .at(path)
    }

    pub(crate) fn acquire(path: &Path) -> Result<Self> {
        let file = Self::open(path)?;
        file.lock().at(path)?;
        Ok(Self { _file: file })
    }

    pub(crate) fn try_acquire(path: &Path) -> Result<Option<Self>> {
        let file = Self::open(path)?;
        match file.try_lock() {
            Ok(()) => Ok(Some(Self { _file: file })),
            Err(TryLockError::WouldBlock) => Ok(None),
            Err(TryLockError::Error(error)) => Err(error).at(path),
        }
    }
}

/// An exclusive writer owns every scratch entry in this directory.
pub(crate) fn scratch(dir: &Path) -> Result<Lock> {
    let lock = Lock::acquire(&dir.join("writer.lock"))?;
    for entry in entries(dir)? {
        if entry
            .file_name()
            .to_str()
            .is_some_and(|name| name.starts_with(".rat-"))
        {
            remove(&entry.path())?;
        }
    }
    Ok(lock)
}
