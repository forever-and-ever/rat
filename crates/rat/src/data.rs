//! Sandtables, immutable Revisions, content-addressed attachments and Marks.

use rat_engine::check::TextCap;
use rat_engine::check::text_violations;
use rat_engine::syntax::Span;

use std::{
    collections::BTreeMap,
    fmt::{self, Display, Formatter, Write as _},
    fs,
    num::NonZeroU32,
    path::{Path, PathBuf},
    str::FromStr,
};

use schemars::JsonSchema;
use serde::{Deserialize, Deserializer, Serialize, de};
use sha2::{Digest as _, Sha256};
use time::OffsetDateTime;

use crate::{
    Fault, Result,
    disk::{self, At as _},
};

macro_rules! name {
    ($kind:ident, $description:literal, $validate:expr) => {
        #[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, JsonSchema)]
        #[serde(transparent)]
        pub struct $kind(String);

        impl $kind {
            pub fn as_str(&self) -> &str {
                &self.0
            }
        }

        impl Display for $kind {
            fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
                formatter.write_str(self.as_str())
            }
        }

        impl FromStr for $kind {
            type Err = Fault;

            fn from_str(text: &str) -> Result<Self> {
                if ($validate)(text) {
                    Ok(Self(text.to_owned()))
                } else {
                    Err(Fault::Input(format!("invalid {}: {text:?}", $description)))
                }
            }
        }

        impl<'de> Deserialize<'de> for $kind {
            fn deserialize<D: Deserializer<'de>>(input: D) -> std::result::Result<Self, D::Error> {
                String::deserialize(input)?
                    .parse()
                    .map_err(de::Error::custom)
            }
        }
    };
}

fn slug(text: &str) -> bool {
    let mut bytes = text.bytes();
    text.len() <= 48
        && bytes.next().is_some_and(alphanumeric)
        && bytes.all(|byte| alphanumeric(byte) || byte == b'-')
}

const fn alphanumeric(byte: u8) -> bool {
    byte.is_ascii_lowercase() || byte.is_ascii_digit()
}

fn hex(byte: u8) -> bool {
    byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase()
}

name!(Slug, "Sandtable slug", slug);
name!(GambitName, "Gambit name", slug);
name!(Hash, "SHA-256", |text: &str| text.len() == 64
    && text.bytes().all(hex));
name!(AttachmentName, "attachment name", |text: &str| !text
    .trim()
    .is_empty()
    && !text.contains(['\r', '\n', '\0']));
name!(MarkId, "Mark ID", |text: &str| {
    text.split_once('-').is_some_and(|(ms, suffix)| {
        !ms.is_empty()
            && ms.bytes().all(|byte| byte.is_ascii_digit())
            && suffix.len() == 4
            && suffix.bytes().all(hex)
    })
});

impl Hash {
    pub fn bytes(bytes: &[u8]) -> Self {
        let mut text = String::with_capacity(64);
        for byte in Sha256::digest(bytes) {
            let _ = write!(text, "{byte:02x}");
        }
        Self(text)
    }
}

/// Explanation text admitted under its field's word and character caps.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, JsonSchema)]
#[serde(transparent)]
pub struct Explanation<const CAP: usize>(String);

impl<const CAP: usize> Explanation<CAP> {
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Admit the text or report every violated bound.
    ///
    /// # Errors
    /// Refuses whitespace-only text and either bound being exceeded.
    pub fn admit(text: String, label: &str) -> Result<Self> {
        let errors = text_violations(
            TextCap {
                words: CAP,
                required: true,
            },
            &text,
            label,
            Span::default(),
        );
        if errors.is_empty() {
            Ok(Self(text))
        } else {
            Err(Fault::Input(
                errors
                    .into_iter()
                    .map(|error| error.message)
                    .collect::<Vec<_>>()
                    .join("\n"),
            ))
        }
    }
}

impl<'de, const CAP: usize> Deserialize<'de> for Explanation<CAP> {
    fn deserialize<D: Deserializer<'de>>(input: D) -> std::result::Result<Self, D::Error> {
        Self::admit(String::deserialize(input)?, "explanation").map_err(de::Error::custom)
    }
}

impl<const CAP: usize> Display for Explanation<CAP> {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

pub type RevisionReason = Explanation<20>;
pub type GambitDescription = Explanation<15>;
pub type FlareNote = Explanation<12>;
pub type MarkText = Explanation<40>;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Author {
    Owner,
    Agent,
}

impl Display for Author {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Owner => "owner",
            Self::Agent => "agent",
        })
    }
}

#[derive(
    Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize, JsonSchema,
)]
#[serde(transparent)]
pub struct RevisionNo(NonZeroU32);

impl RevisionNo {
    pub const FIRST: Self = Self(NonZeroU32::MIN);

    pub const fn get(self) -> u32 {
        self.0.get()
    }

    const fn next(self) -> Option<Self> {
        match self.0.checked_add(1) {
            Some(next) => Some(Self(next)),
            None => None,
        }
    }

    fn filename(self) -> String {
        format!("{:06}.toml", self.get())
    }
}

impl Display for RevisionNo {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

impl FromStr for RevisionNo {
    type Err = Fault;

    fn from_str(text: &str) -> Result<Self> {
        text.parse()
            .map(Self)
            .map_err(|_| Fault::Input(format!("invalid Revision number: {text:?}")))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Revision {
    pub number: RevisionNo,
    pub parent: Option<RevisionNo>,
    pub author: Author,
    #[serde(with = "time::serde::rfc3339")]
    pub at: OffsetDateTime,
    pub reason: RevisionReason,
    pub model: String,
    #[serde(default)]
    pub attachments: BTreeMap<AttachmentName, Hash>,
}

#[derive(Debug)]
pub(crate) struct CheckedRevision {
    pub(crate) model: String,
    pub(crate) attachments: BTreeMap<AttachmentName, Hash>,
    pub(crate) pending: BTreeMap<Hash, Vec<u8>>,
}

#[derive(Debug)]
pub(crate) enum Commit {
    Published(Revision),
    Moved(Option<RevisionNo>),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Mark {
    pub node: String,
    pub revision: RevisionNo,
    #[serde(with = "time::serde::rfc3339")]
    pub at: OffsetDateTime,
    pub note: Option<MarkText>,
    pub reply: Option<MarkReply>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MarkReply {
    #[serde(with = "time::serde::rfc3339")]
    pub at: OffsetDateTime,
    pub text: MarkText,
}

#[derive(Debug, Clone)]
pub struct Data {
    root: PathBuf,
}

impl Data {
    pub fn new(data: &Path) -> Self {
        Self {
            root: data.join("sandtables"),
        }
    }

    pub(crate) fn root(&self) -> &Path {
        &self.root
    }

    pub fn sandtable(&self, slug: &Slug) -> Sandtable {
        Sandtable {
            root: self.root.join(slug.as_str()),
        }
    }

    /// List all Sandtables with a published first Revision.
    ///
    /// # Errors
    /// Returns a fault if the Sandtable directory cannot be inspected.
    pub fn list(&self) -> Result<Vec<Slug>> {
        let mut names = Vec::new();
        for entry in disk::entries(&self.root)? {
            let filename = entry.file_name();
            if let Some(name) = filename.to_str().and_then(|text| text.parse().ok())
                && disk::absent(
                    fs::metadata(self.sandtable(&name).revision_path(RevisionNo::FIRST)),
                    &entry.path(),
                )?
                .is_some_and(|metadata| metadata.is_file())
            {
                names.push(name);
            }
        }
        names.sort_unstable();
        Ok(names)
    }
}

#[derive(Debug, Clone)]
pub struct Sandtable {
    root: PathBuf,
}

impl Sandtable {
    pub(crate) fn root(&self) -> &Path {
        &self.root
    }

    /// Find the newest Revision number, if the Sandtable exists.
    ///
    /// # Errors
    /// Returns a fault if the revision directory cannot be read.
    pub fn head(&self) -> Result<Option<RevisionNo>> {
        Ok(self.history()?.last().copied())
    }

    /// Find the head or report an absent Sandtable.
    ///
    /// # Errors
    /// Returns a fault if the Sandtable is absent or cannot be read.
    pub fn require_head(&self) -> Result<RevisionNo> {
        self.head()?
            .ok_or_else(|| Fault::Missing("Sandtable does not exist".into()))
    }

    /// List the numbers of committed Revisions, oldest first.
    ///
    /// # Errors
    /// Returns a fault if the revision directory cannot be read.
    pub fn history(&self) -> Result<Vec<RevisionNo>> {
        let mut numbers = Vec::new();
        for entry in disk::entries(&self.root.join("revisions"))? {
            let filename = entry.file_name();
            if let Some((filename, number)) = filename.to_str().and_then(|filename| {
                let number: RevisionNo = filename.strip_suffix(".toml")?.parse().ok()?;
                Some((filename, number))
            }) && filename == number.filename()
                && entry.file_type().at(&entry.path())?.is_file()
            {
                numbers.push(number);
            }
        }
        numbers.sort_unstable();
        if numbers.first() != Some(&RevisionNo::FIRST) {
            numbers.clear();
        }
        Ok(numbers)
    }

    fn revision_path(&self, number: RevisionNo) -> PathBuf {
        self.root.join("revisions").join(number.filename())
    }

    /// Read a committed Revision.
    ///
    /// # Errors
    /// Returns a fault for an absent, unreadable or invalid Revision.
    pub fn revision(&self, number: RevisionNo) -> Result<Revision> {
        let path = self.revision_path(number);
        let revision: Revision =
            disk::read(&path)?.ok_or_else(|| Fault::Missing(format!("no Revision {number}")))?;
        let expected_number = revision
            .parent
            .and_then(RevisionNo::next)
            .or_else(|| revision.parent.is_none().then_some(RevisionNo::FIRST));
        if revision.number != number || expected_number != Some(number) {
            return Err(Fault::Corrupt {
                path,
                detail: "invalid Revision number or parent".into(),
            });
        }
        Ok(revision)
    }

    fn attachment_path(&self, hash: &Hash) -> PathBuf {
        self.root.join("attachments").join(format!("{hash}.csv"))
    }

    /// Read and verify an attachment's bytes.
    ///
    /// # Errors
    /// Returns a fault if the file cannot be read or its hash differs.
    pub fn attachment(&self, hash: &Hash) -> Result<Vec<u8>> {
        let path = self.attachment_path(hash);
        let bytes = fs::read(&path).at(&path)?;
        if Hash::bytes(&bytes) != *hash {
            return Err(Fault::Corrupt {
                path,
                detail: "attachment hash differs from its filename".into(),
            });
        }
        Ok(bytes)
    }

    pub(crate) fn commit(
        &self,
        base: Option<RevisionNo>,
        author: Author,
        reason: RevisionReason,
        checked: CheckedRevision,
    ) -> Result<Commit> {
        let tmp = self.root.join("tmp");
        let _writer = disk::scratch(&tmp)?;
        let head = self.head()?;
        if head != base {
            return Ok(Commit::Moved(head));
        }
        let number = match base {
            Some(parent) => parent
                .next()
                .ok_or_else(|| Fault::Conflict("Revision numbers exhausted".into()))?,
            None => RevisionNo::FIRST,
        };
        let CheckedRevision {
            model,
            attachments,
            pending,
        } = checked;
        let revision = Revision {
            number,
            parent: base,
            author,
            at: OffsetDateTime::now_utc(),
            reason,
            model,
            attachments,
        };
        let staged = disk::temporary(&tmp, disk::encode(&revision)?.as_bytes())?;
        for (hash, bytes) in pending {
            let path = self.attachment_path(&hash);
            let attachment = disk::temporary(&tmp, &bytes)?;
            if disk::link(&attachment, &path)? {
                disk::sync_dir(disk::parent(&path)?)?;
            } else {
                self.attachment(&hash)?;
            }
        }
        let path = self.revision_path(number);
        if !disk::link(&staged, &path)? {
            let latest = self.head()?;
            if latest == head {
                return Err(Fault::Corrupt {
                    path,
                    detail: "Revision destination exists but did not advance the head".into(),
                });
            }
            return Ok(Commit::Moved(latest));
        }
        // Once the link exists, an I/O failure can only report uncertain durability.
        for dir in path.ancestors().skip(1).take(4) {
            disk::sync_dir(dir)?;
        }
        Ok(Commit::Published(revision))
    }

    fn mark_path(&self, id: &MarkId) -> PathBuf {
        self.root.join("marks").join(format!("{id}.toml"))
    }

    /// List existing Marks by ID.
    ///
    /// # Errors
    /// Returns a fault if an extant Mark cannot be read.
    pub fn marks(&self) -> Result<BTreeMap<MarkId, Mark>> {
        let mut marks = BTreeMap::new();
        for entry in disk::entries(&self.root.join("marks"))? {
            if let Some(id) = entry
                .file_name()
                .to_str()
                .and_then(|name| name.strip_suffix(".toml")?.parse::<MarkId>().ok())
                && let Some(mark) = disk::read(&entry.path())?
            {
                marks.insert(id, mark);
            }
        }
        Ok(marks)
    }

    /// Create a Mark on a Revision.
    ///
    /// # Errors
    /// Returns a fault if the Revision is absent or publishing the Mark fails.
    pub fn mark(
        &self,
        revision: RevisionNo,
        node: String,
        note: Option<MarkText>,
    ) -> Result<MarkId> {
        self.revision(revision)?;
        let tmp = self.root.join("tmp");
        let _writer = disk::scratch(&tmp)?;
        let at = OffsetDateTime::now_utc();
        let mark = Mark {
            node,
            revision,
            at,
            note,
            reply: None,
        };
        let file = disk::temporary(&tmp, disk::encode(&mark)?.as_bytes())?;
        for suffix in 0..=u16::MAX {
            let id = MarkId(format!(
                "{}-{suffix:04x}",
                at.unix_timestamp_nanos() / 1_000_000
            ));
            if disk::link(&file, &self.mark_path(&id))? {
                disk::sync_dir(&self.root.join("marks"))?;
                disk::sync_dir(&self.root)?;
                return Ok(id);
            }
        }
        Err(Fault::Conflict(
            "Mark IDs exhausted for this millisecond".into(),
        ))
    }

    /// Reply to an extant Mark without restoring it if it has been dismissed.
    ///
    /// # Errors
    /// Returns a fault for an absent Mark or an unsuccessful replacement.
    pub fn reply(&self, id: &MarkId, text: MarkText) -> Result<()> {
        let tmp = self.root.join("tmp");
        let _writer = disk::scratch(&tmp)?;
        let path = self.mark_path(id);
        let mut mark: Mark =
            disk::read(&path)?.ok_or_else(|| Fault::Missing(format!("no Mark {id}")))?;
        mark.reply = Some(MarkReply {
            text,
            at: OffsetDateTime::now_utc(),
        });
        disk::replace(&path, &tmp, &mark)?;
        disk::sync_dir(disk::parent(&path)?)
    }

    /// Dismiss an extant Mark; an already-dismissed Mark is unchanged.
    ///
    /// # Errors
    /// Returns a fault if the Mark cannot be removed.
    pub fn dismiss(&self, id: &MarkId) -> Result<()> {
        let _writer = disk::scratch(&self.root.join("tmp"))?;
        disk::remove(&self.mark_path(id))
    }
}

/// An attachment admitted from a local CSV with a header.
pub struct StagedAttachment {
    pub(crate) hash: Hash,
    pub(crate) bytes: Vec<u8>,
}

impl StagedAttachment {
    /// Read one attachment, validate its CSV framing, and hash its exact bytes.
    ///
    /// # Errors
    /// Returns a fault if the file is inaccessible or contains invalid CSV.
    pub fn read(path: &Path) -> Result<Self> {
        if !fs::metadata(path).at(path)?.is_file() {
            return Err(Fault::Input(format!(
                "{} is not a regular file",
                path.display()
            )));
        }
        let bytes = fs::read(path).at(path)?;
        let mut csv = csv::Reader::from_reader(bytes.as_slice());
        let corrupt = |error: csv::Error| Fault::Corrupt {
            path: path.to_owned(),
            detail: error.to_string(),
        };
        if csv.headers().map_err(corrupt)?.is_empty() {
            return Err(Fault::Input(format!(
                "{} must have a CSV header",
                path.display()
            )));
        }
        for row in csv.records() {
            row.map_err(corrupt)?;
        }
        Ok(Self {
            hash: Hash::bytes(&bytes),
            bytes,
        })
    }

    pub fn hash(&self) -> &Hash {
        &self.hash
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}
