use std::{
    collections::{BTreeMap, BTreeSet},
    fs::create_dir_all,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{Receiver, Sender, channel},
    },
    thread::{Builder, JoinHandle},
};

use anyhow::Context as _;
use eternalist_apps::{ApplicationPaths, NativeWake};
use notify::{Event, RecommendedWatcher, RecursiveMode, Watcher as _};
use rat_engine::syntax::{self, Item, Model, Node, Operation};
use time::OffsetDateTime;

use crate::{
    Fault, Result,
    data::{Author, Mark, MarkId, MarkText, Revision, RevisionNo, RevisionReason, Slug},
    disk::At as _,
    mailbox::{Flare, Mailbox, Proposal, ProposalId},
    model,
    state::{Gambit, Gambits, State},
};

use super::board::Diagram;

pub(super) type AgentChange = (OffsetDateTime, Slug, RevisionNo);

pub(super) struct Library {
    pub tables: Vec<Slug>,
    pub opened: BTreeMap<Slug, Gambits>,
    pub change: Option<AgentChange>,
    pub seen: Option<AgentChange>,
    pub proposals: BTreeMap<ProposalId, Proposal>,
}

pub(super) struct Table {
    pub slug: Slug,
    pub head: RevisionNo,
    pub revision: Revision,
    pub history: Vec<RevisionHeader>,
    pub diagram: Arc<Diagram>,
    pub marks: BTreeMap<MarkId, Mark>,
    pub flare: Option<Flare>,
    pub fresh: BTreeSet<String>,
    pub invalid: BTreeMap<crate::data::GambitName, String>,
    pub preview: Option<Gambit>,
    pub edits: BTreeMap<String, syntax::Distribution>,
}

pub(super) struct RevisionHeader {
    pub number: RevisionNo,
    pub author: Author,
    pub at: OffsetDateTime,
    pub reason: RevisionReason,
}

impl From<Revision> for RevisionHeader {
    fn from(revision: Revision) -> Self {
        let Revision {
            number,
            author,
            at,
            reason,
            ..
        } = revision;
        Self {
            number,
            author,
            at,
            reason,
        }
    }
}

pub(super) struct Load {
    pub slug: Slug,
    pub at: Option<RevisionNo>,
    pub seen: Option<RevisionNo>,
    pub gambits: Gambits,
    pub active: Option<crate::data::GambitName>,
    pub previous: Option<Arc<Table>>,
}

pub(super) enum Edit {
    Mark {
        revision: RevisionNo,
        node: String,
        note: Option<MarkText>,
    },
    Dismiss(MarkId),
    Adopt {
        head: RevisionNo,
        gambit: Gambit,
    },
    Trash,
    Tweak {
        head: RevisionNo,
        gambit: Gambit,
        node: String,
        distribution: syntax::Distribution,
    },
}

pub(super) enum Change {
    Marks,
    Adopted(crate::data::GambitName),
    Trashed,
    Tweaked(Gambit),
}

enum Request {
    Scan {
        known: BTreeSet<Slug>,
        seen: BTreeMap<Slug, RevisionNo>,
    },
    Load(Box<Load>),
    Edit(Slug, Box<Edit>),
    Acknowledge(Vec<ProposalId>),
}

pub(super) enum Arrival {
    Scan(Result<Library>),
    Table(Result<Arc<Table>>),
    Edit(Slug, Result<Change>),
    Fault(Fault),
}

#[derive(Clone)]
struct Disk {
    data: crate::data::Data,
    state: State,
    mailbox: Mailbox,
}

pub(super) struct Workspace {
    sender: Option<Sender<Request>>,
    pub arrivals: Receiver<Arrival>,
    changed: Arc<AtomicBool>,
    _watcher: RecommendedWatcher,
    thread: Option<JoinHandle<()>>,
}

impl Workspace {
    pub fn raise(paths: &ApplicationPaths, ctx: &egui::Context) -> Result<Self> {
        let disk = Disk {
            data: crate::data::Data::new(&paths.data),
            state: State::new(&paths.state),
            mailbox: Mailbox::new(paths),
        };
        let wake = NativeWake::from_context(ctx);
        let (publish, arrivals) = channel();
        let changed = Arc::new(AtomicBool::new(true));
        let flag = Arc::clone(&changed);
        let watcher_wake = wake.clone();
        let watcher_publish = publish.clone();
        let data_root = disk.data.root().to_path_buf();
        let mailbox_root = disk.mailbox.root().to_path_buf();
        let mut watcher =
            notify::recommended_watcher(move |event: notify::Result<Event>| match event {
                Ok(event) if notice(&event, &data_root, &mailbox_root) => {
                    if !flag.swap(true, Ordering::AcqRel) {
                        let _woken = watcher_wake.request_repaint();
                    }
                }
                Ok(_) => {}
                Err(error) => {
                    if watcher_publish
                        .send(Arrival::Fault(Fault::Platform(error.into())))
                        .is_ok()
                    {
                        let _woken = watcher_wake.request_repaint();
                    }
                }
            })
            .context("start Sandtable watcher")?;
        for root in [disk.data.root(), disk.mailbox.root()] {
            create_dir_all(root).at(root)?;
            watcher
                .watch(root, RecursiveMode::Recursive)
                .with_context(|| format!("watch {}", root.display()))?;
        }
        let (sender, requests) = channel();
        let thread = Builder::new()
            .name("rat-workspace".into())
            .spawn(move || {
                while let Ok(request) = requests.recv() {
                    let arrival = match request {
                        Request::Scan { known, seen } => Arrival::Scan(disk.scan(&known, &seen)),
                        Request::Load(load) => Arrival::Table(disk.load(*load).map(Arc::new)),
                        Request::Edit(slug, edit) => {
                            Arrival::Edit(slug.clone(), disk.edit(&slug, *edit))
                        }
                        Request::Acknowledge(ids) => {
                            if let Err(error) = model::collect_errors(
                                ids.iter().map(|id| disk.mailbox.acknowledge(id)),
                            ) {
                                Arrival::Fault(error)
                            } else {
                                continue;
                            }
                        }
                    };
                    if publish.send(arrival).is_err() {
                        break;
                    }
                    let _woken = wake.request_repaint();
                }
            })
            .context("start workspace reader")?;
        Ok(Self {
            sender: Some(sender),
            arrivals,
            changed,
            _watcher: watcher,
            thread: Some(thread),
        })
    }

    fn send(&self, request: Request) -> Result<()> {
        self.sender
            .as_ref()
            .context("workspace worker has retired")?
            .send(request)
            .map_err(|_| Fault::Platform(anyhow::anyhow!("workspace worker stopped")))
    }

    pub fn changed(&self) -> bool {
        self.changed.swap(false, Ordering::AcqRel)
    }

    pub fn scan(&self, known: BTreeSet<Slug>, seen: BTreeMap<Slug, RevisionNo>) -> Result<()> {
        self.send(Request::Scan { known, seen })
    }

    pub fn load(&self, load: Load) -> Result<()> {
        self.send(Request::Load(Box::new(load)))
    }

    pub fn edit(&self, slug: Slug, edit: Edit) -> Result<()> {
        self.send(Request::Edit(slug, Box::new(edit)))
    }

    pub fn acknowledge(&self, ids: Vec<ProposalId>) -> Result<()> {
        self.send(Request::Acknowledge(ids))
    }

    pub fn finish(&mut self) {
        drop(self.sender.take());
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            eprintln!("rat: workspace worker stopped unexpectedly");
        }
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        self.finish();
    }
}

fn notice(event: &Event, data: &Path, mailbox: &Path) -> bool {
    if event.need_rescan() {
        return true;
    }
    if matches!(event.kind, notify::EventKind::Access(_)) {
        return false;
    }
    event.paths.iter().any(|path| {
        if let Ok(path) = path.strip_prefix(data) {
            let mut parts = path.iter();
            parts.next();
            return parts
                .next()
                .is_none_or(|part| part == "revisions" || part == "marks")
                && path.extension().is_none_or(|extension| extension == "toml");
        }
        path.strip_prefix(mailbox).is_ok_and(|path| {
            path.iter()
                .next()
                .is_none_or(|part| part == "flares" || part == "proposals")
                && path.extension().is_none_or(|extension| extension == "toml")
        })
    })
}

impl Disk {
    fn scan(&self, known: &BTreeSet<Slug>, seen: &BTreeMap<Slug, RevisionNo>) -> Result<Library> {
        let tables = self.data.list()?;
        let mut opened = BTreeMap::new();
        let mut change = None;
        let mut seen_latest = None;
        for slug in &tables {
            let table = self.data.sandtable(slug);
            let revisions = table.history()?;
            if !known.contains(slug) {
                opened.insert(slug.clone(), self.state.gambits(slug)?);
            }
            if let Some(number) = seen.get(slug).filter(|number| revisions.contains(number)) {
                let revision = table.revision(*number)?;
                seen_latest = seen_latest.max(Some((revision.at, slug.clone(), revision.number)));
            }
            for number in revisions.into_iter().rev() {
                let revision = table.revision(number)?;
                if revision.author == Author::Agent {
                    change = change.max(Some((revision.at, slug.clone(), number)));
                    break;
                }
            }
        }
        Ok(Library {
            tables,
            opened,
            change,
            seen: seen_latest,
            proposals: self.mailbox.proposals()?,
        })
    }

    fn load(&self, load: Load) -> Result<Table> {
        let Load {
            slug,
            at,
            seen,
            gambits,
            active,
            previous,
        } = load;
        let store = self.data.sandtable(&slug);
        let revisions = store.history()?;
        let head = *revisions
            .last()
            .ok_or_else(|| Fault::Missing(format!("No Revisions in {slug}")))?;
        let number = at
            .filter(|number| revisions.contains(number))
            .unwrap_or(head);
        let previous = previous.as_deref().filter(|table| table.slug == slug);
        let mut history = Vec::with_capacity(revisions.len());
        let mut revision = None;
        for entry in revisions.into_iter().rev() {
            let entry = store.revision(entry)?;
            if entry.number == number {
                revision = Some(entry.clone());
            }
            history.push(entry.into());
        }
        let revision = revision.ok_or_else(|| Fault::Missing(format!("Revision {number}")))?;
        let same = previous.filter(|table| {
            table.revision.number == revision.number && table.revision.at == revision.at
        });
        let diagram = if let Some(table) = same {
            Arc::clone(&table.diagram)
        } else {
            let graph = model::check(&store, &revision, &[])?;
            Arc::new(
                Diagram::arrange(
                    &graph,
                    model::model(&revision)?,
                    previous.map(|table| table.diagram.as_ref()),
                )
                .context("arrange the plate diagram")?,
            )
        };
        let fresh = if let Some(table) = same {
            table.fresh.clone()
        } else if number == head {
            match seen {
                Some(seen) if seen < head => fresh_nodes(&store.revision(seen)?, &revision)?,
                _ => BTreeSet::new(),
            }
        } else {
            BTreeSet::new()
        };
        let (mut invalid, mut preview, mut edits) = (BTreeMap::new(), None, BTreeMap::new());
        if number == head {
            for (name, gambit) in gambits {
                let checked = if gambit.base > head {
                    Err(Fault::Conflict(format!(
                        "Revision {} is no longer in this Sandtable",
                        gambit.base
                    )))
                } else {
                    model::check(&store, &revision, &gambit.ops)
                };
                match checked {
                    Ok(_) if active.as_ref() == Some(&name) => {
                        for op in &gambit.ops {
                            let op = syntax::parse_operation(op).map_err(model::diagnostics)?;
                            if let Operation::Prior(node, family) = op.value {
                                edits.insert(node.value, family);
                            }
                        }
                        if gambit.visible && !gambit.ops.is_empty() {
                            preview = Some(gambit);
                        }
                    }
                    Ok(_) => {}
                    Err(fault) => {
                        invalid.insert(name, fault.to_string());
                    }
                }
            }
        }
        let flare = self
            .mailbox
            .newest_flare(&slug, OffsetDateTime::now_utc())?;
        Ok(Table {
            slug,
            head,
            revision,
            history,
            diagram,
            marks: store.marks()?,
            flare,
            fresh,
            invalid,
            preview,
            edits,
        })
    }

    fn edit(&self, slug: &Slug, edit: Edit) -> Result<Change> {
        let table = self.data.sandtable(slug);
        match edit {
            Edit::Mark {
                revision,
                node,
                note,
            } => {
                table.mark(revision, node, note)?;
                Ok(Change::Marks)
            }
            Edit::Dismiss(id) => {
                table.dismiss(&id)?;
                Ok(Change::Marks)
            }
            Edit::Adopt { head, gambit } => {
                model::adopt(&table, head, &gambit, None)?;
                Ok(Change::Adopted(gambit.name))
            }
            Edit::Trash => {
                table.require_head()?;
                trash::delete(table.root()).with_context(|| format!("move {slug} to the Trash"))?;
                Ok(Change::Trashed)
            }
            Edit::Tweak {
                head,
                mut gambit,
                node,
                distribution,
            } => {
                model_tweak(&table, head, &mut gambit, &node, &distribution)?;
                Ok(Change::Tweaked(gambit))
            }
        }
    }
}

fn model_tweak(
    table: &crate::data::Sandtable,
    head: RevisionNo,
    gambit: &mut Gambit,
    node: &str,
    distribution: &syntax::Distribution,
) -> Result<()> {
    if table.require_head()? != head {
        return Err(Fault::Conflict(
            "Revision changed before the tweak was applied".into(),
        ));
    }
    let base = table.revision(head)?;
    let mut ops = Vec::with_capacity(gambit.ops.len() + 1);
    for op in &gambit.ops {
        let statement = syntax::parse_operation(op).map_err(model::diagnostics)?;
        if !matches!(statement.value, Operation::Prior(name, _) if name.value == node) {
            ops.push(op.clone());
        }
    }
    ops.push(format!("prior {node} ~ {distribution}"));
    gambit.ops = model::canonical_operations(table, &base, &ops)?;
    Ok(())
}

fn fresh_nodes(before: &Revision, after: &Revision) -> Result<BTreeSet<String>> {
    fn nodes(model: &Model) -> BTreeMap<&str, &Node> {
        model
            .items
            .iter()
            .filter_map(|item| match &item.value {
                Item::Node(node) => Some((node.name.value.as_str(), node.as_ref())),
                _ => None,
            })
            .collect()
    }
    fn plates(model: &Model) -> BTreeMap<&str, &syntax::PlateDomain> {
        model
            .items
            .iter()
            .filter_map(|item| match &item.value {
                Item::Plate(plate) => Some((plate.name.value.as_str(), &plate.domain)),
                _ => None,
            })
            .collect()
    }
    let before_model = model::model(before)?;
    let after_model = model::model(after)?;
    let prior_nodes = nodes(&before_model);
    let prior_plates = plates(&before_model);
    let current_plates = plates(&after_model);
    let prior_targets: Vec<_> = before_model
        .items
        .iter()
        .filter_map(|item| match &item.value {
            Item::Target(target) => Some(target),
            _ => None,
        })
        .collect();
    let current_targets: Vec<_> = after_model
        .items
        .iter()
        .filter_map(|item| match &item.value {
            Item::Target(target) => Some(target),
            _ => None,
        })
        .collect();
    Ok(nodes(&after_model)
        .into_iter()
        .filter(|(name, node)| {
            prior_nodes.get(name) != Some(node)
                || node.plates.iter().any(|plate| {
                    let name = plate.value.as_str();
                    let current = current_plates.get(name);
                    current != prior_plates.get(name)
                        || matches!(current, Some(syntax::PlateDomain::Rows(file))
                        if attachment_changed(before, after, &file.value))
                })
                || prior_targets
                    .iter()
                    .filter(|target| target.name.value == *name)
                    .ne(current_targets
                        .iter()
                        .filter(|target| target.name.value == *name))
        })
        .map(|(name, _)| name.to_owned())
        .collect())
}

fn attachment_changed(before: &Revision, after: &Revision, name: &str) -> bool {
    let hash = |revision: &Revision| {
        revision
            .attachments
            .iter()
            .find(|(file, _)| file.as_str() == name)
            .map(|(_, hash)| hash.clone())
    };
    hash(before) != hash(after)
}
