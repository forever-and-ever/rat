use std::time::Duration;

use serde::Serialize;
use serde_json::json;
use similar::TextDiff;
use time::format_description::well_known::Rfc3339;

use crate::{
    Fault, Result,
    cache::Cache,
    configuration,
    data::{Author, Commit, FlareNote, GambitDescription, MarkText, RevisionReason},
    inference::{Inference, InferenceInput},
    mailbox::Proposal,
    model as language,
    state::Gambit,
};

use super::{
    Worker,
    args::{
        Ask, Create, Diff, Drivers, EmptySight, Execute, Fire, GambitRead, Health, History, List,
        Patch, Propose, Read, ReadView, Resolve, Telemetry,
    },
    model,
    porcelain::Projection,
};

impl Execute for List {
    fn execute<I: Inference>(worker: &Worker<I>, args: Self) -> Result<Projection> {
        let names = worker.data.list()?;
        let (page, next) = page(&names, args.offset, args.limit)?;
        let sandtables = page
            .iter()
            .map(|name| {
                let head = worker.data.sandtable(name).require_head()?;
                Ok(json!({ "sandtable": name, "head": head }))
            })
            .collect::<Result<Vec<_>>>()?;
        Projection::new(json!({ "sandtables": sandtables, "next_offset": next }))
    }
}

impl Execute for Create {
    fn execute<I: Inference>(worker: &Worker<I>, args: Self) -> Result<Projection> {
        let sandtable = worker.data.sandtable(&args.name);
        let (draft, reason) = paired(
            language::draft(&args.source),
            RevisionReason::admit(args.reason, "Revision reason"),
        )?;
        if let Commit::Published(revision) = sandtable.commit(None, Author::Agent, reason, draft)? {
            worker.revision_receipt(&args.name, &sandtable, &revision)
        } else {
            Err(Fault::Conflict(format!(
                "Sandtable {} already exists",
                args.name
            )))
        }
    }
}

impl Execute for Read {
    fn execute<I: Inference>(worker: &Worker<I>, args: Self) -> Result<Projection> {
        let sandtable = worker.data.sandtable(&args.sandtable);
        let number = match args.revision {
            Some(number) => number,
            None => sandtable.require_head()?,
        };
        let revision = sandtable.revision(number)?;
        let view = model::view(&revision, args.view, args.nodes.as_deref())?;
        let projection = Projection::new(json!({
            "sandtable": args.sandtable, "revision": number, "view": view,
        }))?;
        Ok(if matches!(args.view, ReadView::Outline) {
            projection.with_outline("view")
        } else {
            projection
        })
    }
}

impl Execute for History {
    fn execute<I: Inference>(worker: &Worker<I>, args: Self) -> Result<Projection> {
        #[derive(Serialize)]
        struct Row {
            number: crate::data::RevisionNo,
            parent: Option<crate::data::RevisionNo>,
            author: Author,
            at: String,
            reason: RevisionReason,
        }
        let sandtable = worker.data.sandtable(&args.sandtable);
        let mut history = sandtable.history()?;
        history.reverse();
        if history.is_empty() {
            return Err(Fault::Missing(format!("no Sandtable {}", args.sandtable)));
        }
        let (page, next) = page(&history, args.offset, args.limit)?;
        let revisions = page
            .iter()
            .map(|number| {
                let revision = sandtable.revision(*number)?;
                let at = revision.at.format(&Rfc3339).map_err(anyhow::Error::from)?;
                Ok(Row {
                    number: *number,
                    parent: revision.parent,
                    author: revision.author,
                    at,
                    reason: revision.reason,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Projection::new(
            json!({ "sandtable": args.sandtable, "revisions": revisions, "next_offset": next }),
        )
    }
}

impl Execute for Diff {
    fn execute<I: Inference>(worker: &Worker<I>, args: Self) -> Result<Projection> {
        let sandtable = worker.data.sandtable(&args.sandtable);
        let a = sandtable.revision(args.a)?;
        let b = sandtable.revision(args.b)?;
        let diff = TextDiff::from_lines(&a.model, &b.model)
            .unified_diff()
            .header(
                &format!("Revision {}", a.number),
                &format!("Revision {}", b.number),
            )
            .to_string();
        let changed = a
            .attachments
            .keys()
            .chain(b.attachments.keys())
            .collect::<std::collections::BTreeSet<_>>();
        let attachments = changed
            .into_iter()
            .filter_map(|name| {
                let a = a.attachments.get(name);
                let b = b.attachments.get(name);
                (a != b).then(|| json!({"name": name, "before": a, "after": b}))
            })
            .collect::<Vec<_>>();
        Projection::new(json!({
            "sandtable": args.sandtable, "a": args.a, "b": args.b, "diff": diff, "attachments": attachments,
        }))
    }
}

impl Execute for Patch {
    fn execute<I: Inference>(worker: &Worker<I>, args: Self) -> Result<Projection> {
        let sandtable = worker.data.sandtable(&args.sandtable);
        let base = sandtable.revision(args.base)?;
        let mut head = sandtable.revision(sandtable.require_head()?)?;
        let prepared = model::PatchEdits::read(args.ops).and_then(|ops| {
            ops.stage(&sandtable, &base, &head)
                .map(|draft| (ops, draft))
        });
        let ((ops, mut draft), reason) = paired(
            prepared,
            RevisionReason::admit(args.reason, "Revision reason"),
        )?;
        loop {
            match sandtable.commit(Some(head.number), Author::Agent, reason.clone(), draft)? {
                Commit::Published(revision) => {
                    return worker.revision_receipt(&args.sandtable, &sandtable, &revision);
                }
                Commit::Moved(Some(number)) => {
                    head = sandtable.revision(number)?;
                    draft = ops.stage(&sandtable, &base, &head)?;
                }
                Commit::Moved(None) => {
                    return Err(Fault::Conflict(
                        "Sandtable disappeared while applying patch".into(),
                    ));
                }
            }
        }
    }
}

impl Execute for Ask {
    fn execute<I: Inference>(worker: &Worker<I>, args: Self) -> Result<Projection> {
        let budget = duration(args.budget_s)?;
        let loaded = Loaded::load(worker, &args.sandtable, args.gambit.as_ref())?;
        let answer = worker.inference.ask(
            loaded.input(&args.sandtable),
            &args.whatif,
            &args.queries,
            budget,
        )?;
        Ok(Projection::new(answer)?.with_belief())
    }
}

impl Execute for Drivers {
    fn execute<I: Inference>(worker: &Worker<I>, args: Self) -> Result<Projection> {
        let loaded = Loaded::load(worker, &args.sandtable, args.gambit.as_ref())?;
        Ok(Projection::new(
            worker
                .inference
                .drivers(loaded.input(&args.sandtable), &args.target)?,
        )?
        .with_drivers())
    }
}

struct Loaded {
    store: crate::data::Sandtable,
    revision: crate::data::Revision,
    gambit: Option<Gambit>,
    config: configuration::Configuration,
    cache: Cache,
}

impl Loaded {
    fn load<I>(
        worker: &Worker<I>,
        slug: &crate::data::Slug,
        gambit: Option<&crate::data::GambitName>,
    ) -> Result<Self> {
        let config = configuration::read(&worker.paths)?;
        let cache = Cache::new(
            &worker.paths.cache,
            worker.data.clone(),
            config.cache.ceiling_mib,
        );
        let store = worker.data.sandtable(slug);
        let revision = store.revision(store.require_head()?)?;
        let gambit = gambit
            .map(|name| {
                worker
                    .state
                    .gambit(slug, name)?
                    .ok_or_else(|| Fault::Missing(format!("no Gambit {name} on {slug}")))
            })
            .transpose()?;
        Ok(Self {
            store,
            revision,
            gambit,
            config,
            cache,
        })
    }

    fn input<'a>(&'a self, slug: &'a crate::data::Slug) -> InferenceInput<'a> {
        InferenceInput {
            sandtable: slug,
            store: &self.store,
            revision: &self.revision,
            gambit: self.gambit.as_ref(),
            settings: &self.config.inference,
            cache: &self.cache,
        }
    }
}

impl Execute for GambitRead {
    fn execute<I: Inference>(worker: &Worker<I>, args: Self) -> Result<Projection> {
        let table = worker.data.sandtable(&args.sandtable);
        let head = table.revision(table.require_head()?)?;
        let gambits: Vec<_> = worker
            .state
            .gambits(&args.sandtable)?
            .into_values()
            .collect();
        let (page, next) = page(&gambits, args.offset, args.limit)?;
        let gambits = page.iter().map(|gambit| {
            let (status, detail) = match language::check(&table, &head, &gambit.ops) {
                Ok(_) => (if gambit.base == head.number { "current" } else { "reapplies" }, None),
                Err(error) => ("stale", Some(error.public_message())),
            };
            json!({
                "name": gambit.name, "description": gambit.description, "author": gambit.author,
                "base": gambit.base, "visible": gambit.visible, "ops": gambit.ops, "status": status, "detail": detail,
            })
        }).collect::<Vec<_>>();
        Projection::new(
            json!({"sandtable": args.sandtable, "head": head.number, "gambits": gambits, "next_offset": next}),
        )
    }
}

impl Execute for Propose {
    fn execute<I: Inference>(worker: &Worker<I>, args: Self) -> Result<Projection> {
        let sandtable = worker.data.sandtable(&args.sandtable);
        let revision = sandtable.revision(sandtable.require_head()?)?;
        let (ops, description) = paired(
            language::canonical_operations(&sandtable, &revision, &args.ops),
            GambitDescription::admit(args.description, "Gambit description"),
        )?;
        let proposal = Proposal {
            sandtable: args.sandtable,
            gambit: Gambit {
                name: args.name,
                description,
                author: Author::Agent,
                base: revision.number,
                visible: true,
                ops,
            },
        };
        let id = worker.mailbox.propose(&proposal)?;
        Projection::new(json!({
            "sandtable": proposal.sandtable, "gambit": proposal.gambit.name,
            "base": revision.number, "proposal": id,
        }))
    }
}

impl Execute for EmptySight {
    fn execute<I: Inference>(worker: &Worker<I>, _: Self) -> Result<Projection> {
        let sight = worker.state.sight()?;
        let marks = sight
            .open
            .as_ref()
            .map(|slug| worker.data.sandtable(slug).marks())
            .transpose()?;
        let rows = marks.into_iter().flatten().map(|(id, mark)| {
            Ok(json!({
                "mark": id, "node": mark.node, "revision": mark.revision, "note": mark.note,
                "reply": mark.reply.as_ref().map(|reply| &reply.text),
                "replied_at": mark.reply.as_ref().map(|reply| reply.at.format(&Rfc3339)).transpose().map_err(anyhow::Error::from)?,
            }))
        }).collect::<Result<Vec<_>>>()?;
        Projection::new(json!({
            "open": sight.open, "follow": sight.follow, "inspector": sight.inspector,
            "sandtables": sight.sandtables, "marks": rows,
        }))
    }
}

impl Execute for Fire {
    fn execute<I: Inference>(worker: &Worker<I>, args: Self) -> Result<Projection> {
        let sandtable = worker.data.sandtable(&args.sandtable);
        let head = sandtable.revision(sandtable.require_head()?)?;
        let ((), note) = paired(
            model::validate_nodes(&head, &args.nodes),
            FlareNote::admit(args.note, "Flare note"),
        )?;
        let flare = worker
            .mailbox
            .fire(&worker.session, args.sandtable, args.nodes, note)?;
        let expires = flare
            .expires
            .format(&Rfc3339)
            .map_err(anyhow::Error::from)?;
        Projection::new(
            json!({"sandtable": flare.sandtable, "nodes": flare.nodes, "note": flare.note, "expires": expires}),
        )
    }
}

impl Execute for Resolve {
    fn execute<I: Inference>(worker: &Worker<I>, args: Self) -> Result<Projection> {
        let reply = MarkText::admit(args.reply, "Mark reply")?;
        worker
            .data
            .sandtable(&args.sandtable)
            .reply(&args.mark, reply)?;
        Projection::new(json!({"sandtable": args.sandtable, "mark": args.mark, "replied": true}))
    }
}

impl Execute for Health {
    fn execute<I: Inference>(worker: &Worker<I>, _: Self) -> Result<Projection> {
        worker.operational(false)
    }
}

impl Execute for Telemetry {
    fn execute<I: Inference>(worker: &Worker<I>, _: Self) -> Result<Projection> {
        worker.operational(true)
    }
}

impl<I: Inference> Worker<I> {
    fn revision_receipt(
        &self,
        slug: &crate::data::Slug,
        store: &crate::data::Sandtable,
        revision: &crate::data::Revision,
    ) -> Result<Projection> {
        let outline = model::view(revision, ReadView::Outline, None)?;
        let loaded = configuration::read(&self.paths).and_then(|config| {
            let cache = Cache::new(
                &self.paths.cache,
                self.data.clone(),
                config.cache.ceiling_mib,
            );
            let input = InferenceInput {
                sandtable: slug,
                store,
                revision,
                gambit: None,
                settings: &config.inference,
                cache: &cache,
            };
            self.inference.ask(input, &[], &[], Duration::from_secs(2))
        });
        // A readout fault cannot turn a committed Revision into a failed mutation.
        let targets = match loaded {
            Ok(answer) => json!(answer),
            Err(fault) => {
                json!({"status": "unavailable", "code": fault.code(), "message": fault.public_message()})
            }
        };
        Ok(Projection::new(
            json!({"sandtable": slug, "revision": revision.number, "outline": outline, "targets": targets}),
        )?.with_outline("outline"))
    }
}

impl Fault {
    pub(super) const fn code(&self) -> &'static str {
        match self {
            Self::Io { .. } => "storage_io",
            Self::Corrupt { .. } => "corrupt_storage",
            Self::Format { .. } => "unsupported_format",
            Self::Input(_) => "invalid_input",
            Self::Missing(_) => "not_found",
            Self::Conflict(_) => "conflict",
            Self::Inference(_) => "inference_failed",
            Self::InferenceBusy => "inference_busy",
            Self::CacheFull => "cache_full",
            Self::Busy => "busy",
            Self::Configuration(_) => "configuration",
            Self::Platform(_) => "platform",
        }
    }

    pub(super) fn public_message(&self) -> String {
        match self {
            Self::Platform(_) => "Rat platform operation failed".into(),
            _ => self.to_string(),
        }
    }
}

fn page<T>(items: &[T], offset: usize, limit: Option<usize>) -> Result<(&[T], Option<usize>)> {
    let limit = limit.unwrap_or(32);
    if !(1..=128).contains(&limit) {
        return Err(Fault::Input("limit must be between 1 and 128".into()));
    }
    let end = offset.saturating_add(limit).min(items.len());
    Ok((
        items.get(offset..end).unwrap_or_default(),
        (end < items.len()).then_some(end),
    ))
}

fn duration(seconds: Option<f64>) -> Result<Duration> {
    let seconds = seconds.unwrap_or(2.0);
    let budget = Duration::try_from_secs_f64(seconds)
        .map_err(|_| Fault::Input("budget_s must be a finite positive duration".into()))?;
    if budget.is_zero() {
        return Err(Fault::Input("budget_s must be positive".into()));
    }
    Ok(budget)
}

fn paired<A, B>(first: Result<A>, second: Result<B>) -> Result<(A, B)> {
    match (first, second) {
        (Ok(first), Ok(second)) => Ok((first, second)),
        (Err(Fault::Input(first)), Err(Fault::Input(second))) => {
            Err(Fault::Input(format!("{first}\n{second}")))
        }
        (Err(error), _) | (_, Err(error)) => Err(error),
    }
}
