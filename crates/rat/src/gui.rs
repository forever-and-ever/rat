mod board;
mod commands;
mod gambits;
mod inspector;
mod reading;
mod scope;
mod workspace;

use std::{
    collections::{BTreeMap, BTreeSet},
    mem::take,
    sync::Arc,
    time::{Duration, Instant},
};

use brass_poolrooms::{
    chrome,
    chrome::afterglow,
    water::{Domain, Frame, Surface, Wetness},
};
use egui::{Context, Rect, Ui};
use eternalist_apps::{
    ApplicationPaths, Ingress, Inspector, LivingWait, NativeApp, ProductIdentity, ScribeOutcome,
    SettledScribe, WindowSpec, command_guide::CommandGuide, commands::CommandDispatch,
    panel_navigation::PanelNavigator, settings::SettingsSheet,
};
use time::OffsetDateTime;

use crate::{
    Fault, PRODUCT, Result,
    configuration::{self, Configuration},
    data::{Data, GambitName, RevisionNo, Slug},
    inference::{BeliefProgress, Inference},
    mailbox::Flare,
    state::{Gambit, InspectorPanel, SandtableSight, Sight, State},
};

use self::{
    gambits::Book,
    reading::{Reader, Reading},
    workspace::{AgentChange, Arrival, Change, Edit, Library, Load, Table, Workspace},
};

const SETTLE: Duration = Duration::from_millis(240);

pub(super) fn run(inference: impl Inference) -> Result<()> {
    let ctx = Context::default();
    chrome::install(&ctx);
    eternalist_apps::run_with(Ingress::Desktop, ctx, move |ctx, ingress| {
        Ok(Rat::open(
            &ApplicationPaths::claim_from(PRODUCT, ingress)?,
            ctx,
            inference,
        )?)
    })
    .map_err(Fault::Platform)
}

#[derive(Default)]
enum Refresh<T> {
    #[default]
    Idle,
    Requested,
    Running(T),
    Superseded(T),
}

impl<T> Refresh<T> {
    fn request(&mut self) {
        *self = match take(self) {
            Self::Running(ticket) | Self::Superseded(ticket) => Self::Superseded(ticket),
            Self::Requested | Self::Idle => Self::Requested,
        };
    }

    fn complete(&mut self) -> Option<T> {
        match take(self) {
            Self::Running(ticket) => Some(ticket),
            Self::Superseded(_) => {
                *self = Self::Requested;
                None
            }
            state => {
                *self = state;
                None
            }
        }
    }

    const fn busy(&self) -> bool {
        !matches!(self, Self::Idle)
    }

    const fn requested(&self) -> bool {
        matches!(self, Self::Requested)
    }
}

struct Rat {
    ctx: Context,
    state: State,
    sight: Sight,
    scribe: SettledScribe<Sight>,
    configuration: eternalist_apps::configuration::ConfigurationLedger<Configuration>,
    books: BTreeMap<Slug, Book>,
    slugs: Vec<Slug>,
    workspace: Workspace,
    scan: Refresh<()>,
    initial: bool,
    latest_agent: Option<AgentChange>,
    at: Option<RevisionNo>,
    table: Option<Arc<Table>>,
    load: Refresh<Slug>,
    editing: bool,
    flare_dismissed: BTreeMap<Slug, Flare>,
    reader: Reader,
    asked: Option<reading::Key>,
    reading: Option<Reading>,
    inference_retry: Option<Instant>,
    warn: Option<String>,
    mark_note: String,
    tweak: Option<inspector::Tweak>,
    scroll_restore: Option<f64>,
    activate_panel: Option<InspectorPanel>,
    fresh_until: Option<Instant>,
    navigator: PanelNavigator,
    guide: CommandGuide,
    settings: SettingsSheet,
    water: Surface,
    waiting: LivingWait,
}

impl Rat {
    fn open(paths: &ApplicationPaths, ctx: &Context, inference: impl Inference) -> Result<Self> {
        let state = State::new(&paths.state);
        let sight = state.sight()?;
        let scribe = state.sight_scribe(ctx, SETTLE)?;
        let configuration = configuration::ledger(paths, ctx, SETTLE)?;
        let workspace = Workspace::raise(paths, ctx)?;
        let reader = Reader::raise(Data::new(&paths.data), paths.cache.clone(), ctx, inference)?;
        let scroll_restore = Some(sight.inspector.scroll);
        let activate_panel = Some(sight.inspector.panel);
        Ok(Self {
            ctx: ctx.clone(),
            state,
            sight,
            scribe,
            configuration,
            workspace,
            reader,
            books: BTreeMap::new(),
            slugs: Vec::new(),
            scan: Refresh::Requested,
            initial: true,
            latest_agent: None,
            at: None,
            table: None,
            load: Refresh::Idle,
            editing: false,
            flare_dismissed: BTreeMap::new(),
            asked: None,
            reading: None,
            inference_retry: None,
            warn: None,
            mark_note: String::new(),
            tweak: None,
            scroll_restore,
            activate_panel,
            fresh_until: None,
            navigator: PanelNavigator::default(),
            guide: CommandGuide::default(),
            settings: SettingsSheet::default(),
            water: Surface::new(Wetness::Wet),
            waiting: LivingWait::default(),
        })
    }

    fn tell(&mut self, result: Result<()>) {
        if let Err(fault) = result {
            self.warn = Some(fault.to_string());
        }
    }

    fn present_panel(&mut self, panel: InspectorPanel) {
        if self.sight.inspector.panel != panel {
            self.sight.inspector.panel = panel;
            self.activate_panel = Some(panel);
            self.scribe.mark();
        }
    }

    fn open_table(&mut self, slug: Option<Slug>) {
        if slug == self.sight.open {
            return;
        }
        self.sight.open = slug;
        self.table = None;
        self.at = None;
        self.load.request();
        self.mark_note.clear();
        self.tweak = None;
        self.scribe.mark();
    }

    fn book(&self) -> Option<&Book> {
        self.books.get(self.sight.open.as_ref()?)
    }

    fn table_sight(&self) -> Option<&SandtableSight> {
        self.sight.sandtables.get(self.sight.open.as_ref()?)
    }

    fn table_sight_mut(&mut self) -> Option<&mut SandtableSight> {
        Some(
            self.sight
                .sandtables
                .entry(self.sight.open.clone()?)
                .or_default(),
        )
    }

    fn save_book(&mut self, slug: &Slug, ctx: &Context) -> Result<()> {
        self.books
            .get_mut(slug)
            .ok_or_else(|| Fault::Missing(format!("Gambits for {slug}")))?
            .save(&self.state, slug, ctx)
    }

    fn inspect_library(&mut self, library: Library, ctx: &Context) -> Result<()> {
        let Library {
            tables,
            opened,
            change,
            seen,
            proposals,
        } = library;
        self.slugs = tables;
        self.books.extend(
            opened
                .into_iter()
                .map(|(slug, gambits)| (slug, Book::opened(gambits))),
        );
        if self
            .sight
            .open
            .as_ref()
            .is_some_and(|slug| !self.slugs.contains(slug))
        {
            self.open_table(None);
        }
        let baseline = self.latest_agent.as_ref().max(seen.as_ref());
        if self.sight.follow
            && change.as_ref() > baseline
            && let Some((_, slug, _)) = &change
        {
            self.open_table(Some(slug.clone()));
        }
        self.latest_agent = change;
        self.initial = false;
        let mut changed = BTreeSet::new();
        for (id, proposal) in proposals {
            if self.slugs.contains(&proposal.sandtable)
                && let Some(book) = self.books.get_mut(&proposal.sandtable)
                && book.propose(id, proposal.gambit)?
            {
                changed.insert(proposal.sandtable);
            }
        }
        for slug in changed {
            self.save_book(&slug, ctx)?;
        }
        self.load.request();
        Ok(())
    }

    fn apply_change(&mut self, slug: &Slug, change: Change, ctx: &Context) -> Result<()> {
        match change {
            Change::Marks => self.mark_note.clear(),
            Change::Adopted(name) => {
                let active = self.sight.sandtables.entry(slug.clone()).or_default();
                if active.gambit.as_ref() == Some(&name) {
                    active.gambit = None;
                    self.scribe.mark();
                }
                if let Some(book) = self.books.get_mut(slug) {
                    book.entries.remove(&name);
                    self.save_book(slug, ctx)?;
                }
            }
            Change::Trashed => {
                if self.sight.open.as_ref() == Some(slug) {
                    self.open_table(None);
                }
                self.slugs.retain(|known| known != slug);
                if let Some(book) = self.books.get_mut(slug) {
                    book.entries.clear();
                    self.save_book(slug, ctx)?;
                }
                self.sight.sandtables.remove(slug);
                self.scribe.mark();
                self.scan.request();
            }
            Change::Tweaked(gambit) => {
                let name = gambit.name.clone();
                if let Some(book) = self.books.get_mut(slug) {
                    book.entries.insert(name.clone(), gambit);
                    self.save_book(slug, ctx)?;
                }
                self.sight
                    .sandtables
                    .entry(slug.clone())
                    .or_default()
                    .gambit = Some(name);
                self.scribe.mark();
            }
        }
        Ok(())
    }

    fn exchange(&mut self, ctx: &Context) -> Result<()> {
        if self.workspace.changed() {
            self.scan.request();
        }
        // Do not move a control out from under a pending pointer action.
        if !ctx.input(|input| input.pointer.any_down()) {
            for index in 0..8 {
                let Ok(arrival) = self.workspace.arrivals.try_recv() else {
                    break;
                };
                if index == 7 {
                    ctx.request_repaint();
                }
                match arrival {
                    Arrival::Scan(library) => {
                        self.scan.complete();
                        if library.is_err() {
                            self.initial = false;
                        }
                        self.inspect_library(library?, ctx)?;
                    }
                    Arrival::Table(table) => {
                        let target = self.load.complete();
                        if target.is_some() && target == self.sight.open && !self.load.requested() {
                            let table = table?;
                            if table.head == table.revision.number {
                                let sight =
                                    self.sight.sandtables.entry(table.slug.clone()).or_default();
                                let before = sight.clone();
                                sight
                                    .selected
                                    .retain(|name| table.diagram.node(name).is_some());
                                if *sight != before {
                                    self.scribe.mark();
                                }
                            }
                            if self
                                .table
                                .as_ref()
                                .is_none_or(|prior| prior.revision.number != table.revision.number)
                                && !table.fresh.is_empty()
                            {
                                self.fresh_until =
                                    Some(Instant::now() + Duration::from_millis(1500));
                            }
                            self.table = Some(table);
                        }
                    }
                    Arrival::Edit(slug, change) => {
                        self.editing = false;
                        self.load.request();
                        let change = match change {
                            Ok(change) => change,
                            Err(fault) => {
                                self.warn = Some(fault.to_string());
                                continue;
                            }
                        };
                        self.apply_change(&slug, change, ctx)?;
                    }
                    Arrival::Fault(fault) => return Err(fault),
                }
            }
        }
        if self.scan.requested() {
            let known = self.books.keys().cloned().collect();
            let seen = if self.initial {
                self.sight
                    .sandtables
                    .iter()
                    .filter_map(|(slug, sight)| Some((slug.clone(), sight.seen?)))
                    .collect()
            } else {
                BTreeMap::new()
            };
            self.workspace.scan(known, seen)?;
            self.scan = Refresh::Running(());
        }
        if self.load.requested() && !self.scan.busy() && !self.editing {
            if let Some(slug) = self.sight.open.clone()
                && let Some(book) = self.book()
            {
                let sight = self.table_sight();
                self.workspace.load(Load {
                    slug: slug.clone(),
                    at: self.at,
                    seen: sight.and_then(|sight| sight.seen),
                    gambits: book.entries.clone(),
                    active: sight.and_then(|sight| sight.gambit.clone()),
                    previous: self.table.clone(),
                })?;
                self.load = Refresh::Running(slug);
            } else {
                self.load = Refresh::Idle;
            }
        }
        let mut done = Vec::new();
        for book in self.books.values_mut() {
            done.extend(book.absorb()?);
        }
        if !done.is_empty() {
            self.workspace.acknowledge(done)?;
        }
        if let Some(ScribeOutcome::Fault { message, .. }) = self.scribe.take_outcome() {
            return Err(Fault::Platform(anyhow::Error::msg(message)));
        }
        Ok(())
    }

    fn refresh_reading(&mut self, ctx: &Context) -> Result<()> {
        let live = self.configuration.live();
        let key = self.table.as_ref().map(|table| reading::Key {
            slug: table.slug.clone(),
            number: table.revision.number,
            gambit: table.preview.clone(),
            inference: live.inference.clone(),
            cache: live.cache.clone(),
        });
        if self.asked != key {
            self.reading = None;
            self.inference_retry = None;
            self.asked = key;
            if let (Some(key), Some(table)) = (&self.asked, &self.table) {
                self.reader.ask(key.clone(), Arc::clone(table))?;
            }
        }
        while let Ok(reading) = self.reader.receive.try_recv() {
            if Some(&reading.key) != self.asked.as_ref() {
                continue;
            }
            let pending = matches!(reading.baseline, Ok(BeliefProgress::Pending { .. }))
                || matches!(reading.gambit, Some(Ok(BeliefProgress::Pending { .. })));
            self.inference_retry = pending.then(|| Instant::now() + Duration::from_millis(750));
            self.reading = Some(reading);
        }
        if let Some(retry) = self.inference_retry {
            let wait = retry.saturating_duration_since(Instant::now());
            if wait.is_zero() {
                self.inference_retry = None;
                if let (Some(key), Some(table)) = (&self.asked, &self.table) {
                    self.reader.ask(key.clone(), Arc::clone(table))?;
                }
            } else {
                ctx.request_repaint_after(wait);
            }
        }
        Ok(())
    }

    fn edit(&mut self, slug: Slug, edit: Edit) -> Result<()> {
        if self.editing {
            return Err(Fault::Busy);
        }
        self.workspace.edit(slug, edit)?;
        self.editing = true;
        Ok(())
    }

    fn current(&self) -> Option<&Table> {
        self.table
            .as_deref()
            .filter(|_| !self.load.busy() && !self.editing)
    }

    fn head(&self) -> Option<&Table> {
        self.current()
            .filter(|table| table.head == table.revision.number)
    }

    fn active_gambit(&self) -> Option<&Gambit> {
        self.book()?
            .entries
            .get(self.table_sight()?.gambit.as_ref()?)
    }

    fn choose_gambit(&mut self, name: Option<GambitName>) {
        if let Some(sight) = self.table_sight_mut()
            && sight.gambit != name
        {
            sight.gambit = name;
            self.tweak = None;
            self.scribe.mark();
            self.load.request();
        }
    }

    fn live_flare(&self) -> Option<&Flare> {
        self.table.as_ref()?.flare.as_ref().filter(|flare| {
            flare.expires > OffsetDateTime::now_utc()
                && Some(*flare) != self.flare_dismissed.get(&flare.sandtable)
        })
    }

    fn select(&mut self, node: Option<String>) {
        if let Some(flare) = self
            .live_flare()
            .filter(|flare| node.as_ref().is_some_and(|node| flare.nodes.contains(node)))
        {
            self.flare_dismissed
                .insert(flare.sandtable.clone(), flare.clone());
        }
        let nodes: Vec<_> = node.into_iter().collect();
        if let Some(sight) = self.table_sight_mut()
            && sight.selected != nodes
        {
            let select = !nodes.is_empty();
            sight.selected = nodes;
            if select {
                self.present_panel(InspectorPanel::Node);
            }
            self.mark_note.clear();
            self.tweak = None;
            self.scribe.mark();
        }
    }

    fn selected(&self) -> Option<&str> {
        self.table_sight()?.selected.first().map(String::as_str)
    }

    fn history(&mut self, revision: RevisionNo) {
        if let Some(table) = self.current()
            && table.revision.number != revision
        {
            self.at = (revision != table.head).then_some(revision);
            self.load.request();
            self.tweak = None;
        }
    }

    fn follow(&mut self, follow: bool) {
        if self.sight.follow != follow {
            self.sight.follow = follow;
            if follow && let Some((_, slug, _)) = &self.latest_agent {
                self.open_table(Some(slug.clone()));
            }
            self.scribe.mark();
        }
    }

    fn chamber(&mut self, ui: &mut Ui) {
        let arena = ui.available_rect_before_wrap();
        self.water.begin(Domain::shelf(arena));
        let Some(table) = &self.table else {
            if self.initial || self.load.busy() {
                self.waiting.bouncer_with(ui, arena, "Opening Sandtable");
            } else {
                let _hint = ui.label(chrome::muted(
                    "Open a Sandtable, or ask your agent to create one.",
                ));
            }
            return;
        };
        if table.revision.number != table.head {
            let _history = ui.label(chrome::muted(format!(
                "Revision {} · Read only",
                table.revision.number
            )));
        }
        let mut sight = self.table_sight().cloned().unwrap_or_default();
        let marked = table
            .marks
            .values()
            .map(|mark| mark.node.as_str())
            .collect();
        let baseline = self.reading.as_ref().map(|reading| &reading.baseline);
        let gambit = self
            .reading
            .as_ref()
            .and_then(|reading| reading.gambit.as_ref());
        for readout in [baseline, gambit].into_iter().flatten() {
            let status = match readout {
                Ok(BeliefProgress::Pending { route }) => {
                    Some(format!("Computing beliefs · {route:?}"))
                }
                Err(fault) => Some(fault.to_string()),
                Ok(BeliefProgress::Ready { .. }) => None,
            };
            if let Some(status) = status {
                let _status = ui.label(chrome::muted(status));
            }
        }
        let empty = BTreeSet::new();
        let (fresh, glow) =
            if let Some(until) = self.fresh_until.filter(|until| *until > Instant::now()) {
                ui.ctx().request_repaint();
                let remaining = until
                    .saturating_duration_since(Instant::now())
                    .as_secs_f32();
                (&table.fresh, afterglow(1.5 - remaining).unwrap_or(1.0))
            } else {
                (&empty, 1.0)
            };
        let view = board::View {
            diagram: &table.diagram,
            selection: &sight.selected.clone(),
            fresh,
            flare: self.live_flare(),
            marked: &marked,
            belief: Reading::ready(baseline),
            gambit: Reading::ready(gambit),
            glow,
            picture: u64::from(table.revision.number.get()).rotate_left(32)
                ^ u64::from(Reading::ready(baseline).is_some())
                ^ (u64::from(Reading::ready(gambit).is_some()) << 1),
        };
        let action = board::show(ui, &view, &mut sight);
        if let Some(saved) = self.table_sight_mut()
            && (saved.pan.map(f64::to_bits) != sight.pan.map(f64::to_bits)
                || saved.zoom.to_bits() != sight.zoom.to_bits())
        {
            saved.pan = sight.pan;
            saved.zoom = sight.zoom;
            self.scribe.mark();
        }
        match action {
            Some(board::Action::Select(node)) => self.select(Some(node)),
            Some(board::Action::Clear) => self.select(None),
            None => {}
        }
    }

    fn retire(&mut self) {
        self.workspace.finish();
        let ctx = self.ctx.clone();
        while let Ok(arrival) = self.workspace.arrivals.try_recv() {
            if let Arrival::Edit(slug, change) = arrival
                && let Err(fault) = change.and_then(|change| self.apply_change(&slug, change, &ctx))
            {
                eprintln!("rat: {fault}");
            }
        }
        for book in self.books.values_mut() {
            if let Err(fault) = book.flush() {
                eprintln!("rat: {fault}");
            }
        }
        if let Err(fault) = self.scribe.flush(self.sight.clone()) {
            eprintln!("rat: {fault:#}");
        }
    }
}

impl NativeApp for Rat {
    const PRODUCT: ProductIdentity = PRODUCT;
    const RELEASE: &'static str = env!("CARGO_PKG_VERSION");
    const WINDOW: WindowSpec = WindowSpec::new(rat_contract::PRODUCT_NAME, [1180.0, 820.0]);
    const SINGLE_INSTANCE: bool = true;

    fn draw(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        let result = self.exchange(&ctx);
        self.tell(result);
        self.configuration.absorb();
        chrome::set_font_scale(&ctx, self.configuration.live().font_size);
        let result = self.refresh_reading(&ctx);
        self.tell(result);
        if self.configuration.fault().is_some() {
            self.settings.require_attention(&ctx);
        }
        let settings_key = !self.guide.is_open() && self.settings.take_shortcut(&ctx);
        let guide_key =
            !settings_key && !self.settings.is_open() && self.guide.take_shortcuts(&ctx);
        if !settings_key
            && !guide_key
            && !self.guide.is_open()
            && !self.settings.is_open()
            && let Some(dispatch) =
                commands::canon().route(&ctx, &[], |command| self.status(command))
        {
            let result = match dispatch {
                CommandDispatch::Invoke(command) => self.command(command, &ctx),
                CommandDispatch::Refused { reason, .. } => Err(Fault::Input(reason.to_owned())),
            };
            self.tell(result);
        }

        let mut inspector = Inspector::new("rat-inspector");
        let restore_ready = !self.initial && (self.sight.open.is_none() || self.table.is_some());
        if restore_ready && let Some(scroll) = self.scroll_restore {
            inspector = inspector.scroll_offset(inspector::scroll_offset(scroll));
        }
        let response = inspector.show(ui, |ui| self.inspector(ui));
        if response.response.is_some() && restore_ready {
            self.scroll_restore = None;
            let scroll = f64::from(response.scroll_offset);
            if (scroll - self.sight.inspector.scroll).abs() > f64::EPSILON {
                self.sight.inspector.scroll = scroll;
                self.scribe.mark();
            }
        }
        response.agitate(&mut self.water);
        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(chrome::PAGE)
                    .inner_margin(egui::Margin::same(14)),
            )
            .show(ui, |ui| self.chamber(ui));

        let mut guide = take(&mut self.guide);
        guide.show(
            &ctx,
            commands::canon(),
            &[],
            |()| "",
            |command| self.status(command),
            &commands::GUIDE,
        );
        self.guide = guide;
        let result = self.show_settings(&ctx);
        self.tell(result);
    }

    fn after_present(&mut self) -> bool {
        if let Some(table) = &self.table
            && table.head == table.revision.number
            && let Some(sight) = self.sight.sandtables.get_mut(&table.slug)
            && sight.seen != Some(table.head)
        {
            sight.seen = Some(table.head);
            self.scribe.mark();
        }
        false
    }

    fn service_deadline(&self, _now: Instant) -> Option<Instant> {
        self.configuration
            .deadline()
            .into_iter()
            .chain(self.scribe.deadline())
            .min()
    }

    fn service_deadline_reached(&mut self, now: Instant) -> bool {
        let changed = self.configuration.service_deadline_reached(now);
        match self.scribe.tend(now, || self.sight.clone()) {
            Ok(_) => changed,
            Err(fault) => {
                self.warn = Some(fault.to_string());
                true
            }
        }
    }

    fn water(&mut self, ctx: &Context, pixels_per_point: f32, tooltip_rects: &[Rect]) -> Frame {
        self.waiting.compose(ctx, &mut self.water);
        self.water.frame(ctx, pixels_per_point, tooltip_rects, None)
    }

    fn retiring(&mut self) {
        self.retire();
    }

    #[cfg(feature = "egui-test")]
    type Observation = rat_contract::Observation;

    #[cfg(feature = "egui-test")]
    fn observe(&self, _: bool) -> Self::Observation {
        rat_contract::Observation {
            ready: !self.initial,
            open: self.table.as_ref().map(|table| table.slug.to_string()),
            revision: self.table.as_ref().map(|table| table.revision.number.get()),
            selected: self.selected().map(str::to_owned),
            active: self.active_gambit().map(|gambit| gambit.name.to_string()),
            gambits: self.book().map_or(0, |book| book.entries.len()),
            marks: self.table.as_ref().map_or(0, |table| table.marks.len()),
            fault: self.warn.clone(),
        }
    }
}
