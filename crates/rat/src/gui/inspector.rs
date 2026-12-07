use std::{mem::take, ops::RangeInclusive};

use brass_poolrooms::{
    chrome::{self, Checkbox, MechanismSize, NumberInput, Rail, TypeRole},
    water::Surface,
};
use egui::{Context, TextEdit, Ui, collapsing_header::CollapsingState};
use eternalist_apps::{
    ApplicationHeader, commands::CommandStatus, settings::SettingSpec, witness::anchor,
};
use rat_engine::syntax::{
    Asserter, At, Basis, Definition, Distribution, Expr, Expression, Literal, Unary,
};
use time::format_description::well_known::Rfc3339;

use crate::{
    Fault, Result,
    configuration::{self, InferenceSettings},
    data::{MarkText, RevisionNo},
    state::{Gambit, InspectorPanel},
};

use super::{
    Rat,
    commands::{self, Command},
    workspace::Edit,
};

const PANELS: [(InspectorPanel, &str, &str); 4] = [
    (InspectorPanel::Sandtables, "sandtables", "Sandtables"),
    (InspectorPanel::Node, "node", "Node"),
    (InspectorPanel::Gambits, "gambits", "Gambits"),
    (InspectorPanel::Revisions, "revisions", "Revisions"),
];

fn body(ui: &mut Ui, text: impl Into<String>) {
    let _text = ui.label(TypeRole::Body.text(text));
}

fn action(ui: &mut Ui, caption: impl Into<String>, selected: bool) -> egui::Response {
    ui.add(egui::Button::new(TypeRole::Body.text(caption)).selected(selected))
}

impl Rat {
    pub(super) fn inspector(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        let _header = ApplicationHeader::new(rat_contract::PRODUCT_NAME)
            .settings_attention(self.configuration.fault().is_some())
            .show(ui, &mut self.guide, &mut self.settings, &mut self.water);
        if let Some(fault) = &self.warn {
            let _fault = ui.label(TypeRole::Body.text(fault).color(chrome::HOT));
        }
        if self.editing {
            let _working = ui.label(chrome::muted("Applying change…"));
        }
        let mut navigator = take(&mut self.navigator);
        {
            let mut panels = navigator.frame(&ctx);
            if let Some(panel) = self.activate_panel.take()
                && let Some((_, id, _)) =
                    PANELS.iter().find(|(candidate, _, _)| *candidate == panel)
            {
                panels.activate(ui, id);
                let id = ui.make_persistent_id(id);
                let mut state = CollapsingState::load_with_default_open(&ctx, id, true);
                state.set_open(true);
                state.store(&ctx);
            }
            for (panel, id, title) in PANELS {
                let response =
                    panels.panel(ui, id, title, panel == self.sight.inspector.panel, |ui| {
                        match panel {
                            InspectorPanel::Sandtables => self.sandtables(ui),
                            InspectorPanel::Node => self.node_panel(ui),
                            InspectorPanel::Gambits => self.gambit_panel(ui),
                            InspectorPanel::Revisions => self.revision_panel(ui),
                        }
                    });
                if panel == InspectorPanel::Gambits {
                    anchor(ui, rat_contract::GAMBITS, response.header.rect);
                }
                self.water.fold(response.wake);
            }
        }
        if let Some(active) = navigator.active()
            && let Some((panel, _, _)) = PANELS
                .iter()
                .find(|(_, id, _)| ui.make_persistent_id(id) == active)
            && self.sight.inspector.panel != *panel
        {
            self.sight.inspector.panel = *panel;
            self.scribe.mark();
        }
        self.navigator = navigator;
    }

    fn command_button(&mut self, ui: &mut Ui, command: Command, target: Option<&str>) {
        let status = self.status(command);
        let response = ui
            .add_enabled_ui(status == CommandStatus::Enabled, |ui| {
                commands::canon().button_with(command, ui, |button| {
                    button.selected(command == Command::Follow && self.sight.follow)
                })
            })
            .inner;
        if let Some(target) = target {
            anchor(ui, target, response.rect);
        }
        if let CommandStatus::Disabled(detail) = status {
            let _hint = response.into_response().on_disabled_hover_text(detail);
        } else if response.clicked() {
            self.water.click(response.rect);
            let result = self.command(command, ui.ctx());
            self.tell(result);
        }
    }

    fn sandtables(&mut self, ui: &mut Ui) {
        self.command_button(ui, Command::Follow, None);
        let mut open = None;
        let mut trash = None;
        for slug in &self.slugs {
            ui.push_id(slug.as_str(), |ui| {
                ui.horizontal(|ui| {
                    let active = Some(slug) == self.sight.open.as_ref();
                    let response = action(ui, slug.as_str(), active);
                    if chrome::exact_activation(ui, &response) {
                        self.water.click(response.rect);
                        open = Some(slug.clone());
                    }
                    if active {
                        let response =
                            ui.add_enabled(!self.editing, egui::Button::new("Move to Trash"));
                        if chrome::exact_activation(ui, &response) {
                            self.water.click(response.rect);
                            trash = Some(slug.clone());
                        }
                    }
                });
            });
        }
        if let Some(slug) = open {
            self.open_table(Some(slug));
        }
        if let Some(slug) = trash {
            let result = self.edit(slug, Edit::Trash);
            self.tell(result);
        }
    }

    fn node_panel(&mut self, ui: &mut Ui) {
        let Some(table) = self.table.clone() else {
            return;
        };
        let Some(node) = self.selected().and_then(|name| table.diagram.node(name)) else {
            body(ui, "Select a node.");
            return;
        };
        let node_name = node.name();
        let _name = ui.label(TypeRole::Heading.text(node_name));
        let annotations = &node.source.annotations;
        if let Some(gloss) = &annotations.gloss {
            body(ui, &gloss.value);
        }
        if let Some(warrant) = &annotations.because {
            let basis = match warrant.basis {
                Basis::Data => "Data",
                Basis::Reference => "Reference class",
                Basis::Judgment => "Judgment",
            };
            let asserter = match warrant.author {
                Asserter::Owner => "owner",
                Asserter::Agent => "agent",
            };
            let _heading = ui.label(chrome::muted(format!("{basis} · {asserter}")));
            body(ui, &warrant.text.value);
        }
        for source in &annotations.sources {
            match &source.url {
                Some(url)
                    if url.value.starts_with("https://") || url.value.starts_with("http://") =>
                {
                    let _link = ui.hyperlink_to(&source.label.value, &url.value);
                }
                Some(url) => {
                    body(ui, format!("{} · {}", source.label.value, url.value));
                }
                None => body(ui, &source.label.value),
            }
        }
        ui.separator();
        if table.revision.number == table.head {
            let response = ui.add_enabled(
                !self.editing,
                TextEdit::singleline(&mut self.mark_note)
                    .hint_text("Optional note")
                    .desired_width(f32::INFINITY),
            );
            eternalist_apps::witness::response(ui, rat_contract::MARK_NOTE, &response);
            self.command_button(ui, Command::Mark, Some(rat_contract::MARK));
        }
        for (id, mark) in table
            .marks
            .iter()
            .filter(|(_, mark)| mark.node == node_name && mark.revision <= table.revision.number)
        {
            let revision = if mark.revision == table.revision.number {
                "Mark".to_owned()
            } else {
                format!("Mark · Revision {}", mark.revision)
            };
            let _revision = ui.label(chrome::muted(revision));
            if let Some(note) = &mark.note {
                body(ui, note.as_str());
            }
            if let Some(reply) = &mark.reply {
                let _agent = ui.label(chrome::muted("Agent reply"));
                body(ui, reply.text.as_str());
            }
            if table.revision.number == table.head
                && ui
                    .push_id(id.as_str(), |ui| {
                        let response = ui
                            .add_enabled(self.head().is_some(), egui::Button::new("Dismiss Mark"));
                        let activated = chrome::exact_activation(ui, &response);
                        if activated {
                            self.water.click(response.rect);
                        }
                        activated
                    })
                    .inner
            {
                let result = self.edit(table.slug.clone(), Edit::Dismiss(id.clone()));
                self.tell(result);
            }
        }
        if table.revision.number == table.head
            && let Definition::Random { family, .. } = &node.source.definition
        {
            let family = table.edits.get(node_name).unwrap_or(family);
            let Some(gambit) = self
                .active_gambit()
                .map(|gambit| gambit.name.clone())
                .or_else(|| {
                    self.book()?
                        .draft(table.head)
                        .ok()
                        .map(|gambit| gambit.name)
                })
            else {
                return;
            };
            let available = self.head().is_some() && !table.invalid.contains_key(&gambit);
            let mut tweak = self
                .tweak
                .take()
                .filter(|draft| {
                    draft.revision == table.head
                        && draft.node == node_name
                        && draft.gambit == gambit
                        && draft.original == *family
                })
                .unwrap_or_else(|| Tweak {
                    revision: table.head,
                    node: node_name.to_owned(),
                    gambit,
                    original: family.clone(),
                    draft: family.clone(),
                });
            ui.separator();
            let _family = ui.label(TypeRole::Heading.text(&family.family.value));
            let engaged = ui
                .add_enabled_ui(available, |ui| tweak.controls(ui, &mut self.water))
                .inner;
            if available && !engaged && tweak.draft != tweak.original {
                let result = (|| {
                    let gambit = self.gambit_or_draft(table.head)?;
                    self.edit(
                        table.slug.clone(),
                        Edit::Tweak {
                            head: table.head,
                            gambit,
                            node: tweak.node,
                            distribution: tweak.draft,
                        },
                    )
                })();
                self.tell(result);
            } else if available {
                self.tweak = Some(tweak);
            }
        }
    }

    fn gambit_panel(&mut self, ui: &mut Ui) {
        self.command_button(ui, Command::NewGambit, None);
        let Some(slug) = self.sight.open.clone() else {
            return;
        };
        let mut selected = None;
        let mut visible = None;
        let entries = self.books.get(&slug).map(|book| &book.entries);
        let active = self
            .sight
            .sandtables
            .get(&slug)
            .and_then(|sight| sight.gambit.as_ref());
        let ready = self.head().is_some();
        for (name, gambit) in entries.into_iter().flatten() {
            ui.push_id(name.as_str(), |ui| {
                let response = ui.add_enabled(
                    ready,
                    egui::Button::new(TypeRole::Body.text(name.as_str()))
                        .selected(Some(name) == active),
                );
                if chrome::exact_activation(ui, &response) {
                    selected = Some(if Some(name) == active {
                        None
                    } else {
                        Some(name.clone())
                    });
                }
                body(ui, gambit.description.as_str());
                let _author = ui.label(chrome::muted(format!(
                    "{} · Revision {}",
                    gambit.author, gambit.base
                )));
                if let Some(reason) = self
                    .table
                    .as_ref()
                    .and_then(|table| table.invalid.get(name))
                {
                    let _stale = ui
                        .label(TypeRole::Body.text("Stale").color(chrome::HOT))
                        .on_hover_text(reason);
                }
                let mut shown = gambit.visible;
                let control = ui
                    .add_enabled_ui(ready, |ui| {
                        Checkbox::new(&mut shown, "Show belief overlay")
                            .size(MechanismSize::Small)
                            .show(ui)
                    })
                    .inner;
                self.water.checkbox(&control);
                if control.changed() {
                    visible = Some((name.clone(), shown));
                }
            });
        }
        if let Some(name) = selected {
            self.choose_gambit(name);
        }
        if let Some((name, visible)) = visible
            && let Some(gambit) = self
                .books
                .get_mut(&slug)
                .and_then(|book| book.entries.get_mut(&name))
        {
            gambit.visible = visible;
            self.load.request();
            let result = self.save_book(&slug, ui.ctx());
            self.tell(result);
        }
        self.command_button(ui, Command::Adopt, Some(rat_contract::ADOPT));
        self.command_button(ui, Command::Discard, None);
    }

    fn revision_panel(&mut self, ui: &mut Ui) {
        let Some(table) = self.table.clone() else {
            return;
        };
        let enabled = self.current().is_some();
        for revision in &table.history {
            let response = ui.add_enabled(
                enabled,
                egui::Button::new(TypeRole::Body.text(format!(
                    "Revision {} · {}",
                    revision.number, revision.author,
                )))
                .selected(revision.number == table.revision.number),
            );
            if chrome::exact_activation(ui, &response) {
                self.water.click(response.rect);
                self.history(revision.number);
            }
            let stamp = revision
                .at
                .format(&Rfc3339)
                .unwrap_or_else(|_| revision.at.to_string());
            let _when = ui.label(chrome::muted(stamp));
            body(ui, revision.reason.as_str());
        }
    }

    fn gambit_or_draft(&self, head: RevisionNo) -> Result<Gambit> {
        match (self.active_gambit(), self.book()) {
            (Some(gambit), _) => Ok(gambit.clone()),
            (None, Some(book)) => book.draft(head),
            (None, None) => Err(Fault::Missing("No Sandtable open".into())),
        }
    }

    pub(super) fn status(&self, command: Command) -> CommandStatus<'static> {
        use CommandStatus::{Disabled, Enabled};
        match command {
            Command::Next | Command::Previous | Command::Reset if self.table.is_none() => {
                Disabled("Open a Sandtable first.")
            }
            Command::Parent | Command::Child if self.selected().is_none() => {
                Disabled("Select a node first.")
            }
            Command::Older | Command::Newer if self.step_revision(command).is_none() => {
                Disabled("No further Revision in that direction.")
            }
            Command::Mark if self.selected().is_none() => Disabled("Select a node first."),
            Command::NewGambit | Command::Mark | Command::Adopt | Command::Discard
                if self.head().is_none() =>
            {
                Disabled("Open the latest Revision and let it settle.")
            }
            Command::Adopt | Command::Discard if self.active_gambit().is_none() => {
                Disabled("Select a Gambit first.")
            }
            Command::Adopt
                if self.active_gambit().is_some_and(|gambit| {
                    gambit.ops.is_empty()
                        || self
                            .table
                            .as_ref()
                            .is_some_and(|table| table.invalid.contains_key(&gambit.name))
                }) =>
            {
                Disabled("The Gambit must contain valid changes.")
            }
            _ => Enabled,
        }
    }

    pub(super) fn command(&mut self, command: Command, ctx: &Context) -> Result<()> {
        match command {
            Command::Next | Command::Previous | Command::Parent | Command::Child => {
                if let Some(table) = &self.table {
                    let node = self.selected();
                    let index = node.and_then(|name| {
                        table
                            .diagram
                            .nodes
                            .iter()
                            .position(|node| node.name() == name)
                    });
                    let navigate = |index: usize| {
                        table
                            .diagram
                            .nodes
                            .get(index)
                            .map(|node| node.name().to_owned())
                    };
                    let target = match command {
                        Command::Next => navigate(
                            index.map_or(0, |index| (index + 1) % table.diagram.nodes.len()),
                        ),
                        Command::Previous => navigate(
                            index
                                .and_then(|index| index.checked_sub(1))
                                .unwrap_or(table.diagram.nodes.len().saturating_sub(1)),
                        ),
                        Command::Parent => node
                            .and_then(|node| {
                                table
                                    .diagram
                                    .layout
                                    .edges()
                                    .iter()
                                    .find(|edge| edge.to == node && edge.from != node)
                            })
                            .map(|edge| edge.from.clone()),
                        Command::Child => node
                            .and_then(|node| {
                                table
                                    .diagram
                                    .layout
                                    .edges()
                                    .iter()
                                    .find(|edge| edge.from == node && edge.to != node)
                            })
                            .map(|edge| edge.to.clone()),
                        _ => None,
                    };
                    if target.is_some() {
                        self.select(target);
                    }
                }
            }
            Command::Follow => self.follow(!self.sight.follow),
            Command::Reset => {
                if let Some(sight) = self.table_sight_mut() {
                    sight.pan = [0.0; 2];
                    sight.zoom = 1.0;
                    self.scribe.mark();
                }
            }
            Command::Older | Command::Newer => {
                if let Some(revision) = self.step_revision(command) {
                    self.history(revision);
                }
            }
            Command::Mark => {
                if let Some(table) = self.head()
                    && let Some(node) = self.selected()
                {
                    let note = (!self.mark_note.trim().is_empty())
                        .then(|| MarkText::admit(self.mark_note.clone(), "Mark note"))
                        .transpose()?;
                    self.edit(
                        table.slug.clone(),
                        Edit::Mark {
                            revision: table.head,
                            node: node.to_owned(),
                            note,
                        },
                    )?;
                }
            }
            Command::NewGambit => {
                if let Some(table) = self.head()
                    && let Some(book) = self.book()
                {
                    let slug = table.slug.clone();
                    let gambit = book.draft(table.head)?;
                    let name = gambit.name.clone();
                    if let Some(book) = self.books.get_mut(&slug) {
                        book.entries.insert(name.clone(), gambit);
                        self.save_book(&slug, ctx)?;
                        self.choose_gambit(Some(name));
                        self.present_panel(InspectorPanel::Gambits);
                    }
                }
            }
            Command::Adopt => {
                if let Some(table) = self.head()
                    && let Some(gambit) = self.active_gambit().cloned()
                {
                    self.edit(
                        table.slug.clone(),
                        Edit::Adopt {
                            head: table.head,
                            gambit,
                        },
                    )?;
                }
            }
            Command::Discard => {
                if let Some(table) = self.head()
                    && let Some(gambit) = self.active_gambit()
                {
                    let slug = table.slug.clone();
                    let name = gambit.name.clone();
                    if let Some(book) = self.books.get_mut(&slug) {
                        book.entries.remove(&name);
                        self.save_book(&slug, ctx)?;
                        self.choose_gambit(None);
                    }
                }
            }
        }
        Ok(())
    }

    fn step_revision(&self, command: Command) -> Option<RevisionNo> {
        let table = self.current()?;
        let index = table
            .history
            .iter()
            .position(|revision| revision.number == table.revision.number)?;
        let target = match command {
            Command::Older => index.checked_add(1)?,
            Command::Newer => index.checked_sub(1)?,
            _ => return None,
        };
        table.history.get(target).map(|revision| revision.number)
    }

    pub(super) fn show_settings(&mut self, ctx: &Context) -> Result<()> {
        let mut live = self.configuration.live().clone();
        let response = self.settings.show(
            ctx,
            &mut self.water,
            Some(self.configuration.settings_file()),
            |ui| {
                ui.group("Appearance");
                let _font = ui.font_size(&mut live.font_size);
                ui.group("Inference");
                let InferenceSettings {
                    forward_draws,
                    chains,
                    tune,
                    draws,
                    particles,
                } = &mut live.inference;
                for (value, minimum, id, name, meaning) in [
                    (
                        forward_draws,
                        1.0,
                        "forward_draws",
                        "Forward draws",
                        "Draws for a model with no conditioning.",
                    ),
                    (
                        chains,
                        1.0,
                        "chains",
                        "Chains",
                        "Independent sampling chains.",
                    ),
                    (
                        tune,
                        0.0,
                        "tune",
                        "Tuning draws",
                        "Warm-up steps per sampling chain.",
                    ),
                    (
                        draws,
                        1.0,
                        "draws",
                        "Draws per chain",
                        "Retained draws per sampling chain.",
                    ),
                    (
                        particles,
                        1.0,
                        "particles",
                        "Particles",
                        "Particles for sequential Monte Carlo.",
                    ),
                ] {
                    let mut number = f64::from(*value);
                    if ui.number(
                        SettingSpec::new(id, name, meaning),
                        &mut number,
                        minimum..=f64::from(u32::MAX),
                        1.0,
                        0,
                    ) {
                        #[expect(
                            clippy::cast_possible_truncation,
                            clippy::cast_sign_loss,
                            reason = "the control bounds to unsigned integers"
                        )]
                        let number = number.round() as u32;
                        *value = number;
                    }
                }
            },
        );
        if live != *self.configuration.live() {
            configuration::revise(&mut self.configuration, |settings| *settings = live)?;
        }
        self.configuration.respond_to_settings(response)?;
        Ok(())
    }
}

pub(super) struct Tweak {
    revision: RevisionNo,
    node: String,
    gambit: crate::data::GambitName,
    original: Distribution,
    draft: Distribution,
}

impl Tweak {
    fn controls(&mut self, ui: &mut Ui, water: &mut Surface) -> bool {
        let family = &self.draft.family.value;
        let trial_count = self
            .draft
            .parameters
            .iter()
            .find(|parameter| parameter.name.value == "of")
            .and_then(|parameter| literal(&parameter.expression));
        let mut engaged = ui.input(|input| input.pointer.any_down());
        for parameter in &mut self.draft.parameters {
            let name = &parameter.name.value;
            let bounds = Bounds::of(family, name, trial_count);
            let mut ordinal = 0;
            ui.push_id((self.node.as_str(), name), |ui| {
                let _label = ui.label(TypeRole::Label.text(name));
                numbers(&mut parameter.expression, bounds, &mut |number, bounds| {
                    let id = ordinal;
                    ordinal += 1;
                    let response = ui.push_id(id, |ui| bounds.control(ui, water, number)).inner;
                    if id == 0 {
                        anchor(ui, rat_contract::parameter(name), response.rect);
                    }
                    engaged |= response.dragged();
                });
                if ordinal == 0 {
                    body(ui, parameter.expression.to_string());
                }
            });
        }
        engaged
    }
}

#[derive(Clone, Copy)]
enum Bounds {
    Exact,
    Count,
    Stops(f64),
    Proportion,
}

impl Bounds {
    fn of(family: &str, parameter: &str, trials: Option<f64>) -> Self {
        match (family, parameter) {
            ("Bernoulli" | "Binomial" | "Geometric" | "NegBinomial", "p") | ("Beta", "mean") => {
                Self::Proportion
            }
            ("BaseRate", "hits") => trials
                .filter(|value| (1.0..=23.0).contains(value))
                .map_or(Self::Count, Self::Stops),
            ("BaseRate", "of") | ("Binomial" | "BetaBinomial", "n") => Self::Count,
            _ => Self::Exact,
        }
    }

    fn control(self, ui: &mut Ui, water: &mut Surface, value: &mut f64) -> egui::Response {
        match self {
            Self::Exact => tape(ui, water, value, -f64::MAX..=f64::MAX, false),
            Self::Count => tape(ui, water, value, 0.0..=9_007_199_254_740_992.0, true),
            Self::Stops(maximum) => {
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "count bound is an integer in 1…23"
                )]
                let stops = maximum as u16 + 1;
                let control = Rail::new(value, 0.0..=maximum)
                    .detents(stops)
                    .width(ui.available_width())
                    .show(ui);
                water.rail(&control);
                control.into_response()
            }
            Self::Proportion => {
                // The registry Rail has no stopless mode.
                let response = ui.add(egui::Slider::new(value, 0.0..=1.0).show_value(false));
                if response.changed() {
                    water.click(response.rect);
                }
                response
            }
        }
    }
}

fn tape(
    ui: &mut Ui,
    water: &mut Surface,
    value: &mut f64,
    range: RangeInclusive<f64>,
    count: bool,
) -> egui::Response {
    let (step, precision) = if count { (1.0, 0) } else { (0.01, 8) };
    // The registry Brass release still exposes the typed register on NumberInput.
    let control = NumberInput::new(value, range, step, precision).show(ui);
    water.number_input(&control);
    control.into_response()
}

fn literal(expression: &Expr) -> Option<f64> {
    match &expression.value {
        Expression::Literal(Literal::Number(value)) => Some(*value),
        Expression::Unary(Unary::Negate, expression) => match expression.value {
            Expression::Literal(Literal::Number(value)) => Some(-value),
            _ => None,
        },
        _ => None,
    }
}

fn numbers(expression: &mut Expr, bounds: Bounds, control: &mut impl FnMut(&mut f64, Bounds)) {
    if let Some(mut value) = literal(expression) {
        let original = value.to_bits();
        control(&mut value, bounds);
        if value.to_bits() != original {
            expression.value = if value.is_sign_negative() {
                Expression::Unary(
                    Unary::Negate,
                    Box::new(At::new(
                        expression.span,
                        Expression::Literal(Literal::Number(-value)),
                    )),
                )
            } else {
                Expression::Literal(Literal::Number(value))
            };
        }
        return;
    }
    let nested = Bounds::Exact;
    match &mut expression.value {
        Expression::Unary(_, expression) | Expression::Reduce(_, _, expression) => {
            numbers(expression, nested, control);
        }
        Expression::Binary(_, left, right) => {
            numbers(left, nested, control);
            numbers(right, nested, control);
        }
        Expression::Call(_, arguments) => {
            for argument in arguments {
                numbers(argument, nested, control);
            }
        }
        Expression::If(condition, yes, no) => {
            numbers(condition, nested, control);
            numbers(yes, nested, control);
            numbers(no, nested, control);
        }
        Expression::Match(value, arms) => {
            numbers(value, nested, control);
            for (_, expression) in arms {
                numbers(expression, nested, control);
            }
        }
        Expression::Literal(_) | Expression::Reference(_) => {}
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "inspector scroll projects from persisted coordinates to egui points"
)]
pub(super) fn scroll_offset(scroll: f64) -> f32 {
    scroll.min(f64::from(f32::MAX)) as f32
}
