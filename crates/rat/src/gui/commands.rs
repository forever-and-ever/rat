use std::sync::OnceLock;

use eternalist_apps::{
    command_guide::{GuideGesture, GuideGroup},
    commands::{CommandCanon, CommandScope, CommandSpec, Shortcut, ShortcutKey, ShortcutModifiers},
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Command {
    Next,
    Previous,
    Parent,
    Child,
    Mark,
    NewGambit,
    Adopt,
    Discard,
    Follow,
    Older,
    Newer,
    Reset,
}

macro_rules! command {
    ($variant:ident, $id:literal, $name:literal, $detail:literal, $modifiers:ident, $key:expr) => {
        CommandSpec::new(Command::$variant, $id, $name, CommandScope::Global)
            .with_detail($detail)
            .with_default_shortcuts(&[Shortcut::new(ShortcutModifiers::$modifiers, $key)])
    };
}

use ShortcutKey::{ArrowDown, ArrowLeft, ArrowRight, ArrowUp, Character, Home, PageDown, PageUp};

const COMMANDS: [CommandSpec<Command, ()>; 12] = [
    command!(
        Next,
        "node.next",
        "Next node",
        "Select the next node.",
        ALT,
        ArrowRight
    ),
    command!(
        Previous,
        "node.previous",
        "Previous node",
        "Select the previous node.",
        ALT,
        ArrowLeft
    ),
    command!(
        Parent,
        "node.parent",
        "Parent node",
        "Follow a dependency toward its input.",
        ALT,
        ArrowUp
    ),
    command!(
        Child,
        "node.child",
        "Child node",
        "Follow a dependency toward its result.",
        ALT,
        ArrowDown
    ),
    command!(
        Mark,
        "node.mark",
        "Mark node",
        "Flag the selected node for your agent.",
        NONE,
        Character('M')
    ),
    command!(
        NewGambit,
        "gambit.new",
        "New Gambit",
        "Start a what-if without changing the Sandtable.",
        NONE,
        Character('G')
    ),
    command!(
        Adopt,
        "gambit.adopt",
        "Adopt Gambit",
        "Write the active Gambit into a new Revision.",
        ALT,
        Character('A')
    ),
    command!(
        Discard,
        "gambit.discard",
        "Discard Gambit",
        "Remove the active Gambit without changing the model.",
        ALT,
        Character('D')
    ),
    command!(
        Follow,
        "sandtable.follow",
        "Follow agent",
        "Switch to the Sandtable your agent last revised.",
        NONE,
        Character('F')
    ),
    command!(
        Older,
        "revision.older",
        "Older Revision",
        "Step back to a read-only Revision.",
        ALT,
        PageUp
    ),
    command!(
        Newer,
        "revision.newer",
        "Newer Revision",
        "Step toward the latest Revision.",
        ALT,
        PageDown
    ),
    command!(
        Reset,
        "board.reset",
        "Reset view",
        "Restore the diagram’s original pan and scale.",
        ALT,
        Home
    ),
];

const GESTURES: [GuideGesture; 3] = [
    GuideGesture::new(
        "Select a node",
        "Click a node to read its Warrant and Marks.",
        &[],
    ),
    GuideGesture::new("Pan", "Drag the diagram to move it.", &[]),
    GuideGesture::new(
        "Zoom",
        "Scroll or pinch over the diagram to zoom about the pointer.",
        &[],
    ),
];

pub(super) const GUIDE: [GuideGroup; 1] = [GuideGroup::new("Plate diagram", &GESTURES)];

pub(super) fn canon() -> &'static CommandCanon<Command, ()> {
    static CANON: OnceLock<CommandCanon<Command, ()>> = OnceLock::new();
    CANON.get_or_init(|| CommandCanon::new(&COMMANDS))
}
