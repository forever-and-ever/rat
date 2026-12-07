use rmcp::model::{MetaObject, Tool, ToolAnnotations};
use schemars::{JsonSchema, schema_for};
use serde::{Deserialize, de::DeserializeOwned};
use serde_json::{Map, Value, json};

use crate::{
    Fault, Result,
    data::{AttachmentName, GambitName, MarkId, RevisionNo, Slug},
    inference::Inference,
};

use super::{Worker, porcelain::Projection};

#[derive(Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Render {
    #[default]
    Porcelain,
    Json,
}

impl Render {
    pub(super) fn parse(value: Value) -> Result<Self> {
        serde_json::from_value(value)
            .map_err(|_| Fault::Input("render must be porcelain or json".into()))
    }
}

macro_rules! commands {
    ($( $variant:ident : ($name:literal, $effect:ident, $args:ident, $description:expr) ),+ $(,)?) => {
        #[derive(Clone, Copy)]
        pub(super) enum Command { $( $variant ),+ }

        impl Command {
            pub(super) const ALL: &[Self] = &[ $( Self::$variant ),+ ];

            pub(super) const fn name(self) -> &'static str {
                match self { $( Self::$variant => $name, )+ }
            }

            pub(super) fn named(name: &str) -> Option<Self> {
                match name { $( $name => Some(Self::$variant), )+ _ => None }
            }

            pub(super) fn declaration(self) -> Tool {
                match self {
                    $( Self::$variant => declare::<$args>($name, Effect::$effect, $description), )+
                }
            }

            pub(super) fn dispatch<I: Inference>(self, worker: &Worker<I>, args: Value) -> Result<Projection> {
                match self {
                    $( Self::$variant => <$args>::execute(worker, decode(args)?), )+
                }
            }
        }
    };
}

commands! {
    List: ("sandtable.list", Read, List, "List Sandtables and head Revision numbers."),
    Create: ("sandtable.create", Write, Create, concat!(
        "Create a Sandtable from a whole checked model; return its outline and initial Target readout. ",
        "question: 30 words; gloss: 12; because: 30; source label: 12, at most 5 per node; ",
        "Omission: 15, at most 12 per model; Revision reason: 20. Each character cap is ten times the word cap; excess is refused."
    )),
    Read: ("model.read", Read, Read, "Read a Revision or its selected nodes. The default view is outline; source gives canonical text; nodes gives node statements and annotations."),
    History: ("model.history", Read, History, "List Revisions newest first: number, parent, author, time, and reason."),
    Diff: ("model.diff", Read, Diff, "Compare canonical text and attachment hashes between two Revisions of one Sandtable."),
    Patch: ("model.patch", Write, Patch, concat!(
        "Apply all operations or none. Revision reason: 20 words; question and because: 30 each; ",
        "gloss and source labels: 12 each; omission: 15. At most 5 sources per node and 12 omissions per model. ",
        "Each character cap is ten times the word cap; excess is refused."
    )),
    Ask: ("belief.ask", Compute, Ask, "Read posterior quantities; empty queries read the Targets. Reports the route and reasons an Ensemble is suspect. whatif holds Gambit operations."),
    Drivers: ("belief.drivers", Compute, Drivers, "Measure how much of a Target's variance each random node explains. Reports the route and reasons an Ensemble is suspect."),
    Gambits: ("gambit.read", Read, GambitRead, "Read the named Sandtable's saved Gambits and whether they can run on head."),
    Propose: ("gambit.propose", Write, Propose, "Propose a Gambit for the owner. Its description must be at most 15 words and 150 characters; excess is refused."),
    Sight: ("sight.read", Read, EmptySight, "Read the GUI's saved Sight without opening or modifying the GUI."),
    Flare: ("sight.flare", Write, Fire, "Pulse nodes on a Sandtable for ten minutes. The note must be at most 12 words and 120 characters; excess is refused."),
    Resolve: ("mark.resolve", Write, Resolve, "Reply to an extant Mark. The reply must be at most 40 words and 400 characters; excess is refused."),
    Health: ("system.health", Read, Health, "Read libmcp lifecycle and worker handshake status."),
    Telemetry: ("system.telemetry", Read, Telemetry, "Read libmcp counters for this worker's session."),
}

pub(super) trait Execute: Sized {
    fn execute<I: Inference>(worker: &Worker<I>, args: Self) -> Result<Projection>;
}

fn decode<T: DeserializeOwned>(value: Value) -> Result<T> {
    serde_json::from_value(value).map_err(|err| Fault::Input(err.to_string()))
}

#[derive(Clone, Copy)]
enum Effect {
    Read,
    Compute,
    Write,
}

fn declare<T: JsonSchema>(name: &'static str, effect: Effect, description: &'static str) -> Tool {
    let mut schema = schema_for!(T)
        .to_value()
        .as_object()
        .cloned()
        .unwrap_or_default();
    if let Value::Object(properties) = schema
        .entry("properties")
        .or_insert_with(|| Value::Object(Map::new()))
    {
        properties.insert(
            "render".into(),
            json!({
                "type": "string", "enum": ["porcelain", "json"], "default": "porcelain",
            }),
        );
    }
    let replay = match effect {
        Effect::Read | Effect::Compute => libmcp::EffectRecovery::ReplaySafe,
        Effect::Write => libmcp::EffectRecovery::AtMostOnce,
    };
    let mut meta = Map::new();
    meta.insert(
        "io.libmcp/effect".into(),
        json!({
            "recovery": { "kind": replay },
            "state": libmcp::SessionStateContract::Stateless,
        }),
    );
    Tool::new(name, description, schema)
        .with_annotations(
            ToolAnnotations::new()
                .read_only(matches!(effect, Effect::Read))
                .open_world(false),
        )
        .with_meta(MetaObject(meta))
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct List {
    #[serde(default)]
    pub offset: usize,
    pub limit: Option<usize>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct Create {
    pub name: Slug,
    pub source: String,
    pub reason: String,
}

#[derive(Clone, Copy, Default, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub(super) enum ReadView {
    #[default]
    Outline,
    Source,
    Nodes,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct Read {
    pub sandtable: Slug,
    pub revision: Option<RevisionNo>,
    #[serde(default)]
    pub view: ReadView,
    pub nodes: Option<Vec<String>>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct History {
    pub sandtable: Slug,
    #[serde(default)]
    pub offset: usize,
    pub limit: Option<usize>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct Diff {
    pub sandtable: Slug,
    pub a: RevisionNo,
    pub b: RevisionNo,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct Patch {
    pub sandtable: Slug,
    pub base: RevisionNo,
    pub reason: String,
    pub ops: Vec<PatchOp>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum PatchOp {
    Put {
        statement: String,
    },
    Drop {
        node: String,
    },
    Rename {
        from: String,
        to: String,
    },
    Plate {
        statement: String,
    },
    DropPlate {
        name: String,
    },
    Attach {
        name: AttachmentName,
        csv_path: String,
    },
    Omit {
        text: String,
    },
    Unomit {
        text: String,
    },
    Target {
        reference: String,
    },
    Untarget {
        reference: String,
    },
    Question {
        text: String,
    },
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct Ask {
    pub sandtable: Slug,
    pub gambit: Option<GambitName>,
    #[serde(default)]
    pub whatif: Vec<String>,
    #[serde(default)]
    pub queries: Vec<String>,
    pub budget_s: Option<f64>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct Drivers {
    pub sandtable: Slug,
    pub gambit: Option<GambitName>,
    pub target: String,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct GambitRead {
    pub sandtable: Slug,
    #[serde(default)]
    pub offset: usize,
    pub limit: Option<usize>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct Propose {
    pub sandtable: Slug,
    pub name: GambitName,
    pub description: String,
    pub ops: Vec<String>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct EmptySight {}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct Fire {
    pub sandtable: Slug,
    pub nodes: Vec<String>,
    pub note: String,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct Resolve {
    pub sandtable: Slug,
    pub mark: MarkId,
    pub reply: String,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct Health {}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct Telemetry {}
