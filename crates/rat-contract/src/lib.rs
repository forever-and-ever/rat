//! Tester-independent names crossing Rat's native UI boundary.

/// Reverse-DNS product identifier; the sole source of Rat's platform identity.
pub const PRODUCT_IDENTIFIER: &str = "moe.eternalist.rat";
/// Product display name.
pub const PRODUCT_NAME: &str = "Rat";
/// The MCP server's name in its initialization; `.mcp-depot.toml` repeats it.
pub const MCP_SERVER: &str = "rat";
/// Native UI contract revision.
pub const UI_FINGERPRINT: &str = "rat.ui/1";

pub const MARK_NOTE: &str = "rat.mark.note";
pub const MARK: &str = "rat.mark.create";
pub const GAMBITS: &str = "rat.inspector.gambits";
pub const ADOPT: &str = "rat.gambit.adopt";

pub fn node(name: &str) -> String {
    format!("rat.board.node/{name}")
}

pub fn parameter(name: &str) -> String {
    format!("rat.node.parameter/{name}")
}

#[cfg(feature = "observe")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Observation {
    pub ready: bool,
    pub open: Option<String>,
    pub revision: Option<u32>,
    pub selected: Option<String>,
    pub active: Option<String>,
    pub gambits: usize,
    pub marks: usize,
    pub fault: Option<String>,
}
