//! Rat: a Bayesian sandtable.

pub mod cache;
pub mod configuration;
pub mod data;
pub mod inference;
pub mod layout;
pub mod mailbox;
pub mod model;
pub mod presentation;
pub mod state;

mod disk;
mod mcp;

pub use disk::{Fault, Result};
use eternalist_apps::{ApplicationPaths, ProductIdentity};
use rat_contract::{PRODUCT_IDENTIFIER, PRODUCT_NAME};

pub const PRODUCT: ProductIdentity = ProductIdentity::declare(PRODUCT_IDENTIFIER, PRODUCT_NAME);

/// Resolve Rat's platform paths without creating them.
///
/// # Errors
/// Returns a fault if the platform provides no application directories.
pub fn application_paths() -> Result<ApplicationPaths> {
    ApplicationPaths::claim(PRODUCT).map_err(Fault::Platform)
}

mod gui;

/// Run one Rat command.
///
/// # Errors
/// Returns a fault if the command fails or its arguments are unknown.
pub fn run() -> Result<()> {
    let arguments: Vec<_> = std::env::args_os().skip(1).collect();
    match arguments.as_slice() {
        [] => return gui::run(inference::Engine::default()),
        [argument] if argument == "--version" || argument == "-V" => {
            println!("rat {}", env!("CARGO_PKG_VERSION"));
        }
        [group, command] if group == "mcp" && command == "serve" => return mcp::serve(),
        _ => return Err(Fault::Input("usage: rat [--version | mcp serve]".into())),
    }
    Ok(())
}
