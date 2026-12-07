//! Rat: a Bayesian sandtable.

pub mod layout;

/// Run Rat as its arguments ask.
pub fn run() {
    match std::env::args_os().nth(1) {
        Some(argument) if argument == "--version" || argument == "-V" => {
            println!("rat {}", env!("CARGO_PKG_VERSION"));
        }
        _ => println!("usage: rat [--version]"),
    }
}
