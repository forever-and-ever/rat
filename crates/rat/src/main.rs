#![expect(
    unused_crate_dependencies,
    reason = "the binary delegates to the library in the same package"
)]

use std::process::ExitCode;

fn main() -> ExitCode {
    match rat::run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(fault) => {
            eprintln!("rat: {fault}");
            ExitCode::FAILURE
        }
    }
}
