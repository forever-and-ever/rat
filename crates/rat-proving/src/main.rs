mod conformance;
mod sbc;

use std::{env, error::Error, path::Path, process::ExitCode};

use rat_engine::{check, syntax};

type Failure = Box<dyn Error + Send + Sync>;
type Result<T> = std::result::Result<T, Failure>;

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<bool> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [mode, repository, opts @ ..] if (mode == "conformance" || mode == "timing") && opts.len() <= 1 => {
            let timing = mode == "timing";
            if timing && (env::var_os("SLURM_JOB_ID").is_none() || env::var_os("SLURM_STEP_ID").is_none()) {
                return Err("timing requires a native Slurm job step".into());
            }
            conformance::run(Path::new(repository), opts.first().map(String::as_str), timing)
        }
        [mode, opts @ ..] if mode == "sbc" && opts.len() <= 3 => {
            let name = opts.first().map(String::as_str).filter(|&value| value != "all");
            let trials = opts.get(1).map_or(Ok(128), |arg| arg.parse())?;
            let seed = opts.get(2).map(|arg| arg.parse()).transpose()?;
            sbc::run(name, trials, seed)
        }
        _ => Err("usage: rat-proving conformance|timing POSTERIORDB [CASE]\n       rat-proving sbc [CASE|all] [REPLICATES] [SEED]".into()),
    }
}

fn graph(source: &str, attachments: &check::Attachments) -> Result<check::Graph> {
    let tree = syntax::parse(source).map_err(|diagnostics| format!("{diagnostics:#?}"))?;
    Ok(check::check(&tree, attachments).map_err(|diagnostics| format!("{diagnostics:#?}"))?)
}

#[expect(
    clippy::cast_precision_loss,
    reason = "resident samples and dimensions fit the exact f64 integer range"
)]
fn real(n: usize) -> f64 {
    n as f64
}
