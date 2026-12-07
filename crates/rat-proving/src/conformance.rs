use std::{
    collections::BTreeMap,
    fs,
    hint::black_box,
    path::{Path, PathBuf},
    process::Command,
    time::Instant,
};

use rat_engine::{
    check::{Graph, NodeId},
    compile::{self, Ensemble, Route, Settings},
    infer::LogDensity,
    readout::{diagnose, mcse_quantile},
    syntax,
};
use serde::Deserialize;

use super::{Result, graph, real};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/posteriors");
const MANIFEST: &str = include_str!("../posteriors/manifest.json");
const PROBABILITIES: [f64; 3] = [0.05, 0.5, 0.95];
const GRADIENT_EVALUATIONS: usize = 4096;

#[derive(Deserialize)]
struct Manifest {
    revision: String,
    cases: Vec<Case>,
    gaps: BTreeMap<String, String>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    reference: String,
    data: Vec<String>,
    mapping: BTreeMap<String, String>,
}

type Draws = BTreeMap<String, Vec<f64>>;

pub(super) fn run(repository: &Path, case_name: Option<&str>, timing: bool) -> Result<bool> {
    let manifest: Manifest = serde_json::from_str(MANIFEST)?;
    println!("reference\t{}", manifest.revision);
    if case_name != Some("hamden")
        && !repository
            .join("posterior_database/reference_posteriors/draws/draws")
            .is_dir()
    {
        return Err("POSTERIORDB must be the unpacked pinned repository".into());
    }
    let mut matched = 0;
    let mut passed = true;
    for case in &manifest.cases {
        if case_name.is_none_or(|name| name == case.name) {
            matched += 1;
            match compare(repository, case, timing) {
                Ok(verdict) => passed &= verdict,
                Err(error) => {
                    println!("case\t{}\tERROR\t{}", case.name, flat(&error.to_string()));
                    passed = false;
                }
            }
        }
    }
    for (case, cause) in &manifest.gaps {
        if case_name.is_none_or(|name| name == case) {
            matched += 1;
            println!("case\t{case}\tGAP\t{cause}");
        }
    }
    if timing && case_name.is_none_or(|name| name == "hamden") {
        matched += 1;
        time_hamden()?;
    }
    if matched == 0 {
        return Err("unknown posterior fixture".into());
    }
    Ok(passed)
}

fn flat(detail: &str) -> String {
    detail.replace(['\n', '\r', '\t'], " ")
}

fn fixture(case: &Case) -> Result<Graph> {
    let directory = Path::new(FIXTURES);
    let source = fs::read_to_string(directory.join(format!("{}.rat", case.name)))?;
    let attachments = case
        .data
        .iter()
        .map(|name| Ok((name.clone(), fs::read(directory.join(name))?)))
        .collect::<Result<_>>()?;
    graph(&source, &attachments)
}

fn reference_path(repository: &Path, case: &Case) -> PathBuf {
    repository.join(format!(
        "posterior_database/reference_posteriors/draws/draws/{}.json.zip",
        case.reference
    ))
}

fn compare(repository: &Path, case: &Case, timing: bool) -> Result<bool> {
    let graph = fixture(case)?;
    let archive = Command::new("unzip")
        .arg("-p")
        .arg(reference_path(repository, case))
        .arg(format!("{}.json", case.reference))
        .output()?;
    if !archive.status.success() {
        return Err(format!("unzip: {}", String::from_utf8_lossy(&archive.stderr)).into());
    }
    let reference: Vec<Draws> = serde_json::from_slice(&archive.stdout)?;
    let first = reference.first().ok_or("reference has no chains")?;
    if first.is_empty() {
        return Err("reference has no columns".into());
    }
    let settings = Settings {
        seed: 0x652b_5731_3c31_a119,
        chains: 4,
        tune: 1500,
        draws: 2500,
        ..Settings::default()
    };
    let before = timing.then(Instant::now);
    let ensemble = compile::infer(&graph, settings)?;
    let seconds = before.map(|start| start.elapsed().as_secs_f64());
    let mut crossings = 0;
    let mut worst = 0.0_f64;
    let mut min_ess = f64::INFINITY;
    for parameter in first.keys() {
        let target = case
            .mapping
            .get(parameter)
            .map_or_else(|| parameter.to_ascii_lowercase(), Clone::clone);
        let draws = column(&graph, &ensemble, &target)?;
        let rat_ends = if ensemble.chain_ends.is_empty() {
            vec![draws.len()]
        } else {
            ensemble.chain_ends.clone()
        };
        let mut ends = Vec::with_capacity(reference.len());
        let mut all = Vec::with_capacity(reference.len() * 1000);
        for draw in &reference {
            if draw.len() != first.len() {
                return Err("reference chains have different schemas".into());
            }
            all.extend_from_slice(
                draw.get(parameter)
                    .ok_or("reference chain lacks a column")?,
            );
            ends.push(all.len());
        }
        let rat = summarize(draws, &rat_ends)?;
        let stan = summarize(&all, &ends)?;
        min_ess = min_ess.min(rat.ess);
        for (name, (rat, stan)) in ["mean", "sd", "p05", "p50", "p95"]
            .into_iter()
            .zip(rat.cells.into_iter().zip(stan.cells))
        {
            let diff = (rat.value - stan.value).abs();
            let error = rat.error.hypot(stan.error);
            let score = if diff == 0.0 { 0.0 } else { diff / error };
            worst = worst.max(score);
            if score > 4.0 || !score.is_finite() {
                crossings += 1;
                println!(
                    "outlier\t{}\t{parameter}\t{name}\t{:.9}\t{:.9}\t{error:.9}\t{score:.3}",
                    case.name, rat.value, stan.value
                );
            }
        }
    }
    let verdict = if crossings == 0 { "PASS" } else { "FAIL" };
    println!(
        "case\t{}\t{verdict}\t{}\t{crossings}\t{worst:.3}\t{:?}\t{:?}",
        case.name,
        first.len(),
        ensemble.route,
        ensemble.suspect
    );
    if !ensemble.chain_tuning.is_empty() {
        println!("tuning\t{}\t{:?}", case.name, ensemble.chain_tuning);
    }
    if let Some(seconds) = seconds {
        let throughput = gradient_rate(&graph)?;
        println!(
            "time\t{}\t{seconds:.6}\t{min_ess:.1}\t{:.8}\t{throughput:.2}",
            case.name,
            seconds / min_ess
        );
    }
    Ok(crossings == 0)
}

pub(super) fn column<'a>(
    graph: &Graph,
    ensemble: &'a Ensemble,
    expression: &str,
) -> Result<&'a [f64]> {
    let ast =
        syntax::parse_reference(expression).map_err(|diagnostics| format!("{diagnostics:?}"))?;
    let (id, node) = graph
        .nodes
        .iter()
        .enumerate()
        .find(|(_, node)| node.name == ast.name.value)
        .ok_or_else(|| format!("unknown reference column {expression}"))?;
    if ast.indices.len() != node.plates.len() {
        return Err(format!("reference must index every plate: {expression}").into());
    }
    let mut element = 0;
    for (index, &plate) in ast.indices.iter().zip(&node.plates) {
        let plate = &graph.plates[plate.0];
        let syntax::Index::At(index) = index.value else {
            return Err("nonliteral reference column index".into());
        };
        let offset = plate
            .offset(index)
            .ok_or("reference index outside its plate")?;
        element = element * plate.extent + offset;
    }
    element_column(ensemble, NodeId(id), element)
}

fn element_column(ensemble: &Ensemble, id: NodeId, element: usize) -> Result<&[f64]> {
    let begin = ensemble.draws * element;
    let end = begin + ensemble.draws;
    ensemble
        .columns
        .get(id.0)
        .and_then(|values| values.get(begin..end))
        .ok_or_else(|| "missing Ensemble element".into())
}

#[derive(Clone, Copy)]
struct Cell {
    value: f64,
    error: f64,
}

struct Summary {
    cells: [Cell; 5],
    ess: f64,
}

fn summarize(values: &[f64], ends: &[usize]) -> Result<Summary> {
    let diagnostics = diagnose(values, ends)?;
    let mean = values.iter().sum::<f64>() / real(values.len());
    let squared: Vec<_> = values.iter().map(|x| (x - mean).powi(2)).collect();
    let sd = (squared.iter().sum::<f64>() / real(squared.len() - 1)).sqrt();
    let sd_mcse = if sd > 0.0 {
        diagnose(&squared, ends)?.mean_mcse / (2.0 * sd)
    } else {
        0.0
    };
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let mut cells = [Cell {
        value: mean,
        error: diagnostics.mean_mcse,
    }; 5];
    cells[1] = Cell {
        value: sd,
        error: sd_mcse,
    };
    for (cell, p) in cells[2..].iter_mut().zip(PROBABILITIES) {
        *cell = Cell {
            value: quantile(&sorted, p),
            error: mcse_quantile(values, ends, p)?,
        };
    }
    Ok(Summary {
        cells,
        ess: diagnostics.bulk_ess,
    })
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the quantile index is bounded by the slice"
)]
fn quantile(sorted: &[f64], p: f64) -> f64 {
    let index = real(sorted.len() - 1) * p;
    let floor = index as usize;
    let next = (floor + 1).min(sorted.len() - 1);
    (sorted[next] - sorted[floor]).mul_add(index.fract(), sorted[floor])
}

fn gradient_rate(graph: &Graph) -> Result<f64> {
    let Some(plan) = compile::gradient_program(graph)? else {
        return Ok(f64::NAN);
    };
    let mut target = plan.evaluator();
    if target.dimension() == 0 {
        return Ok(f64::NAN);
    }
    let mut point = vec![0.0; target.dimension()];
    let mut gradient = vec![0.0; target.dimension()];
    if !target.evaluate(&point, Some(&mut gradient)).is_finite() {
        for (i, x) in point.iter_mut().enumerate() {
            *x = (real(i % 17) - 8.0) / 11.0;
        }
        if !target.evaluate(&point, Some(&mut gradient)).is_finite() {
            return Err("gradient timing found no finite witness".into());
        }
    }
    let start = Instant::now();
    for _ in 0..GRADIENT_EVALUATIONS {
        black_box(target.evaluate(black_box(&point), Some(black_box(&mut gradient))));
    }
    Ok(real(GRADIENT_EVALUATIONS) / start.elapsed().as_secs_f64())
}

fn time_hamden() -> Result<()> {
    let graph = graph(
        include_str!("../../rat-engine/fixtures/hamden.rat"),
        &BTreeMap::new(),
    )?;
    let mut seconds = Vec::with_capacity(11);
    for seed in 0..11 {
        let start = Instant::now();
        let ensemble = compile::infer(
            &graph,
            Settings {
                seed,
                ..Settings::default()
            },
        )?;
        if ensemble.draws != 16_384 || ensemble.route != Route::Forward {
            return Err("Hamden no longer matches the forward timing case".into());
        }
        seconds.push(start.elapsed().as_secs_f64());
        black_box(ensemble);
    }
    seconds.sort_unstable_by(f64::total_cmp);
    println!(
        "forward\thamden\t16384\t{:.6}\t{:.6}\t{:.6}\t11",
        seconds[5], seconds[0], seconds[10]
    );
    Ok(())
}

#[cfg(test)]
#[test]
fn the_pinned_fixtures_check() -> Result<()> {
    let manifest: Manifest = serde_json::from_str(MANIFEST)?;
    for case in manifest.cases {
        fixture(&case).map_err(|error| format!("{}: {error}", case.name))?;
    }
    Ok(())
}
