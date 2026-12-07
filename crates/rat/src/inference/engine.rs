use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use rat_engine::{
    check::{self, Graph},
    compile::{CACHE_EPOCH, Ensemble, Route, plan_route},
    readout::{Readout, Reweight},
    syntax,
};

use crate::{
    Fault, Result,
    cache::{Cache, Inputs, Origin, Seed},
    model,
};

use super::{Belief, BeliefProgress, Drivers, Inference, InferenceInput};
use super::{jobs::Jobs, readout_projection, targets};

#[derive(Default)]
pub struct Engine {
    jobs: Jobs<Posterior>,
}

impl Inference for Engine {
    fn ask(
        &self,
        input: InferenceInput<'_>,
        whatif: &[String],
        queries: &[String],
        budget: Duration,
    ) -> Result<BeliefProgress> {
        let start = Instant::now();
        let work = Work::new(&input, whatif)?;
        let defaults;
        let queries = if queries.is_empty() {
            defaults = targets::queries(&work.graph)?;
            &defaults
        } else {
            queries
        };
        if queries.len() > targets::MAX_QUANTITIES {
            return Err(targets::too_many());
        }
        let parsed = model::collect_errors(queries.iter().map(|text| {
            let query = syntax::parse_query(text).map_err(model::diagnostics)?;
            check::check_query(&work.graph, &query).map_err(model::diagnostics)?;
            Ok(query)
        }))?;
        let graph = Arc::clone(&work.graph);
        let route = work.route;
        let key = work.job_key()?;
        let job = self.jobs.start(key, move || work.run())?;
        let Some(posterior) = job.wait(Some(budget.saturating_sub(start.elapsed())))? else {
            return Ok(BeliefProgress::Pending { route });
        };
        let readout = posterior.view(&graph)?;
        let answers = model::collect_errors(queries.iter().zip(parsed).map(|(text, query)| {
            readout_projection::answer(
                &graph,
                text,
                &query,
                readout.query(&query).map_err(engine_error)?,
            )
        }))?;
        Ok(BeliefProgress::Ready {
            belief: Belief {
                route: posterior.ensemble().route,
                suspect: readout_projection::suspect(&posterior.ensemble().suspect),
                reweight: readout
                    .weights()
                    .map(|weights| readout_projection::tail(weights.tail())),
                answers,
            },
        })
    }

    fn drivers(&self, input: InferenceInput<'_>, target: &str) -> Result<Drivers> {
        let expr = syntax::parse_expression(target).map_err(model::diagnostics)?;
        let work = Work::new(&input, &[])?;
        check::check_read_expression(&work.graph, &expr).map_err(model::diagnostics)?;
        let graph = Arc::clone(&work.graph);
        let key = work.job_key()?;
        let job = self.jobs.start(key, move || work.run())?;
        let posterior = job
            .wait(None)?
            .ok_or_else(|| Fault::Inference("no completed driver Ensemble".into()))?;
        let readout = posterior.view(&graph)?;
        let drivers = readout.drivers(&expr).map_err(engine_error)?;
        readout_projection::drivers(
            &graph,
            target,
            readout
                .weights()
                .map(rat_engine::readout::ImportanceWeights::tail),
            drivers,
        )
    }
}

struct Work {
    graph: Arc<Graph>,
    reweight_base: Option<Graph>,
    cache: Cache,
    origin: Origin,
    inputs: Inputs,
    route: Route,
}

impl Work {
    fn new(input: &InferenceInput<'_>, whatif: &[String]) -> Result<Self> {
        let base = model::model(input.revision)?;
        let attachments = model::attachment_bytes(
            input.store,
            &input.revision.attachments,
            &model::Unpublished::new(),
        )?;
        let operations = input
            .gambit
            .into_iter()
            .flat_map(|gambit| &gambit.ops)
            .chain(whatif);
        let ops = model::parse_operations(operations)?;
        let edited = if ops.is_empty() {
            base.clone()
        } else {
            syntax::apply(&base, &ops).map_err(model::diagnostics)?
        };
        let graph = check::check(&edited, &attachments).map_err(model::diagnostics)?;
        let route = plan_route(&graph, false).map_err(engine_error)?;
        let reweight_base = if ops.is_empty() || route == Route::Forward {
            None
        } else {
            let base = check::check(&base, &attachments).map_err(model::diagnostics)?;
            Readout::can_reweight(&base, &graph).then_some(base)
        };
        let seed = Seed::sandtable(input.sandtable);
        Ok(Self {
            graph: Arc::new(graph),
            reweight_base,
            route,
            cache: input.cache.clone(),
            origin: Origin {
                sandtable: input.sandtable.clone(),
                revision: input.revision.number,
            },
            inputs: Inputs {
                epoch: CACHE_EPOCH,
                model: input.revision.model.clone(),
                attachments: input.revision.attachments.clone(),
                gambit: ops.iter().map(|op| op.value.to_string()).collect(),
                settings: input.settings.clone(),
                seed,
            },
        })
    }

    fn job_key(&self) -> Result<String> {
        Ok(format!(
            "{}/{}/{}",
            self.inputs.key()?.as_str(),
            self.origin.sandtable,
            self.origin.revision
        ))
    }

    fn run(self) -> Result<Posterior> {
        let Self {
            graph,
            reweight_base,
            cache,
            origin,
            inputs,
            ..
        } = self;
        if let Some(base_graph) = reweight_base {
            if let Some(ensemble) = cache.cached(&graph, origin.clone(), inputs.clone())? {
                return Ok(Posterior::Drawn(ensemble));
            }
            let base_inputs = Inputs {
                gambit: Vec::new(),
                ..inputs.clone()
            };
            let base = cache.infer(&base_graph, origin.clone(), base_inputs)?;
            if matches!(
                Readout::reweight(&base_graph, &base, &graph).map_err(engine_error)?,
                Reweight::Accepted(_)
            ) {
                return Ok(Posterior::Reweighted { base_graph, base });
            }
        }
        cache.infer(&graph, origin, inputs).map(Posterior::Drawn)
    }
}

enum Posterior {
    Drawn(Ensemble),
    Reweighted { base_graph: Graph, base: Ensemble },
}

impl Posterior {
    fn view<'a>(&'a self, candidate: &'a Graph) -> Result<Readout<'a>> {
        match self {
            Self::Drawn(ensemble) => Ok(Readout::new(candidate, ensemble)),
            Self::Reweighted { base_graph, base } => {
                match Readout::reweight(base_graph, base, candidate).map_err(engine_error)? {
                    Reweight::Accepted(view) => Ok(view),
                    Reweight::Rerun(_) => Err(Fault::Inference(
                        "cached reweighting could not be recovered".into(),
                    )),
                }
            }
        }
    }

    const fn ensemble(&self) -> &Ensemble {
        match self {
            Self::Drawn(ensemble) | Self::Reweighted { base: ensemble, .. } => ensemble,
        }
    }
}

fn engine_error(error: impl std::fmt::Display) -> Fault {
    Fault::Inference(error.to_string())
}
