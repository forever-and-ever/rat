//! The boundary between MCP requests and the inference engine.

mod engine;
mod jobs;
mod readout_projection;
mod targets;

pub use engine::Engine;

use std::time::Duration;

use serde::Serialize;

use crate::{
    Result,
    cache::{Cache, Route},
    configuration::InferenceSettings,
    data::{Revision, Sandtable, Slug},
    state::Gambit,
};

pub struct InferenceInput<'a> {
    pub sandtable: &'a Slug,
    pub store: &'a Sandtable,
    pub revision: &'a Revision,
    pub gambit: Option<&'a Gambit>,
    pub settings: &'a InferenceSettings,
    pub cache: &'a Cache,
}

#[derive(Clone, Debug, Serialize)]
pub struct Belief {
    #[serde(with = "crate::cache::RouteWire")]
    pub route: Route,
    pub suspect: Vec<String>,
    pub reweight: Option<Tail>,
    pub answers: Vec<Answer>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Answer {
    pub query: String,
    pub draws: usize,
    pub unit: Option<String>,
    #[serde(flatten)]
    pub value: AnswerValue,
}

#[derive(Clone, Debug, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AnswerValue {
    Summary {
        mean: f64,
        sd: f64,
        p5: f64,
        p25: f64,
        p50: f64,
        p75: f64,
        p95: f64,
    },
    Scalar {
        statistic: &'static str,
        value: f64,
    },
    Quantiles {
        quantiles: Vec<Quantile>,
    },
    NoEstimate {
        reason: &'static str,
    },
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Quantile {
    pub probability: f64,
    pub value: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Drivers {
    pub target: String,
    #[serde(with = "crate::cache::RouteWire")]
    pub route: Route,
    pub suspect: Vec<String>,
    pub reweight: Option<Tail>,
    pub drivers: Vec<Driver>,
    pub prior_sensitivity: Option<Sensitivity>,
    pub likelihood_sensitivity: Option<Sensitivity>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Driver {
    pub node: String,
    pub share: Option<f64>,
    pub unavailable: Option<&'static str>,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Sensitivity {
    pub derivative: f64,
    pub sensitive: bool,
    pub lower_tail: Tail,
    pub upper_tail: Tail,
}

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Tail {
    Uniform,
    Estimated { pareto_k: f64 },
    Unavailable,
}

#[derive(Clone, Debug, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum BeliefProgress {
    Ready {
        belief: Belief,
    },
    Pending {
        #[serde(with = "crate::cache::RouteWire")]
        route: Route,
    },
}

pub trait Inference: Send + Sync + 'static {
    /// Read the requested quantities, or the Targets when there are no queries.
    ///
    /// # Errors
    /// Returns a fault when the request is invalid or the engine fails.
    fn ask(
        &self,
        input: InferenceInput<'_>,
        whatif: &[String],
        queries: &[String],
        budget: Duration,
    ) -> Result<BeliefProgress>;

    /// Measure how much of the Target's variance each random node explains.
    ///
    /// # Errors
    /// Returns a fault when the Target is invalid or the engine fails.
    fn drivers(&self, input: InferenceInput<'_>, target: &str) -> Result<Drivers>;
}
