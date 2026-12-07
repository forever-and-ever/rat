//! The boundary between MCP requests and the inference engine.

use std::time::Duration;

use serde::Serialize;

use crate::{
    Fault, Result,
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
    pub answers: Vec<Answer>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Answer {
    pub query: String,
    pub draws: u64,
    pub statistics: Vec<Statistic>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Statistic {
    pub statistic: String,
    pub value: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Drivers {
    #[serde(with = "crate::cache::RouteWire")]
    pub route: Route,
    pub suspect: Vec<String>,
    pub drivers: Vec<Driver>,
    pub prior_sensitivity: Option<f64>,
    pub likelihood_sensitivity: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Driver {
    pub node: String,
    pub share: f64,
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

pub(crate) struct Unavailable;

impl Inference for Unavailable {
    fn ask(
        &self,
        _: InferenceInput<'_>,
        _: &[String],
        _: &[String],
        _: Duration,
    ) -> Result<BeliefProgress> {
        Err(Fault::InferenceUnavailable)
    }

    fn drivers(&self, _: InferenceInput<'_>, _: &str) -> Result<Drivers> {
        Err(Fault::InferenceUnavailable)
    }
}
