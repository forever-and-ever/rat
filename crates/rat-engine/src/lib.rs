//! A probabilistic modelling language, its compiler and its inference routes.
//!
//! The language is specified in `docs/language.md` and the engine in
//! `docs/engine.md`, both in the Rat repository.

#[cfg(test)]
mod canonical;
pub mod check;
pub mod compile;
pub mod infer;
pub mod metalog;
pub mod numeric;
pub mod program;
pub mod readout;
pub mod syntax;
