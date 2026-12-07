//! A probabilistic modelling language, its compiler and its inference routes.
//!
//! The language is specified in `docs/language.md` and the engine in
//! `docs/engine.md`, both in the Rat repository.

pub mod check;
pub mod metalog;
pub mod syntax;

#[cfg(test)]
mod canonical;
