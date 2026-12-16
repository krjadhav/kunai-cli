//! Kunai core engine: a small, provider-agnostic coding agent loop.
//!
//! A lean engine that speaks the OpenAI Chat
//! Completions API and Anthropic Messages API, local or remote, and drives a
//! workspace through a tool loop. The engine is UI-free; front-ends (CLI,
//! GPUI, Temporal worker) embed it.

pub mod agent;
pub mod policy;
pub mod provider;
pub mod session;
pub mod tools;
pub mod workspace;
