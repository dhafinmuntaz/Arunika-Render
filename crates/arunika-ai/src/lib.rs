#![recursion_limit = "256"]

//! `arunika-ai`: Self-contained external AI provider bridge, OAuth PKCE / Windows Credential storage,
//! privacy guardrails, photometric telemetry, swatch builder, and bounded Render Director session loop.

pub mod auth;
pub mod privacy;
pub mod protocol;
pub mod providers;
pub mod session;
pub mod telemetry;
pub mod tools;
pub mod updater;
