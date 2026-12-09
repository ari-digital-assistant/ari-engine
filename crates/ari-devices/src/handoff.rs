//! Handing the conversation to another member: "continue this on my phone".
//! See `docs/superpowers/specs/2026-12-09-handoff-design.md`.

use serde::{Deserialize, Serialize};

/// One exchange of a conversation handed off: what the user said, and Ari's
/// answer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Exchange {
    pub user: String,
    pub answer: String,
    /// The answer as the assistant wrote it, when it had formatting.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub markdown: Option<String>,
}

/// Why a handoff didn't reach the member.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum HandoffError {
    #[error("the member isn't in touch")]
    NotInTouch,
    #[error("the member didn't say it had it in time")]
    NoAnswer,
    #[error("even the latest exchange is too large for one message")]
    TooLarge,
}
