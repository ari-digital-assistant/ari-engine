//! A message to someone that a computer has its phone send: only the phone
//! can text, and it's where the messaging apps are.

use serde::{Deserialize, Serialize};

/// The message, as the skill that wrote it asked for it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Draft {
    pub text: String,
    /// A messaging service's id, such as "sms".
    pub service: Option<String>,
    /// The number or address the service knows them by.
    pub recipient_id: Option<String>,
    /// Their name, only for saying back.
    pub recipient_label: Option<String>,
    /// "send" or "compose".
    pub delivery: Option<String>,
}

/// What the phone did with it. `app` is an app on the phone, by name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DraftOutcome {
    /// It went, with nobody touching the phone.
    Sent,
    /// It's written in their chat, open on the phone: the user presses send.
    Ready {
        app: String,
    },
    /// It's open on the phone, for the user to pick who it's for, or the app
    /// too when there's none.
    Pick {
        app: Option<String>,
    },
    /// The phone isn't in use, so a notification there opens it.
    Waiting,
    NotInstalled {
        app: String,
    },
    Failed,
}

/// Why there's no saying what the phone did.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SendError {
    #[error("the phone isn't in touch, so it never got the message")]
    NotInTouch,
    #[error("the phone didn't say in time: the message may still go")]
    NoAnswer,
}
