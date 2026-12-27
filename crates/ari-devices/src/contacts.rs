//! Asking a phone for the people in its address book by a name the user
//! said: a computer has no address book of its own. Nothing asks for the
//! whole list.

use serde::{Deserialize, Serialize};

/// Someone in the phone's address book.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Person {
    pub name: String,
    pub channels: Vec<Channel>,
}

/// One way to reach them: `service` is a messaging service's id, such as
/// "sms", and `id` the number or address it knows them by.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Channel {
    pub service: String,
    pub id: String,
}

/// Why a phone didn't say who it knows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ContactsError {
    #[error("the phone isn't in touch")]
    NotInTouch,
    #[error("the phone didn't answer in time")]
    NoAnswer,
    #[error("Ari may not read the phone's address book")]
    NotAllowed,
}
