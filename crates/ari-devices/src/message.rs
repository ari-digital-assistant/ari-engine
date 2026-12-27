//! What members send each other over a session.

use std::net::SocketAddr;

use serde::{Deserialize, Serialize};

use crate::bytes::key;
use crate::contacts::Person;
use crate::device::Member;
use crate::handoff::Exchange;
use crate::sending::{Draft, DraftOutcome};
use crate::standby::Item;
use crate::vote::Claim;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "body", rename_all = "kebab-case")]
pub enum Message {
    /// The latest record of a member: one just paired, renamed or removed.
    /// The newer record wins, so the members agree whatever order the
    /// records reach them in.
    Member(Member),
    /// The group's new beacon key, after a removal.
    BeaconKey {
        #[serde(with = "key")]
        key: [u8; 32],
        at: i64,
    },
    /// Where the sender listens on the network now, told over a Bluetooth
    /// session: the other member moves the session to the network if it can
    /// reach one of them, as an idle Bluetooth connection costs more battery.
    Addresses(Vec<SocketAddr>),
    /// A claim to the wake the sender just heard, for the wake vote.
    Wake(Claim),
    /// Whether the sender's voice session is in a conversation with the
    /// user, which wins it every wake vote while it lasts.
    Conversation {
        active: bool,
    },
    /// The conversation, oldest exchange first, handed to the receiver,
    /// which answers [`Message::HandedOff`] with the same `id` once it has
    /// shown it.
    Handoff {
        id: u64,
        exchanges: Vec<Exchange>,
    },
    HandedOff {
        id: u64,
    },
    /// A computer's alarms and timers on standby on the receiving phone,
    /// replacing the last list. The phone answers [`Message::StandingBy`].
    Standby {
        items: Vec<Item>,
    },
    /// The ids a phone now holds on standby from the receiving computer.
    StandingBy {
        ids: Vec<String>,
    },
    /// A phone asking, shortly before these items are due, whether the
    /// receiving computer is still there to ring them: it answers
    /// [`Message::Standby`].
    Check {
        ids: Vec<String>,
    },
    /// A computer asking the receiving phone to ring this item now. The
    /// phone answers [`Message::Taken`].
    Ring {
        id: String,
    },
    /// The items a phone has taken over from the receiving computer.
    Taken {
        ids: Vec<String>,
    },
    /// A computer about to sleep: the receiving phone takes over what it
    /// holds from it, and answers [`Message::Taken`].
    Away,
    /// A timer that moved, cancelled on the sender's side.
    Cancel {
        id: String,
    },
    /// A computer asking the receiving phone who in its address book goes by
    /// `name`. The phone answers [`Message::People`] with the same `id`.
    FindPeople {
        id: u64,
        name: String,
    },
    /// The people a phone found, or None when Ari may not read its address
    /// book.
    People {
        id: u64,
        people: Option<Vec<Person>>,
    },
    /// A computer asking the receiving phone to send `draft`. The phone
    /// answers [`Message::DraftOutcome`] with the same `id`.
    SendDraft {
        id: u64,
        draft: Draft,
    },
    DraftOutcome {
        id: u64,
        outcome: DraftOutcome,
    },
    /// A message from a later Ari that this one doesn't know: passed over,
    /// rather than ending the session. Never sent.
    #[serde(skip)]
    Unknown,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wake_claim_goes_and_comes_back() {
        let wake = Message::Wake(Claim {
            in_use: true,
            clarity: 17.5,
        });
        let json = serde_json::to_string(&wake).unwrap();
        assert_eq!(
            json,
            r#"{"type":"wake","body":{"in_use":true,"clarity":17.5}}"#
        );
        assert_eq!(serde_json::from_str::<Message>(&json).unwrap(), wake);
    }

    #[test]
    fn a_computer_going_away_says_only_that() {
        let json = serde_json::to_string(&Message::Away).unwrap();
        assert_eq!(json, r#"{"type":"away"}"#);
        assert_eq!(
            serde_json::from_str::<Message>(&json).unwrap(),
            Message::Away
        );
    }
}
