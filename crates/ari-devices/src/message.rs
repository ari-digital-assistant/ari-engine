//! What members send each other over a session.

use std::net::SocketAddr;

use serde::{Deserialize, Serialize};

use crate::bytes::key;
use crate::device::Member;
use crate::handoff::Exchange;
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
}
