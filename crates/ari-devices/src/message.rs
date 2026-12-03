//! What members send each other over a session.

use serde::{Deserialize, Serialize};

use crate::bytes::key;
use crate::device::Member;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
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
}
