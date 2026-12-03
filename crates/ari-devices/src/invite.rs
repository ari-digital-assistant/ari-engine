//! A pairing code: what the inviting device's QR code holds.

use std::fmt;
use std::net::SocketAddr;

use serde::{Deserialize, Serialize};

use crate::Error;
use crate::bytes::{self, key};

const PREFIX: &str = "ari-pair:1:";

/// Everything a joining device needs to reach the inviter and prove it
/// scanned the code: the inviter's public key, a one-time secret, the
/// inviter's name to show while pairing, and where on the local network it
/// listens.
#[derive(Clone, PartialEq, Eq)]
pub struct Invite {
    pub public: [u8; 32],
    pub secret: [u8; 32],
    pub name: String,
    pub addresses: Vec<SocketAddr>,
}

/// Short field names keep the QR code small.
#[derive(Serialize, Deserialize)]
struct Code {
    #[serde(rename = "k", with = "key")]
    public: [u8; 32],
    #[serde(rename = "s", with = "key")]
    secret: [u8; 32],
    #[serde(rename = "n")]
    name: String,
    #[serde(rename = "a")]
    addresses: Vec<SocketAddr>,
}

impl Invite {
    /// The text the QR code holds.
    pub fn encode(&self) -> String {
        let code = Code {
            public: self.public,
            secret: self.secret,
            name: self.name.clone(),
            addresses: self.addresses.clone(),
        };
        let json = serde_json::to_vec(&code).expect("a code serialises");
        format!("{PREFIX}{}", bytes::encode(&json))
    }

    /// The code in `text`, as a scanner read it.
    pub fn parse(text: &str) -> Result<Self, Error> {
        let json = text
            .trim()
            .strip_prefix(PREFIX)
            .and_then(bytes::decode)
            .ok_or(Error::NotAnInvite)?;
        let code: Code = serde_json::from_slice(&json).map_err(|_| Error::NotAnInvite)?;
        Ok(Self {
            public: code.public,
            secret: code.secret,
            name: code.name,
            addresses: code.addresses,
        })
    }
}

impl Invite {
    /// What the device showing this code broadcasts over Bluetooth while it
    /// does, so the device that scanned it can find it without a network:
    /// meaningless to anyone without the code.
    pub(crate) fn beacon(&self) -> [u8; 8] {
        let key = ring::hmac::Key::new(ring::hmac::HMAC_SHA256, &self.secret);
        let tag = ring::hmac::sign(&key, b"ari pairing beacon");
        tag.as_ref()[..8]
            .try_into()
            .expect("an HMAC is longer than eight bytes")
    }
}

/// Leaves the secret out, so a code that ends up in a log can't be used.
impl fmt::Debug for Invite {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Invite")
            .field("name", &self.name)
            .field("addresses", &self.addresses)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn invite() -> Invite {
        Invite {
            public: [7; 32],
            secret: [9; 32],
            name: "Keith's laptop".into(),
            addresses: vec!["192.168.1.20:47100".parse().unwrap()],
        }
    }

    #[test]
    fn a_code_reads_back_as_written() {
        let text = invite().encode();
        assert!(text.starts_with("ari-pair:1:"), "{text}");
        assert_eq!(Invite::parse(&text).unwrap(), invite());
    }

    #[test]
    fn text_that_isnt_a_code_is_refused() {
        for text in [
            "https://heyari.dev",
            "ari-pair:1:",
            "ari-pair:1:bm90IGpzb24",
            "ari-pair:2:e30",
        ] {
            assert!(
                matches!(Invite::parse(text), Err(Error::NotAnInvite)),
                "{text}"
            );
        }
    }

    #[test]
    fn a_logged_code_shows_no_secret() {
        let shown = format!("{:?}", invite());
        assert!(!shown.contains("secret"), "{shown}");
    }
}
