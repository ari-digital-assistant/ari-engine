//! Pairing by a short code: eight digits one computer shows and another
//! types, for devices that can't scan a QR code. SPAKE2 turns the digits into
//! a strong key, so an eavesdropper learns nothing from the exchange and an
//! attacker gets one guess per code. That key and the showing device's public
//! key then stand in for a QR code, and pairing runs as it does for one.

use serde::{Deserialize, Serialize};
use spake2::{Ed25519Group, Identity, Password, Spake2};

use crate::bytes::{self, key};
use crate::{Error, Invite};

/// Binds the exchange to this use, so it can't be replayed into another.
const IDENTITY: &[u8] = b"ari-devices pair 1";

/// The first byte of a typed code's first frame.
pub(crate) const CODE_TAG: u8 = b'C';

const DIGITS: usize = 8;

/// The digits of a code as typed, whatever spaces or dashes came with them.
pub(crate) fn digits(typed: &str) -> Result<String, Error> {
    let digits: String = typed.chars().filter(|c| !matches!(c, ' ' | '-')).collect();
    if digits.len() == DIGITS && digits.bytes().all(|b| b.is_ascii_digit()) {
        Ok(digits)
    } else {
        Err(Error::NotACode)
    }
}

/// A new code, every one of the hundred million equally likely.
pub(crate) fn fresh() -> Result<String, Error> {
    // The largest multiple of 10^8 a u32 holds: a draw at or above it would
    // make the lower codes likelier than the rest.
    const LIMIT: u32 = 4_200_000_000;
    loop {
        let n = getrandom::u32().map_err(|error| Error::Random(error.to_string()))?;
        if n < LIMIT {
            return Ok(format!("{:08}", n % 100_000_000));
        }
    }
}

/// What the showing device answers a typed code with.
#[derive(Serialize, Deserialize)]
struct Reply {
    #[serde(rename = "m")]
    spake: String,
    #[serde(rename = "k", with = "key")]
    public: [u8; 32],
    #[serde(rename = "n")]
    name: String,
}

/// A device that typed a code, waiting for the answer.
pub struct Typing {
    spake: Spake2<Ed25519Group>,
}

pub(crate) fn start(typed: &str) -> Result<(Typing, Vec<u8>), Error> {
    let (spake, message) = exchange(&digits(typed)?);
    let mut first = vec![CODE_TAG];
    first.extend(message);
    Ok((Typing { spake }, first))
}

impl Typing {
    /// The pairing code the answer amounts to.
    pub(crate) fn finish(self, reply: &[u8]) -> Result<Invite, Error> {
        let reply: Reply = serde_json::from_slice(reply).map_err(handshake)?;
        let theirs = bytes::decode(&reply.spake)
            .ok_or_else(|| Error::Handshake("not a SPAKE2 message".into()))?;
        Ok(Invite {
            public: reply.public,
            secret: finish(self.spake, &theirs)?,
            name: reply.name,
            addresses: Vec::new(),
        })
    }
}

/// The showing device's side: its answer to a typed code's first frame, and
/// the secret the pairing that follows has to open with. A wrong code isn't
/// noticed here: it gives each side a different secret, so the pairing fails.
pub(crate) fn answer(
    code: &str,
    first: &[u8],
    public: [u8; 32],
    name: &str,
) -> Result<(Vec<u8>, [u8; 32]), Error> {
    let (spake, message) = exchange(code);
    let secret = finish(spake, first)?;
    let reply = Reply {
        spake: bytes::encode(&message),
        public,
        name: name.into(),
    };
    Ok((
        serde_json::to_vec(&reply).expect("a reply serialises"),
        secret,
    ))
}

fn exchange(code: &str) -> (Spake2<Ed25519Group>, Vec<u8>) {
    Spake2::<Ed25519Group>::start_symmetric(&Password::new(code), &Identity::new(IDENTITY))
}

fn finish(spake: Spake2<Ed25519Group>, theirs: &[u8]) -> Result<[u8; 32], Error> {
    let key = spake.finish(theirs).map_err(handshake)?;
    key.try_into()
        .map_err(|key: Vec<u8>| Error::Handshake(format!("a {}-byte key", key.len())))
}

fn handshake(error: impl std::fmt::Display) -> Error {
    Error::Handshake(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_code_is_its_eight_digits_however_it_was_typed() {
        for typed in ["47392018", "4739 2018", "4739-2018", " 4739 2018 "] {
            assert_eq!(digits(typed).unwrap(), "47392018", "{typed}");
        }
        for typed in ["4739201", "473920181", "4739 201x", "", "４７３９２０１８"] {
            assert!(matches!(digits(typed), Err(Error::NotACode)), "{typed}");
        }
    }

    #[test]
    fn a_fresh_code_is_eight_digits() {
        for _ in 0..100 {
            assert!(digits(&fresh().unwrap()).is_ok());
        }
    }

    #[test]
    fn the_same_code_gives_both_sides_the_same_secret_and_a_wrong_one_doesn_t() {
        let (typing, first) = start("4739 2018").unwrap();
        let (reply, shower) = answer("47392018", &first[1..], [5; 32], "Desktop").unwrap();
        let invite = typing.finish(&reply).unwrap();
        assert_eq!(invite.secret, shower);
        assert_eq!(invite.public, [5; 32]);
        assert_eq!(invite.name, "Desktop");

        let (typing, first) = start("47392019").unwrap();
        let (reply, shower) = answer("47392018", &first[1..], [5; 32], "Desktop").unwrap();
        assert_ne!(typing.finish(&reply).unwrap().secret, shower);
    }
}
