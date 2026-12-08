//! The Noise handshakes, and the sessions they open.
//!
//! Pairing is `IKpsk1`: the scanning device knows the public key of the one
//! showing the code, and the code's one-time secret is mixed in before the
//! first message's payload, so the device showing it knows the other scanned
//! it before either joins the other's group. Members open sessions with `IK`: the
//! answering device learns who's calling from the first message, and checks
//! them against the group before it answers.

use serde::{Deserialize, Serialize};

use crate::device::{DeviceId, Group, Kind};
use crate::message::Message;
use crate::shortcode::CODE_TAG;
use crate::{Error, Invite};

const PAIR: &str = "Noise_IKpsk1_25519_ChaChaPoly_SHA256";
const MEMBER: &str = "Noise_IK_25519_ChaChaPoly_SHA256";
/// Ties every handshake to this protocol, so a frame from anything else
/// using Noise can't be mistaken for one of ours.
const PROLOGUE: &[u8] = b"ari-devices 1";

/// The first byte of the first frame on a link: which handshake follows.
const PAIR_TAG: u8 = b'P';
const MEMBER_TAG: u8 = b'M';

/// Noise's own limit on a message, and what its authentication tag takes.
const MAX_FRAME: usize = 65_535;
const TAG: usize = 16;

/// What the scanning device says first.
#[derive(Serialize, Deserialize)]
pub(crate) struct Hello {
    pub name: String,
    pub kind: Kind,
    /// The scanner's group, when it's already in one with other devices: it
    /// brings the device showing the code in, rather than joining it.
    pub group: Option<Group>,
}

/// What the device showing the code answers.
#[derive(Serialize, Deserialize)]
pub(crate) enum Reply {
    /// The group both devices now belong to.
    Welcome { group: Group },
    /// Both are already in groups with other devices, which don't merge.
    Refused,
}

/// The handshake a link's first frame opens.
pub(crate) enum Opening<'a> {
    Pair(&'a [u8]),
    Code(&'a [u8]),
    Member(&'a [u8]),
}

pub(crate) fn opening(first: &[u8]) -> Result<Opening<'_>, Error> {
    match first.split_first() {
        Some((&PAIR_TAG, rest)) => Ok(Opening::Pair(rest)),
        Some((&MEMBER_TAG, rest)) => Ok(Opening::Member(rest)),
        Some((&CODE_TAG, rest)) => Ok(Opening::Code(rest)),
        _ => Err(Error::Handshake("not a handshake this device knows".into())),
    }
}

/// A new key pair: private, then public.
pub(crate) fn keypair() -> Result<([u8; 32], [u8; 32]), Error> {
    let keys = builder(MEMBER).generate_keypair().map_err(noise)?;
    Ok((key(&keys.private)?, key(&keys.public)?))
}

/// A device part way through pairing by a code it scanned: it has sent its
/// first frame and waits for the answer.
pub struct Scanning {
    handshake: snow::HandshakeState,
    /// The public key of the device showing the code.
    pub(crate) shower: [u8; 32],
}

pub(crate) fn scan(
    private: &[u8; 32],
    hello: &Hello,
    invite: &Invite,
) -> Result<(Scanning, Vec<u8>), Error> {
    let mut handshake = builder(PAIR)
        .local_private_key(private)
        .and_then(|b| b.remote_public_key(&invite.public))
        .and_then(|b| b.psk(1, &invite.secret))
        .and_then(|b| b.prologue(PROLOGUE))
        .and_then(|b| b.build_initiator())
        .map_err(noise)?;
    let hello = serde_json::to_vec(hello).expect("a hello serialises");
    let first = write(&mut handshake, Some(PAIR_TAG), &hello)?;
    Ok((
        Scanning {
            handshake,
            shower: invite.public,
        },
        first,
    ))
}

impl Scanning {
    pub(crate) fn finish(mut self, reply: &[u8]) -> Result<Reply, Error> {
        let reply = read(&mut self.handshake, reply)?;
        serde_json::from_slice(&reply).map_err(|error| Error::Handshake(error.to_string()))
    }
}

/// The side showing the code, on a pairing's first frame: what the scanner
/// said, its public key, and the handshake to answer it on. Fails unless the
/// scanner had the code's secret.
pub(crate) fn answer_pairing(
    private: &[u8; 32],
    secret: &[u8; 32],
    first: &[u8],
) -> Result<(Hello, [u8; 32], snow::HandshakeState), Error> {
    let mut handshake = builder(PAIR)
        .local_private_key(private)
        .and_then(|b| b.psk(1, secret))
        .and_then(|b| b.prologue(PROLOGUE))
        .and_then(|b| b.build_responder())
        .map_err(noise)?;
    let hello = read(&mut handshake, first)?;
    let hello: Hello =
        serde_json::from_slice(&hello).map_err(|error| Error::Handshake(error.to_string()))?;
    let scanner = remote(&handshake)?;
    Ok((hello, scanner, handshake))
}

pub(crate) fn reply(mut handshake: snow::HandshakeState, reply: &Reply) -> Result<Vec<u8>, Error> {
    let reply = serde_json::to_vec(reply).expect("a reply serialises");
    write(&mut handshake, None, &reply)
}

/// A member part way through opening a session with another.
pub struct Connecting {
    handshake: snow::HandshakeState,
    peer: DeviceId,
}

pub(crate) fn connect(private: &[u8; 32], peer: &[u8; 32]) -> Result<(Connecting, Vec<u8>), Error> {
    let mut handshake = builder(MEMBER)
        .local_private_key(private)
        .and_then(|b| b.remote_public_key(peer))
        .and_then(|b| b.prologue(PROLOGUE))
        .and_then(|b| b.build_initiator())
        .map_err(noise)?;
    let first = write(&mut handshake, Some(MEMBER_TAG), &[])?;
    Ok((
        Connecting {
            handshake,
            peer: DeviceId::of(peer),
        },
        first,
    ))
}

impl Connecting {
    /// The session, once the other member has answered.
    pub fn finish(mut self, reply: &[u8]) -> Result<Session, Error> {
        read(&mut self.handshake, reply)?;
        Session::new(self.handshake, self.peer)
    }

    pub fn peer(&self) -> DeviceId {
        self.peer
    }
}

/// The answering side of a member's first frame: who's calling, and the
/// handshake to answer on once they're found to be a member.
pub(crate) fn answer_member(
    private: &[u8; 32],
    first: &[u8],
) -> Result<([u8; 32], snow::HandshakeState), Error> {
    let mut handshake = builder(MEMBER)
        .local_private_key(private)
        .and_then(|b| b.prologue(PROLOGUE))
        .and_then(|b| b.build_responder())
        .map_err(noise)?;
    read(&mut handshake, first)?;
    Ok((remote(&handshake)?, handshake))
}

pub(crate) fn accept(
    mut handshake: snow::HandshakeState,
    peer: DeviceId,
) -> Result<(Session, Vec<u8>), Error> {
    let reply = write(&mut handshake, None, &[])?;
    Ok((Session::new(handshake, peer)?, reply))
}

/// An open session with another member. Frames have to arrive in the order
/// they were sealed, as a stream or a Bluetooth connection delivers them.
pub struct Session {
    transport: snow::TransportState,
    peer: DeviceId,
}

impl Session {
    fn new(handshake: snow::HandshakeState, peer: DeviceId) -> Result<Self, Error> {
        let transport = handshake.into_transport_mode().map_err(noise)?;
        Ok(Self { transport, peer })
    }

    /// The member at the other end.
    pub fn peer(&self) -> DeviceId {
        self.peer
    }

    /// `message` as one frame for the other member.
    pub fn seal(&mut self, message: &Message) -> Result<Vec<u8>, Error> {
        let plain = serde_json::to_vec(message).expect("a message serialises");
        self.seal_plain(&plain)
    }

    pub(crate) fn seal_plain(&mut self, plain: &[u8]) -> Result<Vec<u8>, Error> {
        if plain.len() + TAG > MAX_FRAME {
            return Err(Error::TooLarge);
        }
        let mut frame = vec![0; plain.len() + TAG];
        let n = self
            .transport
            .write_message(plain, &mut frame)
            .map_err(|error| Error::Frame(error.to_string()))?;
        frame.truncate(n);
        Ok(frame)
    }

    /// The message in a frame the other member sealed. One this version
    /// of Ari doesn't know, from a later one, is [`Message::Unknown`], to be
    /// passed over rather than end the session.
    pub fn open(&mut self, frame: &[u8]) -> Result<Message, Error> {
        let mut plain = vec![0; frame.len()];
        let n = self
            .transport
            .read_message(frame, &mut plain)
            .map_err(|error| Error::Frame(error.to_string()))?;
        Ok(serde_json::from_slice(&plain[..n]).unwrap_or(Message::Unknown))
    }
}

fn builder<'a>(pattern: &str) -> snow::Builder<'a> {
    snow::Builder::new(pattern.parse().expect("a Noise pattern snow knows"))
}

fn write(
    handshake: &mut snow::HandshakeState,
    tag: Option<u8>,
    payload: &[u8],
) -> Result<Vec<u8>, Error> {
    let mut frame = vec![0; MAX_FRAME];
    let n = handshake
        .write_message(payload, &mut frame)
        .map_err(noise)?;
    frame.truncate(n);
    if let Some(tag) = tag {
        frame.insert(0, tag);
    }
    Ok(frame)
}

fn read(handshake: &mut snow::HandshakeState, frame: &[u8]) -> Result<Vec<u8>, Error> {
    let mut payload = vec![0; frame.len()];
    let n = handshake.read_message(frame, &mut payload).map_err(noise)?;
    payload.truncate(n);
    Ok(payload)
}

fn remote(handshake: &snow::HandshakeState) -> Result<[u8; 32], Error> {
    key(handshake
        .get_remote_static()
        .ok_or_else(|| Error::Handshake("no key from the other device".into()))?)
}

fn key(bytes: &[u8]) -> Result<[u8; 32], Error> {
    bytes
        .try_into()
        .map_err(|_| Error::Handshake(format!("a {}-byte key", bytes.len())))
}

fn noise(error: snow::Error) -> Error {
    Error::Handshake(error.to_string())
}
