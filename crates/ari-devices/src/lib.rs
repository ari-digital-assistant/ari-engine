//! The user's devices, paired into a group by scanning a QR code so they can
//! talk to each other directly, with no cloud between them. See
//! `docs/superpowers/specs/2026-12-02-paired-devices-design.md`.
//!
//! Nothing here opens a socket or a radio. A [`Device`] turns the frames a
//! link received into the frames to send back; the link (the local network,
//! Bluetooth, or a test passing frames by hand) carries them.

mod bytes;
pub mod contacts;
mod device;
pub mod handoff;
mod invite;
mod link;
mod message;
mod net;
pub mod sending;
mod session;
mod shortcode;
pub mod standby;
pub mod vote;

pub use device::{Answer, Device, DeviceId, INVITE_MS, Kind, Member, Outgoing, Paired};
pub use invite::Invite;
pub use message::Message;
pub use net::{Host, Network};
pub use session::{Connecting, Scanning, Session};
pub use shortcode::Typing;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("not a pairing code")]
    NotAnInvite,
    #[error("the pairing code has expired or been used")]
    InviteGone,
    #[error("not an 8-digit code")]
    NotACode,
    #[error("the short code has expired or been tried")]
    CodeGone,
    #[error("the device with the code is already paired with others")]
    OtherAlreadyPaired,
    #[error("this device isn't paired")]
    NotPaired,
    #[error("{0} isn't a member")]
    NotAMember(DeviceId),
    #[error("a device can't remove itself")]
    RemovingItself,
    #[error("the handshake failed: {0}")]
    Handshake(String),
    #[error("a frame wouldn't open: {0}")]
    Frame(String),
    #[error("the network: {0}")]
    Link(String),
    #[error("a message too large for one frame")]
    TooLarge,
    #[error("the kept state doesn't read: {0}")]
    State(String),
    #[error("no randomness: {0}")]
    Random(String),
}
