//! A device: its identity, its name, and the group of the user's devices it
//! belongs to.

use std::fmt;
use std::net::SocketAddr;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::bytes::{key, optional_key, random};
use crate::message::Message;
use crate::session::{self, Connecting, Hello, Opening, Reply, Scanning, Session};
use crate::shortcode::{self, Typing};
use crate::standby::Standby;
use crate::{Error, Invite};

/// How long a pairing code works for, in milliseconds.
pub const INVITE_MS: i64 = 5 * 60 * 1000;

/// How long a beacon lasts before the next replaces it, in milliseconds.
pub const BEACON_MS: i64 = 15 * 60 * 1000;

/// A device's id: the first half of its public key's SHA-256.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DeviceId(pub [u8; 16]);

impl DeviceId {
    pub fn of(public: &[u8; 32]) -> Self {
        let mut id = [0; 16];
        id.copy_from_slice(&Sha256::digest(public)[..16]);
        Self(id)
    }
}

impl fmt::Display for DeviceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.iter().try_for_each(|b| write!(f, "{b:02x}"))
    }
}

impl fmt::Debug for DeviceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

/// As hex, so a map keyed by it is kept as a JSON object.
impl Serialize for DeviceId {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for DeviceId {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = String::deserialize(deserializer)?;
        crate::bytes::from_hex(&text)
            .map(Self)
            .ok_or_else(|| serde::de::Error::custom("not a device id"))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Phone,
    Computer,
}

/// One device in the group, as the members last heard of it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Member {
    #[serde(with = "key")]
    pub public: [u8; 32],
    pub name: String,
    pub kind: Kind,
    /// When this record last changed, in milliseconds since 1970. Members
    /// pass records on, and the newer one wins.
    pub changed_at: i64,
    /// No longer in the group. Kept, so an older record still on its way
    /// can't bring it back.
    pub removed: bool,
}

impl Member {
    pub fn id(&self) -> DeviceId {
        DeviceId::of(&self.public)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Group {
    /// Makes and recognises the beacons members broadcast to find each
    /// other. Never used to encrypt.
    #[serde(with = "key")]
    pub beacon_key: [u8; 32],
    pub beacon_key_at: i64,
    /// The one before, still recognised: a member that was away when it
    /// changed broadcasts with it until it hears of the new one.
    #[serde(default, with = "optional_key")]
    pub previous_beacon_key: Option<[u8; 32]>,
    /// This device among them, and the removed ones.
    pub members: Vec<Member>,
}

impl Group {
    fn find(&self, public: &[u8; 32]) -> Option<&Member> {
        self.members.iter().find(|m| m.public == *public)
    }

    fn current(&self, id: &DeviceId) -> Option<&Member> {
        self.members.iter().find(|m| !m.removed && m.id() == *id)
    }

    /// Take `record` if it's new or newer than the one held. Whether it was
    /// taken.
    fn take(&mut self, record: Member) -> bool {
        match self.members.iter_mut().find(|m| m.public == record.public) {
            Some(held) if held.changed_at >= record.changed_at => false,
            Some(held) => {
                *held = record;
                true
            }
            None => {
                self.members.push(record);
                true
            }
        }
    }

    /// A time for a change to the record of `public` that's newer than the
    /// one held, even if this device's clock is behind the one that wrote it.
    fn stamp(&self, public: &[u8; 32], now: i64) -> i64 {
        self.find(public)
            .map_or(now, |held| now.max(held.changed_at + 1))
    }
}

/// What a device keeps between runs: the frontend stores it with its other
/// secrets, since it holds the private key.
#[derive(Serialize, Deserialize)]
struct State {
    version: u32,
    #[serde(with = "key")]
    private: [u8; 32],
    #[serde(with = "key")]
    public: [u8; 32],
    name: String,
    kind: Kind,
    group: Option<Group>,
    /// Where this device last listened on the local network: kept, so after
    /// a restart the others find it where it was without looking.
    #[serde(default)]
    port: Option<u16>,
    #[serde(default, skip_serializing_if = "Standby::is_empty")]
    standby: Standby,
}

/// A pairing code on show, or the secret a typed short code came to.
struct Pending {
    secret: [u8; 32],
    expires_at: i64,
}

/// A short code on show.
struct PendingCode {
    digits: String,
    expires_at: i64,
}

/// A message for one member, to send over a session with it.
#[derive(Debug, Clone, PartialEq)]
pub struct Outgoing {
    pub to: DeviceId,
    pub message: Message,
}

/// A device this one paired with, through either's code.
#[derive(Debug)]
pub struct Paired {
    pub member: Member,
    /// Its record, for the other members, who haven't heard of it.
    pub announce: Vec<Outgoing>,
}

/// What a link's first frame from another device came to. Each carries the
/// frame to send back.
pub enum Answer {
    /// A device scanned this one's code, and they paired.
    Paired { paired: Paired, reply: Vec<u8> },
    /// A device scanned this one's code, but both are in groups with other
    /// devices already: the reply tells it so.
    Refused { reply: Vec<u8> },
    /// A device typed this one's short code: the pairing follows on the
    /// same link.
    Code { reply: Vec<u8> },
    /// A member opened a session.
    Session { session: Session, reply: Vec<u8> },
}

pub struct Device {
    state: State,
    /// Not kept: a restart ends the code on show.
    invite: Option<Pending>,
    code: Option<PendingCode>,
}

impl Device {
    /// A device with a new identity, in no group.
    pub fn new(name: &str, kind: Kind) -> Result<Self, Error> {
        let (private, public) = session::keypair()?;
        Ok(Self {
            state: State {
                version: 1,
                private,
                public,
                name: name.into(),
                kind,
                group: None,
                port: None,
                standby: Standby::default(),
            },
            invite: None,
            code: None,
        })
    }

    /// The device [`Self::keep`] gave.
    pub fn restore(kept: &str) -> Result<Self, Error> {
        let state: State =
            serde_json::from_str(kept).map_err(|error| Error::State(error.to_string()))?;
        if state.version != 1 {
            return Err(Error::State(format!("version {}", state.version)));
        }
        Ok(Self {
            state,
            invite: None,
            code: None,
        })
    }

    /// Everything to keep, the private key included, for the frontend to
    /// store where it stores secrets. Kept again after every change.
    pub fn keep(&self) -> String {
        serde_json::to_string(&self.state).expect("the state serialises")
    }

    pub fn id(&self) -> DeviceId {
        DeviceId::of(&self.state.public)
    }

    pub fn name(&self) -> &str {
        &self.state.name
    }

    pub fn kind(&self) -> Kind {
        self.state.kind
    }

    /// The alarms and timers on standby, kept with the rest of the state.
    pub(crate) fn standby(&mut self) -> &mut Standby {
        &mut self.state.standby
    }

    /// Where this device last listened on the local network.
    pub fn port(&self) -> Option<u16> {
        self.state.port
    }

    pub fn set_port(&mut self, port: u16) {
        self.state.port = Some(port);
    }

    /// Whether this device is in a group, alone or not. A device another
    /// member removed isn't.
    pub fn in_group(&self) -> bool {
        self.state.group.is_some()
    }

    /// The other devices in the group.
    pub fn paired(&self) -> Vec<&Member> {
        self.state
            .group
            .iter()
            .flat_map(|g| &g.members)
            .filter(|m| !m.removed && m.public != self.state.public)
            .collect()
    }

    /// Rename this device, telling the others.
    pub fn rename(&mut self, name: &str, now: i64) -> Vec<Outgoing> {
        self.state.name = name.into();
        let public = self.state.public;
        let Some(group) = self.state.group.as_mut() else {
            return Vec::new();
        };
        let changed_at = group.stamp(&public, now);
        let mut record = group
            .find(&public)
            .expect("a device is in its own group")
            .clone();
        record.name = name.into();
        record.changed_at = changed_at;
        group.take(record.clone());
        self.to_others(&Message::Member(record), None)
    }

    /// A pairing code to show, for [`INVITE_MS`] or one pairing. It lists
    /// `addresses`, where this device listens on the local network.
    pub fn invite(&mut self, addresses: Vec<SocketAddr>, now: i64) -> Result<Invite, Error> {
        let secret = random()?;
        self.invite = Some(Pending {
            secret,
            expires_at: now + INVITE_MS,
        });
        Ok(Invite {
            public: self.state.public,
            secret,
            name: self.state.name.clone(),
            addresses,
        })
    }

    /// A short code to show, for [`INVITE_MS`] or one attempt, for a device
    /// that can't scan a QR code to type: eight digits.
    pub fn offer_code(&mut self, now: i64) -> Result<String, Error> {
        let digits = shortcode::fresh()?;
        self.code = Some(PendingCode {
            digits: digits.clone(),
            expires_at: now + INVITE_MS,
        });
        Ok(digits)
    }

    /// Start pairing by a short code typed in. Send the frame this gives,
    /// then hand the answer to [`Self::finish_typing`].
    pub fn type_code(&self, typed: &str) -> Result<(Typing, Vec<u8>), Error> {
        shortcode::start(typed)
    }

    /// Carry on from the answer to a typed code as if the other device's QR
    /// code had been scanned: send the frame this gives on the same link,
    /// then hand the answer to [`Self::finish_scan`].
    pub fn finish_typing(
        &self,
        typing: Typing,
        reply: &[u8],
    ) -> Result<(Scanning, Vec<u8>), Error> {
        self.scan(&typing.finish(reply)?)
    }

    /// Start pairing with the device whose code was scanned: join its
    /// group, or, in one with other devices already, bring it in. Send the
    /// frame this gives, then hand the answer to [`Self::finish_scan`].
    pub fn scan(&self, invite: &Invite) -> Result<(Scanning, Vec<u8>), Error> {
        let hello = Hello {
            name: self.state.name.clone(),
            kind: self.state.kind,
            group: self.others_group().cloned(),
        };
        session::scan(&self.state.private, &hello, invite)
    }

    /// Finish the pairing the device with the code answered.
    pub fn finish_scan(&mut self, scanning: Scanning, reply: &[u8]) -> Result<Paired, Error> {
        let shower = scanning.shower;
        let Reply::Welcome { group } = scanning.finish(reply)? else {
            return Err(Error::OtherAlreadyPaired);
        };
        let member = listed(&group, &shower)?.clone();
        listed(&group, &self.state.public)?;
        let announce = if self.others_group().is_some() {
            // This device brought the other in, so the others need to hear.
            let own = self.state.group.as_mut().expect("a group with others");
            own.take(member.clone());
            self.to_others(&Message::Member(member.clone()), Some(member.id()))
        } else {
            self.state.group = Some(group);
            Vec::new()
        };
        Ok(Paired { member, announce })
    }

    /// Answer the first frame a link received from another device: a
    /// pairing with this device's code, or a member opening a session.
    pub fn answer(&mut self, first: &[u8], now: i64) -> Result<Answer, Error> {
        match session::opening(first)? {
            Opening::Pair(first) => self.accept_pairing(first, now),
            Opening::Code(first) => {
                // Taken, so a wrong code ends it: an attacker gets one guess.
                let code = self
                    .code
                    .take()
                    .filter(|c| now <= c.expires_at)
                    .ok_or(Error::CodeGone)?;
                let (reply, secret) =
                    shortcode::answer(&code.digits, first, self.state.public, &self.state.name)?;
                self.invite = Some(Pending {
                    secret,
                    expires_at: code.expires_at,
                });
                Ok(Answer::Code { reply })
            }
            Opening::Member(first) => {
                let (public, handshake) = session::answer_member(&self.state.private, first)?;
                let peer = DeviceId::of(&public);
                self.member(&peer)?;
                let (session, reply) = session::accept(handshake, peer)?;
                Ok(Answer::Session { session, reply })
            }
        }
    }

    fn accept_pairing(&mut self, first: &[u8], now: i64) -> Result<Answer, Error> {
        let pending = self
            .invite
            .as_ref()
            .filter(|p| now <= p.expires_at)
            .ok_or(Error::InviteGone)?;
        let (hello, public, handshake) =
            session::answer_pairing(&self.state.private, &pending.secret, first)?;
        let paired = match hello.group {
            Some(_) if self.others_group().is_some() => {
                let reply = session::reply(handshake, &Reply::Refused)?;
                return Ok(Answer::Refused { reply });
            }
            // The scanner brings this device into its group.
            Some(mut group) => {
                let member = listed(&group, &public)?.clone();
                let me = self.own_record(Some(&group), now);
                group.take(me);
                self.state.group = Some(group);
                Paired {
                    member,
                    announce: Vec::new(),
                }
            }
            None => {
                let group = self.group_or_start(now)?;
                let member = Member {
                    public,
                    name: hello.name,
                    kind: hello.kind,
                    changed_at: group.stamp(&public, now),
                    removed: false,
                };
                group.take(member.clone());
                let announce = self.to_others(&Message::Member(member.clone()), Some(member.id()));
                Paired { member, announce }
            }
        };
        let group = self.state.group.clone().expect("joined or started a group");
        let reply = session::reply(handshake, &Reply::Welcome { group })?;
        self.invite = None;
        Ok(Answer::Paired { paired, reply })
    }

    /// The group, when this device shares it with others.
    fn others_group(&self) -> Option<&Group> {
        self.state
            .group
            .as_ref()
            .filter(|_| !self.paired().is_empty())
    }

    /// This device's record, newer than any `group` holds.
    fn own_record(&self, group: Option<&Group>, now: i64) -> Member {
        let public = self.state.public;
        Member {
            public,
            name: self.state.name.clone(),
            kind: self.state.kind,
            changed_at: group.map_or(now, |g| g.stamp(&public, now)),
            removed: false,
        }
    }

    /// The group, started with this device alone if there isn't one.
    fn group_or_start(&mut self, now: i64) -> Result<&mut Group, Error> {
        if self.state.group.is_none() {
            let me = self.own_record(None, now);
            self.state.group = Some(Group {
                beacon_key: random()?,
                beacon_key_at: now,
                previous_beacon_key: None,
                members: vec![me],
            });
        }
        Ok(self.state.group.as_mut().expect("started"))
    }

    /// Start a session with device `to`. Send the frame it gives, then hand
    /// the answer to [`Connecting::finish`]. A removed device can be called,
    /// to tell it it's been removed; it's sessions it opens that are refused.
    pub fn connect(&self, to: DeviceId) -> Result<(Connecting, Vec<u8>), Error> {
        let group = self.state.group.as_ref().ok_or(Error::NotPaired)?;
        let device = group
            .members
            .iter()
            .find(|m| m.id() == to)
            .ok_or(Error::NotAMember(to))?;
        session::connect(&self.state.private, &device.public)
    }

    /// Remove member `id` from the group. The messages tell the others, and
    /// the removed device itself, and give the others a new beacon key.
    pub fn remove(&mut self, id: DeviceId, now: i64) -> Result<Vec<Outgoing>, Error> {
        if id == self.id() {
            return Err(Error::RemovingItself);
        }
        let mut record = self.member(&id)?.clone();
        let group = self.state.group.as_mut().expect("a member means a group");
        record.removed = true;
        record.changed_at = group.stamp(&record.public, now);
        group.take(record.clone());
        group.previous_beacon_key = Some(group.beacon_key);
        group.beacon_key = random()?;
        group.beacon_key_at = now;
        let beacon_key = Message::BeaconKey {
            key: group.beacon_key,
            at: now,
        };
        let removal = Message::Member(record);
        let mut outgoing = vec![Outgoing {
            to: id,
            message: removal.clone(),
        }];
        outgoing.extend(self.to_others(&removal, None));
        outgoing.extend(self.to_others(&beacon_key, None));
        Ok(outgoing)
    }

    /// Act on `message` from member `from`. Whether it changed the group.
    pub fn receive(&mut self, from: DeviceId, message: Message) -> Result<bool, Error> {
        self.member(&from)?;
        let public = self.state.public;
        let group = self.state.group.as_mut().expect("a member means a group");
        match message {
            Message::Member(record) if record.public == public => {
                // Only a removal: this device's name and kind are its own.
                let own = group.find(&public).expect("a device is in its own group");
                if record.removed && record.changed_at > own.changed_at {
                    self.state.group = None;
                    return Ok(true);
                }
                Ok(false)
            }
            Message::Member(record) => Ok(group.take(record)),
            Message::BeaconKey { key, at } if at > group.beacon_key_at => {
                group.previous_beacon_key = Some(group.beacon_key);
                group.beacon_key = key;
                group.beacon_key_at = at;
                Ok(true)
            }
            Message::BeaconKey { .. } => Ok(false),
            // Where a session runs, the wake vote, handoffs, alarms on
            // standby and contacts are the network's business, not the
            // group's.
            Message::Addresses(_)
            | Message::Wake(_)
            | Message::Conversation { .. }
            | Message::Handoff { .. }
            | Message::HandedOff { .. }
            | Message::Standby { .. }
            | Message::StandingBy { .. }
            | Message::Check { .. }
            | Message::Ring { .. }
            | Message::Taken { .. }
            | Message::Away
            | Message::Cancel { .. }
            | Message::FindPeople { .. }
            | Message::People { .. }
            | Message::SendDraft { .. }
            | Message::DraftOutcome { .. }
            | Message::Unknown => Ok(false),
        }
    }

    /// What this device broadcasts now, so the members can find it and tell
    /// it from each other. None outside a group.
    pub fn beacon(&self, now: i64) -> Option<[u8; 8]> {
        let group = self.state.group.as_ref()?;
        Some(beacon(&group.beacon_key, &self.id(), now / BEACON_MS))
    }

    /// The member broadcasting `beacon`, if it's one of this group's. Made
    /// with the current beacon key or the one before, this period or the
    /// last, so a beacon that just changed is still known.
    pub fn recognise(&self, heard: &[u8; 8], now: i64) -> Option<DeviceId> {
        let group = self.state.group.as_ref()?;
        let period = now / BEACON_MS;
        let keys = std::iter::once(&group.beacon_key).chain(&group.previous_beacon_key);
        let ids: Vec<DeviceId> = self.paired().into_iter().map(Member::id).collect();
        keys.flat_map(|key| {
            ids.iter()
                .flat_map(move |id| [period, period - 1].map(|p| (*id, beacon(key, id, p))))
        })
        .find(|(_, made)| made == heard)
        .map(|(id, _)| id)
    }

    /// Every member's record and the beacon key, for a member a session has
    /// just opened with: whatever either missed while they were apart.
    pub fn records(&self) -> Vec<Message> {
        let Some(group) = &self.state.group else {
            return Vec::new();
        };
        group
            .members
            .iter()
            .cloned()
            .map(Message::Member)
            .chain([Message::BeaconKey {
                key: group.beacon_key,
                at: group.beacon_key_at,
            }])
            .collect()
    }

    /// Member `id`, unless it's been removed or was never one.
    fn member(&self, id: &DeviceId) -> Result<&Member, Error> {
        let group = self.state.group.as_ref().ok_or(Error::NotPaired)?;
        group.current(id).ok_or(Error::NotAMember(*id))
    }

    /// `message` for every other member, but `except`.
    fn to_others(&self, message: &Message, except: Option<DeviceId>) -> Vec<Outgoing> {
        self.paired()
            .into_iter()
            .map(Member::id)
            .filter(|id| Some(*id) != except)
            .map(|to| Outgoing {
                to,
                message: message.clone(),
            })
            .collect()
    }

    #[cfg(test)]
    fn beacon_key(&self) -> Option<[u8; 32]> {
        self.state.group.as_ref().map(|g| g.beacon_key)
    }
}

/// Member `id`'s beacon for `period`: the first eight bytes of an HMAC under
/// the beacon key, meaningless to anyone without it.
fn beacon(key: &[u8; 32], id: &DeviceId, period: i64) -> [u8; 8] {
    let key = ring::hmac::Key::new(ring::hmac::HMAC_SHA256, key);
    let mut data = b"ari beacon".to_vec();
    data.extend(period.to_be_bytes());
    data.extend(id.0);
    let tag = ring::hmac::sign(&key, &data);
    tag.as_ref()[..8]
        .try_into()
        .expect("an HMAC is longer than eight bytes")
}

/// The current member with key `public` in a group another device sent.
fn listed<'a>(group: &'a Group, public: &[u8; 32]) -> Result<&'a Member, Error> {
    group
        .find(public)
        .filter(|m| !m.removed)
        .ok_or_else(|| Error::Handshake("the group doesn't list both devices".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    const NOW: i64 = 1_800_000_000_000;

    fn device(name: &str, kind: Kind) -> Device {
        Device::new(name, kind).unwrap()
    }

    /// `scanner` scans `shower`'s code and they pair, the frames passed by
    /// hand: what each side made of it.
    fn pair(shower: &mut Device, scanner: &mut Device, now: i64) -> (Paired, Paired) {
        let code = shower
            .invite(vec!["192.168.1.20:47100".parse().unwrap()], now)
            .unwrap()
            .encode();
        let (scanning, first) = scanner.scan(&Invite::parse(&code).unwrap()).unwrap();
        let Answer::Paired { paired, reply } = shower.answer(&first, now).unwrap() else {
            panic!("a pairing")
        };
        (paired, scanner.finish_scan(scanning, &reply).unwrap())
    }

    /// A session from `from` to `to`, both ends.
    fn session(from: &Device, to: &mut Device) -> (Session, Session) {
        let (connecting, first) = from.connect(to.id()).unwrap();
        let Answer::Session { session, reply } = to.answer(&first, NOW).unwrap() else {
            panic!("a session")
        };
        (connecting.finish(&reply).unwrap(), session)
    }

    /// Deliver `outgoing` from `from` to `to` over a session, as a link would.
    fn deliver(from: &Device, to: &mut Device, outgoing: &[Outgoing]) {
        let (mut sending, mut receiving) = session(from, to);
        let id = to.id();
        for out in outgoing.iter().filter(|o| o.to == id) {
            let message = receiving
                .open(&sending.seal(&out.message).unwrap())
                .unwrap();
            to.receive(from.id(), message).unwrap();
        }
    }

    fn names(device: &Device) -> Vec<&str> {
        let mut names: Vec<&str> = device.paired().iter().map(|m| m.name.as_str()).collect();
        names.sort();
        names
    }

    fn laptop_and_phone() -> (Device, Device) {
        let (mut laptop, mut phone) = (
            device("Keith's laptop", Kind::Computer),
            device("Pixel", Kind::Phone),
        );
        pair(&mut laptop, &mut phone, NOW);
        (laptop, phone)
    }

    #[test]
    fn scanning_the_code_pairs_both_ways() {
        let (mut laptop, mut phone) = (
            device("Keith's laptop", Kind::Computer),
            device("Pixel", Kind::Phone),
        );
        let (on_laptop, on_phone) = pair(&mut laptop, &mut phone, NOW);

        assert_eq!(on_laptop.member.name, "Pixel");
        assert_eq!(on_laptop.member.id(), phone.id());
        assert_eq!(on_phone.member.id(), laptop.id());
        assert!(on_laptop.announce.is_empty() && on_phone.announce.is_empty());
        assert_eq!(names(&laptop), ["Pixel"]);
        assert_eq!(names(&phone), ["Keith's laptop"]);
        assert_eq!(laptop.beacon_key(), phone.beacon_key());
    }

    #[test]
    fn a_code_pairs_once() {
        let (mut laptop, mut phone) = (
            device("Laptop", Kind::Computer),
            device("Pixel", Kind::Phone),
        );
        let code = laptop.invite(Vec::new(), NOW).unwrap();
        let (scanning, first) = phone.scan(&code).unwrap();
        let Answer::Paired { reply, .. } = laptop.answer(&first, NOW).unwrap() else {
            panic!()
        };
        phone.finish_scan(scanning, &reply).unwrap();

        let (_, first) = device("Another phone", Kind::Phone).scan(&code).unwrap();
        assert!(matches!(laptop.answer(&first, NOW), Err(Error::InviteGone)));
    }

    #[test]
    fn an_expired_code_pairs_nothing() {
        let (mut laptop, phone) = (
            device("Laptop", Kind::Computer),
            device("Pixel", Kind::Phone),
        );
        let code = laptop.invite(Vec::new(), NOW).unwrap();
        let (_, first) = phone.scan(&code).unwrap();
        assert!(matches!(
            laptop.answer(&first, NOW + INVITE_MS + 1),
            Err(Error::InviteGone)
        ));
    }

    #[test]
    fn without_the_code_s_secret_nothing_pairs_and_the_code_still_works() {
        let (mut laptop, mut phone) = (
            device("Laptop", Kind::Computer),
            device("Pixel", Kind::Phone),
        );
        let code = laptop.invite(Vec::new(), NOW).unwrap();
        let guessed = Invite {
            secret: [0; 32],
            ..code.clone()
        };
        let (_, first) = device("Stranger", Kind::Phone).scan(&guessed).unwrap();
        assert!(matches!(
            laptop.answer(&first, NOW),
            Err(Error::Handshake(_))
        ));
        assert!(laptop.paired().is_empty());

        let (scanning, first) = phone.scan(&code).unwrap();
        let Answer::Paired { reply, .. } = laptop.answer(&first, NOW).unwrap() else {
            panic!()
        };
        phone.finish_scan(scanning, &reply).unwrap();
        assert_eq!(names(&laptop), ["Pixel"]);
    }

    #[test]
    fn a_member_that_scans_a_new_device_s_code_brings_it_in() {
        let (mut laptop, mut phone) = laptop_and_phone();
        let mut desktop = device("Desktop", Kind::Computer);
        // The desktop can't scan: it shows its code, and the phone scans it.
        let (on_desktop, on_phone) = pair(&mut desktop, &mut phone, NOW + 1_000);

        assert_eq!(on_desktop.member.id(), phone.id());
        assert!(on_desktop.announce.is_empty());
        assert_eq!(on_phone.member.name, "Desktop");
        assert_eq!(on_phone.announce.len(), 1);
        assert_eq!(on_phone.announce[0].to, laptop.id());
        deliver(&phone, &mut laptop, &on_phone.announce);

        assert_eq!(names(&laptop), ["Desktop", "Pixel"]);
        assert_eq!(names(&phone), ["Desktop", "Keith's laptop"]);
        assert_eq!(names(&desktop), ["Keith's laptop", "Pixel"]);
        assert_eq!(desktop.beacon_key(), laptop.beacon_key());
    }

    #[test]
    fn a_new_device_that_scans_a_member_s_code_joins_and_all_three_know() {
        let (mut laptop, mut phone) = laptop_and_phone();
        let mut tablet = device("Tablet", Kind::Phone);
        let (on_phone, _) = pair(&mut phone, &mut tablet, NOW + 1_000);

        assert_eq!(on_phone.announce.len(), 1);
        assert_eq!(on_phone.announce[0].to, laptop.id());
        deliver(&phone, &mut laptop, &on_phone.announce);

        assert_eq!(names(&laptop), ["Pixel", "Tablet"]);
        assert_eq!(names(&tablet), ["Keith's laptop", "Pixel"]);
    }

    #[test]
    fn two_groups_don_t_merge() {
        let (laptop, mut phone) = laptop_and_phone();
        let (mut desktop, mut tablet) = (
            device("Desktop", Kind::Computer),
            device("Tablet", Kind::Phone),
        );
        pair(&mut desktop, &mut tablet, NOW);

        let code = desktop.invite(Vec::new(), NOW).unwrap();
        let (scanning, first) = phone.scan(&code).unwrap();
        let Answer::Refused { reply } = desktop.answer(&first, NOW).unwrap() else {
            panic!("a refusal")
        };
        assert!(matches!(
            phone.finish_scan(scanning, &reply),
            Err(Error::OtherAlreadyPaired)
        ));
        assert_eq!(names(&phone), ["Keith's laptop"]);
        assert_eq!(names(&desktop), ["Tablet"]);
        assert_eq!(names(&laptop), ["Pixel"]);
    }

    /// `typer` types `typed`, which `shower` shows, and they pair over one
    /// link: the code's exchange, then the pairing it stands in for.
    fn pair_by_code(
        shower: &mut Device,
        typer: &mut Device,
        typed: &str,
        now: i64,
    ) -> Result<(Paired, Paired), Error> {
        let (typing, first) = typer.type_code(typed)?;
        let Answer::Code { reply } = shower.answer(&first, now)? else {
            panic!("a code's answer")
        };
        let (scanning, first) = typer.finish_typing(typing, &reply)?;
        let Answer::Paired { paired, reply } = shower.answer(&first, now)? else {
            panic!("a pairing")
        };
        Ok((paired, typer.finish_scan(scanning, &reply)?))
    }

    #[test]
    fn two_computers_pair_by_typing_a_short_code() {
        let (mut desktop, mut laptop) = (
            device("Desktop", Kind::Computer),
            device("Laptop", Kind::Computer),
        );
        let code = desktop.offer_code(NOW).unwrap();
        let shown = format!("{} {}", &code[..4], &code[4..]);
        pair_by_code(&mut desktop, &mut laptop, &shown, NOW).unwrap();

        assert_eq!(names(&desktop), ["Laptop"]);
        assert_eq!(names(&laptop), ["Desktop"]);
        assert_eq!(desktop.beacon_key(), laptop.beacon_key());
    }

    #[test]
    fn a_wrong_code_pairs_nothing_and_ends_the_code() {
        let (mut desktop, mut laptop) = (
            device("Desktop", Kind::Computer),
            device("Laptop", Kind::Computer),
        );
        let code = desktop.offer_code(NOW).unwrap();
        let wrong = if code == "00000000" {
            "11111111"
        } else {
            "00000000"
        };
        assert!(matches!(
            pair_by_code(&mut desktop, &mut laptop, wrong, NOW),
            Err(Error::Handshake(_))
        ));
        assert!(desktop.paired().is_empty());
        assert!(matches!(
            pair_by_code(&mut desktop, &mut laptop, &code, NOW),
            Err(Error::CodeGone)
        ));
    }

    #[test]
    fn an_expired_short_code_pairs_nothing() {
        let (mut desktop, mut laptop) = (
            device("Desktop", Kind::Computer),
            device("Laptop", Kind::Computer),
        );
        let code = desktop.offer_code(NOW).unwrap();
        assert!(matches!(
            pair_by_code(&mut desktop, &mut laptop, &code, NOW + INVITE_MS + 1),
            Err(Error::CodeGone)
        ));
    }

    #[test]
    fn a_member_that_types_a_new_computer_s_code_brings_it_in() {
        let (mut laptop, mut phone) = laptop_and_phone();
        let mut desktop = device("Desktop", Kind::Computer);
        let code = desktop.offer_code(NOW).unwrap();
        let (_, on_laptop) = pair_by_code(&mut desktop, &mut laptop, &code, NOW + 1_000).unwrap();
        deliver(&laptop, &mut phone, &on_laptop.announce);

        assert_eq!(names(&desktop), ["Keith's laptop", "Pixel"]);
        assert_eq!(names(&phone), ["Desktop", "Keith's laptop"]);
    }

    #[test]
    fn members_talk_over_sessions_that_only_they_can_read() {
        let (mut laptop, phone) = laptop_and_phone();
        let (mut on_phone, mut on_laptop) = session(&phone, &mut laptop);
        assert_eq!(on_phone.peer(), laptop.id());
        assert_eq!(on_laptop.peer(), phone.id());

        let message = Message::BeaconKey {
            key: [3; 32],
            at: NOW,
        };
        assert_eq!(
            on_laptop.open(&on_phone.seal(&message).unwrap()).unwrap(),
            message
        );
        assert_eq!(
            on_phone.open(&on_laptop.seal(&message).unwrap()).unwrap(),
            message
        );

        let mut tampered = on_phone.seal(&message).unwrap();
        tampered[5] ^= 1;
        assert!(matches!(on_laptop.open(&tampered), Err(Error::Frame(_))));
    }

    #[test]
    fn a_message_from_a_later_ari_is_passed_over() {
        let (mut laptop, phone) = laptop_and_phone();
        let (mut on_phone, mut on_laptop) = session(&phone, &mut laptop);
        let later = br#"{"type":"handoff","body":{"turn":"what time is it"}}"#;
        let frame = on_phone.seal_plain(later).unwrap();
        assert_eq!(on_laptop.open(&frame).unwrap(), Message::Unknown);
    }

    #[test]
    fn a_device_outside_the_group_can_t_open_a_session() {
        let (mut laptop, phone) = laptop_and_phone();
        // A stranger who somehow knows the laptop's public key.
        let stranger = device("Stranger", Kind::Phone);
        let laptop_public = phone.paired()[0].public;
        let (_, first) = session::connect(&stranger.state.private, &laptop_public).unwrap();
        assert!(matches!(
            laptop.answer(&first, NOW),
            Err(Error::NotAMember(id)) if id == stranger.id()
        ));
    }

    #[test]
    fn a_removed_device_is_gone_everywhere_and_locked_out() {
        let (mut laptop, mut phone) = laptop_and_phone();
        let mut desktop = device("Desktop", Kind::Computer);
        pair(&mut laptop, &mut desktop, NOW);
        let old_key = laptop.beacon_key();

        // The phone, still believing it's a member, before it hears.
        let (_, first) = phone.connect(laptop.id()).unwrap();
        let outgoing = laptop.remove(phone.id(), NOW + 1_000).unwrap();
        assert!(matches!(
            laptop.answer(&first, NOW + 1_000),
            Err(Error::NotAMember(_))
        ));

        deliver(&laptop, &mut desktop, &outgoing);
        assert_eq!(names(&desktop), ["Keith's laptop"]);
        assert_eq!(desktop.beacon_key(), laptop.beacon_key());
        assert_ne!(desktop.beacon_key(), old_key);

        let to_phone: Vec<_> = outgoing.iter().filter(|o| o.to == phone.id()).collect();
        assert_eq!(
            to_phone.len(),
            1,
            "the phone isn't given the new beacon key"
        );
        deliver(&laptop, &mut phone, &outgoing);
        assert!(phone.paired().is_empty());
    }

    #[test]
    fn an_older_record_arriving_late_doesn_t_undo_a_newer_one() {
        let (mut laptop, mut phone) = laptop_and_phone();
        let mut desktop = device("Desktop", Kind::Computer);
        let (on_laptop, _) = pair(&mut laptop, &mut desktop, NOW + 1_000);
        let removal = laptop.remove(desktop.id(), NOW + 2_000).unwrap();
        deliver(&laptop, &mut phone, &removal);
        assert_eq!(names(&phone), ["Keith's laptop"]);

        // The announcement of the desktop pairing, delayed until now.
        let late = Message::Member(on_laptop.member);
        assert!(!phone.receive(laptop.id(), late).unwrap());
        assert_eq!(names(&phone), ["Keith's laptop"]);
    }

    #[test]
    fn a_removed_device_can_pair_again() {
        let (mut laptop, mut phone) = laptop_and_phone();
        let outgoing = laptop.remove(phone.id(), NOW + 1_000).unwrap();
        deliver(&laptop, &mut phone, &outgoing);
        assert!(phone.paired().is_empty());

        pair(&mut laptop, &mut phone, NOW + 2_000);
        assert_eq!(names(&laptop), ["Pixel"]);
        assert_eq!(names(&phone), ["Keith's laptop"]);
    }

    #[test]
    fn a_rename_reaches_the_others() {
        let (mut laptop, mut phone) = laptop_and_phone();
        let outgoing = phone.rename("Keith's Pixel", NOW + 1_000);
        deliver(&phone, &mut laptop, &outgoing);
        assert_eq!(phone.name(), "Keith's Pixel");
        assert_eq!(names(&laptop), ["Keith's Pixel"]);
    }

    #[test]
    fn a_kept_device_comes_back_the_same() {
        let (laptop, phone) = laptop_and_phone();
        let mut restored = Device::restore(&laptop.keep()).unwrap();

        assert_eq!(restored.id(), laptop.id());
        assert_eq!(names(&restored), ["Pixel"]);
        let (mut on_phone, mut on_laptop) = session(&phone, &mut restored);
        let message = Message::BeaconKey {
            key: [1; 32],
            at: NOW,
        };
        assert_eq!(
            on_laptop.open(&on_phone.seal(&message).unwrap()).unwrap(),
            message
        );
    }

    #[test]
    fn kept_state_that_doesn_t_read_is_refused() {
        assert!(matches!(Device::restore("{}"), Err(Error::State(_))));
        let newer = device("Laptop", Kind::Computer)
            .keep()
            .replace("\"version\":1", "\"version\":2");
        assert!(matches!(Device::restore(&newer), Err(Error::State(_))));
    }

    #[test]
    fn members_recognise_each_other_s_beacons_and_nobody_else_does() {
        let (laptop, phone) = laptop_and_phone();
        let heard = phone.beacon(NOW).unwrap();
        assert_eq!(laptop.recognise(&heard, NOW), Some(phone.id()));
        // Still known just after the period turns, and not long after.
        assert_eq!(laptop.recognise(&heard, NOW + BEACON_MS), Some(phone.id()));
        assert_eq!(laptop.recognise(&heard, NOW + 3 * BEACON_MS), None);
        assert_ne!(phone.beacon(NOW + 3 * BEACON_MS), Some(heard));
        // A device can't recognise itself, and a stranger recognises nobody.
        assert_eq!(phone.recognise(&heard, NOW), None);
        let (stranger, _) = laptop_and_phone();
        assert_eq!(stranger.recognise(&heard, NOW), None);
        assert_eq!(device("Alone", Kind::Phone).beacon(NOW), None);
    }

    #[test]
    fn a_member_that_missed_a_new_beacon_key_is_still_recognised_and_a_removed_one_isn_t() {
        let (mut laptop, mut phone) = laptop_and_phone();
        let mut desktop = device("Desktop", Kind::Computer);
        pair(&mut laptop, &mut desktop, NOW);
        let removal = laptop.remove(desktop.id(), NOW + 1_000).unwrap();
        // The phone was away: it still broadcasts under the old key.
        let stale = phone.beacon(NOW).unwrap();
        assert_eq!(laptop.recognise(&stale, NOW), Some(phone.id()));
        assert_eq!(laptop.recognise(&desktop.beacon(NOW).unwrap(), NOW), None);

        deliver(&laptop, &mut phone, &removal);
        assert_ne!(phone.beacon(NOW), Some(stale));
        assert_eq!(
            laptop.recognise(&phone.beacon(NOW).unwrap(), NOW),
            Some(phone.id())
        );
    }

    #[test]
    fn a_device_can_t_remove_itself() {
        let (mut laptop, _) = laptop_and_phone();
        assert!(matches!(
            laptop.remove(laptop.id(), NOW),
            Err(Error::RemovingItself)
        ));
    }
}
