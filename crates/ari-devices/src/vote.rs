//! The wake vote: when paired devices hear the wake word together, the one
//! the user is using answers, or failing that the one that heard them most
//! clearly. See `docs/superpowers/specs/2026-12-08-wake-vote-design.md`.
//!
//! Each device that hears the wake word sends its [`Claim`] to the members in
//! touch, and works out the winner from the claims it has by the same rules
//! as every other device, so they agree without talking again. Claims are
//! matched by when they arrive, so the devices' clocks needn't agree.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::DeviceId;

/// How long before a device's own wake a claim may have arrived and still
/// count: another device may have heard the wake word first.
const LOOK_BACK: Duration = Duration::from_millis(1_500);
/// Claims older than this are no use to any vote, and are let go.
const KEPT: Duration = Duration::from_secs(5);
/// Claims this close to the clearest tie with it, and the lower id wins.
const TIE_DB: f32 = 2.0;

/// A device's claim to a wake it heard.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Claim {
    /// The user is using the device.
    pub in_use: bool,
    /// How far the wake phrase stood above the device's own background, in
    /// decibels.
    pub clarity: f32,
}

/// How a vote came out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// This device answers. `rivals`: the other claims it beat, none when no
    /// other device heard the wake.
    Won { rivals: usize },
    /// Member `to` answers: its claim was better, or (`conversation`) it's in
    /// a conversation with the user.
    Lost { to: DeviceId, conversation: bool },
}

/// The claims other members sent, as they arrived.
#[derive(Default)]
pub(crate) struct Claims {
    heard: Vec<(DeviceId, Claim, Instant)>,
}

impl Claims {
    pub(crate) fn heard(&mut self, from: DeviceId, claim: Claim, at: Instant) {
        self.heard
            .retain(|(_, _, when)| at.saturating_duration_since(*when) < KEPT);
        self.heard.push((from, claim, at));
    }

    /// The claims that count for a wake at `woke`: those that arrived since
    /// [`LOOK_BACK`] before it, the latest from each member.
    fn since(&self, woke: Instant) -> Vec<(DeviceId, Claim)> {
        let from = woke.checked_sub(LOOK_BACK).unwrap_or(woke);
        let mut counted: Vec<(DeviceId, Claim)> = Vec::new();
        for (id, claim, _) in self.heard.iter().filter(|(_, _, at)| *at >= from) {
            match counted.iter_mut().find(|(counted, _)| counted == id) {
                Some(entry) => entry.1 = *claim,
                None => counted.push((*id, *claim)),
            }
        }
        counted
    }
}

/// The winner among `claims`: a device in use beats one that isn't, then the
/// clearest wins, and of those within [`TIE_DB`] of the clearest, the lowest
/// id. Measured against the clearest, not each other, so any devices with
/// the same claims pick the same winner.
fn winner(claims: &[(DeviceId, Claim)]) -> Option<DeviceId> {
    let any_in_use = claims.iter().any(|(_, claim)| claim.in_use);
    let running: Vec<&(DeviceId, Claim)> = claims
        .iter()
        .filter(|(_, claim)| claim.in_use == any_in_use)
        .collect();
    let clearest = running
        .iter()
        .map(|(_, claim)| clarity(claim))
        .fold(f32::NEG_INFINITY, f32::max);
    running
        .into_iter()
        .filter(|(_, claim)| clarity(claim) >= clearest - TIE_DB)
        .map(|(id, _)| *id)
        .min()
}

/// A claim's clarity, or none for one that isn't a number.
fn clarity(claim: &Claim) -> f32 {
    if claim.clarity.is_finite() {
        claim.clarity
    } else {
        0.0
    }
}

/// One wake's vote. Asked again as the wake goes on, it counts the claims
/// heard by then: a loss is final, as more claims only add rivals, but a win
/// can still turn into one.
pub struct Ballot {
    claims: Arc<Mutex<Claims>>,
    me: DeviceId,
    own: Claim,
    woke: Instant,
    /// The member in a conversation with the user, which wins every vote.
    busy: Option<DeviceId>,
}

impl Ballot {
    pub(crate) fn new(
        claims: Arc<Mutex<Claims>>,
        me: DeviceId,
        own: Claim,
        woke: Instant,
        busy: Option<DeviceId>,
    ) -> Self {
        Self {
            claims,
            me,
            own,
            woke,
            busy,
        }
    }

    pub fn decide(&self) -> Outcome {
        if let Some(to) = self.busy {
            return Outcome::Lost {
                to,
                conversation: true,
            };
        }
        let mut claims = self.claims.lock().expect("claims").since(self.woke);
        claims.retain(|(id, _)| *id != self.me);
        let rivals = claims.len();
        claims.push((self.me, self.own));
        match winner(&claims) {
            Some(to) if to != self.me => Outcome::Lost {
                to,
                conversation: false,
            },
            _ => Outcome::Won { rivals },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(n: u8) -> DeviceId {
        DeviceId([n; 16])
    }

    fn claim(in_use: bool, clarity: f32) -> Claim {
        Claim { in_use, clarity }
    }

    #[test]
    fn a_device_in_use_beats_a_clearer_one() {
        let claims = [(id(1), claim(false, 30.0)), (id(2), claim(true, 5.0))];
        assert_eq!(winner(&claims), Some(id(2)));
    }

    #[test]
    fn otherwise_the_clearest_wins() {
        let claims = [(id(1), claim(false, 12.0)), (id(2), claim(false, 14.5))];
        assert_eq!(winner(&claims), Some(id(2)));
        let claims = [(id(1), claim(true, 12.0)), (id(2), claim(true, 14.5))];
        assert_eq!(winner(&claims), Some(id(2)));
    }

    #[test]
    fn within_two_decibels_the_lower_id_wins() {
        let claims = [(id(2), claim(false, 14.0)), (id(1), claim(false, 12.5))];
        assert_eq!(winner(&claims), Some(id(1)));
    }

    #[test]
    fn three_devices_tie_against_the_clearest_so_every_one_agrees() {
        // 1 is within 2 dB of 2, and 2 of 3, but 1 isn't of 3: measured
        // pairwise, nobody would win.
        let claims = [
            (id(1), claim(false, 10.0)),
            (id(2), claim(false, 11.5)),
            (id(3), claim(false, 13.0)),
        ];
        assert_eq!(winner(&claims), Some(id(2)));
        let outcomes: Vec<Outcome> = claims
            .iter()
            .map(|(me, own)| {
                let heard = Arc::new(Mutex::new(Claims::default()));
                let now = Instant::now();
                for (other, theirs) in claims.iter().filter(|(other, _)| other != me) {
                    heard.lock().unwrap().heard(*other, *theirs, now);
                }
                Ballot::new(heard, *me, *own, now, None).decide()
            })
            .collect();
        let lost = Outcome::Lost {
            to: id(2),
            conversation: false,
        };
        assert_eq!(outcomes, [lost, Outcome::Won { rivals: 2 }, lost]);
    }

    #[test]
    fn a_clarity_that_isn_t_a_number_counts_as_none() {
        let claims = [(id(1), claim(false, f32::NAN)), (id(2), claim(false, 3.0))];
        assert_eq!(winner(&claims), Some(id(2)));
        let claims = [
            (id(1), claim(false, f32::INFINITY)),
            (id(2), claim(false, 3.0)),
        ];
        assert_eq!(winner(&claims), Some(id(2)));
    }

    #[test]
    fn claims_count_from_a_moment_and_a_half_before_the_wake() {
        let heard = Arc::new(Mutex::new(Claims::default()));
        let start = Instant::now();
        let woke = start + Duration::from_secs(2);
        heard
            .lock()
            .unwrap()
            .heard(id(1), claim(false, 20.0), start);
        let ballot = Ballot::new(heard.clone(), id(2), claim(false, 10.0), woke, None);
        assert_eq!(ballot.decide(), Outcome::Won { rivals: 0 });

        // One that arrived after, and the latest from a member counts.
        heard.lock().unwrap().heard(
            id(1),
            claim(false, 20.0),
            start + Duration::from_millis(600),
        );
        assert_eq!(
            ballot.decide(),
            Outcome::Lost {
                to: id(1),
                conversation: false
            }
        );
        heard
            .lock()
            .unwrap()
            .heard(id(1), claim(false, 5.0), woke + Duration::from_millis(100));
        assert_eq!(ballot.decide(), Outcome::Won { rivals: 1 });
    }

    #[test]
    fn old_claims_are_let_go() {
        let mut heard = Claims::default();
        let start = Instant::now();
        heard.heard(id(1), claim(false, 1.0), start);
        heard.heard(id(2), claim(false, 1.0), start + Duration::from_secs(6));
        assert_eq!(heard.heard.len(), 1);
    }

    #[test]
    fn a_member_in_a_conversation_wins_whatever_was_claimed() {
        let heard = Arc::new(Mutex::new(Claims::default()));
        let ballot = Ballot::new(heard, id(1), claim(true, 40.0), Instant::now(), Some(id(2)));
        assert_eq!(
            ballot.decide(),
            Outcome::Lost {
                to: id(2),
                conversation: true
            }
        );
    }
}
