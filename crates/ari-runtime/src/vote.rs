//! The wake vote between paired devices: the voice session's [`WakeVote`]
//! on `ari-devices`' [`Network`], the same for every frontend.

use std::sync::{Arc, Weak};

use ari_devices::vote::{self, Claim, Outcome};
use ari_devices::{Kind, Network};
use ari_voice::vote::{Ballot, VoteOutcome, WakeClaim, WakeVote};

/// The paired devices a wake is put to the vote with. Hand it to
/// `VoicePipeline::attach_vote` once the network runs; it holds the network
/// weakly, so the vote ends with it.
pub struct PairedVote {
    network: Weak<Network>,
}

impl PairedVote {
    pub fn new(network: &Arc<Network>) -> Self {
        Self {
            network: Arc::downgrade(network),
        }
    }
}

impl WakeVote for PairedVote {
    fn claim(&self, claim: WakeClaim) -> Option<Box<dyn Ballot>> {
        let claim = Claim {
            in_use: claim.in_use,
            clarity: claim.clarity_db,
        };
        let ballot = self.network.upgrade()?.claim_wake(claim)?;
        Some(Box::new(PairedBallot {
            ballot,
            network: self.network.clone(),
        }))
    }

    fn conversation(&self, active: bool) {
        if let Some(network) = self.network.upgrade() {
            network.set_conversation(active);
        }
    }
}

struct PairedBallot {
    ballot: vote::Ballot,
    network: Weak<Network>,
}

impl Ballot for PairedBallot {
    fn decide(&self) -> VoteOutcome {
        match self.ballot.decide() {
            Outcome::Won { rivals } => VoteOutcome::Won { rivals },
            Outcome::Lost { to, conversation } => {
                // Named by its kind: the wake log goes into bug reports, and
                // a device's name is the user's own.
                let kind = self.network.upgrade().and_then(|network| {
                    network.device(|device| {
                        device
                            .paired()
                            .iter()
                            .find(|member| member.id() == to)
                            .map(|member| member.kind)
                    })
                });
                let to = match kind {
                    Some(Kind::Phone) => "phone",
                    Some(Kind::Computer) => "computer",
                    None => "device",
                };
                VoteOutcome::Lost {
                    to: to.into(),
                    conversation,
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paired::{eventually, in_touch};

    #[test]
    fn the_session_hears_which_paired_device_won_by_its_kind() {
        let (laptop, phone) = in_touch();

        let (on_laptop, on_phone) = (PairedVote::new(&laptop), PairedVote::new(&phone));
        let claim = |clarity_db| WakeClaim {
            in_use: false,
            clarity_db,
        };
        let laptop_ballot = on_laptop.claim(claim(6.0)).unwrap();
        let phone_ballot = on_phone.claim(claim(18.0)).unwrap();
        let to_the_phone = VoteOutcome::Lost {
            to: "phone".into(),
            conversation: false,
        };
        assert!(eventually(|| laptop_ballot.decide() == to_the_phone));
        assert!(eventually(
            || phone_ballot.decide() == VoteOutcome::Won { rivals: 1 }
        ));

        drop(phone);
        assert!(eventually(|| laptop.connected().is_empty()));
        assert!(on_laptop.claim(claim(6.0)).is_none());
    }
}
