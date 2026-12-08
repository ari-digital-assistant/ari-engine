//! What the voice session asks of the wake vote between paired devices, and
//! the claim it makes there. `ari-runtime` joins it to `ari-devices`. See
//! `docs/superpowers/specs/2026-12-08-wake-vote-design.md`.

/// This device's claim to a wake it heard.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WakeClaim {
    /// The user is using this device ([`SessionHost::in_use`]).
    ///
    /// [`SessionHost::in_use`]: crate::session::SessionHost::in_use
    pub in_use: bool,
    /// [`clarity_db`] of the wake.
    pub clarity_db: f32,
}

/// How a vote came out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VoteOutcome {
    /// This device answers. `rivals`: the other claims it beat, none when no
    /// other device heard the wake.
    Won { rivals: usize },
    /// Another device answers: `to` says which, in one word (its kind), for
    /// the logs. `conversation`: it's in a conversation with the user.
    Lost { to: String, conversation: bool },
}

/// One wake's vote, asked again as the wake goes on. A loss is final; a win
/// is only final once the wake shows itself.
pub trait Ballot: Send {
    fn decide(&self) -> VoteOutcome;
}

/// The paired devices, as the voice session sees them.
pub trait WakeVote: Send + Sync {
    /// The wake word fired: send `claim` to the paired devices in touch, and
    /// return the vote it opens. None when none is in touch: there's no
    /// vote, and this device answers.
    fn claim(&self, claim: WakeClaim) -> Option<Box<dyn Ballot>>;

    /// Whether this device's voice session is in a conversation with the
    /// user, which wins it every vote while it lasts.
    fn conversation(&self, active: bool);
}

const FRAME_SAMPLES: usize = 320; // 20 ms at 16 kHz

/// How far a wake stood above this device's own background, in decibels,
/// from the audio ending at the wake (the session's pre-roll): the loud
/// frames of its second half against the quiet frames of its first.
/// Against its own background, so a microphone's gain doesn't count, and a
/// device next to a running tap hears the wake less clearly than one in a
/// quiet corner.
pub fn clarity_db(pcm: &[i16]) -> f32 {
    // Framed from the end, so the frames line up with the wake.
    let mut energies: Vec<f64> = pcm
        .rchunks_exact(FRAME_SAMPLES)
        .map(|frame| frame.iter().map(|&s| f64::from(s).powi(2)).sum::<f64>() / FRAME_SAMPLES as f64)
        .collect();
    energies.reverse();
    if energies.len() < 2 {
        return 0.0;
    }
    let (before, wake) = energies.split_at(energies.len() / 2);
    let loud = percentile(wake, 0.9);
    let quiet = percentile(before, 0.2);
    // Digital silence would make any wake infinitely clear.
    (10.0 * (loud.max(1.0) / quiet.max(1.0)).log10()).max(0.0) as f32
}

fn percentile(values: &[f64], at: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[((sorted.len() - 1) as f64 * at).round() as usize]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A second of a tone at `amplitude`.
    fn second(amplitude: f64) -> Vec<i16> {
        (0..16_000).map(|i| (amplitude * (i as f64 * 0.1).sin()) as i16).collect()
    }

    #[test]
    fn a_wake_twice_as_loud_as_the_room_is_six_decibels_clear() {
        let pcm = [second(1_000.0), second(2_000.0)].concat();
        assert!((clarity_db(&pcm) - 6.0).abs() < 0.3, "{}", clarity_db(&pcm));
    }

    #[test]
    fn the_microphone_s_gain_doesn_t_count() {
        let quiet = [second(500.0), second(5_000.0)].concat();
        let loud = [second(2_000.0), second(20_000.0)].concat();
        assert!((clarity_db(&quiet) - clarity_db(&loud)).abs() < 0.3);
    }

    #[test]
    fn a_noisy_room_makes_a_wake_less_clear() {
        let quiet_room = [second(300.0), second(6_000.0)].concat();
        let by_the_tap = [second(3_000.0), second(6_000.0)].concat();
        assert!(clarity_db(&quiet_room) > clarity_db(&by_the_tap) + 10.0);
    }

    #[test]
    fn too_little_audio_or_silence_is_no_clearer_than_nothing() {
        assert_eq!(clarity_db(&[1, 2, 3]), 0.0);
        assert_eq!(clarity_db(&[0; 32_000]), 0.0);
        let after_silence = [vec![0; 16_000], second(3_000.0)].concat();
        assert!(clarity_db(&after_silence).is_finite());
    }
}
