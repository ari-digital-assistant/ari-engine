//! The tuner's scoring through the real Hey Ari model, on the openWakeWord
//! parity fixture (see `native_parity.rs` for what it holds). Needs the host
//! build: run `native/voice/build-host.sh` first.

mod common;

use ari_voice::ladder::TunedLadder;
use ari_voice::native::OWW_FRAME_SAMPLES;
use ari_voice::tuning::{self, SessionTake, TakeKind};
use ari_voice::wake_model::by_id;
use common::{asset, fixture, use_host_library, wav};

/// The fixture's 2 s lead, before any speech: the session's room. Whole
/// frames, so a take that starts where it ends is scored exactly as the laptop
/// scorer scored the file from the start.
const LEAD: usize = 25 * OWW_FRAME_SAMPLES;

/// The frame the laptop scorer's first score is for: its scores list starts
/// where the engine's warm-up ends.
const FIRST_SCORED_FRAME: usize = 25;

/// The widest a found cutoff can sit below the true one.
const RESOLUTION: f32 = (TunedLadder::MAX_CUTOFF - TunedLadder::MIN_CUTOFF) / 64.0;

/// The samples up to the end of frame `frame`.
fn through(frame: usize) -> usize {
    (frame + 1) * OWW_FRAME_SAMPLES
}

#[test]
fn each_take_sits_just_under_its_loudest_frame() {
    use_host_library();
    let audio = wav("oww_parity.wav");
    let scores: Vec<f32> = fixture("oww_parity_scores.txt").lines().map(|l| l.parse().unwrap()).collect();
    // Through score 76 the Common Voice clip, whose loudest frame scores
    // 0.14, under the lowest cutoff the tuner tries; score 77 is the first
    // frame of the first "Hey Ari".
    let takes = [
        SessionTake { kind: TakeKind::Decoy, samples: LEAD..through(FIRST_SCORED_FRAME + 76) },
        SessionTake { kind: TakeKind::Phrase, samples: LEAD..through(FIRST_SCORED_FRAME + 77) },
    ];
    let mut progress = Vec::new();
    let session = tuning::score(
        7,
        &by_id(Some("hey_ari_oww")),
        &asset,
        &audio,
        0..LEAD,
        &takes,
        &mut |done| progress.push(done),
    )
    .unwrap();

    assert_eq!(session.id, 7);
    assert_eq!(session.decoy_scores, [0.0]);
    let loudest = scores[77];
    let at = session.phrase_scores[0];
    assert!(at < loudest && at > loudest - RESOLUTION, "{at} against {loudest}");
    assert_eq!(progress, [0, 1, 2]);
}

#[test]
fn a_take_past_the_end_of_the_session_is_an_error() {
    use_host_library();
    let audio = wav("oww_parity.wav");
    let takes = [SessionTake { kind: TakeKind::Phrase, samples: LEAD..audio.len() + 1 }];
    let scored = tuning::score(1, &by_id(Some("hey_ari_oww")), &asset, &audio, 0..LEAD, &takes, &mut |_| {});
    assert!(scored.is_err());
}

