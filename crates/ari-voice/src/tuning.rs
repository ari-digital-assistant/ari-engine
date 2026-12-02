//! The sensitivity tuner's measuring: the schedule a session is recorded on,
//! what each of its takes asks for, and where each take sits. A session hears
//! the room, then [`TAKES`] takes, the wake phrase and a decoy in turn; each is
//! scored by the highest cutoff at which it still wakes Ari, and
//! [`crate::ladder::fit`] turns the sessions into a ladder. The frontend
//! records the session, shows the prompts and plays the cues.

use std::collections::HashMap;
use std::ops::Range;

use crate::detector::WakeDetector;
use crate::ladder::{TunedLadder, TunedSession};
use crate::wake_model::{OperatingPoint, WakeWordModel};

/// Takes in a session, split evenly between the phrase and the decoys.
///
/// Twelve, because the decoys are what set the ladder and six of them is the
/// fewest that can catch a habitual near-miss. There is no gain in running
/// longer: the session is not searching for a threshold by trial and error,
/// it is measuring where each take sits, and the twelfth take measures exactly
/// as well as the fiftieth would. Nobody's patience is spent converging.
pub const TAKES: usize = 12;

/// The room before the first prompt, replayed ahead of every take when it is
/// scored (see [`score`]). Comfortably past the engines' warm-up: microWakeWord
/// reports nothing for its first 100 probabilities, three seconds on a
/// stride-3 model and more on anything slower.
pub const RUN_IN_MS: u64 = 5_000;

/// Between prompts. The pause stops two takes running together.
pub const GET_READY_MS: u64 = 700;

/// After the "now" cue has played, before the take starts: the speaker's
/// output latency with room to spare. The microphone hears the speaker, and a
/// take is meant to hold the person alone.
pub const CUE_CLEARANCE_MS: u64 = 150;

/// How long each take listens.
pub const TAKE_MS: u64 = 2_500;

/// The capture loop's read size: takes are fed to the engine in these.
const READ: usize = 480;

/// Bisection steps. Six resolves the cutoff to about 0.01.
const SEARCH_STEPS: usize = 6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TakeKind {
    /// The wake phrase: it should wake Ari.
    Phrase,
    /// Something that isn't: it shouldn't.
    Decoy,
}

/// What each take asks for, in order: the phrase and a decoy in turn, rather
/// than blocked, so neither half is said in the sing-song a person falls into
/// after the fourth identical prompt. Which decoys is the frontend's choice,
/// drawn fresh each session from its own prompts: half that sound like the
/// wake phrase and half ordinary sentences, because a ladder set only against
/// near-misses is tuned for a trap nobody walks into, and one set only against
/// unrelated speech has never been tested at all.
pub fn take_kinds() -> [TakeKind; TAKES] {
    std::array::from_fn(|at| if at % 2 == 0 { TakeKind::Phrase } else { TakeKind::Decoy })
}

/// One take in a recorded session: what it asked for, and its samples.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionTake {
    pub kind: TakeKind,
    pub samples: Range<usize>,
}

/// Where each take of a recorded session sits. `pcm` is the whole session at
/// 16 kHz, `run_in` the room before the first prompt, and `load` reads the
/// model's files by name, once. `progress` hears how many takes are scored so
/// far: it is several passes a take, and a spinner with no end in sight reads
/// as a hang.
///
/// Each take is scored with the run-in replayed in front of it, and for two
/// reasons, both found the hard way. An engine reports nothing for its warm-up,
/// so a take handed to a fresh engine on its own can never fire however clearly
/// it was spoken: five takes, none heard, from a speaker who scores 16 of 16
/// offline. And the run-in has to be speech-free: the audio just before each
/// take holds the previous take, whose detection resets the engine, and the
/// next take lands inside its blind spell. That cost about one take a session,
/// and only on models with a longer stride, which looked exactly like the new
/// model being worse than the one it replaced.
///
/// A fresh engine for every pass, and that is not defensive: microWakeWord's
/// reset clears the frontend and the detection window but leaves the TFLite
/// interpreter's variable tensors alone, so a reused engine scores a take with
/// the one before still inside it.
pub fn score(
    id: i32,
    model: &WakeWordModel,
    load: &dyn Fn(&str) -> Result<Vec<u8>, String>,
    pcm: &[i16],
    run_in: Range<usize>,
    takes: &[SessionTake],
    progress: &mut dyn FnMut(usize),
) -> Result<TunedSession, String> {
    let files: HashMap<&str, Vec<u8>> = model
        .files()
        .into_iter()
        .map(|name| load(name).map(|bytes| (name, bytes)))
        .collect::<Result<_, _>>()?;
    let read = |name: &str| files.get(name).cloned().ok_or_else(|| format!("{name} was not read"));
    let model_bytes = read(&model.asset_filename)?;
    let room = samples(pcm, &run_in)?;
    let mut session = TunedSession { id, phrase_scores: Vec::new(), decoy_scores: Vec::new() };
    for (done, take) in takes.iter().enumerate() {
        progress(done);
        let heard = samples(pcm, &take.samples)?;
        let at = threshold(|cutoff| {
            let point = OperatingPoint::new(cutoff, model.medium.sliding_window_size);
            let mut engine = WakeDetector::from_bytes(model, point, true, &model_bytes, &read)?;
            feed(&mut engine, room);
            Ok(feed(&mut engine, heard))
        })?;
        match take.kind {
            TakeKind::Phrase => session.phrase_scores.push(at),
            TakeKind::Decoy => session.decoy_scores.push(at),
        }
    }
    progress(takes.len());
    Ok(session)
}

fn samples<'a>(pcm: &'a [i16], range: &Range<usize>) -> Result<&'a [i16], String> {
    pcm.get(range.clone())
        .ok_or_else(|| format!("samples {range:?} are past the session's {}", pcm.len()))
}

/// Whether the engine detected anywhere in `samples`, fed in the capture
/// loop's reads.
fn feed(engine: &mut WakeDetector, samples: &[i16]) -> bool {
    let mut detected = false;
    for read in samples.chunks(READ) {
        detected |= engine.process_audio(read);
    }
    detected
}

/// The highest cutoff at which `fires` still fires, or 0 when it doesn't at
/// the lowest.
///
/// Found by bisection rather than by sweeping a grid, which halves the work and
/// answers more precisely. It is sound because detection is monotonic in the
/// cutoff: an engine fires when its score passes the cutoff, so a take that
/// fires at some cutoff fires at every lower one.
///
/// The top of the tuned ladder's range bounds the search because past it the
/// int8 quantisation makes neighbouring cutoffs identical and the search would
/// be bisecting noise.
pub fn threshold(mut fires: impl FnMut(f32) -> Result<bool, String>) -> Result<f32, String> {
    let (min, max) = (TunedLadder::MIN_CUTOFF, TunedLadder::MAX_CUTOFF);
    if !fires(min)? {
        return Ok(0.0);
    }
    if fires(max)? {
        return Ok(max);
    }
    let (mut low, mut high) = (min, max);
    for _ in 0..SEARCH_STEPS {
        let mid = (low + high) / 2.0;
        if fires(mid)? {
            low = mid;
        } else {
            high = mid;
        }
    }
    Ok(low)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The widest a found cutoff can sit below the true one.
    const RESOLUTION: f32 = (TunedLadder::MAX_CUTOFF - TunedLadder::MIN_CUTOFF) / 64.0;

    #[test]
    fn a_take_sits_just_below_the_cutoff_it_stops_firing_at() {
        let at = threshold(|cutoff| Ok(cutoff < 0.62)).unwrap();
        assert!(at < 0.62 && at > 0.62 - RESOLUTION, "{at}");
    }

    #[test]
    fn a_take_that_never_fires_sits_at_zero_and_one_that_always_does_at_the_top() {
        assert_eq!(threshold(|_| Ok(false)).unwrap(), 0.0);
        assert_eq!(threshold(|_| Ok(true)).unwrap(), TunedLadder::MAX_CUTOFF);
    }

    #[test]
    fn an_engine_that_fails_fails_the_take() {
        assert_eq!(threshold(|_| Err("no model".into())), Err("no model".to_string()));
    }

    #[test]
    fn the_takes_alternate_starting_with_the_phrase() {
        let kinds = take_kinds();
        assert_eq!(kinds.iter().filter(|k| **k == TakeKind::Phrase).count(), TAKES / 2);
        assert_eq!(kinds[0], TakeKind::Phrase);
        assert!(kinds.windows(2).all(|pair| pair[0] != pair[1]));
    }
}
