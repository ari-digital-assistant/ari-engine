//! Ari's own voice taken out of what the microphone hears, for a frontend
//! with no echo canceller of its own: WebRTC's AEC3, through sonora, told
//! what Ari plays as it plays. It cleans only while Ari's voice could still
//! be in the room, so a frontend that never tells it anything, or a
//! microphone between answers, comes through untouched.

use std::borrow::Cow;

use sonora::config::EchoCanceller as Aec3;
use sonora::{AudioProcessing, Config, StreamConfig};

/// 10 ms at 16 kHz: the canceller takes nothing else.
const FRAME: usize = 160;

/// How long after the last of Ari's voice the microphone is still cleaned:
/// the room's echo dying away, and what the output had buffered.
pub const TAIL_MS: i64 = 1_000;

pub struct EchoCanceller {
    apm: AudioProcessing,
    /// The microphone's audio short of a whole frame, while cleaning.
    capture: Vec<i16>,
    /// Ari's voice short of a whole frame.
    render: Vec<i16>,
    played_at: Option<i64>,
}

impl Default for EchoCanceller {
    fn default() -> Self {
        let mono = StreamConfig::new(16_000, 1);
        let apm = AudioProcessing::builder()
            .config(Config { echo_canceller: Some(Aec3::default()), ..Default::default() })
            .capture_config(mono)
            .render_config(mono)
            .build();
        Self { apm, capture: Vec::with_capacity(FRAME), render: Vec::with_capacity(FRAME), played_at: None }
    }
}

impl EchoCanceller {
    /// `samples` of Ari's voice, 16 kHz mono, going out of the speakers at
    /// `now` (milliseconds, the pipeline's clock).
    pub fn played(&mut self, samples: &[i16], now: i64) {
        self.render.extend_from_slice(samples);
        let whole = self.render.len() / FRAME * FRAME;
        let mut unused = [0i16; FRAME];
        for frame in self.render[..whole].chunks_exact(FRAME) {
            let analysed = self.apm.process_render_i16(frame, &mut unused);
            debug_assert!(analysed.is_ok(), "a 10 ms frame is always taken");
        }
        self.render.drain(..whole);
        self.played_at = Some(now);
    }

    /// What the microphone heard at `now`, with Ari's voice taken out while
    /// it may still be heard. Cleaning goes a whole frame at a time, so the
    /// audio comes back in order but up to 10 ms late, the rest kept for the
    /// next call.
    pub fn heard<'a>(&mut self, samples: &'a [i16], now: i64) -> Cow<'a, [i16]> {
        let cleaning = self.played_at.is_some_and(|at| now - at <= TAIL_MS);
        if !cleaning {
            if self.capture.is_empty() {
                return Cow::Borrowed(samples);
            }
            let mut held: Vec<i16> = self.capture.drain(..).collect();
            held.extend_from_slice(samples);
            return Cow::Owned(held);
        }
        self.capture.extend_from_slice(samples);
        let whole = self.capture.len() / FRAME * FRAME;
        let mut cleaned = vec![0i16; whole];
        for (frame, out) in self.capture[..whole].chunks_exact(FRAME).zip(cleaned.chunks_exact_mut(FRAME)) {
            if self.apm.process_capture_i16(frame, out).is_err() {
                out.copy_from_slice(frame);
            }
        }
        self.capture.drain(..whole);
        Cow::Owned(cleaned)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 30 ms at 16 kHz, as the microphones read.
    const READ: usize = 480;

    /// Repeatable noise, loud enough to be speech at arm's length.
    fn noise(seed: u32, len: usize) -> Vec<i16> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((state >> 16) as i16) / 4
            })
            .collect()
    }

    fn tone(hz: f32, len: usize) -> Vec<i16> {
        (0..len).map(|n| ((n as f32 * hz * std::f32::consts::TAU / 16_000.0).sin() * 6_000.0) as i16).collect()
    }

    fn energy(samples: &[i16]) -> f64 {
        samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum()
    }

    /// The room: Ari's voice reaching the microphone 40 ms later at half its
    /// level, plus whatever the user says.
    fn room(voice: &[i16], user: &[i16]) -> Vec<i16> {
        let delay = 640;
        (0..voice.len())
            .map(|n| {
                let echo = if n >= delay { voice[n - delay] / 2 } else { 0 };
                echo.saturating_add(user[n])
            })
            .collect()
    }

    /// Ari's voice and the microphone a read at a time, the clock moving
    /// 30 ms with each, as a frontend's threads do. What came out.
    fn run(canceller: &mut EchoCanceller, voice: &[i16], mic: &[i16]) -> Vec<i16> {
        let mut out = Vec::with_capacity(mic.len());
        for (n, (played, heard)) in voice.chunks(READ).zip(mic.chunks(READ)).enumerate() {
            let now = n as i64 * 30;
            canceller.played(played, now);
            out.extend_from_slice(&canceller.heard(heard, now));
        }
        out
    }

    #[test]
    fn with_nothing_played_the_microphone_comes_through_untouched() {
        let mut canceller = EchoCanceller::default();
        let mic = noise(7, READ);
        assert!(matches!(canceller.heard(&mic, 0), Cow::Borrowed(heard) if heard == mic.as_slice()));
    }

    #[test]
    fn aris_voice_is_taken_out_of_what_the_microphone_hears() {
        let len = 16_000 * 10;
        let voice = noise(1, len);
        let mic = room(&voice, &vec![0; len]);
        let out = run(&mut EchoCanceller::default(), &voice, &mic);
        let last = 16_000 * 3;
        let reduction = 10.0 * (energy(&mic[len - last..]) / energy(&out[out.len() - last..])).log10();
        assert!(reduction > 30.0, "echo down only {reduction:.1} dB");
    }

    #[test]
    fn the_user_talking_over_ari_still_comes_through() {
        let len = 16_000 * 10;
        let voice = noise(1, len);
        // Ari talks alone for 6 s before the user cuts in, as barge-in goes.
        let mut user = vec![0; 16_000 * 6];
        user.extend(tone(440.0, len - user.len()));
        let mic = room(&voice, &user);
        let out = run(&mut EchoCanceller::default(), &voice, &mic);
        // The canceller's filters hold the audio back a few samples, so the
        // output is lined up with the user's words where they match best.
        // Left in, the echo would cap the match at 0.87.
        let last = 16_000 * 3;
        let (out, user) = (&out[len - last..], &user[len - last - FRAME..]);
        let matching = (0..FRAME)
            .map(|lag| {
                let said = &user[FRAME - lag..FRAME - lag + last - FRAME];
                let heard = &out[..last - FRAME];
                let dot: f64 = heard.iter().zip(said).map(|(h, s)| f64::from(*h) * f64::from(*s)).sum();
                dot / (energy(heard) * energy(said)).sqrt()
            })
            .fold(f64::MIN, f64::max);
        let level = 10.0 * (energy(out) / energy(&user[FRAME..])).log10();
        assert!(matching > 0.97, "the user's voice matches only {matching:.3}");
        assert!(level.abs() < 3.0, "the user's voice changed by {level:.1} dB");
    }

    #[test]
    fn once_the_echo_has_died_away_the_microphone_comes_through_untouched() {
        let mut canceller = EchoCanceller::default();
        canceller.played(&noise(1, READ), 0);
        let first = noise(2, 500);
        let cleaned = canceller.heard(&first, 0).into_owned();
        assert_eq!(cleaned.len(), 480);
        let held = &first[480..];
        let later = noise(3, READ);
        let heard = canceller.heard(&later, TAIL_MS + 1);
        assert_eq!(heard.len(), held.len() + later.len());
        assert_eq!(&heard[..held.len()], held);
        assert_eq!(&heard[held.len()..], later.as_slice());
        assert!(matches!(canceller.heard(&later, TAIL_MS + 31), Cow::Borrowed(_)));
    }

    #[test]
    fn cleaning_keeps_every_sample_in_order() {
        let mut canceller = EchoCanceller::default();
        let mut out = 0;
        for (n, size) in [500, 33, 160, 1, 479].into_iter().enumerate() {
            canceller.played(&noise(1, size), n as i64);
            out += canceller.heard(&noise(2, size), n as i64).len();
        }
        let total = 500 + 33 + 160 + 1 + 479;
        assert_eq!(out, total / FRAME * FRAME);
        assert_eq!(canceller.capture.len(), total % FRAME);
    }
}
