//! The wake sample recorder, moved from ari-android's `WakeSampleRecorder.kt`
//! and `WakeSampleStore.kt`: deliberately recorded wake-phrase audio for the
//! held-out evaluation set a retrain is measured against (ari-android
//! `docs/superpowers/specs/2026-09-10-wake-word-retrain-design.md` §4).
//!
//! A recording is a position, not an utterance: the speaker says the phrase
//! several times without touching the device, and the recording is split into
//! takes off-device. The frontend reads the listen feed and pushes its audio
//! into a [`SampleRecording`], which keeps it, counts the takes and measures
//! the level for the screen, and says when it is full. [`save_sample`] writes
//! it with its sidecar and [`list_samples`] reads the directory back. The
//! frontend chooses the directory, and shares and clears it.
//!
//! Unlike the session's captures this is not a rolling diagnostic buffer: it
//! holds a recording session with a real person in it, which cannot be
//! reconstructed after the fact. The caps are therefore set far above any
//! plausible session rather than at a diagnostic's working size. Eviction here
//! would silently destroy the one thing the retrain cannot proceed without.

use std::cmp::Reverse;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use chrono::{DateTime, Local, TimeZone, Utc};

use crate::session::captures::{clip_stem, save_clip};
use crate::wake_log::iso_offset_date_time;

const SAMPLE_RATE: usize = 16_000;

/// The unit the audio is measured in, whatever size the frontend pushes it
/// in: 30 ms, Android's capture read, which the thresholds below were set on.
const FRAME: usize = 480;

/// Ten minutes, at which a recording stops on its own.
const MAX_RECORDING_SAMPLES: usize = 10 * 60 * SAMPLE_RATE;

/// The countdown, when it is on: time for the speaker to walk into position.
const COUNTDOWN_SAMPLES: usize = 10 * SAMPLE_RATE;

/// Silence on the level meter, in dBFS.
const FLOOR_DB: f64 = -60.0;

/// A frame at or above this level counts as speech, for the take counter and
/// the loudness share.
const SPEAKING_LEVEL: f32 = 0.25;

/// Quiet this long after speech ends a take.
const TAKE_GAP_SAMPLES: usize = SAMPLE_RATE * 300 / 1000;

/// Below this share of audio at speaking level, a recording is too quiet to
/// tell anybody anything. Usable recordings have run 15-53%; a living room
/// with the television on and nobody talking came back at 1%.
const QUIET_PERCENT: u32 = 10;

/// The too-quiet verdict waits this long: a recording is all quiet until
/// somebody speaks, and warning about that is just noise.
const QUIET_VERDICT_AFTER_MS: i64 = 20_000;

const SLUG_MAX_CHARS: usize = 24;

const MAX_FILES: usize = 500;
const MAX_BYTES: u64 = 500 * 1024 * 1024;

fn ms(samples: usize) -> i64 {
    (samples * 1000 / SAMPLE_RATE) as i64
}

/// How far the speaker stood from the device. Recorded in the sidecar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampleDistance {
    Near,
    Mid,
    AcrossRoom,
}

impl SampleDistance {
    /// Declaration order, which is the order a frontend offers them in.
    pub const ALL: [Self; 3] = [Self::Near, Self::Mid, Self::AcrossRoom];

    pub fn slug(self) -> &'static str {
        match self {
            Self::Near => "near",
            Self::Mid => "mid",
            Self::AcrossRoom => "across-room",
        }
    }

    pub fn from_slug(slug: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|d| d.slug() == slug)
    }
}

/// What else was making noise. Recorded in the sidecar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampleBackground {
    Quiet,
    Television,
    Kitchen,
    Conversation,
    Music,
}

impl SampleBackground {
    /// Declaration order, which is the order a frontend offers them in.
    pub const ALL: [Self; 5] = [Self::Quiet, Self::Television, Self::Kitchen, Self::Conversation, Self::Music];

    pub fn slug(self) -> &'static str {
        match self {
            Self::Quiet => "quiet",
            Self::Television => "tv",
            Self::Kitchen => "kitchen",
            Self::Conversation => "conversation",
            Self::Music => "music",
        }
    }

    pub fn from_slug(slug: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|b| b.slug() == slug)
    }
}

/// The conditions one continuous recording was made under.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SampleSegment {
    /// Whose voice: the set the recording belongs to.
    pub set_name: String,
    pub phrase: String,
    pub room: String,
    pub distance: SampleDistance,
    pub background: SampleBackground,
}

/// One saved recording, as a settings list shows it.
///
/// `distance` and `background` are `None` when the sidecar carries a slug
/// this build does not know: a recording made by a later version, most
/// likely. The raw slug is kept alongside so the row still says something
/// true instead of vanishing from a list whose whole job is to show what has
/// been captured.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SampleSummary {
    pub stem: String,
    pub set_name: String,
    pub room: String,
    pub distance_slug: String,
    pub background_slug: String,
    pub distance: Option<SampleDistance>,
    pub background: Option<SampleBackground>,
    pub duration_ms: i64,
    pub recorded_at_ms: i64,
    /// Milliseconds from the start of the recording; empty when unmarked.
    pub marks: Vec<i64>,
}

/// What a frontend shows while a recording runs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SampleProgress {
    /// Hearing the room while the speaker walks into position. Nothing is
    /// kept yet.
    CountingDown { seconds_left: u32, level: f32 },
    Recording {
        elapsed_ms: i64,
        /// The latest frame's loudness, 0 to 1.
        level: f32,
        /// Runs of speech-level audio heard so far, each ended by a gap of
        /// quiet. A guide for the speaker, not data: takes are split
        /// off-device.
        takes: u32,
        /// Takes the speaker has flagged with [`SampleRecording::mark`].
        marks: u32,
        /// Share of the recording so far at speaking level, as a whole
        /// percentage.
        ///
        /// A recording of a room too quiet to register tells nobody
        /// anything, and there is no way to tell from the level meter alone:
        /// a near-empty bar looks the same as a bar that is working. Ten
        /// minutes of a living room with the television on came back at 1%,
        /// against 15-53% for every recording that turned out to be usable.
        loud_percent: u32,
        /// Whether to warn that the recording is too quiet to be worth keeping.
        too_quiet: bool,
    },
}

/// One recording in progress. The frontend pushes the listen feed's audio in
/// as it arrives (16 kHz mono) and shows what each push returns; the
/// recording keeps the audio and stops taking it at ten minutes.
pub struct SampleRecording {
    /// Countdown audio still to be heard before anything is kept, in samples.
    countdown_left: usize,
    pcm: Vec<i16>,
    /// The samples since the last whole frame.
    frame: Vec<i16>,
    level: f32,
    takes: u32,
    in_take: bool,
    /// Quiet since the current take's last frame of speech, in samples.
    quiet: usize,
    frames: u64,
    loud_frames: u64,
    marks: Vec<i64>,
}

impl SampleRecording {
    /// With `countdown`, the first ten seconds are heard but not kept.
    pub fn new(countdown: bool) -> Self {
        Self {
            countdown_left: if countdown { COUNTDOWN_SAMPLES } else { 0 },
            pcm: Vec::new(),
            frame: Vec::with_capacity(FRAME),
            level: 0.0,
            takes: 0,
            in_take: false,
            quiet: 0,
            frames: 0,
            loud_frames: 0,
            marks: Vec::new(),
        }
    }

    /// Hear `chunk`, keeping it unless the countdown is still running, and
    /// say where the recording stands. Audio past the ten-minute cap is
    /// dropped.
    pub fn push(&mut self, chunk: &[i16]) -> SampleProgress {
        for &sample in chunk {
            if self.is_full() {
                break;
            }
            if self.countdown_left == 0 {
                self.pcm.push(sample);
            }
            self.frame.push(sample);
            if self.frame.len() == FRAME {
                self.measure_frame();
            }
        }
        self.progress()
    }

    /// Flag that a take was just spoken, at the audio heard so far. Optional:
    /// a recording with no marks is still usable, it just has to be split on
    /// energy alone. Ignored during the countdown and once the recording is
    /// full.
    ///
    /// The mark lands where the speaker tapped, which is shortly AFTER the
    /// phrase; the off-device split reads it as "a take ended near here"
    /// rather than as a start offset.
    pub fn mark(&mut self) {
        if self.countdown_left == 0 && !self.is_full() {
            self.marks.push(ms(self.pcm.len()));
        }
    }

    /// The ten minutes are up: the frontend stops and saves.
    pub fn is_full(&self) -> bool {
        self.pcm.len() >= MAX_RECORDING_SAMPLES
    }

    /// Everything kept, for [`save_sample`].
    pub fn pcm(&self) -> &[i16] {
        &self.pcm
    }

    /// The marks, in the order they were tapped, for [`save_sample`].
    pub fn marks(&self) -> &[i64] {
        &self.marks
    }

    fn measure_frame(&mut self) {
        self.level = level_of(&self.frame);
        self.frame.clear();
        if self.countdown_left > 0 {
            self.countdown_left = self.countdown_left.saturating_sub(FRAME);
            return;
        }
        self.frames += 1;
        if self.level >= SPEAKING_LEVEL {
            self.loud_frames += 1;
            self.quiet = 0;
            if !self.in_take {
                self.in_take = true;
                self.takes += 1;
            }
        } else if self.in_take {
            self.quiet += FRAME;
            if self.quiet >= TAKE_GAP_SAMPLES {
                self.in_take = false;
                self.quiet = 0;
            }
        }
    }

    fn progress(&self) -> SampleProgress {
        if self.countdown_left > 0 {
            let seconds_left = self.countdown_left.div_ceil(SAMPLE_RATE) as u32;
            return SampleProgress::CountingDown { seconds_left, level: self.level };
        }
        let elapsed_ms = ms(self.pcm.len());
        let loud_percent = (self.loud_frames * 100).checked_div(self.frames).unwrap_or(0) as u32;
        SampleProgress::Recording {
            elapsed_ms,
            level: self.level,
            takes: self.takes,
            marks: self.marks.len() as u32,
            loud_percent,
            too_quiet: elapsed_ms > QUIET_VERDICT_AFTER_MS && loud_percent < QUIET_PERCENT,
        }
    }
}

/// A frame's loudness as 0 to 1, mapped from its RMS in dBFS with
/// [`FLOOR_DB`] as silence. Drives the meter and the take counter, neither of
/// which is data: the recording is what gets kept, and takes are split
/// off-device where the thresholds can be chosen after hearing the room.
fn level_of(frame: &[i16]) -> f32 {
    let sum: f64 = frame.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    let rms = (sum / frame.len() as f64).sqrt();
    // Digital silence is minus infinity dB, which the clamp takes to 0.
    let db = 20.0 * (rms / f64::from(i16::MAX)).log10();
    ((db - FLOOR_DB) / -FLOOR_DB).clamp(0.0, 1.0) as f32
}

/// Filename-safe rendering of free text. Unicode-aware rather than
/// ASCII-only, so a non-English room or speaker name survives as itself
/// instead of collapsing to a row of dashes.
fn sample_slug(value: &str) -> String {
    let dashed: String =
        value.trim().to_lowercase().chars().map(|c| if c.is_alphanumeric() { c } else { '-' }).collect();
    let slug: String = dashed.trim_matches('-').chars().take(SLUG_MAX_CHARS).collect();
    if slug.is_empty() { "unnamed".into() } else { slug }
}

/// `sample-<zero-padded epoch ms>-<set>-<room>`: whose voice and where, on a
/// stem that sorts by time.
fn sample_stem(segment: &SampleSegment, timestamp_ms: i64) -> String {
    clip_stem("sample", timestamp_ms, &format!("{}-{}", sample_slug(&segment.set_name), sample_slug(&segment.room)))
}

/// `segment` as the clip's `.txt` sidecar: one `key: value` line per field,
/// matching the shape the other capture stores use so a directory of exports
/// greps and diffs cleanly.
///
/// `marks` are milliseconds from the start of the recording, one per take
/// the speaker flagged. They are the only record of how many times the
/// phrase was actually said: an energy split off-device cannot tell a take
/// from a cough, from the telly, or from somebody else in the room, so
/// without these every recall figure has a denominator nobody can defend.
fn sample_sidecar<Tz: TimeZone>(
    segment: &SampleSegment,
    timestamp_ms: i64,
    duration_ms: i64,
    marks: &[i64],
    app_version: &str,
    zone: &Tz,
) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "when: {}", iso_offset_date_time(timestamp_ms, zone));
    let _ = writeln!(out, "set: {}", segment.set_name);
    let _ = writeln!(out, "phrase: {}", segment.phrase);
    let _ = writeln!(out, "room: {}", segment.room);
    let _ = writeln!(out, "distance: {}", segment.distance.slug());
    let _ = writeln!(out, "background: {}", segment.background.slug());
    let _ = writeln!(out, "durationMs: {duration_ms}");
    // Omitted rather than left empty when nobody tapped the button: absence
    // means "no ground truth here", which is not the same claim as "zero takes".
    if !marks.is_empty() {
        let marks: Vec<String> = marks.iter().map(i64::to_string).collect();
        let _ = writeln!(out, "marks: {}", marks.join(","));
    }
    let _ = writeln!(out, "app: {app_version}");
    out
}

/// Read a sidecar back into a [`SampleSummary`]. The inverse of
/// [`sample_sidecar`]; the round trip is covered by a test, because a silent
/// drift between the two would empty the settings list without failing
/// anything.
fn parse_sample_sidecar(stem: &str, text: &str, fallback_ms: i64) -> SampleSummary {
    let fields: HashMap<&str, &str> =
        text.lines().filter_map(|line| line.split_once(": ")).filter(|(key, _)| !key.is_empty()).collect();
    let field = |key: &str| fields.get(key).copied().unwrap_or_default();
    let distance_slug = field("distance");
    let background_slug = field("background");
    SampleSummary {
        stem: stem.to_string(),
        set_name: field("set").to_string(),
        room: field("room").to_string(),
        distance_slug: distance_slug.to_string(),
        background_slug: background_slug.to_string(),
        distance: SampleDistance::from_slug(distance_slug),
        background: SampleBackground::from_slug(background_slug),
        duration_ms: field("durationMs").parse().unwrap_or(0),
        recorded_at_ms: DateTime::parse_from_rfc3339(field("when")).map_or(fallback_ms, |at| at.timestamp_millis()),
        marks: field("marks").split(',').filter_map(|mark| mark.trim().parse().ok()).collect(),
    }
}

/// Write `pcm` (16 kHz mono) as a recording made under `segment` in `dir`,
/// named for now and stamped in the local time zone, with `marks` in its
/// sidecar, then evict the oldest past the caps. `app_version` is the
/// frontend's own, for the sidecar. The WAV's path, or `None` for empty
/// audio, which writes nothing.
pub fn save_sample(
    dir: &Path,
    pcm: &[i16],
    segment: &SampleSegment,
    marks: &[i64],
    app_version: &str,
) -> io::Result<Option<PathBuf>> {
    write_sample(dir, pcm, segment, marks, app_version, Utc::now().timestamp_millis(), &Local)
}

fn write_sample<Tz: TimeZone>(
    dir: &Path,
    pcm: &[i16],
    segment: &SampleSegment,
    marks: &[i64],
    app_version: &str,
    timestamp_ms: i64,
    zone: &Tz,
) -> io::Result<Option<PathBuf>> {
    if pcm.is_empty() {
        return Ok(None);
    }
    let stem = sample_stem(segment, timestamp_ms);
    let sidecar = sample_sidecar(segment, timestamp_ms, ms(pcm.len()), marks, app_version, zone);
    save_clip(dir, &stem, pcm, &sidecar, MAX_FILES, MAX_BYTES)?;
    Ok(Some(dir.join(format!("{stem}.wav"))))
}

/// Every recording in `dir`, newest first, for a settings list. A sidecar
/// without a readable timestamp is placed by its file's modified time.
pub fn list_samples(dir: &Path) -> Vec<SampleSummary> {
    let Ok(entries) = fs::read_dir(dir) else { return Vec::new() };
    let mut sidecars: Vec<PathBuf> = entries
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "txt"))
        .collect();
    sidecars.sort();
    let mut samples: Vec<SampleSummary> = sidecars
        .iter()
        .filter_map(|path| {
            // A save running alongside can evict a pair between the listing
            // and the read; that recording is simply gone from the list.
            let text = fs::read_to_string(path).ok()?;
            let stem = path.file_stem()?.to_string_lossy();
            Some(parse_sample_sidecar(&stem, &text, modified_ms(path)))
        })
        .collect();
    samples.sort_by_key(|s| Reverse(s.recorded_at_ms));
    samples
}

fn modified_ms(path: &Path) -> i64 {
    fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|at| at.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |since| since.as_millis() as i64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::FixedOffset;
    use std::time::{Duration, SystemTime};

    const LOUD: i16 = 3_000;
    const QUIET: i16 = 10;

    fn frames(count: usize, value: i16) -> Vec<i16> {
        vec![value; count * FRAME]
    }

    fn pushed(recording: &mut SampleRecording, parts: &[(usize, i16)]) -> SampleProgress {
        let mut progress = recording.push(&[]);
        for &(count, value) in parts {
            progress = recording.push(&frames(count, value));
        }
        progress
    }

    fn takes(progress: SampleProgress) -> u32 {
        match progress {
            SampleProgress::Recording { takes, .. } => takes,
            SampleProgress::CountingDown { .. } => panic!("still counting down"),
        }
    }

    fn loud_percent(progress: SampleProgress) -> u32 {
        match progress {
            SampleProgress::Recording { loud_percent, .. } => loud_percent,
            SampleProgress::CountingDown { .. } => panic!("still counting down"),
        }
    }

    fn too_quiet(progress: SampleProgress) -> bool {
        match progress {
            SampleProgress::Recording { too_quiet, .. } => too_quiet,
            SampleProgress::CountingDown { .. } => panic!("still counting down"),
        }
    }

    #[test]
    fn the_level_runs_from_sixty_db_down_to_full_scale() {
        assert_eq!(level_of(&[i16::MAX; FRAME]), 1.0);
        assert_eq!(level_of(&[0; FRAME]), 0.0);
        // -90 dB, below the floor.
        assert_eq!(level_of(&[1; FRAME]), 0.0);
        // 1036 is -30 dBFS, halfway up the meter, whichever way it swings.
        assert!((level_of(&[1_036; FRAME]) - 0.5).abs() < 1e-3);
        assert_eq!(level_of(&[-1_036; FRAME]), level_of(&[1_036; FRAME]));
    }

    #[test]
    fn a_take_is_a_run_of_speech_ended_by_quiet() {
        let mut recording = SampleRecording::new(false);
        assert_eq!(takes(pushed(&mut recording, &[(10, LOUD), (20, QUIET)])), 1);
        assert_eq!(takes(pushed(&mut recording, &[(10, LOUD), (20, QUIET)])), 2);
    }

    #[test]
    fn quiet_shorter_than_the_gap_does_not_split_a_take() {
        // Nine frames are 270 ms, ten are 300.
        let mut dip = SampleRecording::new(false);
        assert_eq!(takes(pushed(&mut dip, &[(5, LOUD), (9, QUIET), (5, LOUD)])), 1);
        let mut gap = SampleRecording::new(false);
        assert_eq!(takes(pushed(&mut gap, &[(5, LOUD), (10, QUIET), (5, LOUD)])), 2);
    }

    #[test]
    fn what_is_heard_does_not_depend_on_how_the_audio_is_chunked() {
        let mut audio = frames(5, LOUD);
        audio.extend(frames(12, QUIET));
        audio.extend(frames(3, LOUD));
        audio.extend(vec![LOUD; 100]);
        let mut whole = SampleRecording::new(false);
        let expected = whole.push(&audio);
        for size in [480, 1_024, 7] {
            let mut chunked = SampleRecording::new(false);
            let mut progress = chunked.push(&[]);
            for chunk in audio.chunks(size) {
                progress = chunked.push(chunk);
            }
            assert_eq!(progress, expected, "pushed {size} at a time");
            assert_eq!(chunked.pcm(), whole.pcm());
        }
        assert_eq!(
            expected,
            SampleProgress::Recording {
                elapsed_ms: 606,
                level: level_of(&[LOUD; FRAME]),
                takes: 2,
                marks: 0,
                loud_percent: 40,
                too_quiet: false,
            }
        );
    }

    #[test]
    fn loudness_is_the_share_of_frames_at_speaking_level() {
        let mut most = SampleRecording::new(false);
        assert_eq!(loud_percent(pushed(&mut most, &[(3, LOUD), (1, QUIET)])), 75);
        let mut third = SampleRecording::new(false);
        assert_eq!(loud_percent(pushed(&mut third, &[(1, LOUD), (2, QUIET)])), 33);
        assert_eq!(loud_percent(SampleRecording::new(false).push(&[])), 0);
    }

    #[test]
    fn the_too_quiet_verdict_waits_twenty_seconds() {
        let mut recording = SampleRecording::new(false);
        // 666 frames are 19,980 ms; the 667th takes it to 20,010.
        assert!(!too_quiet(pushed(&mut recording, &[(666, QUIET)])));
        assert!(too_quiet(pushed(&mut recording, &[(1, QUIET)])));
    }

    #[test]
    fn ten_percent_at_speaking_level_is_loud_enough() {
        let mut enough = SampleRecording::new(false);
        assert!(!too_quiet(pushed(&mut enough, &[(70, LOUD), (630, QUIET)])));
        let mut short = SampleRecording::new(false);
        assert!(too_quiet(pushed(&mut short, &[(69, LOUD), (631, QUIET)])));
    }

    #[test]
    fn the_countdown_keeps_nothing_and_counts_whole_seconds_down() {
        let mut recording = SampleRecording::new(true);
        assert_eq!(recording.push(&[]), SampleProgress::CountingDown { seconds_left: 10, level: 0.0 });
        // 299 frames leave 1,030 ms, 300 leave exactly one second.
        assert_eq!(
            pushed(&mut recording, &[(299, QUIET)]),
            SampleProgress::CountingDown { seconds_left: 2, level: 0.0 }
        );
        assert_eq!(
            pushed(&mut recording, &[(1, LOUD)]),
            SampleProgress::CountingDown { seconds_left: 1, level: level_of(&[LOUD; FRAME]) }
        );
        // The countdown runs in whole frames: 334 of them cover the ten seconds.
        let progress = pushed(&mut recording, &[(34, LOUD)]);
        assert!(recording.pcm().is_empty());
        assert_eq!(takes(progress), 0);
        assert_eq!(loud_percent(progress), 0);
        pushed(&mut recording, &[(1, LOUD)]);
        assert_eq!(recording.pcm().len(), FRAME);
    }

    #[test]
    fn marks_are_the_audio_heard_so_far_and_wait_for_the_countdown() {
        let mut recording = SampleRecording::new(true);
        recording.mark();
        pushed(&mut recording, &[(334, QUIET)]);
        recording.push(&vec![QUIET; SAMPLE_RATE]);
        recording.mark();
        let progress = recording.push(&vec![QUIET; SAMPLE_RATE]);
        recording.mark();
        assert_eq!(recording.marks(), [1_000, 2_000]);
        assert!(matches!(progress, SampleProgress::Recording { marks: 1, .. }));
        assert!(matches!(recording.push(&[]), SampleProgress::Recording { marks: 2, .. }));
    }

    #[test]
    fn a_recording_stops_taking_audio_at_ten_minutes() {
        let mut recording = SampleRecording::new(false);
        recording.push(&vec![QUIET; MAX_RECORDING_SAMPLES - 1]);
        assert!(!recording.is_full());
        let progress = recording.push(&frames(2, QUIET));
        assert!(recording.is_full());
        assert_eq!(recording.pcm().len(), MAX_RECORDING_SAMPLES);
        assert!(matches!(progress, SampleProgress::Recording { elapsed_ms: 600_000, .. }));
        recording.mark();
        assert!(recording.marks().is_empty());
    }

    fn segment() -> SampleSegment {
        SampleSegment {
            set_name: "Gail".into(),
            phrase: "Hey Ari".into(),
            room: "Living Room".into(),
            distance: SampleDistance::AcrossRoom,
            background: SampleBackground::Television,
        }
    }

    fn sidecar(marks: &[i64]) -> String {
        sample_sidecar(&segment(), 1_000, 94_200, marks, "1.2.3", &Utc)
    }

    #[test]
    fn the_conditions_are_stored_as_these_slugs() {
        assert_eq!(SampleDistance::ALL.map(SampleDistance::slug), ["near", "mid", "across-room"]);
        assert_eq!(SampleBackground::ALL.map(SampleBackground::slug), ["quiet", "tv", "kitchen", "conversation", "music"]);
        for distance in SampleDistance::ALL {
            assert_eq!(SampleDistance::from_slug(distance.slug()), Some(distance));
        }
        for background in SampleBackground::ALL {
            assert_eq!(SampleBackground::from_slug(background.slug()), Some(background));
        }
    }

    #[test]
    fn the_sidecar_records_every_condition_the_split_needs() {
        assert_eq!(
            sidecar(&[1_200, 5_400]),
            "when: 1970-01-01T00:00:01Z\n\
             set: Gail\n\
             phrase: Hey Ari\n\
             room: Living Room\n\
             distance: across-room\n\
             background: tv\n\
             durationMs: 94200\n\
             marks: 1200,5400\n\
             app: 1.2.3\n"
        );
    }

    #[test]
    fn an_unmarked_recording_writes_no_marks_line_at_all() {
        // Not "marks: " with nothing after it: a reader has to be able to tell
        // "nobody tapped the button" from "the speaker said it zero times".
        let sidecar = sidecar(&[]);
        assert!(!sidecar.contains("marks"));
        assert!(parse_sample_sidecar("sample-x", &sidecar, 0).marks.is_empty());
    }

    #[test]
    fn marks_survive_the_round_trip_in_the_order_they_were_tapped() {
        assert_eq!(parse_sample_sidecar("sample-x", &sidecar(&[9_000, 1_200]), 0).marks, [9_000, 1_200]);
    }

    #[test]
    fn the_slug_lowercases_and_replaces_everything_that_is_not_a_letter_or_digit() {
        assert_eq!(sample_slug("Living Room"), "living-room");
        assert_eq!(sample_slug("  Gail  "), "gail");
        assert_eq!(sample_slug("Kid's Bedroom"), "kid-s-bedroom");
    }

    #[test]
    fn the_slug_keeps_non_ascii_letters_rather_than_collapsing_them_to_dashes() {
        assert_eq!(sample_slug("Cucina però"), "cucina-però");
    }

    #[test]
    fn the_slug_never_yields_an_empty_stem_and_never_leads_or_trails_with_a_dash() {
        assert_eq!(sample_slug(""), "unnamed");
        assert_eq!(sample_slug("!!!"), "unnamed");
        assert_eq!(sample_slug("--Hall--"), "hall");
    }

    #[test]
    fn the_slug_is_capped_so_one_long_room_name_cannot_dominate_the_filename() {
        assert_eq!(sample_slug(&"a".repeat(80)), "a".repeat(24));
    }

    #[test]
    fn the_stem_names_the_set_and_the_room_after_a_fixed_width_time() {
        assert_eq!(sample_stem(&segment(), 1_000), "sample-00000000000001000-gail-living-room");
    }

    #[test]
    fn a_sidecar_parses_back_into_the_summary_the_settings_list_shows() {
        assert_eq!(
            parse_sample_sidecar("sample-x", &sidecar(&[]), 0),
            SampleSummary {
                stem: "sample-x".into(),
                set_name: "Gail".into(),
                room: "Living Room".into(),
                distance_slug: "across-room".into(),
                background_slug: "tv".into(),
                distance: Some(SampleDistance::AcrossRoom),
                background: Some(SampleBackground::Television),
                duration_ms: 94_200,
                recorded_at_ms: 1_000,
                marks: Vec::new(),
            }
        );
    }

    #[test]
    fn a_time_written_in_a_local_zone_reads_back_as_the_same_instant() {
        let malta_summer = FixedOffset::east_opt(2 * 3600).unwrap();
        let sidecar = sample_sidecar(&segment(), 1_785_230_130_500, 1, &[], "1.2.3", &malta_summer);
        assert!(sidecar.starts_with("when: 2026-07-28T11:15:30.5+02:00\n"));
        assert_eq!(parse_sample_sidecar("sample-x", &sidecar, 0).recorded_at_ms, 1_785_230_130_500);
    }

    #[test]
    fn an_unknown_condition_keeps_its_slug_instead_of_vanishing_from_the_list() {
        let sidecar = sidecar(&[]).replace("distance: across-room", "distance: from-the-garden");
        let summary = parse_sample_sidecar("sample-x", &sidecar, 0);
        assert_eq!(summary.distance, None);
        assert_eq!(summary.distance_slug, "from-the-garden");
        assert_eq!(summary.set_name, "Gail");
    }

    #[test]
    fn a_sidecar_with_no_timestamp_falls_back_to_the_files_own_time() {
        let summary = parse_sample_sidecar("sample-x", "set: Gail\n", 4_242);
        assert_eq!(summary.recorded_at_ms, 4_242);
        assert_eq!(summary.duration_ms, 0);
    }

    fn names(dir: &Path) -> Vec<String> {
        let Ok(entries) = fs::read_dir(dir) else { return Vec::new() };
        let mut names: Vec<String> = entries.map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        names.sort();
        names
    }

    #[test]
    fn a_saved_recording_is_a_wav_and_a_sidecar_timed_by_its_audio() {
        let dir = tempfile::tempdir().unwrap();
        let wav = write_sample(dir.path(), &[100; 24_000], &segment(), &[700], "1.2.3", 1_000, &Utc).unwrap();
        assert_eq!(wav, Some(dir.path().join("sample-00000000000001000-gail-living-room.wav")));
        assert_eq!(
            names(dir.path()),
            ["sample-00000000000001000-gail-living-room.txt", "sample-00000000000001000-gail-living-room.wav"]
        );
        // 44 header bytes and 48,000 of samples.
        assert_eq!(fs::metadata(wav.unwrap()).unwrap().len(), 48_044);
        let sidecar = fs::read_to_string(dir.path().join("sample-00000000000001000-gail-living-room.txt")).unwrap();
        assert_eq!(sidecar, sample_sidecar(&segment(), 1_000, 1_500, &[700], "1.2.3", &Utc));
    }

    #[test]
    fn empty_audio_writes_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let samples = dir.path().join("wake-samples");
        assert_eq!(write_sample(&samples, &[], &segment(), &[], "1.2.3", 1_000, &Utc).unwrap(), None);
        assert!(!samples.exists());
    }

    #[test]
    fn the_list_reads_every_sidecar_newest_first() {
        let dir = tempfile::tempdir().unwrap();
        for (at, room) in [(1_000, "Hall"), (3_000, "Kitchen"), (2_000, "Garden")] {
            let segment = SampleSegment { room: room.into(), ..segment() };
            write_sample(dir.path(), &[100; 160], &segment, &[], "1.2.3", at, &Utc).unwrap();
        }
        let listed: Vec<(i64, String, i64)> =
            list_samples(dir.path()).into_iter().map(|s| (s.recorded_at_ms, s.stem, s.duration_ms)).collect();
        assert_eq!(
            listed,
            [
                (3_000, "sample-00000000000003000-gail-kitchen".to_string(), 10),
                (2_000, "sample-00000000000002000-gail-garden".to_string(), 10),
                (1_000, "sample-00000000000001000-gail-hall".to_string(), 10),
            ]
        );
    }

    #[test]
    fn a_listed_sidecar_with_no_timestamp_takes_its_files_modified_time() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sample-x.txt");
        fs::write(&path, "set: Gail\n").unwrap();
        let file = fs::File::options().write(true).open(&path).unwrap();
        file.set_modified(SystemTime::UNIX_EPOCH + Duration::from_millis(4_242)).unwrap();
        let listed = list_samples(dir.path());
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].stem, "sample-x");
        assert_eq!(listed[0].recorded_at_ms, 4_242);
    }

    #[test]
    fn a_missing_directory_lists_nothing() {
        let dir = tempfile::tempdir().unwrap();
        assert!(list_samples(&dir.path().join("wake-samples")).is_empty());
    }

    #[test]
    fn the_store_holds_five_hundred_recordings_before_it_evicts() {
        let dir = tempfile::tempdir().unwrap();
        for at in 1..=MAX_FILES as i64 {
            write_sample(dir.path(), &[100], &segment(), &[], "1.2.3", at, &Utc).unwrap();
        }
        assert_eq!(list_samples(dir.path()).len(), 500);
        write_sample(dir.path(), &[100], &segment(), &[], "1.2.3", 501, &Utc).unwrap();
        let listed = list_samples(dir.path());
        assert_eq!(listed.len(), 500);
        assert_eq!(listed.last().unwrap().stem, "sample-00000000000000002-gail-living-room");
    }
}
