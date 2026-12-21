//! [`ari_voice::wake_samples`] across the UniFFI boundary: the wake sample
//! recorder's take counter, level meter and too-quiet verdict, and the
//! directory its recordings are saved to and listed from. Audio crosses as
//! 16-bit little-endian bytes, as it does for the voice pipeline.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use ari_voice::wake_samples::{
    self, SampleBackground, SampleDistance, SampleProgress, SampleRecording, SampleSegment, SampleSummary,
};

use crate::voice_pipeline::{FfiVoiceError, samples};

#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiSampleDistance {
    Near,
    Mid,
    AcrossRoom,
}

impl From<FfiSampleDistance> for SampleDistance {
    fn from(d: FfiSampleDistance) -> Self {
        match d {
            FfiSampleDistance::Near => Self::Near,
            FfiSampleDistance::Mid => Self::Mid,
            FfiSampleDistance::AcrossRoom => Self::AcrossRoom,
        }
    }
}

impl From<SampleDistance> for FfiSampleDistance {
    fn from(d: SampleDistance) -> Self {
        match d {
            SampleDistance::Near => Self::Near,
            SampleDistance::Mid => Self::Mid,
            SampleDistance::AcrossRoom => Self::AcrossRoom,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiSampleBackground {
    Quiet,
    Television,
    Kitchen,
    Conversation,
    Music,
}

impl From<FfiSampleBackground> for SampleBackground {
    fn from(b: FfiSampleBackground) -> Self {
        match b {
            FfiSampleBackground::Quiet => Self::Quiet,
            FfiSampleBackground::Television => Self::Television,
            FfiSampleBackground::Kitchen => Self::Kitchen,
            FfiSampleBackground::Conversation => Self::Conversation,
            FfiSampleBackground::Music => Self::Music,
        }
    }
}

impl From<SampleBackground> for FfiSampleBackground {
    fn from(b: SampleBackground) -> Self {
        match b {
            SampleBackground::Quiet => Self::Quiet,
            SampleBackground::Television => Self::Television,
            SampleBackground::Kitchen => Self::Kitchen,
            SampleBackground::Conversation => Self::Conversation,
            SampleBackground::Music => Self::Music,
        }
    }
}

/// The conditions a recording was made under (`ari_voice::wake_samples::SampleSegment`).
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FfiWakeSampleSegment {
    pub set_name: String,
    pub phrase: String,
    pub room: String,
    pub distance: FfiSampleDistance,
    pub background: FfiSampleBackground,
}

impl From<FfiWakeSampleSegment> for SampleSegment {
    fn from(s: FfiWakeSampleSegment) -> Self {
        Self {
            set_name: s.set_name,
            phrase: s.phrase,
            room: s.room,
            distance: s.distance.into(),
            background: s.background.into(),
        }
    }
}

/// One saved recording (`ari_voice::wake_samples::SampleSummary`).
/// `distance` and `background` are `None` for a slug this build does not
/// know; the slug itself is always there.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FfiWakeSampleSummary {
    pub stem: String,
    pub set_name: String,
    pub room: String,
    pub distance_slug: String,
    pub background_slug: String,
    pub distance: Option<FfiSampleDistance>,
    pub background: Option<FfiSampleBackground>,
    pub duration_ms: i64,
    pub recorded_at_ms: i64,
    /// Milliseconds from the start of the recording; empty when unmarked.
    pub marks: Vec<i64>,
}

impl From<SampleSummary> for FfiWakeSampleSummary {
    fn from(s: SampleSummary) -> Self {
        Self {
            stem: s.stem,
            set_name: s.set_name,
            room: s.room,
            distance_slug: s.distance_slug,
            background_slug: s.background_slug,
            distance: s.distance.map(Into::into),
            background: s.background.map(Into::into),
            duration_ms: s.duration_ms,
            recorded_at_ms: s.recorded_at_ms,
            marks: s.marks,
        }
    }
}

/// Where a recording stands (`ari_voice::wake_samples::SampleProgress`).
#[derive(Debug, Clone, Copy, PartialEq, uniffi::Enum)]
pub enum FfiWakeSampleProgress {
    CountingDown {
        seconds_left: u32,
        level: f32,
    },
    Recording {
        elapsed_ms: i64,
        level: f32,
        takes: u32,
        marks: u32,
        loud_percent: u32,
        too_quiet: bool,
    },
}

impl From<SampleProgress> for FfiWakeSampleProgress {
    fn from(p: SampleProgress) -> Self {
        match p {
            SampleProgress::CountingDown { seconds_left, level } => Self::CountingDown { seconds_left, level },
            SampleProgress::Recording { elapsed_ms, level, takes, marks, loud_percent, too_quiet } => {
                Self::Recording { elapsed_ms, level, takes, marks, loud_percent, too_quiet }
            }
        }
    }
}

fn saved(wav: std::io::Result<Option<PathBuf>>) -> Result<Option<String>, FfiVoiceError> {
    wav.map(|wav| wav.map(|path| path.to_string_lossy().into_owned())).map_err(|e| e.to_string().into())
}

/// One recording in progress (`ari_voice::wake_samples::SampleRecording`).
/// Pushed from the thread reading the listen feed and marked from the UI's.
#[derive(uniffi::Object)]
pub struct FfiWakeSampleRecording {
    inner: Mutex<SampleRecording>,
}

#[uniffi::export]
impl FfiWakeSampleRecording {
    /// With `countdown`, the first ten seconds are heard but not kept.
    #[uniffi::constructor]
    pub fn new(countdown: bool) -> Arc<Self> {
        Arc::new(Self { inner: Mutex::new(SampleRecording::new(countdown)) })
    }

    /// Hear `pcm` and say where the recording stands.
    pub fn push(&self, pcm: Vec<u8>) -> FfiWakeSampleProgress {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).push(&samples(&pcm)).into()
    }

    /// Flag that a take was just spoken.
    pub fn mark(&self) {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).mark();
    }

    /// The ten minutes are up: stop and save.
    pub fn is_full(&self) -> bool {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).is_full()
    }

    /// Write what was kept, with its marks, as a recording made under
    /// `segment` in `dir`. The WAV's path, or `None` when nothing was kept.
    pub fn save(
        &self,
        dir: String,
        segment: FfiWakeSampleSegment,
        app_version: String,
    ) -> Result<Option<String>, FfiVoiceError> {
        let recording = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        saved(wake_samples::save_sample(
            Path::new(&dir),
            recording.pcm(),
            &segment.into(),
            recording.marks(),
            &app_version,
        ))
    }
}

/// Write audio recorded elsewhere, the sensitivity tuner's session, as a
/// recording made under `segment` in `dir`, with `marks` in milliseconds from
/// its start. The WAV's path, or `None` for empty audio.
#[uniffi::export]
pub fn save_wake_sample(
    dir: String,
    pcm: Vec<u8>,
    segment: FfiWakeSampleSegment,
    marks: Vec<i64>,
    app_version: String,
) -> Result<Option<String>, FfiVoiceError> {
    saved(wake_samples::save_sample(Path::new(&dir), &samples(&pcm), &segment.into(), &marks, &app_version))
}

/// Every recording in `dir`, newest first.
#[uniffi::export]
pub fn list_wake_samples(dir: String) -> Vec<FfiWakeSampleSummary> {
    wake_samples::list_samples(Path::new(&dir)).into_iter().map(Into::into).collect()
}
