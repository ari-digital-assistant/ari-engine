//! [`ari_voice::contrib`] across the UniFFI boundary: which recordings may be
//! shared to help train Ari, and the runs that send and erase them.

use std::path::Path;
use std::sync::Arc;

use ari_voice::contrib::{self, Category, Choices, ContribHost, DeleteOutcome, SweepOutcome};
use ari_voice::pipeline::LogLevel;

use crate::FfiLogLevel;

#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiContribCategory {
    Wake,
    FalseTrigger,
    Command,
}

impl From<FfiContribCategory> for Category {
    fn from(category: FfiContribCategory) -> Self {
        match category {
            FfiContribCategory::Wake => Self::Wake,
            FfiContribCategory::FalseTrigger => Self::FalseTrigger,
            FfiContribCategory::Command => Self::Command,
        }
    }
}

/// Which categories are kept, or shared ([`Choices`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Record)]
pub struct FfiRecordingChoices {
    #[uniffi(default = false)]
    pub wake: bool,
    #[uniffi(default = false)]
    pub false_trigger: bool,
    #[uniffi(default = false)]
    pub command: bool,
    #[uniffi(default = false)]
    pub everything: bool,
}

impl From<FfiRecordingChoices> for Choices {
    fn from(c: FfiRecordingChoices) -> Self {
        Self { wake: c.wake, false_trigger: c.false_trigger, command: c.command, everything: c.everything }
    }
}

#[uniffi::export]
impl FfiRecordingChoices {
    /// See [`Choices::covers`].
    pub fn covers(&self, category: FfiContribCategory) -> bool {
        Choices::from(*self).covers(category.into())
    }

    /// See [`Choices::is_empty`].
    pub fn is_empty(&self) -> bool {
        Choices::from(*self).is_empty()
    }
}

/// What sharing needs from the app ([`ContribHost`]). Called on the thread
/// that called [`contrib_seal`] or [`contrib_sweep`], which waits for each
/// call to return.
#[uniffi::export(with_foreign)]
pub trait FfiContribHost: Send + Sync {
    /// The contributor's anonymous id, minted and kept the first time it is
    /// asked for.
    fn contributor_id(&self) -> String;
    fn watermark(&self, dir_name: String) -> Option<String>;
    fn set_watermark(&self, dir_name: String, stem: String);
    /// Something reached the corpus, so there is now something to delete.
    fn shared(&self);
    fn log(&self, level: FfiLogLevel, message: String);
}

struct ForeignContribHost(Arc<dyn FfiContribHost>);

impl ContribHost for ForeignContribHost {
    fn contributor_id(&self) -> String {
        self.0.contributor_id()
    }
    fn watermark(&self, dir_name: &str) -> Option<String> {
        self.0.watermark(dir_name.to_string())
    }
    fn set_watermark(&self, dir_name: &str, stem: &str) {
        self.0.set_watermark(dir_name.to_string(), stem.to_string());
    }
    fn shared(&self) {
        self.0.shared();
    }
    fn log(&self, level: LogLevel, message: &str) {
        let level = match level {
            LogLevel::Debug => FfiLogLevel::Debug,
            LogLevel::Info => FfiLogLevel::Info,
            LogLevel::Warn => FfiLogLevel::Warn,
        };
        self.0.log(level, message.to_string());
    }
}

/// See [`SweepOutcome`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiSweepOutcome {
    Idle,
    Sent { clips: u32 },
    Retry,
}

/// See [`DeleteOutcome`].
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Enum)]
pub enum FfiDeleteOutcome {
    Erased { files: u64 },
    Refused { reason: String },
    Failed { reason: String },
}

/// Seal the capture directories under `files_dir` that `enabled` covers
/// ([`contrib::seal`]). Call it as a share switch goes on, before the switch
/// is saved: a run that raced the save would find no watermark and send the
/// whole directory.
#[uniffi::export]
pub fn contrib_seal(files_dir: String, enabled: FfiRecordingChoices, host: Arc<dyn FfiContribHost>) {
    contrib::seal(Path::new(&files_dir), &enabled.into(), &ForeignContribHost(host));
}

/// Send what is new under `files_dir` in every category both kept and shared
/// ([`contrib::sweep`]). Blocking, network included.
#[uniffi::export]
pub fn contrib_sweep(
    files_dir: String,
    keep: FfiRecordingChoices,
    share: FfiRecordingChoices,
    locale: String,
    host: Arc<dyn FfiContribHost>,
) -> FfiSweepOutcome {
    match contrib::sweep(Path::new(&files_dir), &keep.into(), &share.into(), &locale, &ForeignContribHost(host)) {
        SweepOutcome::Idle => FfiSweepOutcome::Idle,
        SweepOutcome::Sent(clips) => FfiSweepOutcome::Sent { clips: clips as u32 },
        SweepOutcome::Retry => FfiSweepOutcome::Retry,
    }
}

/// Erase everything shared under `contributor_id` ([`contrib::delete_all`]).
/// Blocking, network included.
#[uniffi::export]
pub fn contrib_delete_all(contributor_id: String) -> FfiDeleteOutcome {
    match contrib::delete_all(&contributor_id) {
        DeleteOutcome::Erased(files) => FfiDeleteOutcome::Erased { files },
        DeleteOutcome::Refused(reason) => FfiDeleteOutcome::Refused { reason },
        DeleteOutcome::Failed(reason) => FfiDeleteOutcome::Failed { reason },
    }
}

/// See [`contrib::parse_contributor_code`].
#[uniffi::export]
pub fn contrib_parse_contributor_code(code: String) -> Option<String> {
    contrib::parse_contributor_code(&code)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_choices_cross_with_the_everything_umbrella() {
        let wake = FfiRecordingChoices { wake: true, false_trigger: false, command: false, everything: false };
        let everything = FfiRecordingChoices { everything: true, ..wake };

        assert!(wake.covers(FfiContribCategory::Wake));
        assert!(!wake.covers(FfiContribCategory::FalseTrigger));
        assert!(everything.covers(FfiContribCategory::Command));
        assert!(!wake.is_empty());
        assert!(FfiRecordingChoices { wake: false, ..wake }.is_empty());
    }

    #[test]
    fn a_contributor_code_crosses_normalised_or_not_at_all() {
        assert_eq!(
            contrib_parse_contributor_code(" 8B1D4E70-9C2A-4F31-8E55-0D6A7B9C1E23 ".into()).as_deref(),
            Some("8b1d4e70-9c2a-4f31-8e55-0d6a7b9c1e23")
        );
        assert_eq!(contrib_parse_contributor_code("8b1d4e70".into()), None);
    }
}
