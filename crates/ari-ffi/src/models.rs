//! [`ari_voice::stt_models`], [`ari_core::llm_models`],
//! [`ari_core::model_manifest`] and [`ari_core::model_updates`] across the
//! UniFFI boundary: the speech-to-text models on offer, which serves which
//! language, the on-device assistant's models, the manifests models are
//! downloaded by, and which of them are updates.

use ari_core::llm_models::{self, LlmModel};
use ari_core::model_manifest::{ManifestFile, ModelManifest};
use ari_core::model_memory::{MemoryFit, PHONE};
use ari_core::model_updates;
use ari_voice::stt_models::{self, SttModel};
use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FfiSttModel {
    pub id: String,
    pub total_bytes: i64,
    pub encoder_file: String,
    pub decoder_file: String,
    pub joiner_file: Option<String>,
    pub tokens_file: String,
    pub base_url: String,
    pub model_type: String,
    pub manifest_url: String,
}

impl From<SttModel> for FfiSttModel {
    fn from(m: SttModel) -> Self {
        Self {
            id: m.id.to_string(),
            total_bytes: m.total_bytes as i64,
            encoder_file: m.encoder_file.to_string(),
            decoder_file: m.decoder_file.to_string(),
            joiner_file: m.joiner_file.map(str::to_string),
            tokens_file: m.tokens_file.to_string(),
            base_url: m.base_url.to_string(),
            model_type: m.model_type.to_string(),
            manifest_url: m.manifest_url.to_string(),
        }
    }
}

/// Every speech-to-text model offered.
#[uniffi::export]
pub fn stt_models() -> Vec<FfiSttModel> {
    stt_models::ALL.into_iter().map(Into::into).collect()
}

/// The models that can transcribe `locale`, recommended first.
#[uniffi::export]
pub fn stt_on_device_choices(locale: String) -> Vec<FfiSttModel> {
    stt_models::on_device_choices(&locale).into_iter().map(Into::into).collect()
}

/// The model for `locale`: `current` while it serves it, else the
/// recommended one.
#[uniffi::export]
pub fn stt_on_device_for(locale: String, current: Option<String>) -> FfiSttModel {
    stt_models::on_device_for(&locale, current.as_deref()).into()
}

/// Model ids no longer offered, which an install has to move off.
#[uniffi::export]
pub fn stt_retired_ids() -> Vec<String> {
    stt_models::RETIRED_IDS.iter().map(|id| id.to_string()).collect()
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FfiLlmModel {
    pub id: String,
    pub tier: String,
    pub total_bytes: i64,
    pub installed_bytes: i64,
    pub runtime_bytes: i64,
    pub file_name: String,
    pub download_url: String,
    pub manifest_url: String,
    pub speed: u8,
    pub accuracy: u8,
    pub legacy_file_name: Option<String>,
}

impl From<LlmModel> for FfiLlmModel {
    fn from(m: LlmModel) -> Self {
        Self {
            id: m.id.to_string(),
            tier: m.tier.to_string(),
            total_bytes: m.total_bytes as i64,
            installed_bytes: m.installed_bytes as i64,
            runtime_bytes: m.runtime_bytes as i64,
            file_name: m.file_name.to_string(),
            download_url: m.download_url.to_string(),
            manifest_url: m.manifest_url.to_string(),
            speed: m.speed,
            accuracy: m.accuracy,
            legacy_file_name: m.legacy_file_name.map(str::to_string),
        }
    }
}

/// Every model the on-device assistant offers, smallest tier first.
#[uniffi::export]
pub fn llm_models() -> Vec<FfiLlmModel> {
    llm_models::ALL.into_iter().map(Into::into).collect()
}

/// How an on-device model suits the phone's memory
/// ([`ari_core::model_memory`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiMemoryFit {
    Fits,
    Tight,
    TooBig,
}

impl From<MemoryFit> for FfiMemoryFit {
    fn from(fit: MemoryFit) -> Self {
        match fit {
            MemoryFit::Fits => Self::Fits,
            MemoryFit::Tight => Self::Tight,
            MemoryFit::TooBig => Self::TooBig,
        }
    }
}

/// The memory the phone was sold with, in GB, from the total Android
/// reports (`ActivityManager.MemoryInfo.totalMem`); `None` when unknown.
#[uniffi::export]
pub fn phone_memory_gb(total_bytes: i64) -> Option<u32> {
    PHONE.sold_gb(u64::try_from(total_bytes).unwrap_or(0))
}

/// How model `model_id` suits a phone of `phone_gb`; `None` for an id the
/// engine doesn't offer.
#[uniffi::export]
pub fn phone_memory_fit(model_id: String, phone_gb: u32) -> Option<FfiMemoryFit> {
    llm_models::by_id(&model_id).map(|model| PHONE.fit(&model, phone_gb).into())
}

/// The smallest phone, in GB, that model `model_id` isn't too big for.
#[uniffi::export]
pub fn phone_memory_minimum_gb(model_id: String) -> Option<u32> {
    llm_models::by_id(&model_id).map(|model| PHONE.minimum_gb(&model))
}

/// The id of the most capable model that fits a phone of `phone_gb`
/// comfortably, or `None` when none does.
#[uniffi::export]
pub fn phone_recommended_model(phone_gb: u32) -> Option<String> {
    PHONE.recommended(phone_gb).map(|model| model.id.to_string())
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FfiModelManifest {
    pub version: String,
    pub released_at: Option<String>,
    pub files: Vec<FfiManifestFile>,
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FfiManifestFile {
    pub name: String,
    pub url: String,
    pub sha256: String,
    pub size_bytes: i64,
}

#[derive(Debug, Error, uniffi::Error)]
#[uniffi(flat_error)]
pub enum FfiManifestError {
    #[error("model manifest: {message}")]
    Invalid { message: String },
}

impl From<ManifestFile> for FfiManifestFile {
    fn from(f: ManifestFile) -> Self {
        Self { name: f.name, url: f.url, sha256: f.sha256, size_bytes: f.size_bytes as i64 }
    }
}

/// The model manifest in `json` ([`ari_core::model_manifest`]).
#[uniffi::export]
pub fn parse_model_manifest(json: String) -> Result<FfiModelManifest, FfiManifestError> {
    let manifest = ModelManifest::parse(&json).map_err(|e| FfiManifestError::Invalid { message: e.0 })?;
    Ok(FfiModelManifest {
        version: manifest.version,
        released_at: manifest.released_at,
        files: manifest.files.into_iter().map(Into::into).collect(),
    })
}

/// A file of an installed model, as its record lists it.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FfiInstalledFile {
    pub name: String,
    pub sha256: String,
}

/// The record to keep beside a model installed at `version`
/// ([`ari_core::model_updates::record`]).
#[uniffi::export]
pub fn installed_model_record(version: String, files: Vec<FfiInstalledFile>) -> String {
    model_updates::record(&version, files.iter().map(|f| (f.name.as_str(), f.sha256.as_str())))
}

/// The version a model's record says is installed, `unknown` without one.
#[uniffi::export]
pub fn installed_model_version(record: Option<String>) -> String {
    model_updates::installed_version(record.as_deref())
}

/// Whether a manifest at `available` is an update for a model at `installed`,
/// unless the user skipped it.
#[uniffi::export]
pub fn is_model_update(available: String, installed: String, skipped: Option<String>) -> bool {
    model_updates::is_update(&available, &installed, skipped.as_deref())
}

/// An update waiting: a model's or a skill's id, and the version on offer.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FfiPendingUpdate {
    pub id: String,
    pub available_version: String,
}

/// The updates waiting as one key, the same in any order, to remember which
/// the user has been told about ([`ari_core::model_updates::pending_key`]).
#[uniffi::export]
pub fn pending_updates_key(pending: Vec<FfiPendingUpdate>) -> String {
    model_updates::pending_key(pending.iter().map(|p| (p.id.as_str(), p.available_version.as_str())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_models_cross_with_their_files_and_sizes() {
        let models = stt_models();
        assert_eq!(
            models.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
            ["kroko-2025-08-06", "parakeet-ultra-int8-2026-11", "whisper-turbo-int8-2024-09"]
        );
        assert_eq!(models[2].joiner_file, None);
        assert_eq!(models[2].total_bytes, 1_037_000_000);
        assert_eq!(stt_on_device_for("it".into(), Some("kroko-2025-08-06".into())).id, "parakeet-ultra-int8-2026-11");
        assert_eq!(stt_on_device_choices("en-GB".into()).len(), 2);
        assert_eq!(stt_retired_ids(), ["nemotron-0.6b-int8-2026-01-14"]);
    }

    #[test]
    fn the_assistant_models_cross_with_their_tiers_and_figures() {
        let models = llm_models();
        assert_eq!(
            models.iter().map(|m| (m.id.as_str(), m.tier.as_str())).collect::<Vec<_>>(),
            [("gemma3-1b-q4", "small"), ("gemma4-e2b-q4", "medium"), ("gemma4-e4b-q4", "large")]
        );
        assert_eq!(models[2].runtime_bytes, 3_145_000_000);
        assert_eq!((models[2].speed, models[2].accuracy), (2, 5));
        assert_eq!(models[1].legacy_file_name.as_deref(), Some("gemma-4-E2B-it-Q4_K_M.gguf"));
    }

    #[test]
    fn a_manifest_crosses_or_says_why_not() {
        let manifest =
            parse_model_manifest(r#"{"version":"2","url":"https://h/a.onnx","sha256":"s","size_bytes":5}"#.into())
                .unwrap();
        assert_eq!(manifest.files[0].name, "a.onnx");
        assert_eq!(manifest.files[0].size_bytes, 5);
        assert!(matches!(parse_model_manifest("{}".into()), Err(FfiManifestError::Invalid { .. })));
    }

    #[test]
    fn an_installed_model_s_record_and_updates_cross() {
        let files = vec![FfiInstalledFile { name: "tokens.txt".into(), sha256: "bb".into() }];
        let record = installed_model_record("1".into(), files);
        assert_eq!(installed_model_version(Some(record)), "1");
        assert_eq!(installed_model_version(None), "unknown");
        assert!(is_model_update("2".into(), "1".into(), None));
        assert!(!is_model_update("2".into(), "1".into(), Some("2".into())));
        let pending = |id: &str| FfiPendingUpdate { id: id.into(), available_version: "2".into() };
        assert_eq!(pending_updates_key(vec![pending("b"), pending("a")]), "a@2,b@2");
    }
}

/// A setting in a settings backup ([`ari_core::settings_backup`]).
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Enum)]
pub enum FfiBackupSetting {
    Text { value: String },
    Switch { value: bool },
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FfiSettingsBackup {
    pub settings: std::collections::HashMap<String, FfiBackupSetting>,
    pub auto_update: Option<bool>,
    pub auto_update_on_metered: Option<bool>,
    pub skills: Vec<String>,
}

#[derive(Debug, Error, uniffi::Error)]
#[uniffi(flat_error)]
pub enum FfiBackupError {
    #[error("not an Ari settings backup")]
    NotAnExport,
    #[error("a settings backup from a newer Ari")]
    FromNewerAri,
}

/// The backup file's text for `backup`.
#[uniffi::export]
pub fn settings_backup_encode(backup: FfiSettingsBackup) -> String {
    use ari_core::settings_backup::{self, Backup, Setting};
    settings_backup::encode(&Backup {
        settings: backup
            .settings
            .into_iter()
            .map(|(name, value)| {
                let value = match value {
                    FfiBackupSetting::Text { value } => Setting::Text(value),
                    FfiBackupSetting::Switch { value } => Setting::Switch(value),
                };
                (name, value)
            })
            .collect(),
        auto_update: backup.auto_update,
        auto_update_on_metered: backup.auto_update_on_metered,
        skills: backup.skills,
    })
}

/// Read a backup file's text.
#[uniffi::export]
pub fn settings_backup_parse(text: String) -> Result<FfiSettingsBackup, FfiBackupError> {
    use ari_core::settings_backup::{self, BackupError, Setting};
    let backup = settings_backup::parse(&text).map_err(|error| match error {
        BackupError::NotAnExport => FfiBackupError::NotAnExport,
        BackupError::FromNewerAri => FfiBackupError::FromNewerAri,
    })?;
    Ok(FfiSettingsBackup {
        settings: backup
            .settings
            .into_iter()
            .map(|(name, value)| {
                let value = match value {
                    Setting::Text(value) => FfiBackupSetting::Text { value },
                    Setting::Switch(value) => FfiBackupSetting::Switch { value },
                };
                (name, value)
            })
            .collect(),
        auto_update: backup.auto_update,
        auto_update_on_metered: backup.auto_update_on_metered,
        skills: backup.skills,
    })
}

/// A skill setting's id and key from its stored name
/// (`assistant_config_<skill>_<key>`), or `None` for a name that isn't one.
#[uniffi::export]
pub fn split_skill_setting_name(name: String) -> Option<FfiSkillSettingName> {
    ari_core::settings_backup::split_skill_setting_name(&name).map(|(skill, key)| {
        FfiSkillSettingName { skill_id: skill.to_string(), key: key.to_string() }
    })
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FfiSkillSettingName {
    pub skill_id: String,
    pub key: String,
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FfiSkillSettingValue {
    pub skill_id: String,
    pub key: String,
    pub value: String,
}

/// The kind of Ari reading a backup ([`ari_core::settings_backup::Origin`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiBackupOrigin {
    Phone,
    Computer,
}

/// What reading a backup does to the skills' settings.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FfiSkillChanges {
    pub set: Vec<FfiSkillSettingValue>,
    /// Back to the skill's default.
    pub forget: Vec<FfiSkillSettingName>,
}

/// What reading `backup` on a `here` does to the skill settings it has now
/// (secrets left out). `own` are the settings that name something on the
/// device itself, its calendars and task lists. See
/// [`ari_core::settings_backup::skill_changes`].
#[uniffi::export]
pub fn settings_backup_skill_changes(
    backup: FfiSettingsBackup,
    current: Vec<FfiSkillSettingValue>,
    own: Vec<FfiSkillSettingName>,
    here: FfiBackupOrigin,
) -> FfiSkillChanges {
    use ari_core::settings_backup;
    let backup = to_backup(backup);
    let current: Vec<_> = current.into_iter().map(|c| (c.skill_id, c.key, c.value)).collect();
    let own = own.into_iter().map(|o| (o.skill_id, o.key)).collect();
    let here = to_origin(here);
    let changes = settings_backup::skill_changes(&backup, &current, &own, here);
    FfiSkillChanges {
        set: changes
            .set
            .into_iter()
            .map(|(skill_id, key, value)| FfiSkillSettingValue { skill_id, key, value })
            .collect(),
        forget: changes.forget.into_iter().map(|(skill_id, key)| FfiSkillSettingName { skill_id, key }).collect(),
    }
}

/// Whether reading `backup` on a `here` leaves the settings the file doesn't
/// have as they are, instead of putting them back to their defaults: a
/// phone reading a computer's file keeps its own listening modes, voice and
/// the rest. See [`ari_core::settings_backup::keeps_unlisted`].
#[uniffi::export]
pub fn settings_backup_keeps_unlisted(backup: FfiSettingsBackup, here: FfiBackupOrigin) -> bool {
    ari_core::settings_backup::keeps_unlisted(&to_backup(backup), to_origin(here))
}

fn to_backup(backup: FfiSettingsBackup) -> ari_core::settings_backup::Backup {
    use ari_core::settings_backup::{Backup, Setting};
    Backup {
        settings: backup
            .settings
            .into_iter()
            .map(|(name, value)| {
                let value = match value {
                    FfiBackupSetting::Text { value } => Setting::Text(value),
                    FfiBackupSetting::Switch { value } => Setting::Switch(value),
                };
                (name, value)
            })
            .collect(),
        auto_update: backup.auto_update,
        auto_update_on_metered: backup.auto_update_on_metered,
        skills: backup.skills,
    }
}

fn to_origin(here: FfiBackupOrigin) -> ari_core::settings_backup::Origin {
    use ari_core::settings_backup::Origin;
    match here {
        FfiBackupOrigin::Phone => Origin::Phone,
        FfiBackupOrigin::Computer => Origin::Computer,
    }
}
