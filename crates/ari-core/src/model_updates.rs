//! Updates to the models a device has downloaded: the record of which
//! version is installed, and whether a manifest ([`crate::model_manifest`])
//! offers another. Moved from ari-android's `InstalledModelMetadata.kt`,
//! `ModelUpdateChecker.kt` and `UpdatesRepository.kt`. Each frontend fetches
//! the manifests, downloads the files and tells the user its own way.
//!
//! The record is a file beside the model's own:
//!
//! ```json
//! { "version": "…", "files": [{ "name": "…", "sha256": "…" }] }
//! ```
//!
//! Android's on-device assistants have an older shape, with one file's `name`
//! and `sha256` beside the version. Only the version is read, so both work.

use serde_json::{Value, json};

/// What the record is called, in the model's folder.
pub const RECORD_FILE: &str = "version.json";

/// The version of a model with no record, or with one that doesn't read. No
/// manifest has it, so such a model always has an update.
pub const UNKNOWN_VERSION: &str = "unknown";

/// The record for a model installed at `version`, with each file's name and
/// checksum.
pub fn record<'a>(version: &str, files: impl IntoIterator<Item = (&'a str, &'a str)>) -> String {
    let files: Vec<Value> = files
        .into_iter()
        .map(|(name, sha256)| json!({ "name": name, "sha256": sha256 }))
        .collect();
    json!({ "version": version, "files": files }).to_string()
}

/// The version `record` says is installed.
pub fn installed_version(record: Option<&str>) -> String {
    record
        .and_then(|text| serde_json::from_str::<Value>(text).ok())
        .and_then(|record| record.get("version")?.as_str().map(str::to_string))
        .unwrap_or_else(|| UNKNOWN_VERSION.to_string())
}

/// Whether a manifest at `available` is an update for a model at `installed`.
/// Not when it's the version the user chose to skip; the one after it is.
pub fn is_update(available: &str, installed: &str, skipped: Option<&str>) -> bool {
    available != installed && skipped != Some(available)
}

/// `pending`, each an id and the version on offer, as one key: the same in any
/// order, and empty when nothing is pending. A frontend keeps the key it last
/// told the user about, so it mentions the same updates only once.
pub fn pending_key<'a>(pending: impl IntoIterator<Item = (&'a str, &'a str)>) -> String {
    let mut pending: Vec<String> = pending
        .into_iter()
        .map(|(id, version)| format!("{id}@{version}"))
        .collect();
    pending.sort();
    pending.join(",")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_record_reads_back_as_its_version() {
        let record = record(
            "2026.11.14-adf1d21",
            [("encoder.onnx", "aa"), ("tokens.txt", "bb")],
        );
        assert_eq!(
            serde_json::from_str::<Value>(&record).unwrap(),
            json!({
                "version": "2026.11.14-adf1d21",
                "files": [{ "name": "encoder.onnx", "sha256": "aa" }, { "name": "tokens.txt", "sha256": "bb" }],
            })
        );
        assert_eq!(installed_version(Some(&record)), "2026.11.14-adf1d21");
    }

    #[test]
    fn androids_single_file_record_still_reads() {
        let record =
            r#"{"version":"2026.12.15-3bbd6af","name":"gemma-4-E2B-it.litertlm","sha256":"3b"}"#;
        assert_eq!(installed_version(Some(record)), "2026.12.15-3bbd6af");
    }

    #[test]
    fn no_record_or_a_broken_one_is_an_unknown_version() {
        for record in [
            None,
            Some(""),
            Some("not json"),
            Some("[]"),
            Some("{}"),
            Some(r#"{"version":3}"#),
        ] {
            assert_eq!(installed_version(record), UNKNOWN_VERSION, "{record:?}");
        }
    }

    #[test]
    fn another_version_is_an_update_unless_it_was_skipped() {
        assert!(is_update("2", "1", None));
        assert!(is_update("2", UNKNOWN_VERSION, None));
        assert!(!is_update("2", "2", None));
        assert!(!is_update("2", "1", Some("2")));
        assert!(is_update("3", "1", Some("2")));
    }

    #[test]
    fn the_pending_key_changes_with_what_is_on_offer_and_not_its_order() {
        let (timer, weather) = (
            ("dev.heyari.timer", "1.3.0"),
            ("dev.heyari.weather", "1.0.0"),
        );
        assert_eq!(
            pending_key([weather, timer]),
            "dev.heyari.timer@1.3.0,dev.heyari.weather@1.0.0"
        );
        assert_eq!(pending_key([timer, weather]), pending_key([weather, timer]));
        assert_ne!(pending_key([timer]), pending_key([timer, weather]));
        assert_ne!(
            pending_key([timer]),
            pending_key([("dev.heyari.timer", "1.4.0")])
        );
        assert_eq!(pending_key([]), "");
    }
}
