//! The settings backup file: the user's settings and installed skills, which
//! any Ari can write and read back. Moved from ari-android's
//! `SettingsTransfer.kt`, so a phone's file loads on a computer and the
//! other way round.
//!
//! Settings go by the names Android stores them under. A frontend maps its
//! own to those where they mean the same, keeps names of its own for the rest
//! (the desktop's start with `desktop_`), and skips names it doesn't know
//! when it reads a file. API keys and sign-ins never go in.

use std::collections::{BTreeMap, HashSet};

use serde_json::{Map, Value};

pub const FORMAT: &str = "ari-settings";
pub const VERSION: i64 = 1;
/// Bigger than any real backup; frontends refuse larger files unread.
pub const MAX_BYTES: usize = 1_000_000;
/// How a skill's own settings are named in the file: the prefix, then the
/// skill's id, an underscore and the setting's key.
const SKILL_SETTING_PREFIX: &str = "assistant_config_";
/// What a computer's own settings are named under. A phone passes over them,
/// so a file with one came from a computer.
pub const COMPUTER_PREFIX: &str = "desktop_";

/// A setting's value: the file holds only text and switches.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Setting {
    Text(String),
    Switch(bool),
}

/// What a backup holds. The auto-update choices are `None` when the file
/// leaves them out.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Backup {
    pub settings: BTreeMap<String, Setting>,
    pub auto_update: Option<bool>,
    pub auto_update_on_metered: Option<bool>,
    pub skills: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackupError {
    NotAnExport,
    /// Written by a later Ari, in a format this one doesn't know.
    FromNewerAri,
}

/// The file's text: pretty JSON, settings and skills sorted.
pub fn encode(backup: &Backup) -> String {
    let settings: Map<String, Value> = backup
        .settings
        .iter()
        .map(|(name, value)| {
            let value = match value {
                Setting::Text(text) => Value::String(text.clone()),
                Setting::Switch(on) => Value::Bool(*on),
            };
            (name.clone(), value)
        })
        .collect();
    let mut auto_update = Map::new();
    if let Some(enabled) = backup.auto_update {
        auto_update.insert("enabled".into(), Value::Bool(enabled));
    }
    if let Some(metered) = backup.auto_update_on_metered {
        auto_update.insert("allow_metered".into(), Value::Bool(metered));
    }
    let mut skills = backup.skills.clone();
    skills.sort();
    let mut root = Map::new();
    root.insert("format".into(), FORMAT.into());
    root.insert("version".into(), VERSION.into());
    root.insert("settings".into(), Value::Object(settings));
    root.insert("auto_update".into(), Value::Object(auto_update));
    root.insert(
        "skills".into(),
        Value::Array(skills.into_iter().map(Value::String).collect()),
    );
    serde_json::to_string_pretty(&Value::Object(root)).unwrap_or_default()
}

/// Read a backup. Values that are neither text nor switches are dropped, and
/// missing sections read as empty.
pub fn parse(text: &str) -> Result<Backup, BackupError> {
    let Ok(Value::Object(root)) = serde_json::from_str::<Value>(text) else {
        return Err(BackupError::NotAnExport);
    };
    if root.get("format").and_then(Value::as_str) != Some(FORMAT) {
        return Err(BackupError::NotAnExport);
    }
    // Android's reader took "1" as well as 1.
    let version = match root.get("version") {
        Some(Value::Number(n)) => n.as_i64().unwrap_or(0),
        Some(Value::String(s)) => s.trim().parse().unwrap_or(0),
        _ => 0,
    };
    if version < 1 {
        return Err(BackupError::NotAnExport);
    }
    if version > VERSION {
        return Err(BackupError::FromNewerAri);
    }
    let settings = root
        .get("settings")
        .and_then(Value::as_object)
        .map(|settings| {
            settings
                .iter()
                .filter_map(|(name, value)| {
                    let value = match value {
                        Value::String(text) => Setting::Text(text.clone()),
                        Value::Bool(on) => Setting::Switch(*on),
                        _ => return None,
                    };
                    Some((name.clone(), value))
                })
                .collect()
        })
        .unwrap_or_default();
    let auto_update = root.get("auto_update").and_then(Value::as_object);
    let switch = |key: &str| auto_update.and_then(|a| a.get(key)).and_then(Value::as_bool);
    let skills = root
        .get("skills")
        .and_then(Value::as_array)
        .map(|skills| {
            skills
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    Ok(Backup {
        settings,
        auto_update: switch("enabled"),
        auto_update_on_metered: switch("allow_metered"),
        skills,
    })
}

/// The file's name for a skill's setting `key`.
pub fn skill_setting_name(skill: &str, key: &str) -> String {
    format!("{SKILL_SETTING_PREFIX}{skill}_{key}")
}

/// A skill setting's id and key from its name in the file, or `None` for a
/// name that isn't one. Skill ids are reverse-DNS, with dots and no
/// underscores, and keys are snake_case, so the first underscore after the
/// prefix is the boundary.
pub fn split_skill_setting_name(name: &str) -> Option<(&str, &str)> {
    let rest = name.strip_prefix(SKILL_SETTING_PREFIX)?;
    let (skill, key) = rest.split_once('_')?;
    (!skill.is_empty() && !key.is_empty()).then_some((skill, key))
}

/// The kind of Ari that wrote a backup, or that is reading one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Origin {
    Phone,
    Computer,
}

/// Which kind of Ari wrote `backup`.
pub fn origin(backup: &Backup) -> Origin {
    if backup.settings.keys().any(|name| name.starts_with(COMPUTER_PREFIX)) {
        Origin::Computer
    } else {
        Origin::Phone
    }
}

/// Whether reading `backup` on a `here` leaves a setting the file doesn't
/// have as it is, instead of putting it back to its default. A computer
/// writes every setting it has, so one missing from its file is the phone's
/// own, such as the listening modes or the voice, and a phone keeps it. A
/// phone leaves out what's at its default, so a setting missing from its
/// file goes back to the default wherever it's read.
pub fn keeps_unlisted(backup: &Backup, here: Origin) -> bool {
    here == Origin::Phone && origin(backup) == Origin::Computer
}

/// A skill setting, as skill id and key.
pub type SkillKey = (String, String);

/// What reading a backup does to the skills' settings.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SkillChanges {
    /// Skill id, key and value.
    pub set: Vec<(String, String, String)>,
    /// Back to the skill's default.
    pub forget: Vec<SkillKey>,
}

/// What reading `backup` on a `here` does to the skill settings it has now,
/// `current` (skill id, key, value; secrets left out).
///
/// A skill the file lists is set as the file has it, so a setting the file
/// leaves out goes back to the skill's default. A skill it doesn't list is
/// left alone: the file knows nothing of it. `own` are the settings that name
/// something on the device itself, a calendar or a task list: a file from the
/// other kind of device means its own, so those stay as they are.
pub fn skill_changes(
    backup: &Backup,
    current: &[(String, String, String)],
    own: &HashSet<SkillKey>,
    here: Origin,
) -> SkillChanges {
    let foreign = origin(backup) != here;
    let keep = |skill: &str, key: &str| foreign && own.contains(&(skill.to_string(), key.to_string()));
    let set: Vec<(String, String, String)> = backup
        .settings
        .iter()
        .filter_map(|(name, value)| {
            let (skill, key) = split_skill_setting_name(name)?;
            let Setting::Text(value) = value else { return None };
            (!keep(skill, key)).then(|| (skill.to_string(), key.to_string(), value.clone()))
        })
        .collect();
    let in_file: HashSet<(&str, &str)> = set.iter().map(|(skill, key, _)| (skill.as_str(), key.as_str())).collect();
    let forget = current
        .iter()
        .filter(|(skill, key, _)| {
            backup.skills.contains(skill) && !keep(skill, key) && !in_file.contains(&(skill.as_str(), key.as_str()))
        })
        .map(|(skill, key, _)| (skill.clone(), key.clone()))
        .collect();
    SkillChanges { set, forget }
}

/// The name a backup made on `date` (`YYYY-MM-DD`) is saved under.
pub fn file_name(date: &str) -> String {
    format!("ari-settings-{date}.json")
}

#[cfg(test)]
mod tests {
    use super::*;

    const REMINDER: &str = "dev.heyari.reminder";
    const WEATHER: &str = "dev.heyari.weather";
    const MUSIC: &str = "dev.heyari.music";

    fn file(settings: &[(&str, &str)], skills: &[&str]) -> Backup {
        Backup {
            settings: settings
                .iter()
                .map(|(name, value)| (name.to_string(), Setting::Text(value.to_string())))
                .collect(),
            skills: skills.iter().map(|id| id.to_string()).collect(),
            ..Backup::default()
        }
    }

    fn now(values: &[(&str, &str, &str)]) -> Vec<(String, String, String)> {
        values.iter().map(|(s, k, v)| (s.to_string(), k.to_string(), v.to_string())).collect()
    }

    fn key(skill: &str, key: &str) -> SkillKey {
        (skill.to_string(), key.to_string())
    }

    fn set(skill: &str, key: &str, value: &str) -> (String, String, String) {
        (skill.to_string(), key.to_string(), value.to_string())
    }

    #[test]
    fn a_file_with_a_computers_own_settings_came_from_a_computer() {
        assert_eq!(origin(&file(&[("desktop_maps", "osm")], &[])), Origin::Computer);
        assert_eq!(origin(&file(&[("stt_mode", "openai")], &[])), Origin::Phone);
    }

    #[test]
    fn a_skill_the_file_lists_loses_the_settings_the_file_leaves_out() {
        let backup = file(&[("assistant_config_dev.heyari.weather_units", "imperial")], &[WEATHER]);
        let changes = skill_changes(
            &backup,
            &now(&[(WEATHER, "units", "metric"), (WEATHER, "city", "Valletta")]),
            &HashSet::new(),
            Origin::Phone,
        );
        assert_eq!(changes.set, [set(WEATHER, "units", "imperial")]);
        assert_eq!(changes.forget, [key(WEATHER, "city")]);
    }

    #[test]
    fn a_skill_the_file_doesnt_list_is_left_alone() {
        let backup = file(&[], &[WEATHER]);
        let changes = skill_changes(&backup, &now(&[(MUSIC, "spotify_client_id", "abc")]), &HashSet::new(), Origin::Phone);
        assert_eq!(changes, SkillChanges::default());
    }

    #[test]
    fn the_other_kind_of_devices_file_leaves_this_ones_calendars_and_task_lists() {
        let own = HashSet::from([key(REMINDER, "default_task_list")]);
        let current = now(&[(REMINDER, "default_task_list", "here"), (REMINDER, "destination", "tasks")]);
        let phone = file(&[("assistant_config_dev.heyari.reminder_default_task_list", "phone-list")], &[REMINDER]);
        let computer = file(
            &[("assistant_config_dev.heyari.reminder_default_task_list", "caldav-list"), ("desktop_maps", "osm")],
            &[REMINDER],
        );

        // Across: the list stays, and isn't forgotten either.
        for (backup, here) in [(&phone, Origin::Computer), (&computer, Origin::Phone)] {
            let changes = skill_changes(backup, &current, &own, here);
            assert!(changes.set.is_empty(), "{here:?}");
            assert_eq!(changes.forget, [key(REMINDER, "destination")], "{here:?}");
        }
        // Same kind: the file's list is this kind of device's, so it's set.
        let changes = skill_changes(&phone, &current, &own, Origin::Phone);
        assert_eq!(changes.set, [set(REMINDER, "default_task_list", "phone-list")]);
        let changes = skill_changes(&computer, &current, &own, Origin::Computer);
        assert_eq!(changes.set, [set(REMINDER, "default_task_list", "caldav-list")]);
    }

    #[test]
    fn only_a_phone_reading_a_computers_file_keeps_what_the_file_leaves_out() {
        let computer = file(&[("desktop_voice", "en_GB-cori-medium"), ("personality", "")], &[]);
        let phone = file(&[("personality", "")], &[]);
        assert!(keeps_unlisted(&computer, Origin::Phone));
        assert!(!keeps_unlisted(&computer, Origin::Computer));
        assert!(!keeps_unlisted(&phone, Origin::Phone));
        assert!(!keeps_unlisted(&phone, Origin::Computer));
    }

    fn example() -> Backup {
        Backup {
            settings: BTreeMap::from([
                ("stt_mode".into(), Setting::Text("openai".into())),
                ("pure_black".into(), Setting::Switch(false)),
                (
                    "personality".into(),
                    Setting::Text("Dry, \"brief\", British.".into()),
                ),
                (
                    "assistant_config_dev.heyari.weather_units".into(),
                    Setting::Text("metric".into()),
                ),
            ]),
            auto_update: Some(true),
            auto_update_on_metered: Some(false),
            skills: vec!["dev.heyari.reminder".into(), "dev.heyari.weather".into()],
        }
    }

    #[test]
    fn a_backup_reads_back_as_written() {
        assert_eq!(parse(&encode(&example())), Ok(example()));
    }

    #[test]
    fn a_file_android_wrote_reads() {
        // org.json's toString(2), escaped slash and all.
        let android = "{\n  \"format\": \"ari-settings\",\n  \"version\": 1,\n  \"settings\": {\n    \"cloud_stt_endpoint\": \"http:\\/\\/ha.local:10300\\/v1\",\n    \"wake_speech_check\": true\n  },\n  \"auto_update\": {\"enabled\": true},\n  \"skills\": [\"dev.heyari.weather\"]\n}";
        let backup = parse(android).unwrap();
        assert_eq!(
            backup.settings.get("cloud_stt_endpoint"),
            Some(&Setting::Text("http://ha.local:10300/v1".into()))
        );
        assert_eq!(
            backup.settings.get("wake_speech_check"),
            Some(&Setting::Switch(true))
        );
        assert_eq!(backup.auto_update, Some(true));
        assert_eq!(backup.auto_update_on_metered, None);
    }

    #[test]
    fn a_file_that_is_not_json_is_not_a_backup() {
        assert_eq!(parse("PK\u{3}\u{4} a zip, say"), Err(BackupError::NotAnExport));
        assert_eq!(parse("[1, 2]"), Err(BackupError::NotAnExport));
    }

    #[test]
    fn json_without_the_format_marker_is_not_a_backup() {
        for text in [
            r#"{"version": 1, "settings": {}}"#,
            r#"{"format": "ari-settings"}"#,
            r#"{"format": "ari-settings", "version": 0}"#,
        ] {
            assert_eq!(parse(text), Err(BackupError::NotAnExport), "{text}");
        }
    }

    #[test]
    fn a_later_format_is_refused_rather_than_half_read() {
        assert_eq!(
            parse(r#"{"format": "ari-settings", "version": 2}"#),
            Err(BackupError::FromNewerAri)
        );
    }

    #[test]
    fn values_that_are_neither_text_nor_switches_are_dropped() {
        let backup = parse(
            r#"{"format": "ari-settings", "version": 1, "settings": {"stt_mode": "openai", "bug_report_fab_x": 0.5, "x": {}, "y": null}}"#,
        )
        .unwrap();
        assert_eq!(
            backup,
            Backup {
                settings: BTreeMap::from([("stt_mode".into(), Setting::Text("openai".into()))]),
                ..Backup::default()
            }
        );
    }

    #[test]
    fn missing_sections_read_as_empty_and_only_text_skill_ids_count() {
        let backup =
            parse(r#"{"format": "ari-settings", "version": 1, "skills": ["dev.heyari.weather", 7]}"#)
                .unwrap();
        assert_eq!(backup.skills, ["dev.heyari.weather"]);
        assert!(backup.settings.is_empty());
    }

    #[test]
    fn a_skill_setting_splits_at_the_first_underscore_after_the_prefix() {
        let name = skill_setting_name("dev.heyari.message", "default_service");
        assert_eq!(name, "assistant_config_dev.heyari.message_default_service");
        assert_eq!(
            split_skill_setting_name(&name),
            Some(("dev.heyari.message", "default_service"))
        );
        assert_eq!(split_skill_setting_name("stt_mode"), None);
        assert_eq!(split_skill_setting_name("assistant_config_dev.heyari.x_"), None);
    }

    #[test]
    fn a_backup_is_named_for_its_day() {
        assert_eq!(file_name("2026-12-20"), "ari-settings-2026-12-20.json");
    }
}
