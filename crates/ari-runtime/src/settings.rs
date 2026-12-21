//! Skill settings: the values the engine reads, and the fields a settings
//! screen shows. Moved from `ari-ffi`'s `settings_store.rs` and the field
//! mapping its two registries each had.

use std::collections::HashMap;
use std::sync::RwLock;

use ari_skill_loader::assistant::ConfigStore;
use ari_skill_loader::{ConfigField, ConfigFieldType};

/// Every skill's setting values, in memory. One per process, shared by the
/// registries and handed to the engine as its [`ConfigStore`], so a value
/// written through any of them is what every reader sees.
///
/// Intentionally amnesiac: the frontend persists the values (Android to
/// DataStore, and secrets to EncryptedSharedPreferences) and writes each one
/// back in at process start.
#[derive(Default)]
pub struct SettingsStore {
    values: RwLock<HashMap<(String, String), String>>,
}

impl SettingsStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set(&self, skill_id: &str, key: &str, value: &str) {
        self.values
            .write()
            .expect("config store lock poisoned")
            .insert((skill_id.to_string(), key.to_string()), value.to_string());
    }

    /// Forget `key` of skill `skill_id`: the skill sees it unset, as if it
    /// had never been chosen, and falls back to its default. A frontend
    /// replacing every setting with a backup's needs it for the ones the
    /// backup doesn't have.
    pub fn remove(&self, skill_id: &str, key: &str) {
        self.values
            .write()
            .expect("config store lock poisoned")
            .remove(&(skill_id.to_string(), key.to_string()));
    }

    pub fn get_value(&self, skill_id: &str, key: &str) -> Option<String> {
        self.values
            .read()
            .expect("config store lock poisoned")
            .get(&(skill_id.to_string(), key.to_string()))
            .cloned()
    }
}

impl ConfigStore for SettingsStore {
    fn get(&self, skill_id: &str, key: &str) -> Option<String> {
        self.get_value(skill_id, key)
    }
}

/// One settings field as a settings screen draws it, with its current value.
#[derive(Debug, Clone, PartialEq)]
pub struct SettingField {
    pub key: String,
    pub label: String,
    /// `text`, `secret`, `select`, `device_calendar`, `device_task_list`,
    /// `dynamic_select` or `action`.
    pub field_type: String,
    pub required: bool,
    pub default_value: Option<String>,
    pub current_value: Option<String>,
    pub options: Vec<SettingOption>,
    /// Optional visibility gate: when set, the field only renders if the field
    /// `show_when_key` names has a current-or-default value among
    /// `show_when_equals`.
    pub show_when_key: Option<String>,
    pub show_when_equals: Vec<String>,
    /// The music service the field belongs to, such as `spotify` for its
    /// Client ID, for a frontend to show it with that service.
    pub media_service: Option<String>,
    /// Other field keys whose committed values this field's
    /// `dynamic_select`/`validate` query depends on. A change to any of them
    /// (when all are non-empty) re-runs the query.
    pub depends_on: Vec<String>,
    /// The frontend runs the skill's `settings_query` for this field on a
    /// `depends_on` change and shows a validity result.
    pub validate: bool,
    pub help_text: Option<String>,
    /// Fields sharing a label are rendered collapsed under one expander
    /// carrying it.
    pub collapsed_group: Option<String>,
    /// A soft-keyboard hint for text entry, currently only `"url"`. A
    /// frontend that doesn't know a value must fall back to plain text rather
    /// than hide the field.
    pub keyboard: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SettingOption {
    pub value: String,
    pub label: String,
    pub download_url: Option<String>,
    pub download_bytes: Option<u64>,
}

/// `fields` as a settings screen draws them, with `skill_id`'s current values
/// from `store`.
/// `fields` less those belonging to a music service the host can't play.
/// `available` is the services it can, asked only when a field belongs to
/// one, since a host may take a moment to answer.
pub fn playable_fields(fields: Vec<ConfigField>, available: impl FnOnce() -> Vec<String>) -> Vec<ConfigField> {
    if fields.iter().all(|field| field.media_service.is_none()) {
        return fields;
    }
    let available = available();
    fields
        .into_iter()
        .filter(|field| field.media_service.as_ref().is_none_or(|id| available.contains(id)))
        .collect()
}

pub fn setting_fields(skill_id: &str, fields: &[ConfigField], store: &SettingsStore) -> Vec<SettingField> {
    fields
        .iter()
        .map(|field| {
            let current_value = if matches!(field.field_type, ConfigFieldType::Secret) {
                // Never hand a secret's value out: the frontend already has it
                // in encrypted storage, so a set one is signalled with the
                // bullet placeholder and the UI masks the input. Clearing a
                // secret writes an empty one, which isn't set.
                store
                    .get_value(skill_id, &field.key)
                    .filter(|value| !value.is_empty())
                    .map(|_| "••••••••".to_string())
            } else {
                store.get_value(skill_id, &field.key)
            };
            SettingField {
                key: field.key.clone(),
                label: field.label.clone(),
                field_type: field_type_str(&field.field_type).to_string(),
                required: field.required,
                default_value: field.default.clone(),
                current_value,
                options: match &field.field_type {
                    ConfigFieldType::Select { options } => options
                        .iter()
                        .map(|o| SettingOption {
                            value: o.value.clone(),
                            label: o.label.clone(),
                            download_url: o.download_url.clone(),
                            download_bytes: o.download_bytes,
                        })
                        .collect(),
                    _ => Vec::new(),
                },
                show_when_key: field.show_when.as_ref().map(|s| s.key.clone()),
                show_when_equals: field.show_when.as_ref().map(|s| s.equals.clone()).unwrap_or_default(),
                media_service: field.media_service.clone(),
                depends_on: field.depends_on.clone(),
                validate: field.validate,
                help_text: field.help_text.clone(),
                collapsed_group: field.collapsed_group.clone(),
                keyboard: field.keyboard.map(|k| k.as_str().to_string()),
            }
        })
        .collect()
}

/// Where the cloud transcription key is kept, as `(skill id, key)`, on every
/// frontend.
pub const SPEECH_KEY: (&str, &str) = ("stt.cloud", "api_key");

impl SettingsStore {
    /// Whether cloud transcription has no key to use while `cloud` (the
    /// frontend's speech setting) has it on.
    pub fn speech_needs_key(&self, cloud: bool) -> bool {
        cloud && self.get_value(SPEECH_KEY.0, SPEECH_KEY.1).is_none_or(|key| key.trim().is_empty())
    }
}

/// Whether `fields`, as [`setting_fields`] gives them, have a required secret
/// that its settings screen shows but that has no value yet: the skill can't
/// work until it's added.
pub fn needs_key(fields: &[SettingField]) -> bool {
    fields
        .iter()
        .any(|field| field.field_type == "secret" && field.required && field.current_value.is_none() && shown(field, fields))
}

/// Whether `fields`, as [`setting_fields`] gives them, have a required one
/// that its settings screen shows but that has no value and no default: the
/// skill can't work until it's filled in, so a frontend opens its settings
/// straight after installing it.
pub fn needs_setup(fields: &[SettingField]) -> bool {
    fields
        .iter()
        .any(|field| field.required && field.field_type != "action" && shown(field, fields) && !filled(field))
}

/// Whether `field` has a value to work with, its own or its default.
fn filled(field: &SettingField) -> bool {
    let set = |value: &Option<String>| value.as_ref().is_some_and(|value| !value.trim().is_empty());
    set(&field.current_value) || set(&field.default_value)
}

/// The settings screen's `show_when` rule: the field the gate names must have
/// a current-or-default value among `show_when_equals`. A gate naming a field
/// that isn't there hides it.
fn shown(field: &SettingField, fields: &[SettingField]) -> bool {
    let Some(gate) = &field.show_when_key else { return true };
    fields
        .iter()
        .find(|f| &f.key == gate)
        .and_then(|f| f.current_value.as_ref().or(f.default_value.as_ref()))
        .is_some_and(|value| field.show_when_equals.contains(value))
}

fn field_type_str(ft: &ConfigFieldType) -> &'static str {
    match ft {
        ConfigFieldType::Text => "text",
        ConfigFieldType::Secret => "secret",
        ConfigFieldType::Select { .. } => "select",
        ConfigFieldType::DeviceCalendar => "device_calendar",
        ConfigFieldType::DeviceTaskList => "device_task_list",
        ConfigFieldType::DynamicSelect => "dynamic_select",
        ConfigFieldType::Action => "action",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_removed_value_reads_as_never_set_and_leaves_the_rest() {
        let store = SettingsStore::new();
        store.set("dev.heyari.weather", "units", "metric");
        store.set("dev.heyari.weather", "city", "Valletta");
        store.remove("dev.heyari.weather", "units");
        store.remove("dev.heyari.weather", "never_set");
        assert_eq!(store.get_value("dev.heyari.weather", "units"), None);
        assert_eq!(store.get_value("dev.heyari.weather", "city").as_deref(), Some("Valletta"));
    }

    fn field(key: &str, field_type: ConfigFieldType) -> ConfigField {
        ConfigField {
            key: key.into(),
            label: key.to_uppercase(),
            field_type,
            required: false,
            default: None,
            show_when: None,
            media_service: None,
            validate: false,
            depends_on: Vec::new(),
            help_text: None,
            collapsed_group: None,
            keyboard: None,
        }
    }

    #[test]
    fn the_store_round_trips_a_value() {
        let store = SettingsStore::new();
        assert!(store.get_value("a", "b").is_none());
        store.set("a", "b", "val");
        assert_eq!(store.get_value("a", "b").as_deref(), Some("val"));
        store.set("a", "b", "updated");
        assert_eq!(store.get_value("a", "b").as_deref(), Some("updated"));
        assert_eq!(ConfigStore::get(&store, "a", "b").as_deref(), Some("updated"));
    }

    #[test]
    fn a_field_shows_its_current_value_and_a_secret_shows_bullets() {
        let store = SettingsStore::new();
        store.set("dev.heyari.ha", "base_url", "http://ha.local:8123");
        store.set("dev.heyari.ha", "token", "real-token");
        let fields = [
            field("base_url", ConfigFieldType::Text),
            field("token", ConfigFieldType::Secret),
            field("room", ConfigFieldType::Text),
        ];
        let shown = setting_fields("dev.heyari.ha", &fields, &store);
        assert_eq!(shown[0].current_value.as_deref(), Some("http://ha.local:8123"));
        assert_eq!(shown[1].field_type, "secret");
        assert_eq!(shown[1].current_value.as_deref(), Some("••••••••"));
        assert_eq!(shown[2].current_value, None);
    }

    #[test]
    fn a_field_shows_only_while_its_music_service_can_play() {
        let mut client_id = field("spotify_client_id", ConfigFieldType::Text);
        client_id.media_service = Some("spotify".into());
        let fields = vec![field("default_service", ConfigFieldType::Text), client_id];
        let keys = |fields: Vec<ConfigField>| fields.into_iter().map(|f| f.key).collect::<Vec<_>>();
        assert_eq!(
            keys(playable_fields(fields.clone(), || vec!["spotify".into()])),
            ["default_service", "spotify_client_id"]
        );
        assert_eq!(keys(playable_fields(fields, || vec!["tidal".into()])), ["default_service"]);
    }

    #[test]
    fn the_host_is_not_asked_when_no_field_belongs_to_a_service() {
        let fields = vec![field("room", ConfigFieldType::Text)];
        let shown = playable_fields(fields, || panic!("asked the host for nothing"));
        assert_eq!(shown.len(), 1);
    }

    #[test]
    fn an_emptied_secret_shows_as_unset() {
        let store = SettingsStore::new();
        store.set("dev.heyari.ha", "token", "real-token");
        store.set("dev.heyari.ha", "token", "");
        store.set("dev.heyari.ha", "room", "");
        let fields = [
            field("token", ConfigFieldType::Secret),
            field("room", ConfigFieldType::Text),
        ];
        let shown = setting_fields("dev.heyari.ha", &fields, &store);
        assert_eq!(shown[0].current_value, None);
        assert_eq!(shown[1].current_value.as_deref(), Some(""));
    }

    fn needs_key_with(store: &SettingsStore, fields: &[ConfigField]) -> bool {
        needs_key(&setting_fields("s", fields, store))
    }

    fn required(mut field: ConfigField) -> ConfigField {
        field.required = true;
        field
    }

    #[test]
    fn a_required_secret_with_no_value_needs_a_key() {
        let store = SettingsStore::new();
        let fields = [required(field("api_key", ConfigFieldType::Secret))];
        assert!(needs_key_with(&store, &fields));
        store.set("s", "api_key", "sk-1");
        assert!(!needs_key_with(&store, &fields));
        store.set("s", "api_key", "");
        assert!(needs_key_with(&store, &fields));
    }

    #[test]
    fn an_optional_secret_or_a_required_text_field_needs_no_key() {
        let store = SettingsStore::new();
        let fields = [field("api_key", ConfigFieldType::Secret), required(field("model", ConfigFieldType::Text))];
        assert!(!needs_key_with(&store, &fields));
    }

    #[test]
    fn a_hidden_secret_needs_no_key_until_its_gate_shows_it() {
        let store = SettingsStore::new();
        let mut provider = field("provider", ConfigFieldType::Text);
        provider.default = Some("local".into());
        let mut key = required(field("api_key", ConfigFieldType::Secret));
        key.show_when = Some(ari_skill_loader::manifest::ShowWhen { key: "provider".into(), equals: vec!["cloud".into()] });
        let fields = [provider, key];
        assert!(!needs_key_with(&store, &fields), "the default keeps it hidden");
        store.set("s", "provider", "cloud");
        assert!(needs_key_with(&store, &fields), "the stored value shows it");
        let orphan = [fields[1].clone()];
        assert!(!needs_key_with(&store, &orphan), "a gate on a missing field hides it");
    }

    fn needs_setup_with(store: &SettingsStore, fields: &[ConfigField]) -> bool {
        needs_setup(&setting_fields("s", fields, store))
    }

    #[test]
    fn a_required_field_with_no_value_needs_setting_up() {
        let store = SettingsStore::new();
        let fields = [required(field("base_url", ConfigFieldType::Text)), required(field("token", ConfigFieldType::Secret))];
        assert!(needs_setup_with(&store, &fields));
        store.set("s", "base_url", "http://ha.local:8123");
        assert!(needs_setup_with(&store, &fields), "the token is still missing");
        store.set("s", "token", "t-1");
        assert!(!needs_setup_with(&store, &fields));
        store.set("s", "base_url", "  ");
        assert!(needs_setup_with(&store, &fields), "blank is as good as empty");
    }

    #[test]
    fn a_default_an_optional_field_or_a_button_needs_no_setting_up() {
        let store = SettingsStore::new();
        let mut tier = required(field("tier", ConfigFieldType::Text));
        tier.default = Some("fast".into());
        let fields = [tier, field("nickname", ConfigFieldType::Text), required(field("sign_in", ConfigFieldType::Action))];
        assert!(!needs_setup_with(&store, &fields));
    }

    #[test]
    fn a_hidden_required_field_needs_no_setting_up_until_its_gate_shows_it() {
        let store = SettingsStore::new();
        let mut provider = field("provider", ConfigFieldType::Text);
        provider.default = Some("local".into());
        let mut key = required(field("api_key", ConfigFieldType::Secret));
        key.show_when = Some(ari_skill_loader::manifest::ShowWhen { key: "provider".into(), equals: vec!["cloud".into()] });
        let fields = [provider, key];
        assert!(!needs_setup_with(&store, &fields));
        store.set("s", "provider", "cloud");
        assert!(needs_setup_with(&store, &fields));
    }

    #[test]
    fn speech_needs_a_key_only_while_cloud_transcription_is_on() {
        let store = SettingsStore::new();
        assert!(!store.speech_needs_key(false));
        assert!(store.speech_needs_key(true));
        store.set(SPEECH_KEY.0, SPEECH_KEY.1, "  ");
        assert!(store.speech_needs_key(true));
        store.set(SPEECH_KEY.0, SPEECH_KEY.1, "sk-1");
        assert!(!store.speech_needs_key(true));
    }

    #[test]
    fn field_type_str_covers_dynamic_select() {
        assert_eq!(field_type_str(&ConfigFieldType::DynamicSelect), "dynamic_select");
    }

    #[test]
    fn field_type_str_covers_action() {
        assert_eq!(field_type_str(&ConfigFieldType::Action), "action");
    }
}
