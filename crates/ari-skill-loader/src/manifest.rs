//! Parser for `SKILL.md` manifests.
//!
//! A `SKILL.md` is an [AgentSkills](https://agentskills.io/specification.md)
//! document: YAML frontmatter (delimited by `---` lines) followed by a Markdown
//! body. Ari-specific configuration lives entirely under `metadata.ari` in the
//! frontmatter; the body is preserved verbatim and ignored by the deterministic
//! router (it's reserved for future LLM-routing and AgentSkills tooling).
//!
//! A document is only treated as an Ari skill if `metadata.ari` is present.
//! AgentSkills documents without it parse cleanly but yield `ari_extension =
//! None`, so the loader can skip them without error.

use serde::{Deserialize, Deserializer, Serialize};
use std::collections::BTreeMap;
use std::path::Path;
use thiserror::Error;

const FRONTMATTER_DELIM: &str = "---";
const NAME_MAX_LEN: usize = 64;
const DESCRIPTION_MAX_LEN: usize = 1024;

// ── Engine compatibility ──────────────────────────────────────────────

/// The version of what skills can use: host imports, capabilities and
/// manifest fields. A skill's `metadata.ari.engine` range is checked against
/// it, so an Ari never offers a skill it can't load (ari-android#59). Raise
/// the minor version whenever skills gain something an older engine would
/// refuse, such as a host import or a setting type, and have the first skill
/// that uses it ask for the new version.
///
/// 0.6 is the first version anything checks: it brought
/// `media_service_details` and settings that belong to a music service.
/// Ranges written before it ask for nothing an engine with the check lacks.
pub const SKILL_API_VERSION: &str = "0.6.0";

/// Whether this engine's [`SKILL_API_VERSION`] is in `range`, comma-separated
/// comparisons such as `">=0.6"` or `">=0.3,<0.4"`. A range that isn't one is
/// never met, so a typo hides a skill rather than offering one that may not
/// load; the validator refuses such a range before it is published.
pub fn engine_supports(range: &str) -> bool {
    range_includes(SKILL_API_VERSION, range)
}

fn range_includes(version: &str, range: &str) -> bool {
    use std::cmp::Ordering::{Equal, Greater, Less};
    range.split(',').all(|comparison| {
        let comparison = comparison.trim();
        let Some(at) = comparison.find(|c: char| c.is_ascii_digit()) else {
            return false;
        };
        let (op, bound) = comparison.split_at(at);
        let numeric = bound
            .split('.')
            .all(|part| !part.is_empty() && part.chars().all(|c| c.is_ascii_digit()));
        if !numeric {
            return false;
        }
        let order = crate::store::compare_versions(version, bound);
        match op.trim() {
            ">=" => order != Less,
            ">" => order == Greater,
            "<=" => order != Greater,
            "<" => order == Less,
            "=" => order == Equal,
            _ => false,
        }
    })
}

// ── Skill type ────────────────────────────────────────────────────────

/// Distinguishes regular skills (enter ranking rounds) from assistant
/// providers (fire after all rounds fail).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkillType {
    /// Default — a regular skill that competes in ranking rounds.
    Skill,
    /// An assistant provider that answers when no skill matches.
    Assistant,
}

impl Default for SkillType {
    fn default() -> Self {
        SkillType::Skill
    }
}

// ── Assistant manifest types ──────────────────────────────────────────

/// Parsed from `metadata.ari.assistant`.
#[derive(Debug, Clone, PartialEq)]
pub struct AssistantManifest {
    pub provider: AssistantProvider,
    pub privacy: Privacy,
    pub api: Option<ApiConfig>,
    pub config: Vec<ConfigField>,
    /// Voice/text aliases addressable as "ask <alias> ...". The engine
    /// short-circuits the normal pipeline when an utterance starts with
    /// one of these (optionally preceded by a verb like ask/tell/use).
    /// Each entry is post-`normalize_input` form: lowercase ASCII
    /// alphanum + spaces only. Empty list = not addressable by name.
    pub aliases: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AssistantProvider {
    Builtin,
    Api,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Privacy {
    Local,
    Cloud,
}

/// Configuration for `provider: api` assistant skills.
#[derive(Debug, Clone, PartialEq)]
pub struct ApiConfig {
    pub endpoint: Option<String>,
    pub endpoint_config_key: Option<String>,
    pub default_endpoint: Option<String>,
    pub auth: AuthScheme,
    pub auth_header: Option<String>,
    pub auth_config_key: Option<String>,
    pub model_config_key: Option<String>,
    /// Key into `models.json`'s `providers` map (`openai`, `anthropic`,
    /// `google`). Set together with `tier_config_key`.
    pub model_provider: Option<String>,
    /// Which setting holds the user's tier choice. When set, the model ID is
    /// resolved from the registry catalog rather than stored verbatim, so a new
    /// provider release doesn't need a skill release. Mutually exclusive with
    /// `model_config_key`.
    pub tier_config_key: Option<String>,
    /// The tier select's own `default`, captured at parse time so resolution
    /// doesn't need the settings list threaded through it.
    pub default_tier: Option<String>,
    /// Per-tier pinned model, used when the catalog is missing or has no entry
    /// for the tier — first run, offline, or a failed fetch. Validation
    /// requires one entry per selectable tier, so the fallback can never leave
    /// a user's choice unhonoured.
    pub default_models: BTreeMap<String, String>,
    pub default_model: String,
    pub system_prompt: LocalizedPrompt,
    pub request_format: RequestFormat,
    pub response_path: String,
    pub api_version: Option<String>,
    pub api_version_header: Option<String>,
    pub max_tokens: u32,
    pub temperature: f32,
    pub web_search: Option<WebSearchConfig>,
}

/// How to ask the provider to search the web before it answers, for the calls
/// that want current information. Each field left out keeps the skill's own
/// value, so a provider that searches through the same endpoint needs only its
/// `tool`. Engines from before this block ignore it and keep calling the
/// skill's own endpoint without search, which is why it lives apart from the
/// fields above instead of changing them.
#[derive(Debug, Clone, PartialEq)]
pub struct WebSearchConfig {
    /// `{model}` is replaced with the resolved model ID, for providers that
    /// put it in the path.
    pub endpoint: Option<String>,
    pub request_format: Option<RequestFormat>,
    pub auth: Option<AuthScheme>,
    pub auth_header: Option<String>,
    pub response_path: Option<String>,
    /// Instructions for an assistant that can search, replacing the skill's
    /// own, which tell it it has no live data.
    pub system_prompt: Option<LocalizedPrompt>,
    /// The provider's search tool, sent as the request's only tool.
    pub tool: serde_json::Value,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthScheme {
    Bearer,
    Header,
    None,
}

/// A cloud assistant's `system_prompt`, in one or more locales.
///
/// Wire format accepts either:
///
/// ```yaml
/// system_prompt: "You are Ari."           # legacy: implicit en
/// ```
///
/// or:
///
/// ```yaml
/// system_prompt:
///   en: "You are Ari."
///   it: "Sei Ari."
/// ```
///
/// Internally always a `BTreeMap<String, String>` keyed by ISO 639-1
/// lowercase locale code. Lookup via [`for_locale`](Self::for_locale)
/// falls back to canonical English when the requested locale isn't
/// shipped.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LocalizedPrompt {
    /// Per-locale prompt strings. Always contains an `"en"` entry —
    /// the parser synthesises one from a legacy plain-string value.
    by_locale: BTreeMap<String, String>,
}

impl LocalizedPrompt {
    /// Construct from a single English string. Used by the parser to
    /// upgrade the legacy `system_prompt: "..."` form, and by tests /
    /// programmatic builders via the `From<&str> / From<String>`
    /// impls below.
    pub fn from_english(prompt: String) -> Self {
        let mut by_locale = BTreeMap::new();
        by_locale.insert("en".to_string(), prompt);
        Self { by_locale }
    }

    /// Construct from a pre-built map. Used by tests and any caller
    /// that builds the prompts programmatically. Returns `None` if
    /// the map is missing the canonical-English entry — every
    /// localised prompt must have an English baseline to fall back to.
    pub fn from_map(by_locale: BTreeMap<String, String>) -> Option<Self> {
        if !by_locale.contains_key("en") {
            return None;
        }
        Some(Self { by_locale })
    }

    /// The prompt for the given locale, or canonical English if the
    /// requested locale isn't shipped. The `"en"` entry is guaranteed
    /// present by the constructor invariants.
    pub fn for_locale(&self, locale: &str) -> &str {
        self.by_locale
            .get(locale)
            .unwrap_or_else(|| {
                self.by_locale
                    .get("en")
                    .expect("canonical English prompt guaranteed by constructor")
            })
            .as_str()
    }

    /// Locales the prompt has explicit translations for. Always
    /// includes `"en"`; sorted alphabetically.
    pub fn supported_locales(&self) -> Vec<String> {
        self.by_locale.keys().cloned().collect()
    }
}

impl From<&str> for LocalizedPrompt {
    fn from(s: &str) -> Self {
        LocalizedPrompt::from_english(s.to_string())
    }
}

impl From<String> for LocalizedPrompt {
    fn from(s: String) -> Self {
        LocalizedPrompt::from_english(s)
    }
}

impl<'de> Deserialize<'de> for LocalizedPrompt {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        // Accept either a plain string (legacy) or a string→string
        // map (new). serde_yaml_ng routes both through the
        // `serde::de::Value`-style untagged path; using
        // serde_json::Value is uniform across YAML and JSON inputs.
        use serde::de::Error;
        let v = serde_yaml_ng::Value::deserialize(deserializer)?;
        match v {
            serde_yaml_ng::Value::String(s) => Ok(LocalizedPrompt::from_english(s)),
            serde_yaml_ng::Value::Mapping(m) => {
                let mut by_locale = BTreeMap::new();
                for (k, val) in m {
                    let k_str = match k {
                        serde_yaml_ng::Value::String(s) => s,
                        other => {
                            return Err(Error::custom(format!(
                                "system_prompt locale key must be a string, got {other:?}"
                            )));
                        }
                    };
                    let v_str = match val {
                        serde_yaml_ng::Value::String(s) => s,
                        other => {
                            return Err(Error::custom(format!(
                                "system_prompt[{k_str:?}] must be a string, got {other:?}"
                            )));
                        }
                    };
                    by_locale.insert(k_str, v_str);
                }
                if !by_locale.contains_key("en") {
                    return Err(Error::custom(
                        "system_prompt map must contain an 'en' entry — \
                         English is the canonical fallback locale",
                    ));
                }
                Ok(LocalizedPrompt { by_locale })
            }
            other => Err(Error::custom(format!(
                "system_prompt must be a string or a {{locale: prompt}} map, got {other:?}"
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RequestFormat {
    /// Chat Completions, which OpenAI-compatible APIs share.
    Openai,
    Anthropic,
    /// OpenAI's Responses API, the only one of theirs that searches the web
    /// with the general models.
    OpenaiResponses,
    /// Gemini's own `generateContent`; its OpenAI-compatible endpoint can't
    /// ground answers in Google Search.
    Gemini,
}

impl Default for RequestFormat {
    fn default() -> Self {
        RequestFormat::Openai
    }
}

/// A user-configurable field rendered in Settings.
#[derive(Debug, Clone, PartialEq)]
pub struct ConfigField {
    pub key: String,
    pub label: String,
    pub field_type: ConfigFieldType,
    pub required: bool,
    pub default: Option<String>,
    /// Optional visibility gate: the field is only shown when another
    /// field's effective value matches one of the listed values.
    /// `None` means "always visible". Lets skills declare conditional
    /// settings like "only show 'Default task list' when 'Save
    /// reminders to' is `tasks` or `both`" without the frontend
    /// needing skill-specific logic.
    pub show_when: Option<ShowWhen>,
    /// Optional music service the field belongs to, such as `spotify` for its
    /// Client ID: the field is only shown while the host can play that
    /// service, in an app or the browser. `None` means "always visible".
    /// An engine that predates this ignores it and shows the field.
    pub media_service: Option<String>,
    /// When true, the frontend runs the skill's `settings_query` for this
    /// field on `depends_on` change and shows a ✓/✗ validity result.
    pub validate: bool,
    /// Other field keys whose (committed) values this field's
    /// `dynamic_select`/`validate` query depends on. A change to any of them
    /// (when all are non-empty) re-runs the query. Passed to the skill as the
    /// `values` map.
    pub depends_on: Vec<String>,
    /// Optional guidance shown near the field in Settings. `None` = no help.
    pub help_text: Option<String>,
    /// Optional disclosure-group label. Fields sharing a non-`None` value are
    /// rendered collapsed under one expander carrying this label. `None` =
    /// always shown at top level.
    pub collapsed_group: Option<String>,
    /// Optional soft-keyboard hint for text entry. `None` = ordinary text.
    pub keyboard: Option<KeyboardHint>,
}

/// How a text field should be typed on a soft keyboard.
///
/// Deliberately *not* a new [`ConfigFieldType`]. A frontend skips a field
/// whose type it doesn't recognise, so retyping the Home Assistant URL as
/// `type: url` would make the box vanish on any client older than the
/// change — for a required field, that bricks the skill's setup. An
/// unrecognised `keyboard:` is ignored instead, and the field still renders
/// as plain text, so skills can adopt this without waiting for every
/// install to catch up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyboardHint {
    /// A URL. Suppresses the auto-capitalisation and the space-after-a-dot
    /// that a prose keyboard inserts into a hostname.
    Url,
}

impl KeyboardHint {
    fn parse(raw: Option<&str>) -> Option<Self> {
        // Unknown values fall back to `None` rather than erroring: a
        // manifest written for a newer schema must still load here.
        match raw?.trim() {
            "url" => Some(Self::Url),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Url => "url",
        }
    }
}

/// Declarative visibility gate on a [`ConfigField`]. The frontend
/// looks up the field with `key`, resolves its effective value (stored
/// value, or default if none stored), and renders the gated field
/// only if that value appears in `equals`.
#[derive(Debug, Clone, PartialEq)]
pub struct ShowWhen {
    pub key: String,
    pub equals: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ConfigFieldType {
    Text,
    Secret,
    Select { options: Vec<SelectOption> },
    /// Frontend-populated picker: options are the platform calendars
    /// available at runtime (queried via `CalendarContract.Calendars`
    /// on Android). Manifest declares the field with no `options:`
    /// block; the renderer fills it in. Persisted value is the
    /// platform calendar id as a string.
    DeviceCalendar,
    /// Frontend-populated picker: options are the platform task lists
    /// available at runtime (OpenTasks `ContentProvider` on Android,
    /// exposed by Tasks.org / jtx Board / etc). Same shape as
    /// `DeviceCalendar` — manifest declares with no options, renderer
    /// fills them in, persisted value is the task list id as a string.
    DeviceTaskList,
    /// Skill-populated dropdown: the options are fetched by the skill at
    /// settings-time via the `settings_query` export. Manifest declares the
    /// field with no static `options:` (the skill supplies them). Persisted
    /// value is the chosen option's `value` string.
    DynamicSelect,
    /// A button that invokes the skill's `settings_action` export with the
    /// current form values. Effectful (unlike `validate`/`dynamic_select`,
    /// which are read-only). The frontend renders a button + a ✓/✗ result
    /// line. Declares no `options:`. Persists nothing itself; the action's
    /// side effects (e.g. writing a token via `setting_set`) do the work.
    Action,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SelectOption {
    pub value: String,
    pub label: String,
    pub download_url: Option<String>,
    pub download_bytes: Option<u64>,
}

// ── Skill examples ───────────────────────────────────────────────────

/// One example utterance in a SKILL.md manifest. The phrase may carry
/// `{slot}` placeholders, each standing for a run of words the scorer
/// binds to the named argument — `play {song}` matches "play hotel
/// california" and yields `song = "hotel california"`.
///
/// `weight` is the score a full match contributes, on the same 0..=1
/// scale as `matching.patterns`. Oblique phrasings that could plausibly
/// belong to another skill should sit lower than explicit ones.
#[derive(Debug, Clone, PartialEq)]
pub struct SkillExample {
    pub text: String,
    pub args: Option<serde_json::Value>,
    pub weight: f32,
}

const MIN_EXAMPLES: usize = 5;

// ── Errors ─────────────────────────────────────────────────────────────

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ManifestError {
    #[error("file is missing the opening `---` frontmatter delimiter")]
    MissingFrontmatterStart,

    #[error("file is missing the closing `---` frontmatter delimiter")]
    MissingFrontmatterEnd,

    #[error("YAML frontmatter could not be parsed: {0}")]
    YamlParse(String),

    #[error("`name` field is required")]
    MissingName,

    #[error("`name` must be 1-{NAME_MAX_LEN} characters")]
    NameLength,

    #[error("`name` may only contain lowercase letters, digits, and hyphens")]
    NameCharset,

    #[error("`name` must not start or end with a hyphen")]
    NameHyphenEdge,

    #[error("`name` must not contain consecutive hyphens")]
    NameDoubleHyphen,

    #[error("`name` ({name:?}) must match the parent directory name ({dir:?})")]
    NameDirMismatch { name: String, dir: String },

    #[error("`description` field is required")]
    MissingDescription,

    #[error("`description` must be 1-{DESCRIPTION_MAX_LEN} characters")]
    DescriptionLength,

    #[error("`metadata.ari.id` is required")]
    MissingAriId,

    #[error("`metadata.ari.version` is required")]
    MissingAriVersion,

    #[error("`metadata.ari.engine` is required")]
    MissingAriEngine,

    #[error("`metadata.ari.matching.patterns` must contain at least one entry")]
    EmptyPatterns,

    #[error("a matching pattern must contain either `keywords` or `regex`")]
    PatternMissingMatcher,

    #[error("a matching pattern must not contain both `keywords` and `regex`")]
    PatternConflictingMatcher,

    #[error("`keywords` list must not be empty")]
    EmptyKeywords,

    #[error("suggest phrase {phrase:?} needs at least one word outside its {{slots}}")]
    SuggestPhraseWithoutWords { phrase: String },

    #[error("starter {phrase:?} is sent as written, so it can't have {{slots}}")]
    StarterHasSlot { phrase: String },

    #[error(
        "exactly one of `metadata.ari.declarative` or `metadata.ari.wasm` must be present \
         (found {found})"
    )]
    BehaviourCardinality { found: &'static str },

    #[error(
        "declarative skill must set exactly one of `response`, `response_pick`, or \
         `response_template`"
    )]
    DeclarativeResponseCardinality,

    #[error("`response_pick` list must not be empty")]
    EmptyResponsePick,

    #[error(
        "`metadata.ari.matching.custom_score = true` is only valid for WASM skills"
    )]
    CustomScoreWithoutWasm,

    #[error("`metadata.ari.assistant` is required when `type` is `assistant`")]
    MissingAssistantBlock,

    #[error("`metadata.ari.assistant` must not be present for regular skills")]
    UnexpectedAssistantBlock,

    #[error("assistant skill must not have `matching`, `declarative`, or `wasm` blocks")]
    AssistantHasSkillFields,

    #[error("`metadata.ari.assistant.provider` is required")]
    MissingAssistantProvider,

    #[error("`metadata.ari.assistant.privacy` is required")]
    MissingAssistantPrivacy,

    #[error("`metadata.ari.assistant.api` is required when provider is `api`")]
    MissingApiBlock,

    #[error("`metadata.ari.assistant.api` must not be present when provider is `builtin`")]
    UnexpectedApiBlock,

    #[error("`metadata.ari.assistant.api` must have either `endpoint` or `endpoint_config_key`")]
    MissingEndpoint,

    #[error("`metadata.ari.assistant.api` must not have both `endpoint` and `endpoint_config_key`")]
    ConflictingEndpoint,

    #[error("`metadata.ari.assistant.api.default_model` is required")]
    MissingDefaultModel,

    #[error("`metadata.ari.assistant.api.tier_config_key` requires `model_provider`")]
    MissingModelProvider,

    #[error(
        "`metadata.ari.assistant.api` must not have both `model_config_key` and \
         `tier_config_key` — a skill either stores a model ID or resolves a tier"
    )]
    ConflictingModelSource,

    #[error(
        "`metadata.ari.assistant.api.default_models` has no entry for tier `{tier}`, \
         offered by setting `{key}` — there would be no offline fallback for it"
    )]
    MissingTierDefault { tier: String, key: String },

    #[error("setting `{key}` referenced by `tier_config_key` must be a `select` with options")]
    TierKeyNotSelect { key: String },

    #[error("`metadata.ari.assistant.api.system_prompt` is required")]
    MissingSystemPrompt,

    #[error("`metadata.ari.assistant.api.response_path` is required")]
    MissingResponsePath,

    #[error("`metadata.ari.assistant.api.auth_config_key` is required when auth is not `none`")]
    MissingAuthConfigKey,

    #[error("`metadata.ari.assistant.api.web_search.tool` is required and must be a map")]
    MissingWebSearchTool,

    #[error("config key `{key}` referenced by `{field}` not found in config array")]
    ConfigKeyNotFound { key: String, field: String },

    #[error("invalid response_path syntax: `{path}`")]
    InvalidResponsePath { path: String },

    #[error("`metadata.ari.examples` must contain at least {MIN_EXAMPLES} entries (found {found})")]
    TooFewExamples { found: usize },

    #[error("example utterance missing `text` field")]
    ExampleMissingText,

    #[error("`metadata.ari.wasm.memory_limit_mb` must be 1..=16 (found {found})")]
    MemoryLimitOutOfRange { found: u32 },

    #[error(
        "`metadata.ari.assistant.aliases` entry {value:?} is invalid — must be \
         lowercase ASCII alphanumeric + single spaces, no leading/trailing/double spaces"
    )]
    InvalidAlias { value: String },
}

/// A fully parsed `SKILL.md`. Holds both the raw AgentSkills frontmatter fields
/// and (when present) the Ari-specific extension.
#[derive(Debug, Clone, PartialEq)]
pub struct Skillfile {
    pub name: String,
    pub description: String,
    pub license: Option<String>,
    pub compatibility: Option<String>,
    pub ari_extension: Option<AriExtension>,
    pub body: String,
}

/// Everything that lives under `metadata.ari` in the frontmatter.
#[derive(Debug, Clone, PartialEq)]
pub struct AriExtension {
    pub id: String,
    pub version: String,
    /// The name people see, such as "Home Assistant", where `name` is the
    /// identifier "home-assistant". Translated per `SKILL.{locale}.md`.
    pub display_name: Option<String>,
    /// A phrase an empty conversation offers to try, sent as written when
    /// tapped, such as "set a timer for 5 minutes". Translated per
    /// `SKILL.{locale}.md`; never has `{slots}`.
    pub starter: Option<String>,
    pub author: Option<String>,
    pub homepage: Option<String>,
    /// The skill API versions this skill runs on, such as `">=0.6"`: see
    /// [`engine_supports`].
    pub engine: String,
    pub capabilities: Vec<Capability>,
    pub platforms: Option<Vec<String>>,
    pub languages: Vec<String>,
    pub skill_type: SkillType,
    /// Present only for regular skills (`skill_type == Skill`).
    pub specificity: SpecificityLevel,
    /// Present only for regular skills (`skill_type == Skill`).
    pub matching: Option<Matching>,
    /// Present only for regular skills (`skill_type == Skill`).
    pub behaviour: Option<Behaviour>,
    /// Present only for assistant skills (`skill_type == Assistant`).
    pub assistant: Option<AssistantManifest>,
    /// Example utterances the phrase tier matches. Required for
    /// regular skills (minimum 5), optional for assistant skills.
    pub examples: Vec<SkillExample>,
    /// Phrases that clearly need this skill, so Ari can suggest it to
    /// someone who hasn't installed it (ari-android#44). Same `{slot}`
    /// templates as examples, matched against the whole utterance. Opt-in:
    /// a skill without any is never suggested. Kept narrow on purpose,
    /// because an uninstalled skill can't decline a request the way an
    /// installed one can, so these must not catch anything else.
    pub suggest: Vec<String>,
    /// User-configurable fields for this skill, rendered as a settings
    /// panel in the frontend. Any skill type may declare these —
    /// WASM skills read current values at runtime via the `storage_kv`
    /// host imports, declarative skills via `{{config.<key>}}` template
    /// interpolation, and assistant skills via the `auth_config_key` /
    /// `model_config_key` cross-references inside `assistant.api`.
    ///
    /// For legacy assistant manifests that still declare
    /// `metadata.ari.assistant.config`, the parser copies those entries
    /// into this field so old and new frontmatter produce the same
    /// runtime shape. The deprecated sub-location stays readable but
    /// new skills should put settings at the top level.
    pub settings: Vec<ConfigField>,
    /// Fallback-tier declaration, or `None` if this skill is not a fallback.
    /// Parsed from `metadata.ari.fallback`.
    pub fallback: Option<ari_core::FallbackTier>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpecificityLevel {
    Low,
    Medium,
    High,
}

impl SpecificityLevel {
    pub fn as_core(self) -> ari_core::Specificity {
        match self {
            SpecificityLevel::Low => ari_core::Specificity::Low,
            SpecificityLevel::Medium => ari_core::Specificity::Medium,
            SpecificityLevel::High => ari_core::Specificity::High,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Capability {
    Http,
    Location,
    Notifications,
    LaunchApp,
    Clipboard,
    Tts,
    StorageKv,
    /// Read/write access to the platform calendar provider
    /// (`CalendarContract` on Android). Lets a skill enumerate the
    /// user's calendars and insert VEVENTs — needed by the reminder
    /// skill's "Calendar" / "Both" destination modes.
    Calendar,
    /// Read/write access to the platform task provider (OpenTasks
    /// `ContentProvider` on Android, surfaced through Tasks.org / jtx
    /// Board / etc). Lets a skill enumerate the user's task lists and
    /// insert VTODOs — the default destination for the reminder skill.
    Tasks,
    /// Permission to launch an external authorization (OAuth/IndieAuth)
    /// browser round-trip via `ari::authorize`. The host opens a URL in
    /// the system browser and returns the redirect's callback query
    /// params. Generic — carries no protocol knowledge.
    Authorize,
    /// Permission to emit a `media` action — the frontend plays/controls a
    /// free-text query in a music app. Pure frontend: no WASM host import.
    MediaControl,
    /// Permission to call `ari::media_services()` — returns the canonical ids
    /// of installed music services — and `ari::media_service_details()`,
    /// which adds the ones the host plays in the browser. Host-import
    /// capability (needs the WASM import); granted only by hosts that
    /// implement it.
    MediaServices,
    /// Permission to emit a critical, full-takeover alert — one that breaks
    /// through Do Not Disturb and takes over the locked screen (the timer's
    /// "your timer's up" alarm). Pure frontend: no WASM host import. On
    /// Android the frontend maps this to the `USE_FULL_SCREEN_INTENT`
    /// special-access permission and nudges the user to grant it when a
    /// skill declaring the capability is installed. (Apple calls the same
    /// concept "Critical Alerts".)
    CriticalAlert,
    /// Permission to emit an `alarm` action — the frontend sets a device
    /// alarm (Android: the `AlarmClock` intent family; the user's Clock app
    /// owns scheduling, reboot persistence and ringing) or opens the alarm
    /// list. Pure frontend: no WASM host import.
    Alarm,
    /// Permission to emit a `navigate` action — the frontend starts navigation
    /// to a destination (Android: an `ACTION_VIEW` `geo:` intent to the user's
    /// default maps app, or `google.navigation:` for turn-by-turn). The maps
    /// app owns routing, tiles and live traffic. Pure frontend: no WASM host
    /// import.
    Navigation,
    /// Permission to emit a `message` action — the frontend either sends a
    /// message outright or hands it to another app's compose surface with the
    /// text already filled in. Pure frontend: no WASM host import.
    ///
    /// This is the only capability whose action can be *irreversible and
    /// outward-facing* — a sent message cannot be recalled, and it reaches
    /// somebody other than the user. Skills declaring it are expected to
    /// confirm before a true send; see the send-message design doc.
    SendMessage,
    /// Lookup-only access to the user's address book: ask about a name,
    /// get back matching people and the services they can be reached on.
    /// Host-import capability. There is no enumeration — a skill can never
    /// walk the contact list, only ask about a name the user already said.
    ///
    /// The most sensitive capability on the list, more so than `location`,
    /// which is deliberately kept coarse. Declaring it alongside `http`
    /// puts address-book access and arbitrary network egress in one
    /// sandbox; that combination is legitimate for a messaging skill and
    /// warrants a hard look in review everywhere else.
    Contacts,
    /// Reply into a conversation the user has a live notification for.
    ///
    /// Grants both halves of that: the `live_conversations` import, which
    /// reports the display names of threads that can be answered right now,
    /// and permission to emit a `reply` action. They are one capability
    /// because a skill that could emit a reply without seeing what's live
    /// would be guessing which thread it was answering.
    ///
    /// The frontend reads notifications to make this work, but a skill never
    /// sees one — only names.
    Reply,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Matching {
    pub patterns: Vec<MatchPattern>,
    pub custom_score: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub enum MatchPattern {
    Keywords { words: Vec<String>, weight: f32 },
    Regex { pattern: String, weight: f32 },
}

impl MatchPattern {
    pub fn weight(&self) -> f32 {
        match self {
            MatchPattern::Keywords { weight, .. } | MatchPattern::Regex { weight, .. } => *weight,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Behaviour {
    Declarative(DeclarativeBehaviour),
    Wasm(WasmBehaviour),
}

#[derive(Debug, Clone, PartialEq)]
pub struct DeclarativeBehaviour {
    pub response: ResponseSpec,
    pub action: Option<serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ResponseSpec {
    Fixed(String),
    Pick(Vec<String>),
    Template(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct WasmBehaviour {
    pub module: String,
    pub memory_limit_mb: u32,
}

impl Skillfile {
    /// Parse a `SKILL.md` from raw bytes. `parent_dir_name` is the name of the
    /// directory that contains the file (used to enforce the AgentSkills rule
    /// that `name` must match the parent dir). Pass `None` to skip that check —
    /// useful for unit tests that don't care about on-disk layout.
    pub fn parse(source: &str, parent_dir_name: Option<&str>) -> Result<Self, ManifestError> {
        let (frontmatter, body) = split_frontmatter(source)?;
        let raw: RawDocument = serde_yaml_ng::from_str(frontmatter)
            .map_err(|e| ManifestError::YamlParse(e.to_string()))?;

        let name = raw.name.ok_or(ManifestError::MissingName)?;
        validate_name(&name)?;
        if let Some(dir) = parent_dir_name {
            if dir != name {
                return Err(ManifestError::NameDirMismatch {
                    name: name.clone(),
                    dir: dir.to_string(),
                });
            }
        }

        let description = raw.description.ok_or(ManifestError::MissingDescription)?;
        if description.is_empty() || description.len() > DESCRIPTION_MAX_LEN {
            return Err(ManifestError::DescriptionLength);
        }

        let ari_extension = raw
            .metadata
            .as_ref()
            .and_then(|m| m.ari.as_ref())
            .map(AriExtension::from_raw)
            .transpose()?;

        Ok(Skillfile {
            name,
            description,
            license: raw.license,
            compatibility: raw.compatibility,
            ari_extension,
            body: body.to_string(),
        })
    }

    /// Convenience: parse a file on disk, deriving `parent_dir_name` from the
    /// path.
    pub fn parse_file(path: &Path) -> Result<Self, ManifestError> {
        let source = std::fs::read_to_string(path)
            .map_err(|e| ManifestError::YamlParse(format!("could not read {path:?}: {e}")))?;
        let parent = path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str());
        Self::parse(&source, parent)
    }
}

impl AriExtension {
    /// Check that the skill has enough example utterances. Called by
    /// the validator at PR review time, not at install time — existing
    /// skills without examples must still load.
    pub fn validate_examples(&self) -> Result<(), ManifestError> {
        if self.skill_type == SkillType::Skill && self.examples.len() < MIN_EXAMPLES {
            return Err(ManifestError::TooFewExamples {
                found: self.examples.len(),
            });
        }
        Ok(())
    }

    fn from_raw(raw: &RawAriExtension) -> Result<Self, ManifestError> {
        let id = raw
            .id
            .clone()
            .filter(|s| !s.is_empty())
            .ok_or(ManifestError::MissingAriId)?;
        let version = raw
            .version
            .clone()
            .filter(|s| !s.is_empty())
            .ok_or(ManifestError::MissingAriVersion)?;
        let engine = raw
            .engine
            .clone()
            .filter(|s| !s.is_empty())
            .ok_or(ManifestError::MissingAriEngine)?;

        let skill_type = raw.skill_type.unwrap_or_default();

        // Resolve user-facing settings. Top-level `metadata.ari.settings`
        // is the canonical location. For back-compat with pre-migration
        // assistant manifests we also accept `metadata.ari.assistant.config`
        // — but only when `settings` is empty. Mixing both is a bug we'd
        // rather surface than silently merge, so if both are populated we
        // error out.
        let settings_raw: &[RawConfigField] = if !raw.settings.is_empty() {
            if let Some(asst) = raw.assistant.as_ref() {
                if !asst.config.is_empty() {
                    return Err(ManifestError::YamlParse(
                        "skill declares both top-level `settings` and legacy \
                         `assistant.config` — pick one (prefer top-level `settings`)"
                            .to_string(),
                    ));
                }
            }
            &raw.settings
        } else {
            raw.assistant
                .as_ref()
                .map(|a| a.config.as_slice())
                .unwrap_or(&[])
        };
        let settings = settings_raw
            .iter()
            .map(ConfigField::from_raw)
            .collect::<Result<Vec<_>, _>>()?;

        // Validate show_when cross-refs — each gated field must point
        // at a real sibling. Failing loudly at parse time prevents
        // invisible-settings bugs where a typo in `show_when.key`
        // silently hides the field forever.
        for field in &settings {
            if let Some(sw) = &field.show_when {
                if !settings.iter().any(|f| f.key == sw.key) {
                    return Err(ManifestError::ConfigKeyNotFound {
                        key: sw.key.clone(),
                        field: format!("show_when on `{}`", field.key),
                    });
                }
            }
        }

        let (matching, behaviour, assistant) = match skill_type {
            SkillType::Skill => {
                if raw.assistant.is_some() {
                    return Err(ManifestError::UnexpectedAssistantBlock);
                }
                let raw_matching =
                    raw.matching.as_ref().ok_or(ManifestError::EmptyPatterns)?;
                let matching = Matching::from_raw(raw_matching)?;

                let behaviour = match (raw.declarative.as_ref(), raw.wasm.as_ref()) {
                    (Some(d), None) => {
                        Behaviour::Declarative(DeclarativeBehaviour::from_raw(d)?)
                    }
                    (None, Some(w)) => Behaviour::Wasm(WasmBehaviour::from_raw(w)?),
                    (None, None) => {
                        return Err(ManifestError::BehaviourCardinality {
                            found: "neither",
                        })
                    }
                    (Some(_), Some(_)) => {
                        return Err(ManifestError::BehaviourCardinality { found: "both" })
                    }
                };

                if matching.custom_score && !matches!(behaviour, Behaviour::Wasm(_)) {
                    return Err(ManifestError::CustomScoreWithoutWasm);
                }

                (Some(matching), Some(behaviour), None)
            }
            SkillType::Assistant => {
                if raw.matching.is_some()
                    || raw.declarative.is_some()
                    || raw.wasm.is_some()
                {
                    return Err(ManifestError::AssistantHasSkillFields);
                }
                let raw_asst = raw
                    .assistant
                    .as_ref()
                    .ok_or(ManifestError::MissingAssistantBlock)?;
                let assistant = AssistantManifest::from_raw(raw_asst, &settings)?;
                (None, None, Some(assistant))
            }
        };

        // Parse examples.
        let examples: Vec<SkillExample> = raw
            .examples
            .iter()
            .map(|e| {
                let text = e
                    .text
                    .clone()
                    .filter(|s| !s.is_empty())
                    .ok_or(ManifestError::ExampleMissingText)?;
                Ok(SkillExample {
                    text,
                    args: e.args.clone(),
                    weight: e.weight.unwrap_or(1.0),
                })
            })
            .collect::<Result<Vec<_>, ManifestError>>()?;

        // A phrase that's all slots would match anything said, so each
        // needs at least one word of its own.
        let suggest: Vec<String> = raw.suggest.iter().map(|p| p.trim().to_string()).collect();
        if let Some(bad) = suggest.iter().find(|p| !phrase_has_words(p)) {
            return Err(ManifestError::SuggestPhraseWithoutWords { phrase: bad.clone() });
        }

        let display_name = given(&raw.display_name);
        let starter = given(&raw.starter);
        if let Some(phrase) = starter.as_ref().filter(|p| p.contains(['{', '}'])) {
            return Err(ManifestError::StarterHasSlot { phrase: phrase.clone() });
        }

        Ok(AriExtension {
            id,
            version,
            display_name,
            starter,
            author: raw.author.clone(),
            homepage: raw.homepage.clone(),
            engine,
            capabilities: raw.capabilities.clone().unwrap_or_default(),
            platforms: raw.platforms.clone(),
            languages: raw.languages.clone().unwrap_or_default(),
            skill_type,
            specificity: raw.specificity.unwrap_or(SpecificityLevel::Medium),
            matching,
            behaviour,
            assistant,
            examples,
            suggest,
            settings,
            fallback: raw.fallback.as_ref().map(|f| ari_core::FallbackTier {
                requires_setting: f.requires_setting.clone(),
            }),
        })
    }
}

/// `value` trimmed, or None when it's missing or blank.
fn given(value: &Option<String>) -> Option<String> {
    value.as_deref().map(str::trim).filter(|v| !v.is_empty()).map(String::from)
}

/// Whether `phrase` has a letter or digit outside its `{slots}`.
fn phrase_has_words(phrase: &str) -> bool {
    let mut depth = 0u32;
    phrase.chars().any(|c| match c {
        '{' => {
            depth += 1;
            false
        }
        '}' => {
            depth = depth.saturating_sub(1);
            false
        }
        c => depth == 0 && c.is_alphanumeric(),
    })
}

impl Matching {
    fn from_raw(raw: &RawMatching) -> Result<Self, ManifestError> {
        if raw.patterns.is_empty() {
            return Err(ManifestError::EmptyPatterns);
        }
        let patterns = raw
            .patterns
            .iter()
            .map(MatchPattern::from_raw)
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Matching {
            patterns,
            custom_score: raw.custom_score.unwrap_or(false),
        })
    }
}

impl MatchPattern {
    fn from_raw(raw: &RawPattern) -> Result<Self, ManifestError> {
        let weight = raw.weight.unwrap_or(1.0);
        match (raw.keywords.as_ref(), raw.regex.as_ref()) {
            (Some(words), None) => {
                if words.is_empty() {
                    return Err(ManifestError::EmptyKeywords);
                }
                Ok(MatchPattern::Keywords {
                    words: words.iter().map(|w| w.to_lowercase()).collect(),
                    weight,
                })
            }
            (None, Some(pattern)) => Ok(MatchPattern::Regex {
                pattern: pattern.clone(),
                weight,
            }),
            (None, None) => Err(ManifestError::PatternMissingMatcher),
            (Some(_), Some(_)) => Err(ManifestError::PatternConflictingMatcher),
        }
    }
}

impl DeclarativeBehaviour {
    fn from_raw(raw: &RawDeclarative) -> Result<Self, ManifestError> {
        let response = match (
            raw.response.as_ref(),
            raw.response_pick.as_ref(),
            raw.response_template.as_ref(),
        ) {
            (Some(r), None, None) => ResponseSpec::Fixed(r.clone()),
            (None, Some(p), None) => {
                if p.is_empty() {
                    return Err(ManifestError::EmptyResponsePick);
                }
                ResponseSpec::Pick(p.clone())
            }
            (None, None, Some(t)) => ResponseSpec::Template(t.clone()),
            _ => return Err(ManifestError::DeclarativeResponseCardinality),
        };
        Ok(DeclarativeBehaviour {
            response,
            action: raw.action.clone(),
        })
    }
}

impl WasmBehaviour {
    fn from_raw(raw: &RawWasm) -> Result<Self, ManifestError> {
        let mem = raw.memory_limit_mb.unwrap_or(16);
        if !(1..=16).contains(&mem) {
            return Err(ManifestError::MemoryLimitOutOfRange { found: mem });
        }
        Ok(WasmBehaviour {
            module: raw.module.clone(),
            memory_limit_mb: mem,
        })
    }
}

impl AssistantManifest {
    /// `settings` is the already-merged settings list from
    /// [`AriExtension::from_raw`] — the top-level `metadata.ari.settings`
    /// (new) or the legacy `metadata.ari.assistant.config` (old),
    /// whichever was present. This struct mirrors it into its own
    /// `config` field so callers that still read `manifest.config`
    /// stay working during the transition.
    fn from_raw(raw: &RawAssistant, settings: &[ConfigField]) -> Result<Self, ManifestError> {
        let provider = raw.provider.ok_or(ManifestError::MissingAssistantProvider)?;
        let privacy = raw.privacy.ok_or(ManifestError::MissingAssistantPrivacy)?;

        let api = match provider {
            AssistantProvider::Api => {
                let raw_api = raw.api.as_ref().ok_or(ManifestError::MissingApiBlock)?;
                Some(ApiConfig::from_raw(raw_api, settings)?)
            }
            AssistantProvider::Builtin => {
                if raw.api.is_some() {
                    return Err(ManifestError::UnexpectedApiBlock);
                }
                None
            }
        };

        let aliases = raw
            .aliases
            .iter()
            .map(|a| validate_alias(a))
            .collect::<Result<Vec<_>, _>>()?;

        Ok(AssistantManifest {
            provider,
            privacy,
            api,
            config: settings.to_vec(),
            aliases,
        })
    }
}

/// Validate one entry from `metadata.ari.assistant.aliases`. Aliases
/// must be lowercase ASCII alphanumeric with single-space separators
/// (so they survive `normalize_input` byte-for-byte). Returns the
/// trimmed value on success or `InvalidAlias` on any rule violation.
fn validate_alias(raw: &str) -> Result<String, ManifestError> {
    let bad = || ManifestError::InvalidAlias {
        value: raw.to_string(),
    };
    if raw.is_empty() {
        return Err(bad());
    }
    if raw.starts_with(' ') || raw.ends_with(' ') {
        return Err(bad());
    }
    if raw.contains("  ") {
        return Err(bad());
    }
    let mut chars = raw.chars();
    while let Some(c) = chars.next() {
        let ok = c == ' ' || (c.is_ascii_alphanumeric() && !c.is_ascii_uppercase());
        if !ok {
            return Err(bad());
        }
    }
    Ok(raw.to_string())
}

impl ApiConfig {
    fn from_raw(
        raw: &RawApiConfig,
        settings: &[ConfigField],
    ) -> Result<Self, ManifestError> {
        // Endpoint: exactly one of fixed or config-key.
        match (&raw.endpoint, &raw.endpoint_config_key) {
            (None, None) => return Err(ManifestError::MissingEndpoint),
            (Some(_), Some(_)) => return Err(ManifestError::ConflictingEndpoint),
            _ => {}
        }

        let auth = raw.auth.unwrap_or(AuthScheme::None);
        let mut default_tier = None;

        // Auth config key required when auth is not none.
        if !matches!(auth, AuthScheme::None) && raw.auth_config_key.is_none() {
            return Err(ManifestError::MissingAuthConfigKey);
        }

        let default_model = raw
            .default_model
            .clone()
            .filter(|s| !s.is_empty())
            .ok_or(ManifestError::MissingDefaultModel)?;

        let system_prompt = raw
            .system_prompt
            .clone()
            .filter(|p| !p.for_locale("en").is_empty())
            .ok_or(ManifestError::MissingSystemPrompt)?;

        let response_path = raw
            .response_path
            .clone()
            .filter(|s| !s.is_empty())
            .ok_or(ManifestError::MissingResponsePath)?;

        validate_response_path(&response_path)?;

        // Validate that referenced config keys exist. Resolves against
        // the unified settings list (top-level `metadata.ari.settings` —
        // or the legacy `assistant.config` location, since
        // `AriExtension::from_raw` merges them before we get here).
        let config_keys: Vec<&str> = settings.iter().map(|f| f.key.as_str()).collect();

        if let Some(ref key) = raw.auth_config_key {
            if !config_keys.contains(&key.as_str()) {
                return Err(ManifestError::ConfigKeyNotFound {
                    key: key.clone(),
                    field: "auth_config_key".to_string(),
                });
            }
        }
        if let Some(ref key) = raw.model_config_key {
            if !config_keys.contains(&key.as_str()) {
                return Err(ManifestError::ConfigKeyNotFound {
                    key: key.clone(),
                    field: "model_config_key".to_string(),
                });
            }
        }
        if let Some(ref key) = raw.endpoint_config_key {
            if !config_keys.contains(&key.as_str()) {
                return Err(ManifestError::ConfigKeyNotFound {
                    key: key.clone(),
                    field: "endpoint_config_key".to_string(),
                });
            }
        }

        if let Some(ref key) = raw.tier_config_key {
            if raw.model_config_key.is_some() {
                return Err(ManifestError::ConflictingModelSource);
            }
            if raw.model_provider.is_none() {
                return Err(ManifestError::MissingModelProvider);
            }

            let field = settings
                .iter()
                .find(|f| &f.key == key)
                .ok_or_else(|| ManifestError::ConfigKeyNotFound {
                    key: key.clone(),
                    field: "tier_config_key".to_string(),
                })?;

            let ConfigFieldType::Select { options } = &field.field_type else {
                return Err(ManifestError::TierKeyNotSelect { key: key.clone() });
            };
            if options.is_empty() {
                return Err(ManifestError::TierKeyNotSelect { key: key.clone() });
            }

            // Every tier the user can pick needs a pin, or an offline device
            // silently serves them a different tier than they chose.
            for option in options {
                if !raw.default_models.contains_key(&option.value) {
                    return Err(ManifestError::MissingTierDefault {
                        tier: option.value.clone(),
                        key: key.clone(),
                    });
                }
            }

            default_tier = field.default.clone();
        }

        let web_search = raw
            .web_search
            .as_ref()
            .map(|search| WebSearchConfig::from_raw(search, raw.auth_config_key.is_some()))
            .transpose()?;

        Ok(ApiConfig {
            endpoint: raw.endpoint.clone(),
            endpoint_config_key: raw.endpoint_config_key.clone(),
            default_endpoint: raw.default_endpoint.clone(),
            auth,
            auth_header: raw.auth_header.clone(),
            auth_config_key: raw.auth_config_key.clone(),
            model_config_key: raw.model_config_key.clone(),
            model_provider: raw.model_provider.clone(),
            tier_config_key: raw.tier_config_key.clone(),
            default_tier,
            default_models: raw.default_models.clone(),
            default_model,
            system_prompt,
            request_format: raw.request_format.unwrap_or_default(),
            response_path,
            api_version: raw.api_version.clone(),
            api_version_header: raw.api_version_header.clone(),
            max_tokens: raw.max_tokens.unwrap_or(256),
            temperature: raw.temperature.unwrap_or(0.7),
            web_search,
        })
    }
}

impl WebSearchConfig {
    fn from_raw(raw: &RawWebSearch, has_auth_config_key: bool) -> Result<Self, ManifestError> {
        let tool = raw
            .tool
            .clone()
            .filter(|t| t.is_object())
            .ok_or(ManifestError::MissingWebSearchTool)?;
        if let Some(ref path) = raw.response_path {
            validate_response_path(path)?;
        }
        // The key is read through the skill's own `auth_config_key`.
        if raw.auth.is_some_and(|a| !matches!(a, AuthScheme::None)) && !has_auth_config_key {
            return Err(ManifestError::MissingAuthConfigKey);
        }
        Ok(WebSearchConfig {
            endpoint: raw.endpoint.clone(),
            request_format: raw.request_format,
            auth: raw.auth,
            auth_header: raw.auth_header.clone(),
            response_path: raw.response_path.clone(),
            system_prompt: raw.system_prompt.clone(),
            tool,
        })
    }
}

impl ConfigField {
    fn from_raw(raw: &RawConfigField) -> Result<Self, ManifestError> {
        let key = raw
            .key
            .clone()
            .filter(|s| !s.is_empty())
            .ok_or(ManifestError::YamlParse("config field missing `key`".into()))?;
        let label = raw
            .label
            .clone()
            .filter(|s| !s.is_empty())
            .ok_or(ManifestError::YamlParse(
                "config field missing `label`".into(),
            ))?;
        let field_type = match raw.field_type.as_deref() {
            Some("text") => ConfigFieldType::Text,
            Some("secret") => ConfigFieldType::Secret,
            Some("select") => {
                let options = raw
                    .options
                    .iter()
                    .map(|o| {
                        Ok(SelectOption {
                            value: o
                                .value
                                .clone()
                                .filter(|s| !s.is_empty())
                                .ok_or(ManifestError::YamlParse(
                                    "select option missing `value`".into(),
                                ))?,
                            label: o
                                .label
                                .clone()
                                .filter(|s| !s.is_empty())
                                .ok_or(ManifestError::YamlParse(
                                    "select option missing `label`".into(),
                                ))?,
                            download_url: o.download_url.clone(),
                            download_bytes: o.download_bytes,
                        })
                    })
                    .collect::<Result<Vec<_>, ManifestError>>()?;
                ConfigFieldType::Select { options }
            }
            // Frontend-populated picker types — manifest must NOT
            // declare `options:` because the runtime values come from
            // the platform (CalendarContract / OpenTasks). Reject any
            // attempt to bake static options in so authors don't write
            // a manifest that silently shadows the device list.
            Some("device_calendar") => {
                if !raw.options.is_empty() {
                    return Err(ManifestError::YamlParse(
                        "device_calendar field must not declare `options:` — \
                         the frontend populates them at runtime"
                            .into(),
                    ));
                }
                ConfigFieldType::DeviceCalendar
            }
            Some("device_task_list") => {
                if !raw.options.is_empty() {
                    return Err(ManifestError::YamlParse(
                        "device_task_list field must not declare `options:` — \
                         the frontend populates them at runtime"
                            .into(),
                    ));
                }
                ConfigFieldType::DeviceTaskList
            }
            Some("dynamic_select") => {
                if !raw.options.is_empty() {
                    return Err(ManifestError::YamlParse(
                        "dynamic_select field must not declare `options:` — \
                         the skill populates them at runtime via settings_query"
                            .into(),
                    ));
                }
                ConfigFieldType::DynamicSelect
            }
            Some("action") => {
                if !raw.options.is_empty() {
                    return Err(ManifestError::YamlParse(
                        "action field must not declare `options:` — it is a \
                         button, not a picker"
                            .into(),
                    ));
                }
                ConfigFieldType::Action
            }
            Some(other) => {
                return Err(ManifestError::YamlParse(format!(
                    "unknown config field type: {other}"
                )))
            }
            None => {
                return Err(ManifestError::YamlParse(
                    "config field missing `type`".into(),
                ))
            }
        };
        let show_when = match raw.show_when.as_ref() {
            None => None,
            Some(raw_sw) => {
                let sw_key = raw_sw
                    .key
                    .clone()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        ManifestError::YamlParse("show_when missing `key`".into())
                    })?;
                let equals = raw_sw.equals.0.clone();
                if equals.is_empty() {
                    return Err(ManifestError::YamlParse(
                        "show_when `equals` must contain at least one value".into(),
                    ));
                }
                Some(ShowWhen {
                    key: sw_key,
                    equals,
                })
            }
        };

        Ok(ConfigField {
            key,
            label,
            field_type,
            required: raw.required,
            default: raw.default.clone(),
            show_when,
            media_service: raw.media_service.clone().filter(|id| !id.is_empty()),
            validate: raw.validate,
            depends_on: raw.depends_on.clone(),
            help_text: raw.help_text.clone(),
            collapsed_group: raw.collapsed_group.clone(),
            keyboard: KeyboardHint::parse(raw.keyboard.as_deref()),
        })
    }
}

// ── Response path parsing ─────────────────────────────────────────────

/// A segment of a parsed response path like `choices[0].message.content`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PathSegment {
    Field(String),
    Index(usize),
}

/// Parse a response path string into segments. Supports `field`,
/// `field[N]`, and dotted chains like `choices[0].message.content`.
pub fn parse_response_path(path: &str) -> Result<Vec<PathSegment>, ManifestError> {
    let mut segments = Vec::new();
    for part in path.split('.') {
        if part.is_empty() {
            return Err(ManifestError::InvalidResponsePath {
                path: path.to_string(),
            });
        }
        if let Some(bracket) = part.find('[') {
            let field = &part[..bracket];
            if !field.is_empty() {
                segments.push(PathSegment::Field(field.to_string()));
            }
            let rest = &part[bracket..];
            if !rest.ends_with(']') {
                return Err(ManifestError::InvalidResponsePath {
                    path: path.to_string(),
                });
            }
            let idx_str = &rest[1..rest.len() - 1];
            let idx: usize =
                idx_str
                    .parse()
                    .map_err(|_| ManifestError::InvalidResponsePath {
                        path: path.to_string(),
                    })?;
            segments.push(PathSegment::Index(idx));
        } else {
            segments.push(PathSegment::Field(part.to_string()));
        }
    }
    if segments.is_empty() {
        return Err(ManifestError::InvalidResponsePath {
            path: path.to_string(),
        });
    }
    Ok(segments)
}

/// Extract a string value from a JSON value using a parsed path.
pub fn extract_by_path(value: &serde_json::Value, segments: &[PathSegment]) -> Option<String> {
    let mut current = value;
    for seg in segments {
        match seg {
            PathSegment::Field(name) => {
                current = current.get(name)?;
            }
            PathSegment::Index(idx) => {
                current = current.get(idx)?;
            }
        }
    }
    current.as_str().map(|s| s.to_string())
}

fn validate_response_path(path: &str) -> Result<(), ManifestError> {
    parse_response_path(path)?;
    Ok(())
}

fn split_frontmatter(source: &str) -> Result<(&str, &str), ManifestError> {
    let trimmed = source.trim_start_matches('\u{feff}');
    let after_first = trimmed
        .strip_prefix(FRONTMATTER_DELIM)
        .and_then(|rest| rest.strip_prefix('\n').or_else(|| rest.strip_prefix("\r\n")))
        .ok_or(ManifestError::MissingFrontmatterStart)?;

    let end_idx = find_closing_delim(after_first).ok_or(ManifestError::MissingFrontmatterEnd)?;
    let frontmatter = &after_first[..end_idx];
    let body_start = end_idx + FRONTMATTER_DELIM.len();
    let body = after_first[body_start..]
        .trim_start_matches('\n')
        .trim_start_matches("\r\n");
    Ok((frontmatter, body))
}

fn find_closing_delim(s: &str) -> Option<usize> {
    let mut idx = 0;
    for line in s.split_inclusive('\n') {
        let stripped = line.trim_end_matches('\n').trim_end_matches('\r');
        if stripped == FRONTMATTER_DELIM {
            return Some(idx);
        }
        idx += line.len();
    }
    None
}

fn validate_name(name: &str) -> Result<(), ManifestError> {
    if name.is_empty() || name.len() > NAME_MAX_LEN {
        return Err(ManifestError::NameLength);
    }
    if !name
        .chars()
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
    {
        return Err(ManifestError::NameCharset);
    }
    if name.starts_with('-') || name.ends_with('-') {
        return Err(ManifestError::NameHyphenEdge);
    }
    if name.contains("--") {
        return Err(ManifestError::NameDoubleHyphen);
    }
    Ok(())
}

// --- raw deserialisation types -------------------------------------------------

#[derive(Debug, Deserialize)]
struct RawDocument {
    name: Option<String>,
    description: Option<String>,
    license: Option<String>,
    compatibility: Option<String>,
    metadata: Option<RawMetadata>,
}

#[derive(Debug, Deserialize)]
struct RawMetadata {
    ari: Option<RawAriExtension>,
}

#[derive(Debug, Deserialize)]
struct RawAriExtension {
    id: Option<String>,
    version: Option<String>,
    display_name: Option<String>,
    starter: Option<String>,
    author: Option<String>,
    homepage: Option<String>,
    engine: Option<String>,
    capabilities: Option<Vec<Capability>>,
    platforms: Option<Vec<String>>,
    languages: Option<Vec<String>>,
    #[serde(rename = "type")]
    skill_type: Option<SkillType>,
    specificity: Option<SpecificityLevel>,
    matching: Option<RawMatching>,
    declarative: Option<RawDeclarative>,
    wasm: Option<RawWasm>,
    assistant: Option<RawAssistant>,
    #[serde(default)]
    examples: Vec<RawExample>,
    #[serde(default)]
    suggest: Vec<String>,
    /// Top-level user-configurable fields. Replaces the legacy
    /// `metadata.ari.assistant.config` location (which still parses
    /// for back-compat — see [`AriExtension::from_raw`]).
    #[serde(default)]
    settings: Vec<RawConfigField>,
    #[serde(default)]
    fallback: Option<RawFallback>,
}

#[derive(Debug, Deserialize)]
struct RawFallback {
    #[serde(default)]
    requires_setting: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawExample {
    text: Option<String>,
    #[serde(default)]
    args: Option<serde_json::Value>,
    weight: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct RawMatching {
    patterns: Vec<RawPattern>,
    custom_score: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct RawPattern {
    keywords: Option<Vec<String>>,
    regex: Option<String>,
    weight: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct RawDeclarative {
    response: Option<String>,
    response_pick: Option<Vec<String>>,
    response_template: Option<String>,
    action: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct RawWasm {
    module: String,
    memory_limit_mb: Option<u32>,
}

#[derive(Debug, Deserialize)]
struct RawAssistant {
    provider: Option<AssistantProvider>,
    privacy: Option<Privacy>,
    api: Option<RawApiConfig>,
    #[serde(default)]
    config: Vec<RawConfigField>,
    #[serde(default)]
    aliases: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct RawApiConfig {
    endpoint: Option<String>,
    endpoint_config_key: Option<String>,
    default_endpoint: Option<String>,
    auth: Option<AuthScheme>,
    auth_header: Option<String>,
    auth_config_key: Option<String>,
    model_config_key: Option<String>,
    model_provider: Option<String>,
    tier_config_key: Option<String>,
    #[serde(default)]
    default_models: BTreeMap<String, String>,
    default_model: Option<String>,
    /// Accepts either a plain string (legacy form, parsed as
    /// English) or a `{locale: prompt}` map. See [`LocalizedPrompt`].
    system_prompt: Option<LocalizedPrompt>,
    request_format: Option<RequestFormat>,
    response_path: Option<String>,
    api_version: Option<String>,
    api_version_header: Option<String>,
    max_tokens: Option<u32>,
    temperature: Option<f32>,
    web_search: Option<RawWebSearch>,
}

#[derive(Debug, Deserialize)]
struct RawWebSearch {
    endpoint: Option<String>,
    request_format: Option<RequestFormat>,
    auth: Option<AuthScheme>,
    auth_header: Option<String>,
    response_path: Option<String>,
    system_prompt: Option<LocalizedPrompt>,
    tool: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct RawConfigField {
    key: Option<String>,
    label: Option<String>,
    #[serde(rename = "type")]
    field_type: Option<String>,
    #[serde(default)]
    required: bool,
    default: Option<String>,
    #[serde(default)]
    show_when: Option<RawShowWhen>,
    #[serde(default)]
    media_service: Option<String>,
    #[serde(default)]
    options: Vec<RawSelectOption>,
    #[serde(default)]
    validate: bool,
    #[serde(default)]
    depends_on: Vec<String>,
    #[serde(default)]
    help_text: Option<String>,
    #[serde(default)]
    collapsed_group: Option<String>,
    #[serde(default)]
    keyboard: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawSelectOption {
    value: Option<String>,
    label: Option<String>,
    download_url: Option<String>,
    download_bytes: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct RawShowWhen {
    key: Option<String>,
    /// Accept either a single string or a list — common YAML mistake
    /// is `equals: tasks` instead of `equals: [tasks]`, and silently
    /// accepting both keeps authors out of trouble. Modelled as a
    /// custom deserialize target that handles both shapes.
    #[serde(default)]
    equals: RawShowWhenEquals,
}

#[derive(Debug, Default)]
struct RawShowWhenEquals(Vec<String>);

impl<'de> serde::Deserialize<'de> for RawShowWhenEquals {
    fn deserialize<D>(d: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(serde::Deserialize)]
        #[serde(untagged)]
        enum StringOrList {
            One(String),
            Many(Vec<String>),
        }
        Ok(match StringOrList::deserialize(d)? {
            StringOrList::One(s) => RawShowWhenEquals(vec![s]),
            StringOrList::Many(v) => RawShowWhenEquals(v),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_action_field_with_help_and_group() {
        let md = r#"---
name: t
description: Test skill for action field parsing. Use when testing the action field type.
metadata:
  ari:
    id: ai.example.action-test
    version: "0.1.0"
    type: assistant
    engine: ">=0.3"
    settings:
      - key: sign_in
        label: "Sign in with Home Assistant"
        type: action
      - key: token
        label: "Long-lived token"
        type: secret
        help_text: "Create one in your HA profile page."
        collapsed_group: "Use token authentication instead"
    assistant:
      provider: api
      privacy: cloud
      api:
        endpoint: https://api.anthropic.com/v1/messages
        auth: bearer
        auth_config_key: token
        model_config_key: token
        default_model: m
        system_prompt: "p"
        response_path: "content[0].text"
---
body
"#;
        let sf = Skillfile::parse(md, None).expect("parse");
        let ari = sf.ari_extension.expect("ari extension required");
        let fields = &ari.settings;
        let action = fields.iter().find(|f| f.key == "sign_in").unwrap();
        assert_eq!(action.field_type, ConfigFieldType::Action);
        let token = fields.iter().find(|f| f.key == "token").unwrap();
        assert_eq!(
            token.help_text.as_deref(),
            Some("Create one in your HA profile page.")
        );
        assert_eq!(
            token.collapsed_group.as_deref(),
            Some("Use token authentication instead")
        );
        assert_eq!(action.help_text, None);
        assert_eq!(action.collapsed_group, None);
    }

    /// A `keyboard:` hint rides alongside `type: text` rather than replacing
    /// it, so the field keeps rendering on clients that predate the hint.
    #[test]
    fn keyboard_hint_parses_and_tolerates_unknown_values() {
        fn field_with(keyboard_line: &str) -> ConfigField {
            let md = format!(
                r#"---
name: t
description: Test skill for keyboard hint parsing. Use when testing the keyboard hint.
metadata:
  ari:
    id: ai.example.keyboard-test
    version: "0.1.0"
    engine: ">=0.3"
    matching:
      patterns:
        - keywords: [turn, on]
          weight: 0.9
    settings:
      - key: base_url
        label: "Server URL"
        type: text
{keyboard_line}
    declarative:
      response_pick: ["ok"]
---
body
"#
            );
            let sf = Skillfile::parse(&md, None).expect("parse");
            sf.ari_extension
                .expect("ari extension required")
                .settings
                .into_iter()
                .find(|f| f.key == "base_url")
                .expect("base_url field")
        }

        let url = field_with("        keyboard: url");
        assert_eq!(url.keyboard, Some(KeyboardHint::Url));
        // Still an ordinary text field — the hint is presentation only, and
        // must not change how the value is stored or validated.
        assert_eq!(url.field_type, ConfigFieldType::Text);

        // A value from a newer schema degrades to plain text instead of
        // failing the whole manifest and taking the skill down with it.
        assert_eq!(field_with("        keyboard: telephone").keyboard, None);

        assert_eq!(field_with("        required: false").keyboard, None);
    }

    fn parse_with_suggest(suggest_block: &str) -> Result<AriExtension, String> {
        let md = format!(
            r#"---
name: t
description: Test skill for suggest parsing. Use when testing suggest phrases.
metadata:
  ari:
    id: ai.example.suggest-test
    version: "0.1.0"
    engine: ">=0.3"
    matching:
      patterns:
        - keywords: [remind]
{suggest_block}
    declarative:
      response_pick: ["ok"]
---
body
"#
        );
        Skillfile::parse(&md, None)
            .map(|sf| sf.ari_extension.expect("ari extension required"))
            .map_err(|e| e.to_string())
    }

    #[test]
    fn suggest_phrases_parse_trimmed_and_default_to_none() {
        let ari = parse_with_suggest("    suggest:\n      - \" remind me \"\n      - \"remind me to {text}\"").unwrap();
        assert_eq!(ari.suggest, vec!["remind me", "remind me to {text}"]);
        assert!(parse_with_suggest("").unwrap().suggest.is_empty());
    }

    #[test]
    fn a_suggest_phrase_of_only_slots_is_refused() {
        // It would match anything anyone said.
        let err = parse_with_suggest("    suggest:\n      - \"{anything}\"").unwrap_err();
        assert!(err.contains("needs at least one word"), "{err}");
        assert!(parse_with_suggest("    suggest:\n      - \"{a} {b}\"").is_err());
        assert!(parse_with_suggest("    suggest:\n      - \"\"").is_err());
    }

    #[test]
    fn display_name_and_starter_parse_trimmed_and_default_to_none() {
        let ari = parse_with_suggest(
            "    display_name: \" Reminders \"\n    starter: \"remind me to call mum tomorrow\"",
        )
        .unwrap();
        assert_eq!(ari.display_name.as_deref(), Some("Reminders"));
        assert_eq!(ari.starter.as_deref(), Some("remind me to call mum tomorrow"));
        let bare = parse_with_suggest("    display_name: \"  \"").unwrap();
        assert_eq!(bare.display_name, None);
        assert_eq!(bare.starter, None);
    }

    #[test]
    fn a_starter_with_slots_is_refused() {
        // It's sent as written when tapped, so there's nothing to fill them.
        let err = parse_with_suggest("    starter: \"remind me to {text}\"").unwrap_err();
        assert!(err.contains("can't have {slots}"), "{err}");
    }

    fn coin_flip_source() -> &'static str {
        r#"---
name: coin-flip
description: Flips a virtual coin and returns heads or tails. Use when the user asks to flip a coin.
license: MIT
metadata:
  ari:
    id: ai.example.coinflip
    version: "0.1.0"
    author: Mira <mira@example.com>
    engine: ">=0.3,<0.4"
    capabilities: []
    languages: [en]
    specificity: high
    matching:
      patterns:
        - keywords: [flip, coin]
          weight: 0.95
        - keywords: [toss, coin]
          weight: 0.95
    declarative:
      response_pick: ["Heads.", "Tails."]
---

# Coin Flip
Flips a virtual coin.
"#
    }

    #[test]
    fn localized_prompt_legacy_string_form_parses_as_english() {
        // YAML in the wild today: `system_prompt: "be brief"`.
        // Must round-trip into a single-locale "en" entry without
        // breaking existing manifests.
        let yaml = "be brief";
        let p: LocalizedPrompt = serde_yaml_ng::from_str(yaml).unwrap();
        assert_eq!(p.for_locale("en"), "be brief");
        assert_eq!(p.supported_locales(), vec!["en".to_string()]);
        // Unknown locales fall back to English.
        assert_eq!(p.for_locale("it"), "be brief");
    }

    #[test]
    fn localized_prompt_map_form_parses_per_locale() {
        let yaml = "
en: be brief
it: sii breve
";
        let p: LocalizedPrompt = serde_yaml_ng::from_str(yaml).unwrap();
        assert_eq!(p.for_locale("en"), "be brief");
        assert_eq!(p.for_locale("it"), "sii breve");
        // Unsupplied locale falls back to canonical English.
        assert_eq!(p.for_locale("fr"), "be brief");
        assert_eq!(p.supported_locales(), vec!["en".to_string(), "it".to_string()]);
    }

    #[test]
    fn localized_prompt_map_without_english_is_rejected() {
        // Without "en" there's no fallback for any other locale we
        // might add later — disallow at parse time.
        let yaml = "
it: sii breve
";
        let err = serde_yaml_ng::from_str::<LocalizedPrompt>(yaml).unwrap_err();
        assert!(
            err.to_string().contains("'en' entry"),
            "expected error mentioning 'en' entry, got {err:?}"
        );
    }

    #[test]
    fn localized_prompt_non_string_value_rejected() {
        let yaml = "
en: 42
";
        let err = serde_yaml_ng::from_str::<LocalizedPrompt>(yaml).unwrap_err();
        assert!(err.to_string().contains("must be a string"));
    }

    #[test]
    fn parses_canonical_coin_flip() {
        let sf = Skillfile::parse(coin_flip_source(), Some("coin-flip")).unwrap();
        assert_eq!(sf.name, "coin-flip");
        assert_eq!(sf.license.as_deref(), Some("MIT"));
        assert!(sf.body.starts_with("# Coin Flip"));

        let ari = sf.ari_extension.expect("ari extension present");
        assert_eq!(ari.id, "ai.example.coinflip");
        assert_eq!(ari.version, "0.1.0");
        assert_eq!(ari.engine, ">=0.3,<0.4");
        assert_eq!(ari.specificity, SpecificityLevel::High);
        assert_eq!(ari.languages, vec!["en"]);
        assert!(ari.capabilities.is_empty());
        let matching = ari.matching.as_ref().expect("matching present for skill");
        assert_eq!(matching.patterns.len(), 2);
        assert!(!matching.custom_score);

        match &matching.patterns[0] {
            MatchPattern::Keywords { words, weight } => {
                assert_eq!(words, &vec!["flip".to_string(), "coin".to_string()]);
                assert_eq!(*weight, 0.95);
            }
            _ => panic!("expected keywords pattern"),
        }

        match ari.behaviour {
            Some(Behaviour::Declarative(DeclarativeBehaviour {
                response: ResponseSpec::Pick(picks),
                action: None,
            })) => {
                assert_eq!(picks, vec!["Heads.".to_string(), "Tails.".to_string()]);
            }
            _ => panic!("expected declarative response_pick with no action"),
        }
    }

    #[test]
    fn agentskills_doc_without_ari_extension_parses_but_yields_none() {
        let source = "---\nname: pdf-tools\ndescription: Helps with PDFs.\n---\nbody";
        let sf = Skillfile::parse(source, Some("pdf-tools")).unwrap();
        assert_eq!(sf.name, "pdf-tools");
        assert!(sf.ari_extension.is_none());
    }

    #[test]
    fn rejects_missing_frontmatter_start() {
        let err = Skillfile::parse("no frontmatter here", None).unwrap_err();
        assert_eq!(err, ManifestError::MissingFrontmatterStart);
    }

    #[test]
    fn rejects_missing_frontmatter_end() {
        let err = Skillfile::parse("---\nname: foo\ndescription: bar\n", None).unwrap_err();
        assert_eq!(err, ManifestError::MissingFrontmatterEnd);
    }

    #[test]
    fn rejects_uppercase_name() {
        let src = "---\nname: Coin-Flip\ndescription: x\n---\n";
        let err = Skillfile::parse(src, None).unwrap_err();
        assert_eq!(err, ManifestError::NameCharset);
    }

    #[test]
    fn rejects_leading_hyphen_name() {
        let src = "---\nname: -coin\ndescription: x\n---\n";
        assert_eq!(
            Skillfile::parse(src, None).unwrap_err(),
            ManifestError::NameHyphenEdge
        );
    }

    #[test]
    fn rejects_trailing_hyphen_name() {
        let src = "---\nname: coin-\ndescription: x\n---\n";
        assert_eq!(
            Skillfile::parse(src, None).unwrap_err(),
            ManifestError::NameHyphenEdge
        );
    }

    #[test]
    fn rejects_double_hyphen_name() {
        let src = "---\nname: coin--flip\ndescription: x\n---\n";
        assert_eq!(
            Skillfile::parse(src, None).unwrap_err(),
            ManifestError::NameDoubleHyphen
        );
    }

    #[test]
    fn rejects_overly_long_name() {
        let long = "a".repeat(65);
        let src = format!("---\nname: {long}\ndescription: x\n---\n");
        assert_eq!(
            Skillfile::parse(&src, None).unwrap_err(),
            ManifestError::NameLength
        );
    }

    #[test]
    fn rejects_name_dir_mismatch() {
        let src = "---\nname: coin-flip\ndescription: x\n---\n";
        let err = Skillfile::parse(src, Some("something-else")).unwrap_err();
        assert_eq!(
            err,
            ManifestError::NameDirMismatch {
                name: "coin-flip".to_string(),
                dir: "something-else".to_string()
            }
        );
    }

    #[test]
    fn rejects_overly_long_description() {
        let long = "a".repeat(1025);
        let src = format!("---\nname: x\ndescription: {long}\n---\n");
        assert_eq!(
            Skillfile::parse(&src, None).unwrap_err(),
            ManifestError::DescriptionLength
        );
    }

    #[test]
    fn rejects_both_declarative_and_wasm() {
        let src = r#"---
name: x
description: x
metadata:
  ari:
    id: a.b.c
    version: "1"
    engine: ">=0.3"
    matching:
      patterns:
        - keywords: [foo]
    declarative:
      response: hi
    wasm:
      module: x.wasm
---
"#;
        let err = Skillfile::parse(src, None).unwrap_err();
        assert_eq!(err, ManifestError::BehaviourCardinality { found: "both" });
    }

    #[test]
    fn rejects_neither_declarative_nor_wasm() {
        let src = r#"---
name: x
description: x
metadata:
  ari:
    id: a.b.c
    version: "1"
    engine: ">=0.3"
    matching:
      patterns:
        - keywords: [foo]
---
"#;
        let err = Skillfile::parse(src, None).unwrap_err();
        assert_eq!(err, ManifestError::BehaviourCardinality { found: "neither" });
    }

    #[test]
    fn rejects_pattern_with_both_keywords_and_regex() {
        let src = r#"---
name: x
description: x
metadata:
  ari:
    id: a.b.c
    version: "1"
    engine: ">=0.3"
    matching:
      patterns:
        - keywords: [foo]
          regex: "bar"
    declarative:
      response: hi
---
"#;
        assert_eq!(
            Skillfile::parse(src, None).unwrap_err(),
            ManifestError::PatternConflictingMatcher
        );
    }

    #[test]
    fn rejects_pattern_with_neither_keywords_nor_regex() {
        let src = r#"---
name: x
description: x
metadata:
  ari:
    id: a.b.c
    version: "1"
    engine: ">=0.3"
    matching:
      patterns:
        - weight: 0.9
    declarative:
      response: hi
---
"#;
        assert_eq!(
            Skillfile::parse(src, None).unwrap_err(),
            ManifestError::PatternMissingMatcher
        );
    }

    #[test]
    fn rejects_empty_keywords_list() {
        let src = r#"---
name: x
description: x
metadata:
  ari:
    id: a.b.c
    version: "1"
    engine: ">=0.3"
    matching:
      patterns:
        - keywords: []
    declarative:
      response: hi
---
"#;
        assert_eq!(
            Skillfile::parse(src, None).unwrap_err(),
            ManifestError::EmptyKeywords
        );
    }

    #[test]
    fn rejects_empty_response_pick() {
        let src = r#"---
name: x
description: x
metadata:
  ari:
    id: a.b.c
    version: "1"
    engine: ">=0.3"
    matching:
      patterns:
        - keywords: [foo]
    declarative:
      response_pick: []
---
"#;
        assert_eq!(
            Skillfile::parse(src, None).unwrap_err(),
            ManifestError::EmptyResponsePick
        );
    }

    #[test]
    fn rejects_multiple_response_kinds() {
        let src = r#"---
name: x
description: x
metadata:
  ari:
    id: a.b.c
    version: "1"
    engine: ">=0.3"
    matching:
      patterns:
        - keywords: [foo]
    declarative:
      response: hi
      response_pick: ["a", "b"]
---
"#;
        assert_eq!(
            Skillfile::parse(src, None).unwrap_err(),
            ManifestError::DeclarativeResponseCardinality
        );
    }

    #[test]
    fn rejects_custom_score_on_declarative_skill() {
        let src = r#"---
name: x
description: x
metadata:
  ari:
    id: a.b.c
    version: "1"
    engine: ">=0.3"
    matching:
      patterns:
        - keywords: [foo]
      custom_score: true
    declarative:
      response: hi
---
"#;
        assert_eq!(
            Skillfile::parse(src, None).unwrap_err(),
            ManifestError::CustomScoreWithoutWasm
        );
    }

    #[test]
    fn keywords_are_lowercased_on_load() {
        let src = r#"---
name: x
description: x
metadata:
  ari:
    id: a.b.c
    version: "1"
    engine: ">=0.3"
    matching:
      patterns:
        - keywords: [Flip, COIN]
    declarative:
      response: hi
---
"#;
        let sf = Skillfile::parse(src, None).unwrap();
        let ari = sf.ari_extension.unwrap();
        match &ari.matching.as_ref().unwrap().patterns[0] {
            MatchPattern::Keywords { words, .. } => {
                assert_eq!(words, &vec!["flip".to_string(), "coin".to_string()]);
            }
            _ => panic!(),
        }
    }

    #[test]
    fn wasm_skill_with_defaults() {
        let src = r#"---
name: weather
description: Weather lookup.
metadata:
  ari:
    id: ai.example.weather
    version: "1.0.0"
    engine: ">=0.3"
    capabilities: [http]
    matching:
      patterns:
        - keywords: [weather]
    wasm:
      module: skill.wasm
---
"#;
        let sf = Skillfile::parse(src, Some("weather")).unwrap();
        let ari = sf.ari_extension.unwrap();
        assert_eq!(ari.capabilities, vec![Capability::Http]);
        match ari.behaviour {
            Some(Behaviour::Wasm(w)) => {
                assert_eq!(w.module, "skill.wasm");
                assert_eq!(w.memory_limit_mb, 16);
            }
            _ => panic!("expected wasm behaviour"),
        }
    }

    #[test]
    fn parses_carriage_return_line_endings() {
        let src = "---\r\nname: x\r\ndescription: y\r\n---\r\nbody\r\n";
        let sf = Skillfile::parse(src, None).unwrap();
        assert_eq!(sf.name, "x");
        assert_eq!(sf.description, "y");
    }

    #[test]
    fn missing_name_is_explicit_error() {
        let src = "---\ndescription: x\n---\n";
        assert_eq!(
            Skillfile::parse(src, None).unwrap_err(),
            ManifestError::MissingName
        );
    }

    #[test]
    fn missing_description_is_explicit_error() {
        let src = "---\nname: x\n---\n";
        assert_eq!(
            Skillfile::parse(src, None).unwrap_err(),
            ManifestError::MissingDescription
        );
    }

    #[test]
    fn pattern_default_weight_is_one() {
        let src = r#"---
name: x
description: x
metadata:
  ari:
    id: a.b.c
    version: "1"
    engine: ">=0.3"
    matching:
      patterns:
        - keywords: [foo]
    declarative:
      response: hi
---
"#;
        let sf = Skillfile::parse(src, None).unwrap();
        let ari = sf.ari_extension.unwrap();
        assert_eq!(ari.matching.as_ref().unwrap().patterns[0].weight(), 1.0);
    }

    #[test]
    fn specificity_defaults_to_medium_when_omitted() {
        let src = r#"---
name: x
description: x
metadata:
  ari:
    id: a.b.c
    version: "1"
    engine: ">=0.3"
    matching:
      patterns:
        - keywords: [foo]
    declarative:
      response: hi
---
"#;
        let sf = Skillfile::parse(src, None).unwrap();
        assert_eq!(
            sf.ari_extension.unwrap().specificity,
            SpecificityLevel::Medium
        );
    }

    // --- Assistant skill parsing ---

    fn chatgpt_assistant_source() -> &'static str {
        r#"---
name: chatgpt
description: Use OpenAI's ChatGPT to answer general questions.
metadata:
  ari:
    id: dev.heyari.assistant.chatgpt
    version: "0.1.0"
    type: assistant
    author: Ari Project
    engine: ">=0.3"
    languages: [en]
    assistant:
      provider: api
      privacy: cloud
      api:
        endpoint: https://api.openai.com/v1/chat/completions
        auth: bearer
        auth_config_key: api_key
        model_config_key: model
        default_model: gpt-4o-mini
        system_prompt: You are Ari, a helpful voice assistant. Answer in one short sentence.
        response_path: "choices[0].message.content"
      config:
        - key: api_key
          label: API Key
          type: secret
          required: true
        - key: model
          label: Model
          type: text
          default: gpt-4o-mini
---
Uses OpenAI's ChatGPT API.
"#
    }

    fn builtin_assistant_source() -> &'static str {
        r#"---
name: local-llm
description: On-device language model.
metadata:
  ari:
    id: dev.heyari.assistant.local
    version: "0.1.0"
    type: assistant
    engine: ">=0.3"
    languages: [en]
    assistant:
      provider: builtin
      privacy: local
      config:
        - key: model_tier
          label: Model
          type: select
          options:
            - value: small
              label: "Gemma 3 1B"
              download_url: "https://example.com/small.gguf"
              download_bytes: 769000000
---
Runs locally.
"#
    }

    #[test]
    fn parses_api_assistant_skill() {
        let sf = Skillfile::parse(chatgpt_assistant_source(), Some("chatgpt")).unwrap();
        let ari = sf.ari_extension.expect("ari extension present");
        assert_eq!(ari.skill_type, SkillType::Assistant);
        assert!(ari.matching.is_none());
        assert!(ari.behaviour.is_none());

        let asst = ari.assistant.expect("assistant block present");
        assert_eq!(asst.provider, AssistantProvider::Api);
        assert_eq!(asst.privacy, Privacy::Cloud);
        assert_eq!(asst.config.len(), 2);
        assert_eq!(asst.config[0].key, "api_key");
        assert!(matches!(asst.config[0].field_type, ConfigFieldType::Secret));
        assert!(asst.config[0].required);
        assert_eq!(asst.config[1].key, "model");
        assert!(matches!(asst.config[1].field_type, ConfigFieldType::Text));
        assert_eq!(asst.config[1].default.as_deref(), Some("gpt-4o-mini"));

        let api = asst.api.expect("api block present");
        assert_eq!(api.endpoint.as_deref(), Some("https://api.openai.com/v1/chat/completions"));
        assert_eq!(api.auth, AuthScheme::Bearer);
        assert_eq!(api.auth_config_key.as_deref(), Some("api_key"));
        assert_eq!(api.default_model, "gpt-4o-mini");
        assert_eq!(api.response_path, "choices[0].message.content");
        assert_eq!(api.request_format, RequestFormat::Openai);
        assert_eq!(api.max_tokens, 256);
    }

    #[test]
    fn parses_builtin_assistant_skill() {
        let sf = Skillfile::parse(builtin_assistant_source(), Some("local-llm")).unwrap();
        let ari = sf.ari_extension.expect("ari extension present");
        assert_eq!(ari.skill_type, SkillType::Assistant);

        let asst = ari.assistant.expect("assistant block present");
        assert_eq!(asst.provider, AssistantProvider::Builtin);
        assert_eq!(asst.privacy, Privacy::Local);
        assert!(asst.api.is_none());
        assert_eq!(asst.config.len(), 1);
        assert_eq!(asst.config[0].key, "model_tier");
        match &asst.config[0].field_type {
            ConfigFieldType::Select { options } => {
                assert_eq!(options.len(), 1);
                assert_eq!(options[0].value, "small");
                assert_eq!(options[0].download_url.as_deref(), Some("https://example.com/small.gguf"));
                assert_eq!(options[0].download_bytes, Some(769000000));
            }
            _ => panic!("expected select config field"),
        }
    }

    #[test]
    fn parses_assistant_aliases() {
        let src = r#"---
name: claude
description: Anthropic Claude.
metadata:
  ari:
    id: dev.heyari.assistant.claude
    version: "0.2.0"
    type: assistant
    engine: ">=0.3"
    languages: [en]
    assistant:
      provider: api
      privacy: cloud
      aliases: [claude, anthropic]
      api:
        endpoint: https://api.anthropic.com/v1/messages
        auth: header
        auth_header: x-api-key
        auth_config_key: api_key
        default_model: claude-sonnet-4-6
        request_format: anthropic
        system_prompt: be brief
        response_path: "content[0].text"
      config:
        - key: api_key
          label: API Key
          type: secret
          required: true
---
"#;
        let sf = Skillfile::parse(src, Some("claude")).unwrap();
        let asst = sf
            .ari_extension
            .unwrap()
            .assistant
            .expect("assistant present");
        assert_eq!(asst.aliases, vec!["claude".to_string(), "anthropic".to_string()]);
    }

    #[test]
    fn assistant_without_aliases_field_defaults_empty() {
        let sf = Skillfile::parse(chatgpt_assistant_source(), Some("chatgpt")).unwrap();
        let asst = sf.ari_extension.unwrap().assistant.unwrap();
        assert!(asst.aliases.is_empty());
    }

    /// A tier-resolved assistant manifest, with `{EXTRA}` as an injection point
    /// and the api block laid out so individual lines can be removed per test.
    fn tier_assistant_source(api_extra: &str, tier_key: &str) -> String {
        format!(
            r#"---
name: claude
description: Anthropic Claude.
metadata:
  ari:
    id: dev.heyari.assistant.claude
    version: "0.4.0"
    type: assistant
    engine: ">=0.1"
    languages: [en]
    settings:
      - key: api_key
        label: API Key
        type: secret
        required: true
      - key: tier
        label: Model
        type: select
        default: balanced
        options:
          - value: fast
            label: Fast
          - value: balanced
            label: Balanced
    assistant:
      provider: api
      privacy: cloud
      aliases: [claude]
      api:
        endpoint: https://api.anthropic.com/v1/messages
        auth: header
        auth_header: x-api-key
        auth_config_key: api_key
        tier_config_key: {tier_key}
{api_extra}        default_model: claude-sonnet-5
        request_format: anthropic
        system_prompt: be brief
        response_path: "content[0].text"
---
"#
        )
    }

    const TIER_PROVIDER_AND_PINS: &str = "        model_provider: anthropic\n\
        \x20       default_models:\n\
        \x20         fast: claude-haiku-4-5\n\
        \x20         balanced: claude-sonnet-5\n";

    #[test]
    fn parses_tier_resolution_fields() {
        let src = tier_assistant_source(TIER_PROVIDER_AND_PINS, "tier");
        let sf = Skillfile::parse(&src, Some("claude")).unwrap();
        let api = sf
            .ari_extension
            .unwrap()
            .assistant
            .expect("assistant present")
            .api
            .expect("api block present");

        assert_eq!(api.model_provider.as_deref(), Some("anthropic"));
        assert_eq!(api.tier_config_key.as_deref(), Some("tier"));
        // Captured from the select so resolution doesn't need the settings list.
        assert_eq!(api.default_tier.as_deref(), Some("balanced"));
        assert_eq!(
            api.default_models.get("fast").map(String::as_str),
            Some("claude-haiku-4-5")
        );
        assert_eq!(
            api.default_models.get("balanced").map(String::as_str),
            Some("claude-sonnet-5")
        );
        assert!(api.model_config_key.is_none());
    }

    #[test]
    fn tier_config_key_without_model_provider_is_rejected() {
        // Same source minus the model_provider line.
        let pins = "        default_models:\n\
            \x20         fast: claude-haiku-4-5\n\
            \x20         balanced: claude-sonnet-5\n";
        let src = tier_assistant_source(pins, "tier");
        let err = Skillfile::parse(&src, Some("claude")).unwrap_err();
        assert!(matches!(err, ManifestError::MissingModelProvider), "got {err:?}");
    }

    #[test]
    fn a_tier_with_no_pinned_default_is_rejected() {
        let pins = "        model_provider: anthropic\n\
            \x20       default_models:\n\
            \x20         fast: claude-haiku-4-5\n";
        let src = tier_assistant_source(pins, "tier");
        let err = Skillfile::parse(&src, Some("claude")).unwrap_err();
        match err {
            ManifestError::MissingTierDefault { tier, key } => {
                assert_eq!(tier, "balanced");
                assert_eq!(key, "tier");
            }
            other => panic!("expected MissingTierDefault, got {other:?}"),
        }
    }

    #[test]
    fn tier_config_key_must_point_at_a_select() {
        let src = tier_assistant_source(TIER_PROVIDER_AND_PINS, "api_key");
        let err = Skillfile::parse(&src, Some("claude")).unwrap_err();
        match err {
            ManifestError::TierKeyNotSelect { key } => assert_eq!(key, "api_key"),
            other => panic!("expected TierKeyNotSelect, got {other:?}"),
        }
    }

    #[test]
    fn tier_config_key_referencing_an_absent_setting_is_rejected() {
        let src = tier_assistant_source(TIER_PROVIDER_AND_PINS, "nope");
        let err = Skillfile::parse(&src, Some("claude")).unwrap_err();
        match err {
            ManifestError::ConfigKeyNotFound { key, field } => {
                assert_eq!(key, "nope");
                assert_eq!(field, "tier_config_key");
            }
            other => panic!("expected ConfigKeyNotFound, got {other:?}"),
        }
    }

    #[test]
    fn model_config_key_and_tier_config_key_together_are_rejected() {
        let extra = format!("{TIER_PROVIDER_AND_PINS}        model_config_key: api_key\n");
        let src = tier_assistant_source(&extra, "tier");
        let err = Skillfile::parse(&src, Some("claude")).unwrap_err();
        assert!(matches!(err, ManifestError::ConflictingModelSource), "got {err:?}");
    }

    #[test]
    fn a_non_tier_assistant_leaves_the_tier_fields_empty() {
        let sf = Skillfile::parse(chatgpt_assistant_source(), Some("chatgpt")).unwrap();
        let api = sf
            .ari_extension
            .unwrap()
            .assistant
            .unwrap()
            .api
            .expect("api block present");
        assert!(api.tier_config_key.is_none());
        assert!(api.model_provider.is_none());
        assert!(api.default_tier.is_none());
        assert!(api.default_models.is_empty());
    }

    #[test]
    fn rejects_alias_with_uppercase() {
        let src = bad_alias_src("[Claude]");
        assert!(matches!(
            Skillfile::parse(&src, Some("claude")).unwrap_err(),
            ManifestError::InvalidAlias { value } if value == "Claude"
        ));
    }

    #[test]
    fn rejects_alias_with_punctuation() {
        let src = bad_alias_src("[\"chat-gpt\"]");
        assert!(matches!(
            Skillfile::parse(&src, Some("claude")).unwrap_err(),
            ManifestError::InvalidAlias { value } if value == "chat-gpt"
        ));
    }

    #[test]
    fn rejects_alias_with_leading_space() {
        let src = bad_alias_src("[\" claude\"]");
        assert!(matches!(
            Skillfile::parse(&src, Some("claude")).unwrap_err(),
            ManifestError::InvalidAlias { value } if value == " claude"
        ));
    }

    #[test]
    fn rejects_alias_with_double_space() {
        let src = bad_alias_src("[\"chat  gpt\"]");
        assert!(matches!(
            Skillfile::parse(&src, Some("claude")).unwrap_err(),
            ManifestError::InvalidAlias { value } if value == "chat  gpt"
        ));
    }

    fn bad_alias_src(aliases_yaml: &str) -> String {
        format!(
            r#"---
name: claude
description: Anthropic Claude.
metadata:
  ari:
    id: dev.heyari.assistant.claude
    version: "0.2.0"
    type: assistant
    engine: ">=0.3"
    languages: [en]
    assistant:
      provider: api
      privacy: cloud
      aliases: {aliases_yaml}
      api:
        endpoint: https://api.anthropic.com/v1/messages
        auth: header
        auth_header: x-api-key
        auth_config_key: api_key
        default_model: claude-sonnet-4-6
        system_prompt: be brief
        response_path: "content[0].text"
      config:
        - key: api_key
          label: API Key
          type: secret
          required: true
---
"#
        )
    }

    #[test]
    fn rejects_assistant_with_matching_block() {
        let src = r#"---
name: x
description: x
metadata:
  ari:
    id: a.b.c
    version: "1"
    engine: ">=0.3"
    type: assistant
    matching:
      patterns:
        - keywords: [foo]
    assistant:
      provider: builtin
      privacy: local
---
"#;
        assert_eq!(
            Skillfile::parse(src, None).unwrap_err(),
            ManifestError::AssistantHasSkillFields
        );
    }

    #[test]
    fn rejects_assistant_with_declarative_block() {
        let src = r#"---
name: x
description: x
metadata:
  ari:
    id: a.b.c
    version: "1"
    engine: ">=0.3"
    type: assistant
    declarative:
      response: hi
    assistant:
      provider: builtin
      privacy: local
---
"#;
        assert_eq!(
            Skillfile::parse(src, None).unwrap_err(),
            ManifestError::AssistantHasSkillFields
        );
    }

    #[test]
    fn rejects_regular_skill_with_assistant_block() {
        let src = r#"---
name: x
description: x
metadata:
  ari:
    id: a.b.c
    version: "1"
    engine: ">=0.3"
    matching:
      patterns:
        - keywords: [foo]
    declarative:
      response: hi
    assistant:
      provider: builtin
      privacy: local
---
"#;
        assert_eq!(
            Skillfile::parse(src, None).unwrap_err(),
            ManifestError::UnexpectedAssistantBlock
        );
    }

    #[test]
    fn rejects_api_assistant_missing_api_block() {
        let src = r#"---
name: x
description: x
metadata:
  ari:
    id: a.b.c
    version: "1"
    engine: ">=0.3"
    type: assistant
    assistant:
      provider: api
      privacy: cloud
---
"#;
        assert_eq!(
            Skillfile::parse(src, None).unwrap_err(),
            ManifestError::MissingApiBlock
        );
    }

    #[test]
    fn rejects_builtin_assistant_with_api_block() {
        let src = r#"---
name: x
description: x
metadata:
  ari:
    id: a.b.c
    version: "1"
    engine: ">=0.3"
    type: assistant
    assistant:
      provider: builtin
      privacy: local
      api:
        endpoint: https://example.com
        default_model: x
        system_prompt: x
        response_path: "x"
---
"#;
        assert_eq!(
            Skillfile::parse(src, None).unwrap_err(),
            ManifestError::UnexpectedApiBlock
        );
    }

    #[test]
    fn rejects_api_assistant_with_missing_endpoint() {
        let src = r#"---
name: x
description: x
metadata:
  ari:
    id: a.b.c
    version: "1"
    engine: ">=0.3"
    type: assistant
    assistant:
      provider: api
      privacy: cloud
      api:
        default_model: x
        system_prompt: x
        response_path: "x"
      config:
        - key: api_key
          label: Key
          type: secret
---
"#;
        assert_eq!(
            Skillfile::parse(src, None).unwrap_err(),
            ManifestError::MissingEndpoint
        );
    }

    #[test]
    fn rejects_api_assistant_with_bad_response_path() {
        let src = r#"---
name: x
description: x
metadata:
  ari:
    id: a.b.c
    version: "1"
    engine: ">=0.3"
    type: assistant
    assistant:
      provider: api
      privacy: cloud
      api:
        endpoint: https://example.com
        default_model: x
        system_prompt: x
        response_path: "choices[abc].content"
      config:
        - key: api_key
          label: Key
          type: secret
---
"#;
        let err = Skillfile::parse(src, None).unwrap_err();
        assert!(matches!(err, ManifestError::InvalidResponsePath { .. }));
    }

    /// An API assistant with `web_search` set to `block`, indented to sit
    /// under `api:`.
    fn assistant_with_web_search(block: &str) -> String {
        format!(
            r#"---
name: x
description: x
metadata:
  ari:
    id: a.b.c
    version: "1"
    engine: ">=0.3"
    type: assistant
    assistant:
      provider: api
      privacy: cloud
      api:
        endpoint: https://example.com/v1/chat/completions
        auth: bearer
        auth_config_key: api_key
        default_model: m
        system_prompt: No live data.
        response_path: "choices[0].message.content"
        web_search:
{block}
      config:
        - key: api_key
          label: Key
          type: secret
---
"#
        )
    }

    fn api_of(src: &str) -> Result<ApiConfig, ManifestError> {
        let sf = Skillfile::parse(src, None)?;
        Ok(sf.ari_extension.unwrap().assistant.unwrap().api.unwrap())
    }

    #[test]
    fn parses_a_web_search_block() {
        let src = assistant_with_web_search(
            r#"          endpoint: "https://example.com/v1/models/{model}:generate"
          request_format: gemini
          auth: header
          auth_header: x-goog-api-key
          response_path: "candidates[0].content.parts[0].text"
          system_prompt: Search when you need to.
          tool:
            google_search: {}"#,
        );
        let search = api_of(&src).unwrap().web_search.expect("web_search parsed");
        assert_eq!(
            search,
            WebSearchConfig {
                endpoint: Some("https://example.com/v1/models/{model}:generate".into()),
                request_format: Some(RequestFormat::Gemini),
                auth: Some(AuthScheme::Header),
                auth_header: Some("x-goog-api-key".into()),
                response_path: Some("candidates[0].content.parts[0].text".into()),
                system_prompt: Some(LocalizedPrompt::from_english("Search when you need to.".into())),
                tool: serde_json::json!({"google_search": {}}),
            }
        );
    }

    #[test]
    fn a_web_search_block_may_hold_only_its_tool() {
        let src = assistant_with_web_search(
            r#"          tool:
            type: web_search_20250305
            name: web_search
            max_uses: 3"#,
        );
        let search = api_of(&src).unwrap().web_search.expect("web_search parsed");
        assert_eq!(
            search.tool,
            serde_json::json!({"type": "web_search_20250305", "name": "web_search", "max_uses": 3})
        );
        assert_eq!(search.endpoint, None);
        assert_eq!(search.request_format, None);
        assert_eq!(search.auth, None);
        assert_eq!(search.response_path, None);
        assert_eq!(search.system_prompt, None);
    }

    #[test]
    fn an_assistant_without_web_search_has_none() {
        let sf = Skillfile::parse(chatgpt_assistant_source(), Some("chatgpt")).unwrap();
        let api = sf.ari_extension.unwrap().assistant.unwrap().api.unwrap();
        assert_eq!(api.web_search, None);
    }

    #[test]
    fn rejects_a_web_search_block_without_a_tool() {
        let src = assistant_with_web_search(r#"          request_format: openai_responses"#);
        assert!(matches!(api_of(&src).unwrap_err(), ManifestError::MissingWebSearchTool));
    }

    #[test]
    fn rejects_a_web_search_tool_that_isnt_a_map() {
        let src = assistant_with_web_search(r#"          tool: web_search"#);
        assert!(matches!(api_of(&src).unwrap_err(), ManifestError::MissingWebSearchTool));
    }

    #[test]
    fn rejects_a_web_search_block_with_a_bad_response_path() {
        let src = assistant_with_web_search(
            r#"          response_path: "output[abc]"
          tool:
            type: web_search"#,
        );
        assert!(matches!(api_of(&src).unwrap_err(), ManifestError::InvalidResponsePath { .. }));
    }

    #[test]
    fn rejects_web_search_auth_with_no_key_to_send() {
        let src = r#"---
name: x
description: x
metadata:
  ari:
    id: a.b.c
    version: "1"
    engine: ">=0.3"
    type: assistant
    assistant:
      provider: api
      privacy: cloud
      api:
        endpoint: https://example.com
        default_model: m
        system_prompt: x
        response_path: "choices[0].message.content"
        web_search:
          auth: header
          auth_header: x-key
          tool:
            type: web_search
---
"#;
        assert!(matches!(api_of(src).unwrap_err(), ManifestError::MissingAuthConfigKey));
    }

    #[test]
    fn rejects_api_with_auth_but_missing_config_key() {
        let src = r#"---
name: x
description: x
metadata:
  ari:
    id: a.b.c
    version: "1"
    engine: ">=0.3"
    type: assistant
    assistant:
      provider: api
      privacy: cloud
      api:
        endpoint: https://example.com
        auth: bearer
        auth_config_key: api_key
        default_model: x
        system_prompt: x
        response_path: "x"
---
"#;
        let err = Skillfile::parse(src, None).unwrap_err();
        assert!(matches!(err, ManifestError::ConfigKeyNotFound { key, field } if key == "api_key" && field == "auth_config_key"));
    }

    #[test]
    fn top_level_settings_populates_extension_and_assistant_config_mirror() {
        // New canonical location: settings live at metadata.ari.settings.
        // The parser must surface them on AriExtension.settings AND mirror
        // them onto AssistantManifest.config so the existing FFI code that
        // reads manifest.config keeps working untouched.
        let src = r#"---
name: claude
description: Talk to Claude
metadata:
  ari:
    id: dev.heyari.assistant.claude
    version: "0.1.0"
    type: assistant
    engine: ">=0.3"
    settings:
      - key: api_key
        label: API Key
        type: secret
        required: true
      - key: model
        label: Model
        type: select
        options:
          - { value: claude-sonnet-4-6, label: "Sonnet 4.6" }
          - { value: claude-opus-4-6, label: "Opus 4.6" }
    assistant:
      provider: api
      privacy: cloud
      api:
        endpoint: https://api.anthropic.com/v1/messages
        auth: bearer
        auth_config_key: api_key
        model_config_key: model
        default_model: claude-sonnet-4-6
        system_prompt: "you are claude"
        response_path: "content[0].text"
---
"#;
        let sf = Skillfile::parse(src, None).expect("must parse");
        let ari = sf.ari_extension.expect("ari extension required");
        assert_eq!(ari.settings.len(), 2, "top-level settings must be populated");
        assert_eq!(ari.settings[0].key, "api_key");
        assert_eq!(ari.settings[1].key, "model");
        let asst = ari.assistant.expect("assistant block required");
        assert_eq!(
            asst.config, ari.settings,
            "AssistantManifest.config must mirror AriExtension.settings exactly"
        );
    }

    #[test]
    fn legacy_assistant_config_still_parses_for_back_compat() {
        // Old manifests put settings under metadata.ari.assistant.config.
        // We promote them to AriExtension.settings transparently so any
        // skill that hasn't been migrated yet still works.
        let src = r#"---
name: claude
description: Talk to Claude
metadata:
  ari:
    id: dev.heyari.assistant.claude
    version: "0.1.0"
    type: assistant
    engine: ">=0.3"
    assistant:
      provider: api
      privacy: cloud
      api:
        endpoint: https://api.anthropic.com/v1/messages
        auth: bearer
        auth_config_key: api_key
        default_model: claude-sonnet-4-6
        system_prompt: "you are claude"
        response_path: "content[0].text"
      config:
        - key: api_key
          label: API Key
          type: secret
          required: true
---
"#;
        let sf = Skillfile::parse(src, None).expect("legacy manifest must parse");
        let ari = sf.ari_extension.unwrap();
        assert_eq!(ari.settings.len(), 1);
        assert_eq!(ari.settings[0].key, "api_key");
        let asst = ari.assistant.unwrap();
        assert_eq!(asst.config, ari.settings);
    }

    #[test]
    fn rejects_skill_declaring_both_settings_locations() {
        // Mixing top-level and legacy locations is almost certainly a
        // mistake mid-migration — fail loudly rather than silently
        // picking one.
        let src = r#"---
name: claude
description: x
metadata:
  ari:
    id: a.b.c
    version: "1"
    engine: ">=0.3"
    type: assistant
    settings:
      - { key: api_key, label: API Key, type: secret }
    assistant:
      provider: api
      privacy: cloud
      api:
        endpoint: https://x
        auth: bearer
        auth_config_key: api_key
        default_model: x
        system_prompt: x
        response_path: "x"
      config:
        - { key: api_key, label: API Key, type: secret }
---
"#;
        let err = Skillfile::parse(src, None).unwrap_err();
        match err {
            ManifestError::YamlParse(msg) => {
                assert!(
                    msg.contains("both") && msg.contains("settings"),
                    "error message should explain the conflict, got: {msg}"
                );
            }
            other => panic!("expected YamlParse error, got {other:?}"),
        }
    }

    #[test]
    fn device_calendar_and_device_task_list_field_types_parse_without_options() {
        // The reminder skill (and any future picker-driven skill)
        // declares these field types with no `options:` block — Android
        // populates them at render time from CalendarContract /
        // OpenTasks. Verify the parser accepts that shape and surfaces
        // the right enum variants.
        let src = r#"---
name: reminder
description: Sets reminders.
metadata:
  ari:
    id: dev.heyari.reminder
    version: "0.1.0"
    engine: ">=0.3"
    capabilities: [calendar, tasks]
    matching:
      patterns:
        - keywords: [remind]
          weight: 0.95
    examples:
      - text: "remind me to feed the cat at 5pm"
      - text: "remind me about laundry tomorrow"
      - text: "remind me to call mum"
      - text: "remind me to take out bins"
      - text: "remind me to drink water"
    settings:
      - key: default_calendar
        label: Default calendar
        type: device_calendar
      - key: default_task_list
        label: Default task list
        type: device_task_list
    wasm:
      module: skill.wasm
      memory_limit_mb: 1
---
"#;
        let sf = Skillfile::parse(src, None).expect("must parse");
        let ari = sf.ari_extension.unwrap();
        assert_eq!(ari.settings.len(), 2);
        assert_eq!(ari.settings[0].field_type, ConfigFieldType::DeviceCalendar);
        assert_eq!(ari.settings[1].field_type, ConfigFieldType::DeviceTaskList);
        assert_eq!(
            ari.capabilities,
            vec![Capability::Calendar, Capability::Tasks],
        );
    }

    #[test]
    fn device_calendar_with_static_options_is_rejected() {
        // Authors who try to bake static options in are almost
        // certainly making a mistake — those values would silently
        // shadow the real device calendars at render time. Fail the
        // parse so they catch it before publishing.
        let src = r#"---
name: x
description: x
metadata:
  ari:
    id: a.b.c
    version: "0.1.0"
    engine: ">=0.3"
    matching:
      patterns: [{ keywords: [x], weight: 1 }]
    examples:
      - text: "x one"
      - text: "x two"
      - text: "x three"
      - text: "x four"
      - text: "x five"
    settings:
      - key: cal
        label: Calendar
        type: device_calendar
        options:
          - { value: "1", label: "Personal" }
    wasm:
      module: skill.wasm
      memory_limit_mb: 1
---
"#;
        let err = Skillfile::parse(src, None).unwrap_err();
        match err {
            ManifestError::YamlParse(msg) => {
                assert!(
                    msg.contains("device_calendar") && msg.contains("options"),
                    "error should explain the rule, got: {msg}"
                );
            }
            other => panic!("expected YamlParse error, got {other:?}"),
        }
    }

    #[test]
    fn dynamic_select_field_parses_with_depends_on() {
        let src = r#"---
name: t
description: "x. y."
metadata:
  ari:
    id: ai.example.t
    version: "0.1.0"
    engine: ">=0.1"
    capabilities: [http]
    languages: [en]
    specificity: low
    matching:
      patterns:
        - keywords: [t]
    examples:
      - text: a
      - text: b
      - text: c
      - text: d
      - text: e
    settings:
      - key: base_url
        label: URL
        type: text
      - key: agent_id
        label: Agent
        type: dynamic_select
        depends_on: [base_url, token]
      - key: token
        label: Token
        type: secret
        validate: true
        depends_on: [base_url, token]
    wasm:
      module: skill.wasm
---
# T
"#;
        let sf = Skillfile::parse(src, None).expect("must parse");
        let ari = sf.ari_extension.unwrap();
        let agent = &ari.settings[1];
        assert_eq!(agent.field_type, ConfigFieldType::DynamicSelect);
        assert_eq!(agent.depends_on, vec!["base_url".to_string(), "token".to_string()]);
        assert_eq!(agent.validate, false);
        let token = &ari.settings[2];
        assert_eq!(token.validate, true);
        assert_eq!(token.depends_on, vec!["base_url".to_string(), "token".to_string()]);
    }

    #[test]
    fn dynamic_select_with_static_options_is_rejected() {
        let src = r#"---
name: t
description: "x. y."
metadata:
  ari:
    id: ai.example.t
    version: "0.1.0"
    engine: ">=0.1"
    languages: [en]
    specificity: low
    matching:
      patterns:
        - keywords: [t]
    examples:
      - text: a
      - text: b
      - text: c
      - text: d
      - text: e
    settings:
      - key: agent_id
        label: Agent
        type: dynamic_select
        options:
          - value: x
            label: X
    wasm:
      module: skill.wasm
---
# T
"#;
        let err = Skillfile::parse(src, None).unwrap_err();
        let msg = format!("{err:?}");
        assert!(msg.contains("dynamic_select") && msg.contains("options"), "got: {msg}");
    }

    #[test]
    fn show_when_accepts_list_and_scalar_equals() {
        // `equals: [tasks, both]` (list form) and `equals: tasks`
        // (scalar form) should both parse — the scalar form is a
        // common YAML mistake and silently accepting it saves a
        // confusing no-op debugging session for skill authors.
        let src = r#"---
name: reminder
description: Sets reminders.
metadata:
  ari:
    id: dev.heyari.reminder
    version: "0.1.0"
    engine: ">=0.3"
    matching:
      patterns: [{ keywords: [remind], weight: 1 }]
    examples:
      - text: "remind me one"
      - text: "remind me two"
      - text: "remind me three"
      - text: "remind me four"
      - text: "remind me five"
    settings:
      - key: destination
        label: Destination
        type: select
        default: tasks
        options:
          - { value: tasks, label: Tasks }
          - { value: calendar, label: Calendar }
          - { value: both, label: Both }
      - key: default_calendar
        label: Default calendar
        type: device_calendar
        show_when:
          key: destination
          equals: [calendar, both]
      - key: default_task_list
        label: Default task list
        type: device_task_list
        show_when:
          key: destination
          equals: tasks
    wasm:
      module: skill.wasm
      memory_limit_mb: 1
---
"#;
        let sf = Skillfile::parse(src, None).expect("must parse");
        let ari = sf.ari_extension.unwrap();
        assert_eq!(ari.settings.len(), 3);
        let cal_sw = ari.settings[1].show_when.as_ref().unwrap();
        assert_eq!(cal_sw.key, "destination");
        assert_eq!(cal_sw.equals, vec!["calendar".to_string(), "both".to_string()]);
        let task_sw = ari.settings[2].show_when.as_ref().unwrap();
        assert_eq!(task_sw.equals, vec!["tasks".to_string()]);
    }

    #[test]
    fn a_field_can_belong_to_a_music_service() {
        let src = r#"---
name: music
description: Plays music.
metadata:
  ari:
    id: dev.heyari.music
    version: "0.1.0"
    engine: ">=0.3"
    matching:
      patterns: [{ keywords: [play], weight: 1 }]
    examples:
      - text: "play one"
      - text: "play two"
      - text: "play three"
      - text: "play four"
      - text: "play five"
    settings:
      - key: default_service
        label: Default music service
        type: text
      - key: spotify_client_id
        label: Spotify Client ID
        type: text
        media_service: spotify
    wasm:
      module: skill.wasm
---
"#;
        let sf = Skillfile::parse(src, None).expect("must parse");
        let ari = sf.ari_extension.unwrap();
        assert_eq!(ari.settings[0].media_service, None);
        assert_eq!(ari.settings[1].media_service.as_deref(), Some("spotify"));
    }

    #[test]
    fn show_when_rejects_reference_to_missing_sibling() {
        // `show_when.key` must name a real sibling field; a typo
        // would otherwise hide the gated field forever with no
        // feedback. Surface it at parse time instead.
        let src = r#"---
name: x
description: x
metadata:
  ari:
    id: a.b.c
    version: "0.1.0"
    engine: ">=0.3"
    matching:
      patterns: [{ keywords: [x], weight: 1 }]
    examples:
      - text: "x one"
      - text: "x two"
      - text: "x three"
      - text: "x four"
      - text: "x five"
    settings:
      - key: gated
        label: Gated
        type: text
        show_when:
          key: typo_in_key_name
          equals: [yes]
    wasm:
      module: skill.wasm
      memory_limit_mb: 1
---
"#;
        let err = Skillfile::parse(src, None).unwrap_err();
        match err {
            ManifestError::ConfigKeyNotFound { key, field } => {
                assert_eq!(key, "typo_in_key_name");
                assert!(field.contains("show_when"));
            }
            other => panic!("expected ConfigKeyNotFound, got {other:?}"),
        }
    }

    #[test]
    fn show_when_rejects_empty_equals() {
        let src = r#"---
name: x
description: x
metadata:
  ari:
    id: a.b.c
    version: "0.1.0"
    engine: ">=0.3"
    matching:
      patterns: [{ keywords: [x], weight: 1 }]
    examples:
      - text: "x one"
      - text: "x two"
      - text: "x three"
      - text: "x four"
      - text: "x five"
    settings:
      - key: controller
        label: Controller
        type: text
      - key: gated
        label: Gated
        type: text
        show_when:
          key: controller
          equals: []
    wasm:
      module: skill.wasm
      memory_limit_mb: 1
---
"#;
        let err = Skillfile::parse(src, None).unwrap_err();
        match err {
            ManifestError::YamlParse(msg) => assert!(msg.contains("equals"), "got: {msg}"),
            other => panic!("expected YamlParse error, got {other:?}"),
        }
    }

    #[test]
    fn top_level_settings_visible_for_regular_wasm_skills() {
        // The whole point of moving settings out of `assistant.config` is
        // that any skill type can declare them. Verify a WASM skill with
        // settings parses cleanly and exposes them on AriExtension.
        let src = r#"---
name: reminder
description: Sets reminders.
metadata:
  ari:
    id: dev.heyari.reminder
    version: "0.1.0"
    engine: ">=0.3"
    matching:
      patterns:
        - keywords: [remind]
          weight: 0.95
    examples:
      - text: "remind me to feed the cat at 5pm"
      - text: "remind me about laundry tomorrow"
      - text: "remind me to call mum"
      - text: "remind me to take out bins"
      - text: "remind me to drink water"
    settings:
      - key: default_calendar
        label: Default calendar
        type: text
    wasm:
      module: skill.wasm
      memory_limit_mb: 1
---
"#;
        let sf = Skillfile::parse(src, None).expect("must parse");
        let ari = sf.ari_extension.unwrap();
        assert_eq!(ari.skill_type, SkillType::Skill);
        assert_eq!(ari.settings.len(), 1);
        assert_eq!(ari.settings[0].key, "default_calendar");
        assert!(
            ari.assistant.is_none(),
            "non-assistant skill must not have assistant block"
        );
    }

    #[test]
    fn response_path_parse_simple_field() {
        let segs = parse_response_path("result").unwrap();
        assert_eq!(segs, vec![PathSegment::Field("result".into())]);
    }

    #[test]
    fn response_path_parse_nested() {
        let segs = parse_response_path("a.b.c").unwrap();
        assert_eq!(
            segs,
            vec![
                PathSegment::Field("a".into()),
                PathSegment::Field("b".into()),
                PathSegment::Field("c".into()),
            ]
        );
    }

    #[test]
    fn response_path_rejects_empty() {
        assert!(parse_response_path("").is_err());
    }

    #[test]
    fn response_path_rejects_double_dot() {
        assert!(parse_response_path("a..b").is_err());
    }

    // --- fallback parsing ---

    #[test]
    fn parses_fallback_with_required_setting() {
        let md = r#"---
name: t
description: "Test skill. Use when testing fallback parsing."
metadata:
  ari:
    id: a.b.c
    version: "1"
    engine: ">=0.3"
    fallback:
      requires_setting: base_url
    matching:
      patterns:
        - keywords: [xyzzy]
    declarative:
      response: "test"
---
body
"#;
        let sf = crate::manifest::Skillfile::parse(md, None).expect("parse");
        let ext = sf.ari_extension.expect("ari ext");
        let fb = ext.fallback.expect("fallback");
        assert_eq!(fb.requires_setting.as_deref(), Some("base_url"));
    }

    #[test]
    fn parses_fallback_without_required_setting() {
        let md = r#"---
name: t
description: "Test skill. Use when testing fallback parsing."
metadata:
  ari:
    id: a.b.c
    version: "1"
    engine: ">=0.3"
    fallback: {}
    matching:
      patterns:
        - keywords: [xyzzy]
    declarative:
      response: "test"
---
body
"#;
        let sf = crate::manifest::Skillfile::parse(md, None).expect("parse");
        let fb = sf.ari_extension.unwrap().fallback.expect("fallback");
        assert_eq!(fb.requires_setting, None);
    }

    #[test]
    fn absent_fallback_is_none() {
        let md = r#"---
name: t
description: "Test skill. Use when testing fallback parsing."
metadata:
  ari:
    id: a.b.c
    version: "1"
    engine: ">=0.3"
    matching:
      patterns:
        - keywords: [xyzzy]
    declarative:
      response: "test"
---
body
"#;
        let sf = crate::manifest::Skillfile::parse(md, None).expect("parse");
        assert!(sf.ari_extension.unwrap().fallback.is_none());
    }

    #[test]
    fn an_engine_range_is_met_when_every_comparison_holds() {
        let met = [">=0.3", ">=0.6", ">=0.6.0", ">0.5.9", "<0.7", "<=0.6", "=0.6", ">=0.5,<0.7", " >= 0.6 , < 1 "];
        for range in met {
            assert!(range_includes("0.6.0", range), "{range:?} should include 0.6.0");
        }
        let unmet = [">=0.7", ">0.6", "<0.6", "<=0.5.9", "=0.5", ">=0.3,<0.4"];
        for range in unmet {
            assert!(!range_includes("0.6.0", range), "{range:?} should not include 0.6.0");
        }
    }

    #[test]
    fn an_engine_range_that_is_not_one_is_never_met() {
        for range in ["", "0.6", "^0.6", "~0.6", ">=", ">=0.6-beta", ">=0..6", ">=0.6,", "=>0.6", "*"] {
            assert!(!range_includes("0.6.0", range), "{range:?} should not parse as a range");
        }
    }

    #[test]
    fn every_range_the_registry_published_before_the_check_still_runs_here() {
        for range in [">=0.1", ">=0.3", ">=0.4", ">=0.5"] {
            assert!(engine_supports(range), "{range:?}");
        }
    }
}
