//! WASM skill adapter (step 5a).
//!
//! ## ABI
//!
//! A skill module **must** export:
//!
//! - `memory` — its linear memory
//! - `ari_alloc(size: i32) -> i32` — bump-style allocator. Host calls this to
//!   reserve space for the input string before each call. Skill owns the
//!   allocator implementation; host treats the returned pointer as opaque.
//! - `score(input_ptr: i32, input_len: i32) -> f32` — return a score in
//!   [0.0, 1.0] for the given UTF-8 input.
//! - `execute(input_ptr: i32, input_len: i32) -> i64` — return a packed
//!   response value:
//!
//!   ```text
//!   bits 63..56  tag   0x00 = Text, 0x01 = Action (UTF-8 JSON), others reserved
//!   bits 55..32  ptr   24-bit pointer into the skill's linear memory
//!   bits 31..0   len   32-bit byte length of the payload
//!   ```
//!
//!   The 24-bit pointer field caps skill memory at 16 MiB, which matches the
//!   default `memory_limit_mb` and is enforced by the install-time validator.
//!   For `tag = 0`, the payload is UTF-8 text and the host wraps it in
//!   `Response::Text`. For `tag = 1`, the payload is UTF-8 JSON parsed into
//!   a `serde_json::Value` and wrapped in `Response::Action`. Any other tag
//!   returns `(skill error)` — this is a contract, not a guess.
//!
//! A skill module **may** import:
//!
//! - `ari::log(level: i32, ptr: i32, len: i32)` — emit a log line. `level` is
//!   `0=trace, 1=debug, 2=info, 3=warn, 4=error`. Anything else is clamped.
//! - `ari::get_capability(name_ptr: i32, name_len: i32) -> i32` — returns 1
//!   if the capability is **both** declared by the skill in
//!   `metadata.ari.capabilities` **and** granted by the host, else 0. Skills
//!   cannot use this to detect undeclared capabilities — the loader checks
//!   declared caps against the host set at install time, and `get_capability`
//!   only ever answers truthfully for caps the skill is allowed to know about.
//! - `ari::now_ms() -> i64` — current Unix time in milliseconds. Unconditional;
//!   skills that track timers, schedule actions, or timestamp persisted state
//!   all need this and it leaks no more than wall-clock already visible.
//! - `ari::rand_u64() -> i64` — 64 bits of cryptographically-random entropy.
//!   Unconditional; needed for generating ids and other non-predictable tokens
//!   without a DIY PRNG seeded from wall-clock.
//! - `ari::http_fetch(url_ptr: i32, url_len: i32) -> i64` — perform a GET
//!   request. The url must use a scheme allowed by the host's [`HttpConfig`]
//!   (default: `https` only). Response is encoded as a JSON string written
//!   into the skill's linear memory via the skill's own `ari_alloc`, and the
//!   call returns a packed `(ptr << 32) | len`. Response shape:
//!   `{"status": <int>, "body": "<utf-8>"}` for any HTTP response (incl. 4xx
//!   and 5xx, where `status` is the real code), or `{"status": 0, "body":
//!   null, "error": "<msg>"}` for network/timeout/scheme/body-too-large
//!   failures. Requires the `http` capability.
//! - `ari::storage_get(key_ptr: i32, key_len: i32) -> i64` — read a UTF-8
//!   value from the skill's per-skill key-value store. Returns a packed
//!   `(ptr << 32) | len` of the value (allocated via the skill's own
//!   `ari_alloc`), or `0` if the key is not present or the read fails.
//!   Requires the `storage_kv` capability.
//! - `ari::storage_set(key_ptr: i32, key_len: i32, val_ptr: i32, val_len: i32) -> i32`
//!   — write a UTF-8 value into the skill's store. Returns `0` on success,
//!   non-zero on any failure (key/value/total length cap exceeded, IO error,
//!   bad UTF-8). The on-disk state is unchanged on failure. Requires the
//!   `storage_kv` capability.
//!
//! ## Sneak guard
//!
//! At install time the loader scans the WASM module's `ari::*` imports and
//! checks each one against a known import→capability table. If a module
//! imports something whose required capability isn't in the manifest's
//! `metadata.ari.capabilities` list, install fails with
//! [`WasmError::UndeclaredCapability`]. Combined with the manifest-vs-host
//! check that already happens, this means a malicious skill cannot quietly
//! pull in `http_fetch` without the user's knowledge.
//!
//! ## Sandbox guarantees (5a)
//!
//! - **Memory cap**: enforced via `StoreLimits`. Default 16 MiB; configurable
//!   from the manifest's `metadata.ari.wasm.memory_limit_mb`.
//! - **Per-call fuel**: a fixed amount of execution fuel is added to the store
//!   before each call. Skills that bust the budget are killed and the call
//!   returns score `0.0` or a fallback `Response::Text("(skill error)")`.
//!   Default 50_000_000 units, ~tens of milliseconds of pure compute on
//!   modern hardware.
//! - **Fresh store per call**: each `score`/`execute` invocation creates a
//!   brand-new `Store` and `Instance`. Skills cannot retain state between
//!   calls (storage_kv arrives in step 5d).
//!
//! Anything else (capabilities, http, persistent storage) is **not** in 5a.

use crate::host_capabilities::capability_name;
use crate::http_config::HttpConfig;
use crate::manifest::{AriExtension, Behaviour, Capability, ConfigFieldType, Skillfile, WasmBehaviour};
use crate::scoring::{PatternScorer, ScorerError};
use crate::storage_config::StorageConfig;
use ari_core::{Response, Skill, SkillContext, Specificity};
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use thiserror::Error;
use wasmtime::{Caller, Engine, Linker, Memory, Module, Store, StoreLimits, StoreLimitsBuilder};

/// Static table mapping every `ari::*` host import to the capability a skill
/// must declare in order to use it. The install-time sneak guard scans the
/// module's imports against this table.
const HOST_IMPORT_CAPABILITY_TABLE: &[(&str, Option<Capability>)] = &[
    // Unconditional imports — every skill may log, query its own capabilities,
    // read wall-clock time (UTC + local components), and get entropy. Marked
    // `None` so they pass the sneak guard without requiring any declaration.
    ("log", None),
    ("get_capability", None),
    ("now_ms", None),
    ("rand_u64", None),
    ("local_now_components", None),
    ("local_timezone_id", None),
    ("setting_get", None),
    ("setting_set", None),
    ("args", None),
    ("raw_input", None),
    ("get_locale", None),
    ("t", None),
    ("format_date", None),
    ("format_number", None),
    ("format_currency", None),
    ("oauth_redirect_uri", None),
    ("http_fetch", Some(Capability::Http)),
    ("http_request", Some(Capability::Http)),
    ("storage_get", Some(Capability::StorageKv)),
    ("storage_set", Some(Capability::StorageKv)),
    ("tasks_provider_installed", Some(Capability::Tasks)),
    ("tasks_list_lists", Some(Capability::Tasks)),
    ("tasks_insert", Some(Capability::Tasks)),
    ("tasks_delete", Some(Capability::Tasks)),
    ("tasks_query_in_range", Some(Capability::Tasks)),
    ("calendar_has_write_permission", Some(Capability::Calendar)),
    ("calendar_list_calendars", Some(Capability::Calendar)),
    ("calendar_insert", Some(Capability::Calendar)),
    ("calendar_delete", Some(Capability::Calendar)),
    ("calendar_query_in_range", Some(Capability::Calendar)),
    ("location_current", Some(Capability::Location)),
    ("media_services", Some(Capability::MediaServices)),
    ("media_service_details", Some(Capability::MediaServices)),
    ("contacts_permission_granted", Some(Capability::Contacts)),
    ("contacts_lookup", Some(Capability::Contacts)),
    ("live_conversations", Some(Capability::Reply)),
    ("authorize", Some(Capability::Authorize)),
];

/// Default fuel budget per call. Tuned for "tens of milliseconds of compute
/// on modern hardware". Configurable via a future manifest field if needed.
const DEFAULT_FUEL_PER_CALL: u64 = 50_000_000;

/// The set of setting keys a skill marks as `ConfigFieldType::Secret` in its
/// manifest. Computed once per `WasmSkill` from `ari.settings` and threaded to
/// the `setting_set` host import so the frontend can route secret values to
/// encrypted storage without re-deriving secret-ness itself (which would
/// deadlock — the engine mutex is held during the host call).
fn secret_keys_of(settings: &[crate::manifest::ConfigField]) -> std::collections::HashSet<String> {
    settings
        .iter()
        .filter(|f| matches!(f.field_type, ConfigFieldType::Secret))
        .map(|f| f.key.clone())
        .collect()
}

#[derive(Debug, Error)]
pub enum WasmError {
    #[error("skillfile has no `metadata.ari` extension")]
    NotAnAriSkill,

    #[error("skillfile is a declarative skill; use the declarative adapter instead")]
    NotWasm,

    #[error("could not read WASM module {path:?}: {source}")]
    ReadModule {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("could not compile WASM module: {0}")]
    Compile(String),

    #[error("WASM module is missing required export: {0}")]
    MissingExport(&'static str),

    #[error("WASM module export {0} has the wrong signature")]
    BadExportSignature(&'static str),

    #[error("scorer compile failed: {0}")]
    Scorer(#[from] ScorerError),

    #[error("skill needs host capabilities not provided by this host: {missing:?}")]
    MissingCapabilities { missing: Vec<Capability> },

    #[error(
        "WASM module imports `ari::{import}` which requires the `{required:?}` capability, \
         but the skill manifest does not declare it"
    )]
    UndeclaredCapability {
        import: &'static str,
        required: Capability,
    },

    #[error("WASM module imports an unknown host symbol `ari::{0}`")]
    UnknownHostImport(String),
}

/// Levels match the table in the module doc comment.
#[derive(Debug, Clone, Copy)]
pub enum LogLevel {
    Trace,
    Debug,
    Info,
    Warn,
    Error,
}

impl LogLevel {
    fn from_i32(n: i32) -> LogLevel {
        match n {
            0 => LogLevel::Trace,
            1 => LogLevel::Debug,
            2 => LogLevel::Info,
            3 => LogLevel::Warn,
            _ => LogLevel::Error,
        }
    }
}

/// Trait the host implements to receive log messages from a skill.
pub trait LogSink: Send + Sync {
    fn log(&self, skill_id: &str, level: LogLevel, message: &str);
}

/// A no-op log sink. Useful for tests and as a default.
pub struct NullLogSink;

impl LogSink for NullLogSink {
    fn log(&self, _skill_id: &str, _level: LogLevel, _message: &str) {}
}

/// A log sink that captures every line into a `Vec`. Test-only convenience.
#[derive(Default, Clone)]
pub struct CapturingLogSink {
    lines: Arc<Mutex<Vec<(LogLevel, String)>>>,
}

impl CapturingLogSink {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn lines(&self) -> Vec<(LogLevel, String)> {
        self.lines
            .lock()
            .unwrap()
            .iter()
            .map(|(l, m)| (*l, m.clone()))
            .collect()
    }
}

impl LogSink for CapturingLogSink {
    fn log(&self, _skill_id: &str, level: LogLevel, message: &str) {
        self.lines.lock().unwrap().push((level, message.to_string()));
    }
}

/// State that travels with each `Store`. Re-created per call.
struct StoreData {
    skill_id: String,
    log_sink: Arc<dyn LogSink>,
    limits: StoreLimits,
    /// The intersection of (skill-declared capabilities) ∩ (host-granted
    /// capabilities). `get_capability` returns 1 iff the requested name is
    /// in this set. Computed once per `WasmSkill` and cloned into each store.
    granted_capabilities: Arc<HashSet<Capability>>,
    /// The skill's manifest-declared secret setting keys (fields with
    /// `ConfigFieldType::Secret`). Cloned into each store so the
    /// `setting_set` host import can tell the writer whether a value
    /// should go to encrypted storage. Computed once per `WasmSkill`.
    secret_setting_keys: Arc<std::collections::HashSet<String>>,
    /// Reqwest blocking client and policy. Only present when the skill has
    /// the http capability granted; otherwise None and the http_fetch import
    /// is never wired into the linker.
    http_client: Option<Arc<HttpClientCtx>>,
    /// Per-skill key-value storage context. Only present when the skill has
    /// the storage_kv capability granted.
    storage: Option<Arc<StorageCtx>>,
    /// Tasks provider — `Some` when the skill has been granted the
    /// `Capability::Tasks` cap. The WasmSkill-level provider is always
    /// present (possibly Null); here we gate it on the capability so
    /// skills that didn't declare the cap can't invoke the imports.
    tasks_provider: Option<Arc<dyn crate::platform_capabilities::TasksProvider>>,
    calendar_provider: Option<Arc<dyn crate::platform_capabilities::CalendarProvider>>,
    location_provider: Option<Arc<dyn crate::platform_capabilities::LocationProvider>>,
    media_services_provider: Option<Arc<dyn crate::platform_capabilities::MediaServicesProvider>>,
    contacts_provider: Option<Arc<dyn crate::platform_capabilities::ContactsProvider>>,
    live_conversations_provider:
        Option<Arc<dyn crate::platform_capabilities::LiveConversationsProvider>>,
    /// Authorize provider — `Some` only when `Capability::Authorize` granted.
    authorize_provider: Option<Arc<dyn crate::platform_capabilities::AuthorizeProvider>>,
    /// Local clock — ungated; every skill can read the wall clock.
    local_clock: Arc<dyn crate::platform_capabilities::LocalClock>,
    /// Config store — ungated; every skill can read its own settings.
    config_store: Arc<dyn crate::assistant::ConfigStore>,
    /// Setting writer — ungated; every skill may persist its own settings.
    setting_writer: Arc<dyn crate::platform_capabilities::SettingWriter>,
    /// Locale provider — ungated; backs `ari::get_locale` and
    /// `ari::t` (which reads the current locale to pick the right
    /// `strings/{locale}.json` table). Cloned from the WasmSkill,
    /// which got it from `LoadOptions.locale_provider`.
    locale_provider: Arc<dyn crate::platform_capabilities::LocaleProvider>,
    /// Per-skill localized string tables — ungated; backs `ari::t`.
    /// Cloned from the WasmSkill. Empty when the skill bundle
    /// shipped no `strings/` directory; `t()` will return the bare
    /// key in that case.
    localized_strings: Arc<crate::localized_strings::LocalizedStrings>,
    /// Per-call typed args JSON, set by `execute_with_args` before
    /// invoking the WASM module's `execute` export. Read back from
    /// inside the skill via the `ari::args` host import. `None` for
    /// keyword-scorer dispatches and for `score()` invocations — the
    /// SDK's `ari::args()` helper returns an empty/None equivalent.
    args_json: Option<String>,
    /// Per-call utterance as the user actually said it, before
    /// `normalize_input` lowercased it and stripped punctuation. Read back
    /// via the `ari::raw_input` host import. Skills that quote the user to
    /// somebody else — a message body, a note — need this; the normalised
    /// form turns "I'll be home soon" into "i will be home soon".
    raw_input: Option<String>,
}

/// Bundle of (configured client, config) so the host import has everything it
/// needs without poking back into `WasmSkill`.
struct HttpClientCtx {
    client: reqwest::blocking::Client,
    config: HttpConfig,
}

/// Host-side descriptor for `ari::http_request`. The SDK serialises a request
/// into this shape (`{method,url,headers,body}`); `body` and `headers` are
/// optional. Mirrors the SDK-side wrapper added in Task 2.
#[derive(serde::Deserialize)]
struct HttpRequestSpec {
    method: String,
    url: String,
    #[serde(default)]
    headers: std::collections::HashMap<String, String>,
    #[serde(default)]
    body: Option<String>,
}

/// Per-skill storage state. The mutex protects the on-disk file: every
/// load/store goes through it so concurrent calls (which shouldn't happen in
/// practice today, but we don't enforce single-threaded skill execution at
/// the engine level) don't trample each other.
struct StorageCtx {
    file: PathBuf,
    config: StorageConfig,
    lock: Mutex<()>,
}

/// Derive a parameter schema from a skill's example args. The
/// manifest carries no explicit schema, so we infer string properties from the
/// union of arg keys across the examples (every key required) — the same
/// derivation generate-dataset.py does, so the runtime declaration matches what
/// the model was trained on. Parameterless skills get an empty-properties schema.
fn derive_parameters_schema(examples: &[crate::manifest::SkillExample]) -> String {
    let mut keys: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
    for ex in examples {
        if let Some(serde_json::Value::Object(map)) = &ex.args {
            keys.extend(map.keys().map(String::as_str));
        }
    }
    if keys.is_empty() {
        return r#"{"type": "object", "properties": {}}"#.to_string();
    }
    let props: Vec<String> = keys
        .iter()
        .map(|k| format!(r#"{}: {{"type": "string"}}"#, serde_json::to_string(k).unwrap()))
        .collect();
    let required: Vec<String> = keys.iter().map(|k| serde_json::to_string(k).unwrap()).collect();
    format!(
        r#"{{"type": "object", "properties": {{{}}}, "required": [{}]}}"#,
        props.join(", "),
        required.join(", "),
    )
}

/// A WASM skill, ready to plug into the engine. Owns a compiled `Module` and
/// the configuration needed to instantiate it on demand.
pub struct WasmSkill {
    id: String,
    description: String,
    /// Parameter schema shown to a routing assistant, derived at load time
    /// from the manifest's example args (the manifest carries no explicit
    /// schema). Mirrors generate-dataset.py so training and runtime agree.
    parameters_schema: String,
    specificity: Specificity,
    custom_score: bool,
    /// Per-locale native pattern scorers used when `custom_score = false`.
    /// Same code path as the declarative adapter, so a WASM skill that
    /// doesn't override scoring behaves identically to a declarative one
    /// with the same `metadata.ari.matching` block. Keyed by ISO 639-1
    /// locale; `score()` reads `ctx.locale` to dispatch and falls back
    /// to the canonical-English scorer when the requested locale isn't
    /// shipped (best-effort fallback per the multi-language plan).
    scorers: std::collections::BTreeMap<String, PatternScorer>,
    engine: Engine,
    module: Module,
    memory_limit_bytes: usize,
    log_sink: Arc<dyn LogSink>,
    /// Intersection of declared and host-granted capabilities. Cloned into
    /// every store so the `get_capability` host import can answer queries.
    granted_capabilities: Arc<HashSet<Capability>>,
    /// Manifest-declared secret setting keys (fields whose `field_type` is
    /// `ConfigFieldType::Secret`). Computed once from `ari.settings` and
    /// cloned into every store so the `setting_set` host import can pass
    /// `is_secret` to the `SettingWriter`.
    secret_setting_keys: Arc<std::collections::HashSet<String>>,
    /// Pre-built reqwest client honouring `HttpConfig`. Only `Some` when the
    /// skill has the `http` capability granted. Cloned into each store.
    http_client: Option<Arc<HttpClientCtx>>,
    /// Per-skill kv storage context. Only `Some` when the skill has the
    /// `storage_kv` capability granted.
    storage: Option<Arc<StorageCtx>>,
    /// Platform tasks capability. Always present (Null impl when the
    /// host didn't supply one); the linker only wires the `ari::tasks_*`
    /// imports when the `Tasks` capability is actually granted to the
    /// skill.
    tasks_provider: Arc<dyn crate::platform_capabilities::TasksProvider>,
    /// Platform calendar capability. Same pattern as `tasks_provider`.
    calendar_provider: Arc<dyn crate::platform_capabilities::CalendarProvider>,
    /// Platform location capability. Same pattern as `tasks_provider`.
    location_provider: Arc<dyn crate::platform_capabilities::LocationProvider>,
    /// Platform media services capability. Same pattern as `tasks_provider`.
    media_services_provider: Arc<dyn crate::platform_capabilities::MediaServicesProvider>,
    contacts_provider: Arc<dyn crate::platform_capabilities::ContactsProvider>,
    live_conversations_provider:
        Arc<dyn crate::platform_capabilities::LiveConversationsProvider>,
    /// Browser round-trip capability (`ari::authorize`). Always present
    /// (possibly Null); gated into the store only when `Capability::Authorize`
    /// is granted. Same pattern as `tasks_provider`.
    authorize_provider: Arc<dyn crate::platform_capabilities::AuthorizeProvider>,
    /// Wall-clock reader used for local-time host imports. Doesn't
    /// require any capability grant — every skill can read the clock.
    local_clock: Arc<dyn crate::platform_capabilities::LocalClock>,
    /// Backing store for `ari::setting_get` — the skill's own
    /// user-configurable settings declared in `metadata.ari.settings`.
    /// Ungated; every skill can read its own settings.
    config_store: Arc<dyn crate::assistant::ConfigStore>,
    /// Backing writer for `ari::setting_set` — persists the skill's own
    /// settings. Ungated; every skill can write its own settings namespace
    /// (symmetry with `setting_get`). Threaded from `LoadOptions.setting_writer`.
    setting_writer: Arc<dyn crate::platform_capabilities::SettingWriter>,
    /// Locale source for `ari::get_locale` and `ari::t`. Threaded
    /// from `LoadOptions.locale_provider` at construction time.
    /// Ungated; every skill can read the active locale.
    locale_provider: Arc<dyn crate::platform_capabilities::LocaleProvider>,
    /// Per-skill string tables, parsed from `<skill_dir>/strings/`
    /// at construction time. Ungated; backs `ari::t`. Empty when the
    /// skill bundle shipped no strings directory.
    localized_strings: Arc<crate::localized_strings::LocalizedStrings>,
    /// Manifest-declared fallback-tier opt-in, parsed from
    /// `metadata.ari.fallback`. `Some` when the skill acts as a fallback
    /// NLU tier; surfaced verbatim from [`Skill::fallback_tier`]. `None`
    /// for ordinary skills.
    fallback_tier: Option<ari_core::FallbackTier>,
}

impl std::fmt::Debug for WasmSkill {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WasmSkill")
            .field("id", &self.id)
            .field("specificity", &self.specificity)
            .field("custom_score", &self.custom_score)
            .field("memory_limit_bytes", &self.memory_limit_bytes)
            .finish_non_exhaustive()
    }
}

impl WasmSkill {

    /// Scorer for `locale`, falling back to the canonical English one.
    fn scorer_for(&self, locale: &str) -> &PatternScorer {
        self.scorers.get(locale).unwrap_or_else(|| {
            self.scorers
                .get(crate::localized_manifest::CANONICAL_LOCALE)
                .expect("canonical scorer guaranteed by from_parts")
        })
    }
    /// Build a WASM skill from a parsed `SKILL.md` and the directory the
    /// manifest lives in (used to resolve the relative `wasm.module` path).
    /// `host_caps` is the set of capabilities the host provides; the skill's
    /// declared capabilities are checked against it and the intersection is
    /// what `get_capability` will report at runtime. `http_config` controls
    /// the `ari::http_fetch` import for skills that have the `http` cap.
    pub fn from_skillfile(
        sf: &Skillfile,
        skill_dir: &Path,
        options: &crate::LoadOptions,
    ) -> Result<Self, WasmError> {
        let ari = sf.ari_extension.as_ref().ok_or(WasmError::NotAnAriSkill)?;
        let wasm = match &ari.behaviour {
            Some(Behaviour::Wasm(w)) => w,
            Some(Behaviour::Declarative(_)) | None => return Err(WasmError::NotWasm),
        };
        // Single-Skillfile path: synthesise a one-locale set so the
        // build helper can stay locale-aware end-to-end.
        let mut scorers = std::collections::BTreeMap::new();
        if let Some(matching) = ari.matching.as_ref() {
            scorers.insert(
                crate::localized_manifest::CANONICAL_LOCALE.to_string(),
                PatternScorer::compile(
                    matching,
                    &ari.examples,
                    crate::localized_manifest::CANONICAL_LOCALE,
                )
                .map_err(|e| WasmError::Compile(e.to_string()))?,
            );
        }
        Self::build(ari, &sf.description, wasm, skill_dir, options, scorers)
    }

    /// Build from a parsed [`LocalizedManifestSet`] — preferred entry
    /// point. Each locale variant contributes its own pattern scorer;
    /// the canonical structural fields (capabilities, behaviour, WASM
    /// module path) are taken from the canonical entry.
    pub fn from_localized(
        set: &crate::localized_manifest::LocalizedManifestSet,
        skill_dir: &Path,
        options: &crate::LoadOptions,
    ) -> Result<Self, WasmError> {
        let canonical = set.canonical();
        let canonical_ari = canonical
            .ari_extension
            .as_ref()
            .ok_or(WasmError::NotAnAriSkill)?;
        let wasm = match &canonical_ari.behaviour {
            Some(Behaviour::Wasm(w)) => w,
            Some(Behaviour::Declarative(_)) | None => return Err(WasmError::NotWasm),
        };

        // Compile a scorer for every locale variant that ships a
        // matching block. Variants without `metadata.ari.matching`
        // are silently skipped — the canonical-set parser already
        // enforces structural consistency, so any variant lacking
        // matching is an authoring choice (e.g. a translation that
        // didn't bother shipping patterns yet).
        let mut scorers: std::collections::BTreeMap<String, PatternScorer> =
            std::collections::BTreeMap::new();
        for (locale, sf) in &set.manifests {
            let Some(ari) = sf.ari_extension.as_ref() else {
                continue;
            };
            let Some(matching) = ari.matching.as_ref() else {
                continue;
            };
            let scorer = PatternScorer::compile(matching, &ari.examples, locale)
                .map_err(|e| WasmError::Compile(e.to_string()))?;
            scorers.insert(locale.clone(), scorer);
        }
        Self::build(canonical_ari, &canonical.description, wasm, skill_dir, options, scorers)
    }

    fn build(
        ari: &AriExtension,
        description: &str,
        wasm: &WasmBehaviour,
        skill_dir: &Path,
        options: &crate::LoadOptions,
        scorers: std::collections::BTreeMap<String, PatternScorer>,
    ) -> Result<Self, WasmError> {
        let module_path = skill_dir.join(&wasm.module);
        let bytes = std::fs::read(&module_path).map_err(|source| WasmError::ReadModule {
            path: module_path.clone(),
            source,
        })?;
        // Parse the per-skill `strings/{locale}.json` tables alongside
        // the module. Missing `strings/` is fine — skills without any
        // user-facing text don't need translations. Surface fatal
        // failures (broken JSON, missing en.json when others present)
        // as compile errors so a botched bundle never silently loads
        // with hidden empty strings.
        let localized_strings = crate::localized_strings::parse_strings_directory(skill_dir)
            .map_err(|e| WasmError::Compile(format!("strings/ load failed: {e}")))?;
        Self::from_parts(
            ari,
            description,
            wasm,
            &bytes,
            options,
            Arc::new(localized_strings),
            scorers,
        )
    }

    /// Test seam: build directly from in-memory module bytes (WASM or WAT).
    /// Defaults `localized_strings` to an empty table — most tests
    /// don't exercise translations. Use [`from_module_bytes_with_strings`]
    /// when you need to pass a populated string table.
    pub fn from_module_bytes(
        ari: &AriExtension,
        description: &str,
        wasm: &WasmBehaviour,
        bytes: &[u8],
        options: &crate::LoadOptions,
    ) -> Result<Self, WasmError> {
        Self::from_module_bytes_with_strings(
            ari,
            description,
            wasm,
            bytes,
            options,
            Arc::new(crate::localized_strings::LocalizedStrings::default()),
        )
    }

    /// Test seam: build from in-memory module bytes plus a pre-parsed
    /// localized-string table. The scorer table is auto-built as a
    /// single canonical-locale scorer compiled from `ari.matching`.
    pub fn from_module_bytes_with_strings(
        ari: &AriExtension,
        description: &str,
        wasm: &WasmBehaviour,
        bytes: &[u8],
        options: &crate::LoadOptions,
        localized_strings: Arc<crate::localized_strings::LocalizedStrings>,
    ) -> Result<Self, WasmError> {
        let mut scorers: std::collections::BTreeMap<String, PatternScorer> =
            std::collections::BTreeMap::new();
        if let Some(matching) = ari.matching.as_ref() {
            scorers.insert(
                crate::localized_manifest::CANONICAL_LOCALE.to_string(),
                PatternScorer::compile(
                    matching,
                    &ari.examples,
                    crate::localized_manifest::CANONICAL_LOCALE,
                )?,
            );
        }
        Self::from_parts(ari, description, wasm, bytes, options, localized_strings, scorers)
    }

    /// The actual constructor body. Takes pre-compiled per-locale
    /// scorers and pre-parsed localized strings. Called by [`build`]
    /// (production path) and the `from_module_bytes*` test seams.
    fn from_parts(
        ari: &AriExtension,
        description: &str,
        wasm: &WasmBehaviour,
        bytes: &[u8],
        options: &crate::LoadOptions,
        localized_strings: Arc<crate::localized_strings::LocalizedStrings>,
        scorers: std::collections::BTreeMap<String, PatternScorer>,
    ) -> Result<Self, WasmError> {
        let log_sink = options.log_sink.clone();
        let host_caps = &options.host_capabilities;
        let http_config = &options.http_config;
        let storage_config = &options.storage_config;
        let tasks_provider = options.tasks_provider.clone();
        let calendar_provider = options.calendar_provider.clone();
        let location_provider = options.location_provider.clone();
        let media_services_provider = options.media_services_provider.clone();
        let contacts_provider = options.contacts_provider.clone();
        let live_conversations_provider = options.live_conversations_provider.clone();
        let authorize_provider = options.authorize_provider.clone();
        let local_clock = options.local_clock.clone();
        let config_store = options.config_store.clone();
        let setting_writer = options.setting_writer.clone();
        let locale_provider = options.locale_provider.clone();

        let engine =
            Engine::new(&engine_config()?).map_err(|e| WasmError::Compile(e.to_string()))?;

        let module = compile_module_cached(&engine, bytes, options.compile_cache_dir.as_deref())?;

        let memory_limit_bytes = wasm.memory_limit_mb.max(1) as usize * 1024 * 1024;
        let matching = ari.matching.as_ref().ok_or(WasmError::NotWasm)?;
        // `scorers` is supplied by the caller — already compiled per
        // locale. Sanity-check that the canonical entry is present;
        // every entry point guarantees this, but a future refactor
        // could drift the contract.
        if !scorers.contains_key(crate::localized_manifest::CANONICAL_LOCALE) {
            return Err(WasmError::Compile(
                "internal: WasmSkill::from_parts called without canonical-locale scorer".into(),
            ));
        }

        // Capability check at install time. The grant set is the intersection
        // of (declared) ∩ (host-provided). Anything declared but not provided
        // is a hard install failure — we never let a skill load knowing it'll
        // hit a missing host import on first call.
        let missing = host_caps.missing_for(&ari.capabilities);
        if !missing.is_empty() {
            return Err(WasmError::MissingCapabilities { missing });
        }
        let granted: HashSet<Capability> = ari.capabilities.iter().copied().collect();

        // Compute the manifest-declared secret setting keys once. Threaded
        // into each store so `setting_set` can pass `is_secret` to the writer.
        let secret_setting_keys = Arc::new(secret_keys_of(&ari.settings));

        // Manifest fallback-tier opt-in (Task 2 populated `ari.fallback`).
        // Carried on the skill so `fallback_tier()` can return it.
        let fallback_tier = ari.fallback.clone();

        // Sneak guard: scan the module's `ari::*` imports against the
        // declared capability list. A module that imports a capability-bound
        // host function without declaring the corresponding capability is
        // rejected before we ever instantiate.
        validate_module_imports(&module, &granted)?;

        // Build the http client only if the skill has the http capability.
        // The linker only wires up `ari::http_fetch` when this is `Some`, so
        // a skill that didn't declare http (and therefore can't be granted
        // it) will fail at link time if it tries to import http_fetch — but
        // the import scan above catches that case earlier with a friendlier
        // error.
        let http_client = if granted.contains(&Capability::Http) {
            Some(Arc::new(HttpClientCtx {
                client: build_reqwest_client(http_config)?,
                config: http_config.clone(),
            }))
        } else {
            None
        };

        let storage = if granted.contains(&Capability::StorageKv) {
            // Make sure the storage root exists. Skills should never see a
            // missing-directory error from a get/set call.
            std::fs::create_dir_all(&storage_config.root).map_err(|e| {
                WasmError::Compile(format!(
                    "could not create storage root {:?}: {e}",
                    storage_config.root
                ))
            })?;
            Some(Arc::new(StorageCtx {
                file: storage_config.file_for(&ari.id),
                config: storage_config.clone(),
                lock: Mutex::new(()),
            }))
        } else {
            None
        };

        let skill = WasmSkill {
            id: ari.id.clone(),
            description: description.to_string(),
            parameters_schema: derive_parameters_schema(&ari.examples),
            specificity: ari.specificity.as_core(),
            custom_score: matching.custom_score,
            scorers,
            engine,
            module,
            memory_limit_bytes,
            log_sink,
            granted_capabilities: Arc::new(granted),
            secret_setting_keys,
            http_client,
            storage,
            tasks_provider,
            calendar_provider,
            location_provider,
            media_services_provider,
            contacts_provider,
            live_conversations_provider,
            authorize_provider,
            local_clock,
            config_store,
            setting_writer,
            locale_provider,
            localized_strings,
            fallback_tier,
        };
        skill.validate_exports()?;
        Ok(skill)
    }

    /// Throwaway instantiation just to verify the module exposes the expected
    /// exports with the expected signatures, before we ever call it for real.
    /// This catches authoring mistakes at load time, not on first utterance.
    fn validate_exports(&self) -> Result<(), WasmError> {
        let mut store = self.fresh_store();
        let linker = self.fresh_linker()?;
        let instance = linker
            .instantiate(&mut store, &self.module)
            .map_err(|e| WasmError::Compile(e.to_string()))?;

        if instance.get_memory(&mut store, "memory").is_none() {
            return Err(WasmError::MissingExport("memory"));
        }
        instance
            .get_typed_func::<i32, i32>(&mut store, "ari_alloc")
            .map_err(|_| WasmError::BadExportSignature("ari_alloc"))?;
        instance
            .get_typed_func::<(i32, i32), f32>(&mut store, "score")
            .map_err(|_| WasmError::BadExportSignature("score"))?;
        instance
            .get_typed_func::<(i32, i32), i64>(&mut store, "execute")
            .map_err(|_| WasmError::BadExportSignature("execute"))?;
        // `settings_query` is optional. If a skill ships it, it must carry the
        // same `(i32, i32) -> i64` signature as `execute`; skills without it
        // load and validate fine.
        if instance.get_func(&mut store, "settings_query").is_some() {
            instance
                .get_typed_func::<(i32, i32), i64>(&mut store, "settings_query")
                .map_err(|_| WasmError::BadExportSignature("settings_query"))?;
        }
        Ok(())
    }

    fn fresh_store(&self) -> Store<StoreData> {
        let limits = StoreLimitsBuilder::new()
            .memory_size(self.memory_limit_bytes)
            .build();
        let mut store = Store::new(
            &self.engine,
            StoreData {
                skill_id: self.id.clone(),
                log_sink: self.log_sink.clone(),
                limits,
                granted_capabilities: self.granted_capabilities.clone(),
                secret_setting_keys: self.secret_setting_keys.clone(),
                http_client: self.http_client.clone(),
                storage: self.storage.clone(),
                tasks_provider: if self.granted_capabilities.contains(&Capability::Tasks) {
                    Some(self.tasks_provider.clone())
                } else {
                    None
                },
                calendar_provider: if self.granted_capabilities.contains(&Capability::Calendar) {
                    Some(self.calendar_provider.clone())
                } else {
                    None
                },
                location_provider: if self.granted_capabilities.contains(&Capability::Location) {
                    Some(self.location_provider.clone())
                } else {
                    None
                },
                contacts_provider: if self.granted_capabilities.contains(&Capability::Contacts) {
                    Some(self.contacts_provider.clone())
                } else {
                    None
                },
                live_conversations_provider: if self
                    .granted_capabilities
                    .contains(&Capability::Reply)
                {
                    Some(self.live_conversations_provider.clone())
                } else {
                    None
                },
                media_services_provider: if self.granted_capabilities.contains(&Capability::MediaServices) {
                    Some(self.media_services_provider.clone())
                } else {
                    None
                },
                authorize_provider: if self.granted_capabilities.contains(&Capability::Authorize) {
                    Some(self.authorize_provider.clone())
                } else {
                    None
                },
                local_clock: self.local_clock.clone(),
                config_store: self.config_store.clone(),
                setting_writer: self.setting_writer.clone(),
                locale_provider: self.locale_provider.clone(),
                localized_strings: self.localized_strings.clone(),
                args_json: None,
                raw_input: None,
            },
        );
        store.limiter(|data| &mut data.limits);
        // Ignore the error path: with `consume_fuel(true)` set in the
        // engine config, set_fuel always succeeds.
        let _ = store.set_fuel(DEFAULT_FUEL_PER_CALL);
        store
    }

    fn fresh_linker(&self) -> Result<Linker<StoreData>, WasmError> {
        let mut linker = Linker::new(&self.engine);
        linker
            .func_wrap(
                "ari",
                "log",
                |mut caller: Caller<'_, StoreData>, level: i32, ptr: i32, len: i32| {
                    let memory = match caller.get_export("memory") {
                        Some(wasmtime::Extern::Memory(m)) => m,
                        _ => return,
                    };
                    let msg = read_utf8(&memory, &caller, ptr, len).unwrap_or_default();
                    let data = caller.data();
                    data.log_sink
                        .log(&data.skill_id, LogLevel::from_i32(level), &msg);
                },
            )
            .map_err(|e| WasmError::Compile(e.to_string()))?;
        linker
            .func_wrap(
                "ari",
                "get_capability",
                |mut caller: Caller<'_, StoreData>, name_ptr: i32, name_len: i32| -> i32 {
                    let memory = match caller.get_export("memory") {
                        Some(wasmtime::Extern::Memory(m)) => m,
                        _ => return 0,
                    };
                    let Some(name) = read_utf8(&memory, &caller, name_ptr, name_len) else {
                        return 0;
                    };
                    let Some(cap) = crate::host_capabilities::parse_capability(&name) else {
                        return 0;
                    };
                    if caller.data().granted_capabilities.contains(&cap) {
                        1
                    } else {
                        0
                    }
                },
            )
            .map_err(|e| WasmError::Compile(e.to_string()))?;
        linker
            .func_wrap("ari", "now_ms", |_caller: Caller<'_, StoreData>| -> i64 {
                now_ms_impl()
            })
            .map_err(|e| WasmError::Compile(e.to_string()))?;
        linker
            .func_wrap("ari", "rand_u64", |_caller: Caller<'_, StoreData>| -> i64 {
                rand_u64_impl()
            })
            .map_err(|e| WasmError::Compile(e.to_string()))?;

        // Wire up http_fetch only if the skill is allowed to use it. The
        // sneak guard already rejected at install time any module that
        // imported ari::http_fetch without declaring [http], so a skill
        // reaching this point with `http_client = None` cannot possibly
        // import http_fetch.
        if self.http_client.is_some() {
            linker
                .func_wrap(
                    "ari",
                    "http_fetch",
                    |mut caller: Caller<'_, StoreData>,
                     url_ptr: i32,
                     url_len: i32|
                     -> i64 {
                        http_fetch_impl(&mut caller, url_ptr, url_len)
                    },
                )
                .map_err(|e| WasmError::Compile(e.to_string()))?;
            linker
                .func_wrap(
                    "ari",
                    "http_request",
                    |mut caller: Caller<'_, StoreData>,
                     req_ptr: i32,
                     req_len: i32|
                     -> i64 {
                        http_request_impl(&mut caller, req_ptr, req_len)
                    },
                )
                .map_err(|e| WasmError::Compile(e.to_string()))?;
        }

        // Wire up storage_get/storage_set only if the skill is allowed.
        // Same sneak-guard logic as http_fetch.
        if self.storage.is_some() {
            linker
                .func_wrap(
                    "ari",
                    "storage_get",
                    |mut caller: Caller<'_, StoreData>,
                     key_ptr: i32,
                     key_len: i32|
                     -> i64 { storage_get_impl(&mut caller, key_ptr, key_len) },
                )
                .map_err(|e| WasmError::Compile(e.to_string()))?;
            linker
                .func_wrap(
                    "ari",
                    "storage_set",
                    |mut caller: Caller<'_, StoreData>,
                     key_ptr: i32,
                     key_len: i32,
                     val_ptr: i32,
                     val_len: i32|
                     -> i32 {
                        storage_set_impl(&mut caller, key_ptr, key_len, val_ptr, val_len)
                    },
                )
                .map_err(|e| WasmError::Compile(e.to_string()))?;
        }

        // Tasks host imports — gated on the Tasks capability. The
        // provider itself is always present at the WasmSkill level
        // (Null when the host didn't supply one); capability gating
        // here prevents skills that never declared the cap from
        // importing the symbols at all.
        if self.granted_capabilities.contains(&Capability::Tasks) {
            linker
                .func_wrap(
                    "ari",
                    "tasks_provider_installed",
                    |caller: Caller<'_, StoreData>| -> i32 {
                        let p = match caller.data().tasks_provider.as_ref() {
                            Some(p) => p.clone(),
                            None => return 0,
                        };
                        if p.is_provider_installed() { 1 } else { 0 }
                    },
                )
                .map_err(|e| WasmError::Compile(e.to_string()))?;
            linker
                .func_wrap(
                    "ari",
                    "tasks_list_lists",
                    |mut caller: Caller<'_, StoreData>| -> i64 {
                        tasks_list_lists_impl(&mut caller)
                    },
                )
                .map_err(|e| WasmError::Compile(e.to_string()))?;
            linker
                .func_wrap(
                    "ari",
                    "tasks_insert",
                    |mut caller: Caller<'_, StoreData>, ptr: i32, len: i32| -> i64 {
                        tasks_insert_impl(&mut caller, ptr, len)
                    },
                )
                .map_err(|e| WasmError::Compile(e.to_string()))?;
            linker
                .func_wrap(
                    "ari",
                    "tasks_delete",
                    |caller: Caller<'_, StoreData>, id: i64| -> i32 {
                        let p = match caller.data().tasks_provider.as_ref() {
                            Some(p) => p.clone(),
                            None => return 0,
                        };
                        if p.delete(id as u64) { 1 } else { 0 }
                    },
                )
                .map_err(|e| WasmError::Compile(e.to_string()))?;
            linker
                .func_wrap(
                    "ari",
                    "tasks_query_in_range",
                    |mut caller: Caller<'_, StoreData>,
                     start_ms: i64,
                     end_ms: i64,
                     limit: i32|
                     -> i64 {
                        tasks_query_in_range_impl(&mut caller, start_ms, end_ms, limit)
                    },
                )
                .map_err(|e| WasmError::Compile(e.to_string()))?;
        }

        // Calendar host imports — gated on the Calendar capability.
        if self.granted_capabilities.contains(&Capability::Calendar) {
            linker
                .func_wrap(
                    "ari",
                    "calendar_has_write_permission",
                    |caller: Caller<'_, StoreData>| -> i32 {
                        let p = match caller.data().calendar_provider.as_ref() {
                            Some(p) => p.clone(),
                            None => return 0,
                        };
                        if p.has_write_permission() { 1 } else { 0 }
                    },
                )
                .map_err(|e| WasmError::Compile(e.to_string()))?;
            linker
                .func_wrap(
                    "ari",
                    "calendar_list_calendars",
                    |mut caller: Caller<'_, StoreData>| -> i64 {
                        calendar_list_calendars_impl(&mut caller)
                    },
                )
                .map_err(|e| WasmError::Compile(e.to_string()))?;
            linker
                .func_wrap(
                    "ari",
                    "calendar_insert",
                    |mut caller: Caller<'_, StoreData>, ptr: i32, len: i32| -> i64 {
                        calendar_insert_impl(&mut caller, ptr, len)
                    },
                )
                .map_err(|e| WasmError::Compile(e.to_string()))?;
            linker
                .func_wrap(
                    "ari",
                    "calendar_delete",
                    |caller: Caller<'_, StoreData>, id: i64| -> i32 {
                        let p = match caller.data().calendar_provider.as_ref() {
                            Some(p) => p.clone(),
                            None => return 0,
                        };
                        if p.delete(id as u64) { 1 } else { 0 }
                    },
                )
                .map_err(|e| WasmError::Compile(e.to_string()))?;
            linker
                .func_wrap(
                    "ari",
                    "calendar_query_in_range",
                    |mut caller: Caller<'_, StoreData>,
                     start_ms: i64,
                     end_ms: i64,
                     limit: i32|
                     -> i64 {
                        calendar_query_in_range_impl(&mut caller, start_ms, end_ms, limit)
                    },
                )
                .map_err(|e| WasmError::Compile(e.to_string()))?;
        }

        // Location host import — gated on the Location capability.
        if self.granted_capabilities.contains(&Capability::Location) {
            linker
                .func_wrap(
                    "ari",
                    "location_current",
                    |mut caller: Caller<'_, StoreData>, max_age_ms: i64, timeout_ms: i64| -> i64 {
                        location_current_impl(&mut caller, max_age_ms, timeout_ms)
                    },
                )
                .map_err(|e| WasmError::Compile(e.to_string()))?;
        }

        // Media services host import — gated on the MediaServices capability.
        if self.granted_capabilities.contains(&Capability::MediaServices) {
            linker
                .func_wrap(
                    "ari",
                    "media_services",
                    |mut caller: Caller<'_, StoreData>| -> i64 { media_services_impl(&mut caller) },
                )
                .map_err(|e| WasmError::Compile(e.to_string()))?;
            linker
                .func_wrap(
                    "ari",
                    "media_service_details",
                    |mut caller: Caller<'_, StoreData>| -> i64 { media_service_details_impl(&mut caller) },
                )
                .map_err(|e| WasmError::Compile(e.to_string()))?;
        }

        // Live conversations — gated on the Reply capability. Names only;
        // notifications never leave the frontend.
        if self.granted_capabilities.contains(&Capability::Reply) {
            linker
                .func_wrap(
                    "ari",
                    "live_conversations",
                    |mut caller: Caller<'_, StoreData>| -> i64 {
                        live_conversations_impl(&mut caller)
                    },
                )
                .map_err(|e| WasmError::Compile(e.to_string()))?;
        }

        // Contacts host imports — gated on the Contacts capability.
        if self.granted_capabilities.contains(&Capability::Contacts) {
            linker
                .func_wrap(
                    "ari",
                    "contacts_permission_granted",
                    |mut caller: Caller<'_, StoreData>| -> i32 {
                        contacts_permission_granted_impl(&mut caller)
                    },
                )
                .map_err(|e| WasmError::Compile(e.to_string()))?;

            linker
                .func_wrap(
                    "ari",
                    "contacts_lookup",
                    |mut caller: Caller<'_, StoreData>, ptr: i32, len: i32| -> i64 {
                        contacts_lookup_impl(&mut caller, ptr, len)
                    },
                )
                .map_err(|e| WasmError::Compile(e.to_string()))?;
        }

        // Authorize — gated on `Capability::Authorize`. A dumb browser
        // round-trip the host implements; carries no OAuth knowledge.
        if self.granted_capabilities.contains(&Capability::Authorize) {
            linker
                .func_wrap(
                    "ari",
                    "authorize",
                    |mut caller: Caller<'_, StoreData>,
                     req_ptr: i32,
                     req_len: i32|
                     -> i64 {
                        authorize_impl(&mut caller, req_ptr, req_len)
                    },
                )
                .map_err(|e| WasmError::Compile(e.to_string()))?;
        }

        // OAuth redirect URI — ungated. Returns the host's canonical
        // redirect (the verified App Link on Android). Empty when no
        // authorize provider is wired (CLI/tests, or a skill without the
        // `authorize` capability). Skills use it instead of hardcoding a URL.
        linker
            .func_wrap(
                "ari",
                "oauth_redirect_uri",
                |mut caller: Caller<'_, StoreData>| -> i64 {
                    oauth_redirect_uri_impl(&mut caller)
                },
            )
            .map_err(|e| WasmError::Compile(e.to_string()))?;

        // Local clock — ungated; every skill can read the wall clock.
        linker
            .func_wrap(
                "ari",
                "local_now_components",
                |mut caller: Caller<'_, StoreData>| -> i64 {
                    local_now_components_impl(&mut caller)
                },
            )
            .map_err(|e| WasmError::Compile(e.to_string()))?;
        linker
            .func_wrap(
                "ari",
                "local_timezone_id",
                |mut caller: Caller<'_, StoreData>| -> i64 {
                    local_timezone_id_impl(&mut caller)
                },
            )
            .map_err(|e| WasmError::Compile(e.to_string()))?;

        // Skill settings — ungated; every skill can read its own
        // user-configurable settings (declared in SKILL.md under
        // `metadata.ari.settings`, written by the frontend's
        // settings UI). The store is scoped to the skill's id so a
        // skill can't peek at another skill's values.
        linker
            .func_wrap(
                "ari",
                "setting_get",
                |mut caller: Caller<'_, StoreData>, key_ptr: i32, key_len: i32| -> i64 {
                    setting_get_impl(&mut caller, key_ptr, key_len)
                },
            )
            .map_err(|e| WasmError::Compile(e.to_string()))?;

        // Skill settings write — ungated; every skill may persist its own
        // settings namespace (symmetry with `setting_get`). Returns an i32
        // status (0 = success, non-zero = failure).
        linker
            .func_wrap(
                "ari",
                "setting_set",
                |mut caller: Caller<'_, StoreData>,
                 key_ptr: i32,
                 key_len: i32,
                 val_ptr: i32,
                 val_len: i32|
                 -> i32 {
                    setting_set_impl(&mut caller, key_ptr, key_len, val_ptr, val_len)
                },
            )
            .map_err(|e| WasmError::Compile(e.to_string()))?;

        // Typed args — ungated; every skill can read whatever JSON the
        // engine extracted for this call. Returns 0 (the
        // empty-pack sentinel) when the skill was invoked via the
        // keyword scorer or with no extracted args, so the SDK helper
        // surfaces it as `None` to the skill.
        linker
            .func_wrap(
                "ari",
                "args",
                |mut caller: Caller<'_, StoreData>| -> i64 {
                    args_impl(&mut caller)
                },
            )
            .map_err(|e| WasmError::Compile(e.to_string()))?;

        linker
            .func_wrap(
                "ari",
                "raw_input",
                |mut caller: Caller<'_, StoreData>| -> i64 {
                    raw_input_impl(&mut caller)
                },
            )
            .map_err(|e| WasmError::Compile(e.to_string()))?;

        // Locale + i18n — ungated; every skill can read the active
        // locale and look up translations from its own
        // `strings/{locale}.json` tables. `get_locale` returns the
        // ISO 639-1 code (`en`, `it`, …); `t` looks up a key with
        // English fallback and substitutes `{placeholder}` slots from
        // a JSON args object.
        linker
            .func_wrap(
                "ari",
                "get_locale",
                |mut caller: Caller<'_, StoreData>| -> i64 {
                    get_locale_impl(&mut caller)
                },
            )
            .map_err(|e| WasmError::Compile(e.to_string()))?;
        linker
            .func_wrap(
                "ari",
                "t",
                |mut caller: Caller<'_, StoreData>,
                 key_ptr: i32, key_len: i32,
                 args_ptr: i32, args_len: i32| -> i64 {
                    t_impl(&mut caller, key_ptr, key_len, args_ptr, args_len)
                },
            )
            .map_err(|e| WasmError::Compile(e.to_string()))?;

        // Locale-aware formatters — ungated. Skills emit raw values
        // (epoch ms, f64 numbers, currency code + amount) and the
        // host renders to the active locale. Empty `locale` argument
        // means "use the active locale"; explicit code overrides.
        linker
            .func_wrap(
                "ari",
                "format_date",
                |mut caller: Caller<'_, StoreData>,
                 ts_ms: i64,
                 locale_ptr: i32, locale_len: i32,
                 style_ptr: i32, style_len: i32| -> i64 {
                    format_date_impl(&mut caller, ts_ms, locale_ptr, locale_len, style_ptr, style_len)
                },
            )
            .map_err(|e| WasmError::Compile(e.to_string()))?;
        linker
            .func_wrap(
                "ari",
                "format_number",
                |mut caller: Caller<'_, StoreData>,
                 value: f64,
                 locale_ptr: i32, locale_len: i32,
                 style_ptr: i32, style_len: i32| -> i64 {
                    format_number_impl(&mut caller, value, locale_ptr, locale_len, style_ptr, style_len)
                },
            )
            .map_err(|e| WasmError::Compile(e.to_string()))?;
        linker
            .func_wrap(
                "ari",
                "format_currency",
                |mut caller: Caller<'_, StoreData>,
                 amount: f64,
                 currency_ptr: i32, currency_len: i32,
                 locale_ptr: i32, locale_len: i32| -> i64 {
                    format_currency_impl(&mut caller, amount, currency_ptr, currency_len, locale_ptr, locale_len)
                },
            )
            .map_err(|e| WasmError::Compile(e.to_string()))?;

        Ok(linker)
    }

    /// The capabilities this skill is allowed to use (intersection of
    /// declared and host-granted). Test/debug helper.
    pub fn granted_capabilities(&self) -> Vec<Capability> {
        let mut v: Vec<Capability> = self.granted_capabilities.iter().copied().collect();
        v.sort_by_key(|c| capability_name(*c));
        v
    }

    /// Run a closure with a freshly instantiated module. Centralises the
    /// per-call setup so `score` and `execute` don't drift apart.
    fn with_instance<R>(
        &self,
        f: impl FnOnce(&mut Store<StoreData>, wasmtime::Instance) -> R,
        on_error: R,
    ) -> R {
        let mut store = self.fresh_store();
        let linker = match self.fresh_linker() {
            Ok(l) => l,
            Err(_) => return on_error,
        };
        let instance = match linker.instantiate(&mut store, &self.module) {
            Ok(i) => i,
            Err(_) => return on_error,
        };
        f(&mut store, instance)
    }

    fn write_input(
        store: &mut Store<StoreData>,
        instance: wasmtime::Instance,
        input: &str,
    ) -> Option<(Memory, i32, i32)> {
        let memory = instance.get_memory(&mut *store, "memory")?;
        let alloc = instance
            .get_typed_func::<i32, i32>(&mut *store, "ari_alloc")
            .ok()?;
        let len = input.len() as i32;
        let ptr = alloc.call(&mut *store, len).ok()?;
        if ptr <= 0 {
            return None;
        }
        let mem_data = memory.data_mut(&mut *store);
        let start = ptr as usize;
        let end = start.checked_add(input.len())?;
        if end > mem_data.len() {
            return None;
        }
        mem_data[start..end].copy_from_slice(input.as_bytes());
        Some((memory, ptr, len))
    }
}

fn read_utf8(memory: &Memory, store: &impl wasmtime::AsContext, ptr: i32, len: i32) -> Option<String> {
    if ptr < 0 || len < 0 {
        return None;
    }
    let data = memory.data(store);
    let start = ptr as usize;
    let end = start.checked_add(len as usize)?;
    if end > data.len() {
        return None;
    }
    std::str::from_utf8(&data[start..end])
        .ok()
        .map(|s| s.to_string())
}

/// Response tag bytes from `execute`'s packed return value.
const RESPONSE_TAG_TEXT: u8 = 0x00;
const RESPONSE_TAG_ACTION: u8 = 0x01;

/// Decode the packed `i64` that `execute` returns into `(tag, ptr, len)`.
/// See the ABI docs at the top of this module for the layout.
fn decode_execute_return(packed: i64) -> (u8, i32, i32) {
    let tag = ((packed as u64) >> 56) as u8;
    let ptr = (((packed as u64) >> 32) & 0x00FF_FFFF) as i32;
    let len = (packed as u64 & 0xFFFF_FFFF) as i32;
    (tag, ptr, len)
}

/// Decode the JSON a `settings_query` export returns into a
/// `SettingsQueryResult`. Malformed payloads degrade to `ok:false` with a
/// descriptive error rather than panicking — a misbehaving skill must never
/// take down the host.
fn decode_settings_result(payload: &str) -> ari_core::SettingsQueryResult {
    #[derive(serde::Deserialize)]
    struct RawOpt {
        #[serde(default)]
        value: String,
        #[serde(default)]
        label: String,
    }
    #[derive(serde::Deserialize, Default)]
    struct Raw {
        #[serde(default)]
        ok: bool,
        #[serde(default)]
        error: Option<String>,
        #[serde(default)]
        message: Option<String>,
        #[serde(default)]
        options: Vec<RawOpt>,
        #[serde(default)]
        refresh: bool,
    }
    match serde_json::from_str::<Raw>(payload) {
        Ok(r) => ari_core::SettingsQueryResult {
            ok: r.ok,
            error: r.error,
            message: r.message,
            options: r
                .options
                .into_iter()
                .map(|o| ari_core::SettingsOption {
                    value: o.value,
                    label: o.label,
                })
                .collect(),
            refresh: r.refresh,
        },
        Err(e) => ari_core::SettingsQueryResult {
            ok: false,
            error: Some(format!("malformed settings_query result: {e}")),
            options: Vec::new(),
            message: None,
            refresh: false,
        },
    }
}

fn now_ms_impl() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn rand_u64_impl() -> i64 {
    let mut buf = [0u8; 8];
    if getrandom::getrandom(&mut buf).is_err() {
        // Extremely unlikely on any real host; fall back to wall-clock so we
        // don't hand out a constant. Still-bad entropy is still entropy.
        let t = now_ms_impl() as u64;
        buf.copy_from_slice(&t.to_le_bytes());
    }
    i64::from_le_bytes(buf)
}

/// Scan the WASM module's `ari::*` imports and verify each one is satisfied
/// by the skill's declared capability set. Anything imported but not declared
/// is rejected; anything imported that we don't know about is also rejected.
fn validate_module_imports(
    module: &Module,
    granted: &HashSet<Capability>,
) -> Result<(), WasmError> {
    for import in module.imports() {
        if import.module() != "ari" {
            // Other namespaces are forbidden — if a module imports anything
            // outside `ari::`, instantiation will fail at link time anyway,
            // but a clearer error here would be nice. For now we just let
            // wasmtime emit its own diagnostic.
            continue;
        }
        let name = import.name();
        let entry = HOST_IMPORT_CAPABILITY_TABLE
            .iter()
            .find(|(n, _)| *n == name);
        match entry {
            None => return Err(WasmError::UnknownHostImport(name.to_string())),
            Some((_, None)) => {
                // Unconditional import (log, get_capability) — always allowed.
            }
            Some((_, Some(required))) => {
                if !granted.contains(required) {
                    // Find the table entry's static name str so the error
                    // can carry it as a `&'static str`.
                    let static_name = HOST_IMPORT_CAPABILITY_TABLE
                        .iter()
                        .find(|(n, _)| *n == name)
                        .map(|(n, _)| *n)
                        .unwrap();
                    return Err(WasmError::UndeclaredCapability {
                        import: static_name,
                        required: *required,
                    });
                }
            }
        }
    }
    Ok(())
}

/// Cache-file name for a module's bytes: the lowercase hex SHA-256 of the
/// raw `.wasm`, with a `.cwasm` extension. Content-addressed, so a changed
/// skill (new bytes) lands at a new key and the stale entry is simply left
/// behind — wasmtime never reads it again. A handful of orphans for the
/// handful of installed skills isn't worth a GC pass.
fn wasm_cache_key(bytes: &[u8]) -> String {
    format!("{}.cwasm", crate::bundle::sha256_hex(bytes))
}

/// The wasmtime config every engine in this crate is built from.
///
/// On Android, cranelift is pointed at Pulley — wasmtime's portable bytecode
/// target — instead of the host ISA. The compile step is the same; what
/// changes is that the artifact is bytecode the runtime interprets rather than
/// native code, so nothing a user downloads is ever mapped executable. That is
/// the difference between "downloaded skills run in an interpreter" and
/// "downloaded skills are JIT-compiled to native", and only the first sits
/// inside Play's interpreted-code carve-out in the Device & Network Abuse
/// policy. Desktop keeps the native backend: the policy doesn't apply there
/// and the skills run faster for it.
///
/// The target is chosen by pointer width rather than hardcoded, because
/// wasmtime refuses a pulley target whose width doesn't match the host and
/// would take the whole skill loader down with it.
fn engine_config() -> Result<wasmtime::Config, WasmError> {
    let mut config = wasmtime::Config::new();
    config.consume_fuel(true);
    if cfg!(target_os = "android") {
        let target = if cfg!(target_pointer_width = "64") {
            "pulley64"
        } else {
            "pulley32"
        };
        config
            .target(target)
            .map_err(|e| WasmError::Compile(format!("wasmtime rejected target {target}: {e}")))?;
    }
    Ok(config)
}

/// Run the actual cranelift compile on a dedicated 8 MB-stack thread.
///
/// **Why the thread:** `wasmtime::Module::new` runs cranelift synchronously
/// on the calling thread, and cranelift allocates significant stack frames
/// for its IR transforms. Desktop threads have ~8 MB and handle it fine, but
/// Android coroutine workers (`Dispatchers.IO` etc.) can have as little as a
/// few hundred KB and blow the stack with SIGSEGV / "stack pointer is not in
/// a rw map". We hit this installing a WASM skill through the Android UI and
/// it killed the app instantly. Rather than asking every caller to mind its
/// stack, we always compile on a fresh thread sized to match desktop.
///
/// Targeting Pulley does not get us out of this: cranelift still runs, it just
/// emits bytecode at the end instead of machine code. The stack cost is the IR
/// pipeline, not the backend.
fn compile_on_big_stack(engine: &Engine, bytes: &[u8]) -> Result<Module, WasmError> {
    let engine_clone = engine.clone();
    let bytes_vec = bytes.to_vec();
    let handle = std::thread::Builder::new()
        .name("ari-wasm-compile".to_string())
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            Module::new(&engine_clone, &bytes_vec).map_err(|e| WasmError::Compile(e.to_string()))
        })
        .map_err(|e| WasmError::Compile(format!("could not spawn wasm compile thread: {e}")))?;
    handle
        .join()
        .map_err(|_| WasmError::Compile("wasm compile thread panicked".to_string()))?
}

/// Obtain a compiled [`Module`] for `bytes`, using a persistent cwasm cache
/// when `cache_dir` is set.
///
/// The compile path (cranelift) is the multi-second cost behind the Android
/// startup ANR — and it ran on every process start because nothing persisted
/// the result. With a cache dir, the first launch compiles and serialises the
/// module; every later launch `mmap`-deserialises it in ~milliseconds.
///
/// Serialised modules are version- and config-stamped by wasmtime, and
/// [`Module::deserialize_file`] *validates* that stamp — a wasmtime upgrade or
/// a corrupt file yields `Err`, not UB, so we treat any deserialise failure as
/// a cache miss and recompile (overwriting the stale entry). The cache lives
/// in app-private storage, so the file is as trustworthy as the rest of the
/// skill payload we already loaded.
///
/// Caching is strictly best-effort: a missing/unwritable cache dir, a
/// serialise error, or a write error all fall back to a plain compile. We
/// never fail a skill load just because we couldn't cache it.
fn compile_module_cached(
    engine: &Engine,
    bytes: &[u8],
    cache_dir: Option<&Path>,
) -> Result<Module, WasmError> {
    let Some(dir) = cache_dir else {
        return compile_on_big_stack(engine, bytes);
    };

    let cache_path = dir.join(wasm_cache_key(bytes));
    if cache_path.is_file() {
        // SAFETY: the file was produced by this app's `Module::serialize`.
        // `deserialize_file` checks the embedded version/config fingerprint
        // and returns `Err` (not UB) on any mismatch, which we handle as a
        // miss below.
        match unsafe { Module::deserialize_file(engine, &cache_path) } {
            Ok(module) => return Ok(module),
            Err(_) => {
                // Stale (wasmtime upgraded) or corrupt — fall through and
                // recompile, overwriting the bad entry.
            }
        }
    }

    let module = compile_on_big_stack(engine, bytes)?;
    if let Ok(serialized) = module.serialize() {
        write_cache_atomically(dir, &cache_path, &serialized);
    }
    Ok(module)
}

/// Best-effort atomic cache write: write to a sibling temp file, then rename
/// over the final path so a crash mid-write can never leave a truncated
/// cwasm that a later launch would try to `mmap`. All failures are swallowed
/// — the caller already holds a usable in-memory module.
fn write_cache_atomically(dir: &Path, final_path: &Path, bytes: &[u8]) {
    if std::fs::create_dir_all(dir).is_err() {
        return;
    }
    let tmp_path = final_path.with_extension("cwasm.tmp");
    if std::fs::write(&tmp_path, bytes).is_err() {
        return;
    }
    if std::fs::rename(&tmp_path, final_path).is_err() {
        let _ = std::fs::remove_file(&tmp_path);
    }
}

/// Outcome of evaluating one redirect hop against the host policy.
#[derive(Debug, PartialEq, Eq)]
enum RedirectDecision {
    Follow,
    Stop,
    TooMany,
}

/// Decide whether to follow a redirect to `next` after `hops` already taken.
/// `reqwest` follows redirects internally during `.send()`, so the per-request
/// `allows_url` check (initial URL only) can be bypassed by a 302 to an
/// internal host. This is consulted on every hop to close that SSRF gap.
fn redirect_decision(config: &HttpConfig, next: &url::Url, hops: usize) -> RedirectDecision {
    if hops > config.max_redirects as usize {
        RedirectDecision::TooMany
    } else if config.allows_url(next) {
        RedirectDecision::Follow
    } else {
        RedirectDecision::Stop
    }
}

fn build_reqwest_client(config: &HttpConfig) -> Result<reqwest::blocking::Client, WasmError> {
    let policy_config = config.clone();
    let redirect_policy = reqwest::redirect::Policy::custom(move |attempt| {
        match redirect_decision(&policy_config, attempt.url(), attempt.previous().len()) {
            RedirectDecision::Follow => attempt.follow(),
            RedirectDecision::Stop => attempt.stop(),
            RedirectDecision::TooMany => attempt.error(format!(
                "too many redirects (>{})",
                policy_config.max_redirects
            )),
        }
    });
    reqwest::blocking::Client::builder()
        .timeout(config.timeout)
        .redirect(redirect_policy)
        .user_agent(&config.user_agent)
        .use_preconfigured_tls(crate::tls::webpki_roots_config())
        .build()
        .map_err(|e| WasmError::Compile(format!("could not build http client: {e}")))
}

/// Implementation of `ari::http_fetch`. Reads the URL from wasm memory,
/// validates the scheme, performs a blocking GET, encodes the result as a
/// JSON string, allocates space in the skill's linear memory via its own
/// `ari_alloc` export, copies the JSON in, and returns the packed pointer.
///
/// On any failure (network, timeout, scheme, body too large, host out of
/// memory), returns a JSON document with `status: 0` and a non-null `error`
/// field. The skill always gets *some* response — never traps.
fn http_fetch_impl(caller: &mut Caller<'_, StoreData>, url_ptr: i32, url_len: i32) -> i64 {
    // Step 1: read the URL.
    let memory = match caller.get_export("memory") {
        Some(wasmtime::Extern::Memory(m)) => m,
        _ => return 0,
    };
    let url = match read_utf8(&memory, &*caller, url_ptr, url_len) {
        Some(u) => u,
        None => {
            return write_response(
                caller,
                memory,
                &error_json("could not read url from wasm memory"),
            );
        }
    };

    // Step 2: pull the http context out of the store.
    let http = match caller.data().http_client.clone() {
        Some(h) => h,
        None => {
            // Should be impossible — we only wire up http_fetch when this is
            // Some — but defensive.
            return write_response(
                caller,
                memory,
                &error_json("http capability not available"),
            );
        }
    };

    // Step 3: scheme check.
    let parsed = match url::Url::parse(&url) {
        Ok(u) => u,
        Err(e) => {
            return write_response(
                caller,
                memory,
                &error_json(&format!("invalid url: {e}")),
            );
        }
    };
    if !http.config.allows_url(&parsed) {
        return write_response(
            caller,
            memory,
            &error_json(&format!("scheme/host not allowed: {}", parsed.as_str())),
        );
    }

    // Step 4: do the request. Blocking.
    let json = match http.client.get(parsed).send() {
        Ok(resp) => read_capped_response(resp, http.config.max_body_bytes),
        Err(e) => error_json(&format!("request failed: {e}")),
    };

    write_response(caller, memory, &json)
}

/// Read a reqwest blocking response body up to `max_body_bytes`, returning the
/// success JSON, or an error JSON if over the cap or the read fails. Shared by
/// `http_fetch_impl` and `http_request_impl`.
fn read_capped_response(resp: reqwest::blocking::Response, max_body_bytes: usize) -> String {
    use std::io::Read;
    let status = resp.status().as_u16();
    let mut reader = resp.take(max_body_bytes as u64 + 1);
    let mut buf: Vec<u8> = Vec::new();
    match reader.read_to_end(&mut buf) {
        Ok(_) if buf.len() > max_body_bytes => {
            error_json(&format!("response body exceeds {} byte limit", max_body_bytes))
        }
        Ok(_) => success_json(status, &String::from_utf8_lossy(&buf)),
        Err(e) => error_json(&format!("body read failed: {e}")),
    }
}

/// Implementation of `ari::http_request`. Reads a JSON request descriptor
/// (`{method,url,headers,body}`) from wasm memory, validates the URL against
/// the host policy, performs a blocking request, and returns the same
/// `{status,body}` / `{status:0,error}` JSON shape as `http_fetch`.
fn http_request_impl(caller: &mut Caller<'_, StoreData>, req_ptr: i32, req_len: i32) -> i64 {
    let memory = match caller.get_export("memory") {
        Some(wasmtime::Extern::Memory(m)) => m,
        _ => return 0,
    };
    let raw = match read_utf8(&memory, &*caller, req_ptr, req_len) {
        Some(s) => s,
        None => return write_response(caller, memory, &error_json("could not read request from wasm memory")),
    };
    let spec: HttpRequestSpec = match serde_json::from_str(&raw) {
        Ok(s) => s,
        Err(e) => return write_response(caller, memory, &error_json(&format!("bad request json: {e}"))),
    };
    let http = match caller.data().http_client.clone() {
        Some(h) => h,
        None => return write_response(caller, memory, &error_json("http capability not available")),
    };
    let parsed = match url::Url::parse(&spec.url) {
        Ok(u) => u,
        Err(e) => return write_response(caller, memory, &error_json(&format!("invalid url: {e}"))),
    };
    if !http.config.allows_url(&parsed) {
        return write_response(caller, memory, &error_json(&format!("scheme/host not allowed: {}", parsed.as_str())));
    }
    let method = match reqwest::Method::from_bytes(spec.method.to_ascii_uppercase().as_bytes()) {
        Ok(m) => m,
        Err(_) => return write_response(caller, memory, &error_json(&format!("bad method: {}", spec.method))),
    };
    let mut rb = http.client.request(method, parsed);
    for (k, v) in &spec.headers {
        rb = rb.header(k, v);
    }
    if let Some(body) = spec.body {
        rb = rb.body(body);
    }
    let json = match rb.send() {
        Ok(resp) => read_capped_response(resp, http.config.max_body_bytes),
        Err(e) => error_json(&format!("request failed: {e}")),
    };
    write_response(caller, memory, &json)
}

fn success_json(status: u16, body: &str) -> String {
    serde_json::json!({
        "status": status,
        "body": body,
    })
    .to_string()
}

fn error_json(message: &str) -> String {
    serde_json::json!({
        "status": 0,
        "body": serde_json::Value::Null,
        "error": message,
    })
    .to_string()
}

// --- storage_get / storage_set host imports --------------------------------

fn storage_get_impl(caller: &mut Caller<'_, StoreData>, key_ptr: i32, key_len: i32) -> i64 {
    let memory = match caller.get_export("memory") {
        Some(wasmtime::Extern::Memory(m)) => m,
        _ => return 0,
    };
    let key = match read_utf8(&memory, &*caller, key_ptr, key_len) {
        Some(k) => k,
        None => return 0,
    };

    let storage = match caller.data().storage.clone() {
        Some(s) => s,
        None => return 0, // unreachable: import only wired when storage is Some
    };

    let _guard = storage.lock.lock().unwrap_or_else(|e| e.into_inner());
    let map = match load_storage(&storage.file) {
        Ok(m) => m,
        Err(_) => return 0,
    };
    drop(_guard);

    match map.get(&key) {
        Some(value) => write_response(caller, memory, value),
        None => 0,
    }
}

fn storage_set_impl(
    caller: &mut Caller<'_, StoreData>,
    key_ptr: i32,
    key_len: i32,
    val_ptr: i32,
    val_len: i32,
) -> i32 {
    let memory = match caller.get_export("memory") {
        Some(wasmtime::Extern::Memory(m)) => m,
        _ => return 1,
    };
    let key = match read_utf8(&memory, &*caller, key_ptr, key_len) {
        Some(k) => k,
        None => return 2,
    };
    let value = match read_utf8(&memory, &*caller, val_ptr, val_len) {
        Some(v) => v,
        None => return 3,
    };

    let storage = match caller.data().storage.clone() {
        Some(s) => s,
        None => return 4,
    };

    if key.len() > storage.config.max_key_bytes {
        return 5;
    }
    if value.len() > storage.config.max_value_bytes {
        return 6;
    }

    let _guard = storage.lock.lock().unwrap_or_else(|e| e.into_inner());
    let mut map = load_storage(&storage.file).unwrap_or_default();
    map.insert(key, value);

    // Total-byte cap, computed after the insert.
    let total: usize = map.iter().map(|(k, v)| k.len() + v.len()).sum();
    if total > storage.config.max_total_bytes {
        return 7;
    }

    if save_storage_atomic(&storage.file, &map).is_err() {
        return 8;
    }
    0
}

fn load_storage(path: &Path) -> std::io::Result<BTreeMap<String, String>> {
    match std::fs::read(path) {
        Ok(bytes) => serde_json::from_slice::<BTreeMap<String, String>>(&bytes)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(BTreeMap::new()),
        Err(e) => Err(e),
    }
}

fn save_storage_atomic(
    path: &Path,
    map: &BTreeMap<String, String>,
) -> std::io::Result<()> {
    let bytes = serde_json::to_vec(map)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let parent = path.parent().ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "storage path has no parent")
    })?;
    std::fs::create_dir_all(parent)?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, &bytes)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Allocate space in the skill's linear memory via its own `ari_alloc`
/// export, copy `s` in, and return the packed `(ptr << 32) | len`. Returns
/// 0 if the allocation or copy fails (the skill will read 0 as a sentinel).
// ── Platform-capability host imports ──────────────────────────────
//
// Complex parameters and return values cross the WASM ABI as JSON
// strings — same trade-off as the existing http_fetch / storage_get
// marshalling (a little CPU cost in exchange for a schema the SDK
// and host can evolve independently without breaking the ABI).
//
// Sentinel convention: 0 for "failure / nothing to return" on i64
// return channels (matches the existing `unpack` helper in the Rust
// SDK, which reads a 0 as None).

fn tasks_list_lists_impl(caller: &mut Caller<'_, StoreData>) -> i64 {
    let memory = match caller.get_export("memory") {
        Some(wasmtime::Extern::Memory(m)) => m,
        _ => return 0,
    };
    let provider = match caller.data().tasks_provider.clone() {
        Some(p) => p,
        None => return 0,
    };
    let lists = provider.list_lists();
    let json = serde_json::json!(
        lists
            .iter()
            .map(|l| serde_json::json!({
                "id": l.id,
                "display_name": l.display_name,
                "account_name": l.account_name,
            }))
            .collect::<Vec<_>>()
    )
    .to_string();
    write_response(caller, memory, &json)
}

fn tasks_insert_impl(caller: &mut Caller<'_, StoreData>, ptr: i32, len: i32) -> i64 {
    let memory = match caller.get_export("memory") {
        Some(wasmtime::Extern::Memory(m)) => m,
        _ => return 0,
    };
    let params_json = match read_utf8(&memory, &*caller, ptr, len) {
        Some(s) => s,
        None => return 0,
    };
    let params: serde_json::Value = match serde_json::from_str(&params_json) {
        Ok(v) => v,
        Err(_) => return 0,
    };
    let provider = match caller.data().tasks_provider.clone() {
        Some(p) => p,
        None => return 0,
    };
    let insert_params = crate::platform_capabilities::InsertTaskParams {
        list_id: params.get("list_id").and_then(|v| v.as_u64()).unwrap_or(0),
        title: params
            .get("title")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string(),
        due_ms: params.get("due_ms").and_then(|v| v.as_i64()),
        due_all_day: params
            .get("due_all_day")
            .and_then(|v| v.as_bool())
            .unwrap_or(false),
        tz_id: params
            .get("tz_id")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string()),
    };
    provider.insert(insert_params).map(|id| id as i64).unwrap_or(0)
}

fn tasks_query_in_range_impl(
    caller: &mut Caller<'_, StoreData>,
    start_ms: i64,
    end_ms: i64,
    limit: i32,
) -> i64 {
    let memory = match caller.get_export("memory") {
        Some(wasmtime::Extern::Memory(m)) => m,
        _ => return 0,
    };
    let provider = match caller.data().tasks_provider.clone() {
        Some(p) => p,
        None => return 0,
    };
    let limit = if limit < 0 { 0 } else { limit as u32 };
    let rows = provider.query_in_range(start_ms, end_ms, limit);
    let json = serde_json::json!(
        rows.iter()
            .map(|r| serde_json::json!({
                "id": r.id,
                "title": r.title,
                "due_ms": r.due_ms,
                "due_all_day": r.due_all_day,
                "list_id": r.list_id,
            }))
            .collect::<Vec<_>>()
    )
    .to_string();
    write_response(caller, memory, &json)
}

fn calendar_query_in_range_impl(
    caller: &mut Caller<'_, StoreData>,
    start_ms: i64,
    end_ms: i64,
    limit: i32,
) -> i64 {
    let memory = match caller.get_export("memory") {
        Some(wasmtime::Extern::Memory(m)) => m,
        _ => return 0,
    };
    let provider = match caller.data().calendar_provider.clone() {
        Some(p) => p,
        None => return 0,
    };
    let limit = if limit < 0 { 0 } else { limit as u32 };
    let rows = provider.query_in_range(start_ms, end_ms, limit);
    let json = serde_json::json!(
        rows.iter()
            .map(|r| serde_json::json!({
                "id": r.id,
                "title": r.title,
                "start_ms": r.start_ms,
                "end_ms": r.end_ms,
                "all_day": r.all_day,
                "calendar_id": r.calendar_id,
            }))
            .collect::<Vec<_>>()
    )
    .to_string();
    write_response(caller, memory, &json)
}

fn location_current_impl(
    caller: &mut Caller<'_, StoreData>,
    max_age_ms: i64,
    timeout_ms: i64,
) -> i64 {
    let memory = match caller.get_export("memory") {
        Some(wasmtime::Extern::Memory(m)) => m,
        _ => return 0,
    };
    let provider = match caller.data().location_provider.clone() {
        Some(p) => p,
        None => return 0,
    };
    let r = provider.current(max_age_ms, timeout_ms);
    let json = serde_json::json!({
        "status": r.status.as_str(),
        "lat": r.lat,
        "lon": r.lon,
        "accuracy_m": r.accuracy_m,
        "timestamp_ms": r.timestamp_ms,
    })
    .to_string();
    write_response(caller, memory, &json)
}

fn media_services_impl(caller: &mut Caller<'_, StoreData>) -> i64 {
    let memory = match caller.get_export("memory") {
        Some(wasmtime::Extern::Memory(m)) => m,
        _ => return 0,
    };
    let provider = match caller.data().media_services_provider.clone() {
        Some(p) => p,
        None => return 0,
    };
    let ids = provider.installed_services();
    let json = serde_json::to_string(&ids).unwrap_or_else(|_| "[]".to_string());
    write_response(caller, memory, &json)
}

fn media_service_details_impl(caller: &mut Caller<'_, StoreData>) -> i64 {
    let memory = match caller.get_export("memory") {
        Some(wasmtime::Extern::Memory(m)) => m,
        _ => return 0,
    };
    let provider = match caller.data().media_services_provider.clone() {
        Some(p) => p,
        None => return 0,
    };
    let json = media_service_details_json(provider.as_ref());
    write_response(caller, memory, &json)
}

/// Every service the host can play, as the `media_service_details` import
/// answers: `[{"id": "spotify", "web": false}, {"id": "tidal", "web": true}]`.
/// `media_services` stays the apps alone, so a skill written before web
/// services existed never picks one it can't play.
fn media_service_details_json(provider: &dyn crate::platform_capabilities::MediaServicesProvider) -> String {
    serde_json::Value::Array(
        provider
            .available()
            .into_iter()
            .map(|service| serde_json::json!({ "id": service.id, "web": service.web }))
            .collect(),
    )
    .to_string()
}

fn calendar_list_calendars_impl(caller: &mut Caller<'_, StoreData>) -> i64 {
    let memory = match caller.get_export("memory") {
        Some(wasmtime::Extern::Memory(m)) => m,
        _ => return 0,
    };
    let provider = match caller.data().calendar_provider.clone() {
        Some(p) => p,
        None => return 0,
    };
    let calendars = provider.list_calendars();
    let json = serde_json::json!(
        calendars
            .iter()
            .map(|c| serde_json::json!({
                "id": c.id,
                "display_name": c.display_name,
                "account_name": c.account_name,
                "color_argb": c.color_argb,
            }))
            .collect::<Vec<_>>()
    )
    .to_string();
    write_response(caller, memory, &json)
}

fn calendar_insert_impl(caller: &mut Caller<'_, StoreData>, ptr: i32, len: i32) -> i64 {
    let memory = match caller.get_export("memory") {
        Some(wasmtime::Extern::Memory(m)) => m,
        _ => return 0,
    };
    let params_json = match read_utf8(&memory, &*caller, ptr, len) {
        Some(s) => s,
        None => return 0,
    };
    let params: serde_json::Value = match serde_json::from_str(&params_json) {
        Ok(v) => v,
        Err(_) => return 0,
    };
    let provider = match caller.data().calendar_provider.clone() {
        Some(p) => p,
        None => return 0,
    };
    let insert_params = crate::platform_capabilities::InsertCalendarEventParams {
        calendar_id: params
            .get("calendar_id")
            .and_then(|v| v.as_u64())
            .unwrap_or(0),
        title: params
            .get("title")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string(),
        start_ms: params
            .get("start_ms")
            .and_then(|v| v.as_i64())
            .unwrap_or(0),
        duration_minutes: params
            .get("duration_minutes")
            .and_then(|v| v.as_u64())
            .unwrap_or(30) as u32,
        reminder_minutes_before: params
            .get("reminder_minutes_before")
            .and_then(|v| v.as_u64())
            .unwrap_or(5) as u32,
        tz_id: params
            .get("tz_id")
            .and_then(|v| v.as_str())
            .unwrap_or("UTC")
            .to_string(),
    };
    provider
        .insert(insert_params)
        .map(|id| id as i64)
        .unwrap_or(0)
}

fn local_now_components_impl(caller: &mut Caller<'_, StoreData>) -> i64 {
    let memory = match caller.get_export("memory") {
        Some(wasmtime::Extern::Memory(m)) => m,
        _ => return 0,
    };
    let clock = caller.data().local_clock.clone();
    let c = clock.now_components();
    let json = serde_json::json!({
        "year": c.year,
        "month": c.month,
        "day": c.day,
        "hour": c.hour,
        "minute": c.minute,
        "second": c.second,
        "weekday": c.weekday,
        "tz_id": c.tz_id,
    })
    .to_string();
    write_response(caller, memory, &json)
}

fn local_timezone_id_impl(caller: &mut Caller<'_, StoreData>) -> i64 {
    let memory = match caller.get_export("memory") {
        Some(wasmtime::Extern::Memory(m)) => m,
        _ => return 0,
    };
    let clock = caller.data().local_clock.clone();
    let tz = clock.timezone_id();
    write_response(caller, memory, &tz)
}

fn args_impl(caller: &mut Caller<'_, StoreData>) -> i64 {
    let memory = match caller.get_export("memory") {
        Some(wasmtime::Extern::Memory(m)) => m,
        _ => return 0,
    };
    // Empty/None args → return 0 so the SDK helper exposes it as None.
    let args = match caller.data().args_json.as_deref() {
        Some(s) if !s.is_empty() => s.to_string(),
        _ => return 0,
    };
    write_response(caller, memory, &args)
}

fn raw_input_impl(caller: &mut Caller<'_, StoreData>) -> i64 {
    let memory = match caller.get_export("memory") {
        Some(wasmtime::Extern::Memory(m)) => m,
        _ => return 0,
    };
    // Absent/empty → 0 so the SDK helper exposes it as None. `score()` runs
    // without it, matching the normalised-text-only matching contract.
    let raw = match caller.data().raw_input.as_deref() {
        Some(s) if !s.is_empty() => s.to_string(),
        _ => return 0,
    };
    write_response(caller, memory, &raw)
}

fn contacts_permission_granted_impl(caller: &mut Caller<'_, StoreData>) -> i32 {
    match caller.data().contacts_provider.clone() {
        Some(p) => p.has_permission() as i32,
        None => 0,
    }
}

fn contacts_lookup_impl(
    caller: &mut Caller<'_, StoreData>,
    query_ptr: i32,
    query_len: i32,
) -> i64 {
    let memory = match caller.get_export("memory") {
        Some(wasmtime::Extern::Memory(m)) => m,
        _ => return 0,
    };
    let query = match read_utf8(&memory, &*caller, query_ptr, query_len) {
        Some(q) => q,
        None => return 0,
    };
    // An empty query would be an enumeration request in disguise. Refuse it
    // here rather than trusting every host impl to remember.
    if query.trim().is_empty() {
        return 0;
    }
    let provider = match caller.data().contacts_provider.clone() {
        Some(p) => p,
        None => return 0,
    };
    let json = serde_json::json!(
        provider
            .lookup(query.trim())
            .iter()
            .map(|c| serde_json::json!({
                "display_name": c.display_name,
                "channels": c
                    .channels
                    .iter()
                    .map(|ch| serde_json::json!({ "service": ch.service, "id": ch.id }))
                    .collect::<Vec<_>>(),
            }))
            .collect::<Vec<_>>()
    )
    .to_string();
    write_response(caller, memory, &json)
}

fn live_conversations_impl(caller: &mut Caller<'_, StoreData>) -> i64 {
    let memory = match caller.get_export("memory") {
        Some(wasmtime::Extern::Memory(m)) => m,
        _ => return 0,
    };
    let provider = match caller.data().live_conversations_provider.clone() {
        Some(p) => p,
        None => return 0,
    };
    let json = serde_json::json!(provider.names()).to_string();
    write_response(caller, memory, &json)
}

fn setting_get_impl(caller: &mut Caller<'_, StoreData>, key_ptr: i32, key_len: i32) -> i64 {
    let memory = match caller.get_export("memory") {
        Some(wasmtime::Extern::Memory(m)) => m,
        _ => return 0,
    };
    let key = match read_utf8(&memory, &*caller, key_ptr, key_len) {
        Some(s) => s,
        None => return 0,
    };
    let skill_id = caller.data().skill_id.clone();
    let store = caller.data().config_store.clone();
    match store.get(&skill_id, &key) {
        Some(value) => write_response(caller, memory, &value),
        None => 0,
    }
}

/// Implementation of `ari::setting_set`. Persists a single value under the
/// calling skill's own settings namespace. Ungated — symmetry with
/// `setting_get`. Returns an i32 status (0 = success, non-zero = failure),
/// mirroring `storage_set_impl`.
fn setting_set_impl(
    caller: &mut Caller<'_, StoreData>,
    key_ptr: i32,
    key_len: i32,
    val_ptr: i32,
    val_len: i32,
) -> i32 {
    let memory = match caller.get_export("memory") {
        Some(wasmtime::Extern::Memory(m)) => m,
        _ => return 1,
    };
    let key = match read_utf8(&memory, &*caller, key_ptr, key_len) {
        Some(s) => s,
        None => return 1,
    };
    let value = match read_utf8(&memory, &*caller, val_ptr, val_len) {
        Some(s) => s,
        None => return 1,
    };
    let skill_id = caller.data().skill_id.clone();
    let is_secret = caller.data().secret_setting_keys.contains(&key);
    let writer = caller.data().setting_writer.clone();
    if writer.set_value(&skill_id, &key, &value, is_secret) {
        0
    } else {
        1
    }
}

#[derive(serde::Deserialize)]
struct AuthorizeReqSpec {
    auth_url: String,
    redirect_uri: String,
    #[serde(default)]
    timeout_ms: u64,
}

/// Mint a 128-bit nonce as 32 lowercase hex chars (alphabet excludes `.`).
fn mint_nonce() -> String {
    let mut buf = [0u8; 16];
    if getrandom::getrandom(&mut buf).is_err() {
        // Mirror rand_u64_impl's fallback: still-bad entropy is still entropy.
        let t = now_ms_impl() as u64;
        buf[..8].copy_from_slice(&t.to_le_bytes());
        buf[8..].copy_from_slice(&t.rotate_left(7).to_le_bytes());
    }
    let mut s = String::with_capacity(32);
    for b in buf {
        s.push(char::from_digit((b >> 4) as u32, 16).unwrap());
        s.push(char::from_digit((b & 0x0f) as u32, 16).unwrap());
    }
    s
}

/// Append `nonce` to the `state` query param of `auth_url` (adding `state` if
/// absent). Only `state` is touched — its shape is identical across OAuth2 and
/// IndieAuth, so the host does no provider-specific URL surgery. On parse
/// failure the URL is returned unchanged; the subsequent nonce check will then
/// fail closed.
fn inject_nonce(auth_url: &str, nonce: &str) -> String {
    let mut parsed = match url::Url::parse(auth_url) {
        Ok(u) => u,
        Err(_) => return auth_url.to_string(),
    };
    let pairs: Vec<(String, String)> = parsed
        .query_pairs()
        .map(|(k, v)| (k.into_owned(), v.into_owned()))
        .collect();
    let mut saw_state = false;
    {
        let mut qp = parsed.query_pairs_mut();
        qp.clear();
        for (k, v) in &pairs {
            if k == "state" {
                saw_state = true;
                qp.append_pair("state", &format!("{v}.{nonce}"));
            } else {
                qp.append_pair(k, v);
            }
        }
        if !saw_state {
            qp.append_pair("state", nonce);
        }
    }
    parsed.to_string()
}

/// Verify the trailing `.<nonce>` on the returned `state` and strip it,
/// restoring the skill's original state value. Returns false if `state` is
/// absent or the nonce doesn't match.
fn verify_and_strip_nonce(params: &mut [(String, String)], nonce: &str) -> bool {
    for (k, v) in params.iter_mut() {
        if k == "state" {
            if v == nonce {
                v.clear();
                return true;
            }
            if let Some(stripped) = v.strip_suffix(&format!(".{nonce}")) {
                *v = stripped.to_string();
                return true;
            }
            return false;
        }
    }
    false
}

/// Implementation of `ari::authorize`. Opens a browser round-trip via the
/// host-supplied [`AuthorizeProvider`] and returns the callback params as
/// JSON via the packed-i64 data convention. Gated on `Capability::Authorize`
/// — the provider is only `Some` in the store when the cap was granted.
fn authorize_impl(caller: &mut Caller<'_, StoreData>, req_ptr: i32, req_len: i32) -> i64 {
    let memory = match caller.get_export("memory") {
        Some(wasmtime::Extern::Memory(m)) => m,
        _ => return 0,
    };
    let raw = match read_utf8(&memory, &*caller, req_ptr, req_len) {
        Some(s) => s,
        None => {
            return write_response(caller, memory, r#"{"ok":false,"error":"bad_request"}"#)
        }
    };
    let spec: AuthorizeReqSpec = match serde_json::from_str(&raw) {
        Ok(s) => s,
        Err(_) => {
            return write_response(caller, memory, r#"{"ok":false,"error":"bad_request"}"#)
        }
    };
    let provider = match caller.data().authorize_provider.clone() {
        Some(p) => p,
        None => {
            return write_response(caller, memory, r#"{"ok":false,"error":"no_browser"}"#)
        }
    };
    let nonce = mint_nonce();
    let out = provider.authorize(crate::platform_capabilities::AuthorizeInput {
        auth_url: inject_nonce(&spec.auth_url, &nonce),
        redirect_uri: spec.redirect_uri,
        timeout_ms: spec.timeout_ms,
    });
    let json = if out.ok {
        let mut params = out.params;
        if verify_and_strip_nonce(&mut params, &nonce) {
            serde_json::json!({
                "ok": true,
                // OAuth callback params have unique keys (code/state/error/error_description),
                // so collapsing the Vec<(String,String)> into a JSON object is intentional and
                // lossless for this contract.
                "params": params.into_iter().collect::<std::collections::HashMap<_, _>>(),
                "error": serde_json::Value::Null,
            })
            .to_string()
        } else {
            r#"{"ok":false,"error":"state_mismatch"}"#.to_string()
        }
    } else {
        serde_json::json!({
            "ok": false,
            "params": serde_json::Map::new(),
            "error": out.error,
        })
        .to_string()
    };
    write_response(caller, memory, &json)
}

/// Implementation of `ari::get_locale`. Returns the user's currently
/// active language as an ISO 639-1 lowercase string (e.g. `"en"`,
/// `"it"`). Reads through the [`LocaleProvider`] the host supplied via
/// `LoadOptions.locale_provider`.
fn get_locale_impl(caller: &mut Caller<'_, StoreData>) -> i64 {
    let memory = match caller.get_export("memory") {
        Some(wasmtime::Extern::Memory(m)) => m,
        _ => return 0,
    };
    let locale = caller.data().locale_provider.current_locale();
    write_response(caller, memory, &locale)
}

/// Implementation of `ari::oauth_redirect_uri`. Returns the host's canonical
/// OAuth redirect URI (the verified App Link on Android) via the
/// [`AuthorizeProvider`]. Empty when no provider is wired.
fn oauth_redirect_uri_impl(caller: &mut Caller<'_, StoreData>) -> i64 {
    let memory = match caller.get_export("memory") {
        Some(wasmtime::Extern::Memory(m)) => m,
        _ => return 0,
    };
    let uri = match caller.data().authorize_provider.clone() {
        Some(p) => p.redirect_uri(),
        None => String::new(),
    };
    write_response(caller, memory, &uri)
}

/// Implementation of `ari::t`. Reads `key` and `args_json` from the
/// skill's linear memory, looks up `key` in the skill's
/// `strings/{current_locale}.json` table (with English fallback),
/// substitutes `{placeholder}` slots from the parsed args, and returns
/// the rendered string.
///
/// `args_json` is a flat JSON object of string→string. Numeric args
/// the skill wants substituted should be stringified on the skill
/// side (`{"count": "3"}`); the host stays type-agnostic on purpose
/// so the WASM string passing convention doesn't need a side schema.
///
/// Lookup miss → returns the bare key (debug visibility — typoed
/// keys stay visible to the dev rather than rendering as empty).
/// Bad JSON in `args_json` → silently treated as empty args; missing
/// placeholders are left intact in the output by [`LocalizedStrings::render`].
fn t_impl(
    caller: &mut Caller<'_, StoreData>,
    key_ptr: i32,
    key_len: i32,
    args_ptr: i32,
    args_len: i32,
) -> i64 {
    let memory = match caller.get_export("memory") {
        Some(wasmtime::Extern::Memory(m)) => m,
        _ => return 0,
    };
    let key = match read_utf8(&memory, &*caller, key_ptr, key_len) {
        Some(s) => s,
        None => return 0,
    };
    // Empty args is fine — skills frequently call `t("greeting")` with
    // no placeholders. SDK helper passes `args_len = 0` in that case.
    let args_json = if args_len > 0 {
        match read_utf8(&memory, &*caller, args_ptr, args_len) {
            Some(s) => s,
            None => String::new(),
        }
    } else {
        String::new()
    };
    let args: std::collections::BTreeMap<String, String> = if args_json.is_empty() {
        std::collections::BTreeMap::new()
    } else {
        // Bad JSON: silently fall through with empty args. The
        // resulting render will leave any `{placeholder}` slots in
        // the template intact, which is the same visible-failure UX
        // the SDK already gets for typoed placeholder names.
        serde_json::from_str(&args_json).unwrap_or_default()
    };

    let strings = caller.data().localized_strings.clone();
    let locale = caller.data().locale_provider.current_locale();
    let rendered = strings
        .render(&locale, &key, &args)
        .unwrap_or_else(|| key.clone());
    write_response(caller, memory, &rendered)
}

/// Read a `(ptr, len)` pair as UTF-8 from WASM memory; an empty input
/// resolves to `None` so the formatter functions can transparently
/// substitute the active locale.
fn read_optional_string(
    memory: &Memory,
    caller: &Caller<'_, StoreData>,
    ptr: i32,
    len: i32,
) -> Option<String> {
    if len <= 0 {
        return None;
    }
    read_utf8(memory, caller, ptr, len).filter(|s| !s.is_empty())
}

/// Implementation of `ari::format_date`. `locale` may be empty (uses
/// the active locale) or an explicit ISO 639-1 code. `style` is the
/// hint string ("short", "medium", "long", "full"); unrecognised
/// values default to medium.
fn format_date_impl(
    caller: &mut Caller<'_, StoreData>,
    ts_ms: i64,
    locale_ptr: i32,
    locale_len: i32,
    style_ptr: i32,
    style_len: i32,
) -> i64 {
    let memory = match caller.get_export("memory") {
        Some(wasmtime::Extern::Memory(m)) => m,
        _ => return 0,
    };
    let explicit_locale = read_optional_string(&memory, &*caller, locale_ptr, locale_len);
    let style_str = read_optional_string(&memory, &*caller, style_ptr, style_len)
        .unwrap_or_default();
    let locale = explicit_locale.unwrap_or_else(|| caller.data().locale_provider.current_locale());
    let formatted = crate::formatters::format_date(
        ts_ms,
        &locale,
        crate::formatters::FormatStyle::parse(&style_str),
    );
    write_response(caller, memory, &formatted)
}

/// Implementation of `ari::format_number`.
fn format_number_impl(
    caller: &mut Caller<'_, StoreData>,
    value: f64,
    locale_ptr: i32,
    locale_len: i32,
    style_ptr: i32,
    style_len: i32,
) -> i64 {
    let memory = match caller.get_export("memory") {
        Some(wasmtime::Extern::Memory(m)) => m,
        _ => return 0,
    };
    let explicit_locale = read_optional_string(&memory, &*caller, locale_ptr, locale_len);
    let style_str = read_optional_string(&memory, &*caller, style_ptr, style_len)
        .unwrap_or_default();
    let locale = explicit_locale.unwrap_or_else(|| caller.data().locale_provider.current_locale());
    let formatted = crate::formatters::format_number(
        value,
        &locale,
        crate::formatters::FormatStyle::parse(&style_str),
    );
    write_response(caller, memory, &formatted)
}

/// Implementation of `ari::format_currency`. `currency` is the ISO
/// 4217 code (`"USD"`, `"EUR"`); unknown codes pass through verbatim
/// rather than failing.
fn format_currency_impl(
    caller: &mut Caller<'_, StoreData>,
    amount: f64,
    currency_ptr: i32,
    currency_len: i32,
    locale_ptr: i32,
    locale_len: i32,
) -> i64 {
    let memory = match caller.get_export("memory") {
        Some(wasmtime::Extern::Memory(m)) => m,
        _ => return 0,
    };
    let currency = read_optional_string(&memory, &*caller, currency_ptr, currency_len)
        .unwrap_or_default();
    let explicit_locale = read_optional_string(&memory, &*caller, locale_ptr, locale_len);
    let locale = explicit_locale.unwrap_or_else(|| caller.data().locale_provider.current_locale());
    let formatted = crate::formatters::format_currency(amount, &currency, &locale);
    write_response(caller, memory, &formatted)
}

fn write_response(caller: &mut Caller<'_, StoreData>, memory: Memory, s: &str) -> i64 {
    let alloc = match caller.get_export("ari_alloc") {
        Some(wasmtime::Extern::Func(f)) => f,
        _ => return 0,
    };
    let alloc = match alloc.typed::<i32, i32>(&*caller) {
        Ok(t) => t,
        Err(_) => return 0,
    };
    let bytes = s.as_bytes();
    let len = bytes.len() as i32;
    let ptr = match alloc.call(&mut *caller, len) {
        Ok(p) if p > 0 => p,
        _ => return 0,
    };
    let mem_data = memory.data_mut(&mut *caller);
    let start = ptr as usize;
    let end = start.saturating_add(bytes.len());
    if end > mem_data.len() {
        return 0;
    }
    mem_data[start..end].copy_from_slice(bytes);
    ((ptr as i64) << 32) | (len as i64)
}

impl Skill for WasmSkill {
    fn id(&self) -> &str {
        &self.id
    }

    fn description(&self) -> &str {
        &self.description
    }

    fn parameters_schema(&self) -> &str {
        &self.parameters_schema
    }

    fn has_capability(&self, name: &str) -> bool {
        // Check the granted set (declared ∩ host-provided). For a
        // pure-frontend capability like `critical_alert` the host always
        // provides it, so granted == declared — i.e. this answers "did the
        // skill declare it?".
        self.granted_capabilities
            .iter()
            .any(|c| capability_name(*c) == name)
    }

    fn specificity(&self) -> Specificity {
        self.specificity
    }

    /// Manifest example phrases always come from the native scorer, even for
    /// a `custom_score` module — that export replaces the keyword tier, not
    /// the phrases the manifest declares.
    fn phrase_score(&self, normalized: &str, ctx: &SkillContext) -> f32 {
        self.scorer_for(&ctx.locale)
            .phrase_score_normalised(normalized, ctx)
    }

    fn score(&self, input: &str, ctx: &SkillContext) -> f32 {
        // Default path: same native pattern scorer the declarative adapter
        // uses, applied to the manifest's `metadata.ari.matching` block. The
        // WASM module is never invoked. Per-locale dispatch with
        // canonical-English fallback (best-effort rule).
        //
        // Custom path: when `custom_score = true` the manifest grants the
        // module its own `score()` export, called for every input. Documented
        // as a power-user feature with a perf warning.
        if !self.custom_score {
            return self.scorer_for(&ctx.locale).score(input, &ctx.locale);
        }

        self.with_instance(
            |store, instance| {
                let Some((_mem, ptr, len)) = WasmSkill::write_input(store, instance, input) else {
                    return 0.0;
                };
                let score_fn = match instance.get_typed_func::<(i32, i32), f32>(&mut *store, "score")
                {
                    Ok(f) => f,
                    Err(_) => return 0.0,
                };
                score_fn.call(store, (ptr, len)).unwrap_or(0.0).clamp(0.0, 1.0)
            },
            0.0,
        )
    }

    fn execute(&self, input: &str, ctx: &SkillContext) -> Response {
        self.execute_inner(input, None, raw_of(ctx))
    }

    fn settings_query(&self, field: &str, values_json: &str) -> ari_core::SettingsQueryResult {
        self.settings_query_inner(field, values_json)
    }

    fn settings_action(&self, action: &str, values_json: &str) -> ari_core::SettingsQueryResult {
        self.settings_action_inner(action, values_json)
    }

    fn fallback_tier(&self) -> Option<ari_core::FallbackTier> {
        self.fallback_tier.clone()
    }

    fn execute_with_args(
        &self,
        input: &str,
        args_json: &str,
        ctx: &SkillContext,
    ) -> Response {
        // Stash a non-empty args JSON for the duration of this call;
        // the `ari::args` host import reads it back from StoreData.
        // Empty-string args are treated as "no args" so the skill's
        // SDK helper exposes None — same shape as a keyword-scorer
        // dispatch.
        let args = if args_json.trim().is_empty() {
            None
        } else {
            Some(args_json.to_string())
        };
        self.execute_inner(input, args, raw_of(ctx))
    }
}

/// The utterance as spoken, or `None` when the engine didn't supply one
/// (scoring, tests, hosts on an older engine). Empty is the same as absent.
fn raw_of(ctx: &SkillContext) -> Option<String> {
    Some(ctx.raw_input.clone()).filter(|s| !s.is_empty())
}

impl WasmSkill {
    fn execute_inner(
        &self,
        input: &str,
        args_json: Option<String>,
        raw_input: Option<String>,
    ) -> Response {
        let fallback = || Response::Text("(skill error)".to_string());
        let log_sink = self.log_sink.clone();
        let skill_id = self.id.clone();
        let warn = |msg: &str| {
            log_sink.log(&skill_id, LogLevel::Warn, msg);
        };
        self.with_instance(
            |store, instance| {
                // Make the args JSON visible to the `ari::args` host
                // import for the duration of this call. Cleared after
                // by the `fresh_store` cycle since the store is
                // dropped post-`with_instance`.
                store.data_mut().args_json = args_json.clone();
                store.data_mut().raw_input = raw_input.clone();

                let Some((memory, ptr, len)) = WasmSkill::write_input(store, instance, input) else {
                    warn("execute: write_input failed");
                    return fallback();
                };
                let exec_fn = match instance.get_typed_func::<(i32, i32), i64>(&mut *store, "execute")
                {
                    Ok(f) => f,
                    Err(_) => {
                        warn("execute: get_typed_func(execute) failed");
                        return fallback();
                    }
                };
                let packed = match exec_fn.call(&mut *store, (ptr, len)) {
                    Ok(v) => v,
                    Err(e) => {
                        warn(&format!("execute: WASM trap/panic: {e}"));
                        return fallback();
                    }
                };
                let (tag, resp_ptr, resp_len) = decode_execute_return(packed);
                let Some(payload) = read_utf8(&memory, &*store, resp_ptr, resp_len) else {
                    warn(&format!(
                        "execute: read_utf8 failed (tag={tag:#x} ptr={resp_ptr} len={resp_len})"
                    ));
                    return fallback();
                };
                match tag {
                    RESPONSE_TAG_TEXT => Response::Text(payload),
                    RESPONSE_TAG_ACTION => match serde_json::from_str(&payload) {
                        Ok(value) => Response::Action(value),
                        Err(e) => {
                            // Log the exact parse error and a payload preview
                            // (capped) so we can spot bad escapes / size cliffs
                            // without burying logcat in 3 KB JSON dumps.
                            let preview: String = payload.chars().take(200).collect();
                            warn(&format!(
                                "execute: action JSON parse failed: {e}; payload_len={} preview={preview:?}",
                                payload.len()
                            ));
                            fallback()
                        }
                    },
                    _ => {
                        warn(&format!("execute: unknown response tag {tag:#x}"));
                        fallback()
                    }
                }
            },
            fallback(),
        )
    }

    /// Invoke the optional `settings_query` WASM export. Mirrors
    /// `execute_inner`'s instantiate → write_input → call → read_utf8 dance,
    /// only the export name and the decode differ. A skill that doesn't ship
    /// the export gets `SettingsQueryResult::unsupported()`; any other failure
    /// degrades to a generic `ok:false` so the host stays upright.
    fn settings_query_inner(&self, field: &str, values_json: &str) -> ari_core::SettingsQueryResult {
        let input = serde_json::json!({
            "field": field,
            "values": serde_json::from_str::<serde_json::Value>(values_json)
                .unwrap_or(serde_json::Value::Object(Default::default())),
        })
        .to_string();
        let log_sink = self.log_sink.clone();
        let skill_id = self.id.clone();
        let warn = |msg: &str| {
            log_sink.log(&skill_id, LogLevel::Warn, msg);
        };
        let on_error = ari_core::SettingsQueryResult {
            ok: false,
            error: Some("settings_query failed".to_string()),
            options: Vec::new(),
            message: None,
            refresh: false,
        };
        self.with_instance(
            |store, instance| {
                let Some((memory, ptr, len)) =
                    WasmSkill::write_input(store, instance, &input)
                else {
                    warn("settings_query: write_input failed");
                    return on_error.clone();
                };
                let query_fn =
                    match instance.get_typed_func::<(i32, i32), i64>(&mut *store, "settings_query") {
                        Ok(f) => f,
                        // Export absent (or wrong signature): the skill simply
                        // doesn't support interactive settings queries.
                        Err(_) => return ari_core::SettingsQueryResult::unsupported(),
                    };
                let packed = match query_fn.call(&mut *store, (ptr, len)) {
                    Ok(v) => v,
                    Err(e) => {
                        warn(&format!("settings_query: WASM trap/panic: {e}"));
                        return on_error.clone();
                    }
                };
                let (_tag, resp_ptr, resp_len) = decode_execute_return(packed);
                let Some(payload) = read_utf8(&memory, &*store, resp_ptr, resp_len) else {
                    warn(&format!(
                        "settings_query: read_utf8 failed (ptr={resp_ptr} len={resp_len})"
                    ));
                    return on_error.clone();
                };
                decode_settings_result(&payload)
            },
            on_error.clone(),
        )
    }

    /// Invoke the optional `settings_action` WASM export — the effectful
    /// sibling of `settings_query_inner`. Same instantiate → write_input →
    /// call → read_utf8 dance, only the input verb (`action`) and export name
    /// differ. A skill that doesn't ship the export gets
    /// `SettingsQueryResult::unsupported()`; any other failure degrades to a
    /// generic `ok:false` so the host stays upright.
    fn settings_action_inner(&self, action: &str, values_json: &str) -> ari_core::SettingsQueryResult {
        let input = serde_json::json!({
            "action": action,
            "values": serde_json::from_str::<serde_json::Value>(values_json)
                .unwrap_or(serde_json::Value::Object(Default::default())),
        })
        .to_string();
        let log_sink = self.log_sink.clone();
        let skill_id = self.id.clone();
        let warn = |msg: &str| {
            log_sink.log(&skill_id, LogLevel::Warn, msg);
        };
        let on_error = ari_core::SettingsQueryResult {
            ok: false,
            error: Some("settings_action failed".to_string()),
            options: Vec::new(),
            message: None,
            refresh: false,
        };
        self.with_instance(
            |store, instance| {
                let Some((memory, ptr, len)) =
                    WasmSkill::write_input(store, instance, &input)
                else {
                    warn("settings_action: write_input failed");
                    return on_error.clone();
                };
                let action_fn =
                    match instance.get_typed_func::<(i32, i32), i64>(&mut *store, "settings_action") {
                        Ok(f) => f,
                        // Export absent (or wrong signature): the skill simply
                        // doesn't support interactive settings actions.
                        Err(_) => return ari_core::SettingsQueryResult::unsupported(),
                    };
                let packed = match action_fn.call(&mut *store, (ptr, len)) {
                    Ok(v) => v,
                    Err(e) => {
                        warn(&format!("settings_action: WASM trap/panic: {e}"));
                        return on_error.clone();
                    }
                };
                let (_tag, resp_ptr, resp_len) = decode_execute_return(packed);
                let Some(payload) = read_utf8(&memory, &*store, resp_ptr, resp_len) else {
                    warn(&format!(
                        "settings_action: read_utf8 failed (ptr={resp_ptr} len={resp_len})"
                    ));
                    return on_error.clone();
                };
                decode_settings_result(&payload)
            },
            on_error.clone(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derive_parameters_schema_unions_example_arg_keys() {
        use crate::manifest::SkillExample;
        let examples = vec![
            SkillExample {
                text: "x".into(),
                args: Some(serde_json::json!({"location": "", "when": "now"})),
                weight: 1.0,
            },
            SkillExample {
                text: "y".into(),
                args: Some(serde_json::json!({"location": "tokyo", "when": "today"})),
                weight: 1.0,
            },
        ];
        let v: serde_json::Value =
            serde_json::from_str(&derive_parameters_schema(&examples)).unwrap();
        assert_eq!(v["type"], "object");
        assert_eq!(v["properties"]["location"]["type"], "string");
        assert_eq!(v["properties"]["when"]["type"], "string");
        let req: Vec<&str> =
            v["required"].as_array().unwrap().iter().map(|x| x.as_str().unwrap()).collect();
        assert!(req.contains(&"location") && req.contains(&"when"));
    }

    #[test]
    fn derive_parameters_schema_empty_for_no_args() {
        let v: serde_json::Value = serde_json::from_str(&derive_parameters_schema(&[])).unwrap();
        assert_eq!(v["type"], "object");
        assert!(v["properties"].as_object().unwrap().is_empty());
        assert!(v.get("required").is_none());
    }

    #[test]
    fn location_current_is_gated_on_location_capability() {
        let cap = HOST_IMPORT_CAPABILITY_TABLE
            .iter()
            .find(|(name, _)| *name == "location_current")
            .map(|(_, cap)| *cap);
        assert_eq!(cap, Some(Some(Capability::Location)));
    }

    #[test]
    fn secret_keys_of_selects_only_secret_fields() {
        use crate::manifest::{ConfigField, ConfigFieldType};
        let mk = |key: &str, ft: ConfigFieldType| ConfigField {
            key: key.into(),
            label: key.into(),
            field_type: ft,
            required: false,
            default: None,
            show_when: None,
            media_service: None,
            validate: false,
            depends_on: vec![],
            help_text: None,
            collapsed_group: None,
            keyboard: None,
        };
        let fields = vec![
            mk("token", ConfigFieldType::Secret),
            mk("base_url", ConfigFieldType::Text),
        ];
        let got = secret_keys_of(&fields);
        assert!(got.contains("token"));
        assert!(!got.contains("base_url"));
        assert_eq!(got.len(), 1);
    }
    use crate::host_capabilities::HostCapabilities;
    use crate::manifest::{Capability, MatchPattern, Matching, SkillType, SpecificityLevel};
    use std::sync::atomic::{AtomicU64, Ordering};

    #[test]
    fn setting_set_is_an_ungated_known_import() {
        let entry = HOST_IMPORT_CAPABILITY_TABLE
            .iter()
            .find(|(name, _)| *name == "setting_set");
        assert_eq!(entry, Some(&("setting_set", None)));
    }

    #[test]
    fn authorize_is_a_gated_known_import() {
        let entry = HOST_IMPORT_CAPABILITY_TABLE
            .iter()
            .find(|(name, _)| *name == "authorize");
        assert_eq!(entry, Some(&("authorize", Some(Capability::Authorize))));
    }

    /// A unique storage root per test invocation, so concurrent tests don't
    /// share state. Cleaned up by `Drop`-ing the helper if needed; for now we
    /// rely on the OS to reap /tmp.
    fn test_storage_config() -> StorageConfig {
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let mut root = std::env::temp_dir();
        root.push(format!("ari-skill-loader-test-{nanos}-{n}"));
        StorageConfig::new(root)
    }

    /// Build a `LoadOptions` for test fixtures. Collapses the
    /// (log_sink, host_caps, http_config, storage_config, tasks/calendar/clock)
    /// septuplet into one call — most tests don't care about the platform
    /// providers and accept the Null defaults.
    fn test_options(
        log_sink: Arc<dyn LogSink>,
        host_caps: HostCapabilities,
        http_config: HttpConfig,
    ) -> crate::LoadOptions {
        crate::LoadOptions {
            log_sink,
            host_capabilities: host_caps,
            http_config,
            storage_config: test_storage_config(),
            tasks_provider: Arc::new(crate::NullTasksProvider),
            calendar_provider: Arc::new(crate::NullCalendarProvider),
            location_provider: Arc::new(crate::platform_capabilities::NullLocationProvider),
            media_services_provider: Arc::new(crate::platform_capabilities::NullMediaServicesProvider),
            contacts_provider: Arc::new(crate::platform_capabilities::NullContactsProvider),
            live_conversations_provider: Arc::new(
                crate::platform_capabilities::NullLiveConversationsProvider,
            ),
            local_clock: Arc::new(crate::UtcLocalClock),
            config_store: Arc::new(crate::assistant::MemoryConfigStore::new()),
            locale_provider: Arc::new(crate::EnglishLocaleProvider),
            setting_writer: Arc::new(crate::NullSettingWriter),
            authorize_provider: Arc::new(crate::NullAuthorizeProvider),
            compile_cache_dir: None,
        }
    }

    /// Engine used by the compile-cache tests. Shares `engine_config` with
    /// `WasmSkill::from_parts` because a cwasm is stamped with the config that
    /// produced it — two configs that drift apart would make every cache entry
    /// written here unreadable on the production path (and vice-versa).
    fn cache_test_engine() -> Engine {
        Engine::new(&engine_config().unwrap()).unwrap()
    }

    fn unique_cache_dir() -> PathBuf {
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let mut dir = std::env::temp_dir();
        dir.push(format!("ari-wasm-cache-test-{nanos}-{n}"));
        dir
    }

    fn export_names(module: &Module) -> Vec<String> {
        module.exports().map(|e| e.name().to_string()).collect()
    }

    #[test]
    fn the_pulley_interpreter_compiles_and_runs_a_module() {
        // Android compiles skills to Pulley bytecode instead of native code,
        // and that only works while the `pulley` cargo feature is on. Drop it
        // from Cargo.toml and this build still compiles happily — every skill
        // load on Android just starts failing, which no other test would
        // notice. So exercise the interpreter directly, on whatever host runs
        // the suite.
        let mut config = engine_config().unwrap();
        config.target("pulley64").unwrap();
        let engine = Engine::new(&config).unwrap();

        let bytes = wat::parse_str(
            r#"(module (func (export "add") (param i32 i32) (result i32)
                 (i32.add (local.get 0) (local.get 1))))"#,
        )
        .unwrap();
        let module = Module::new(&engine, &bytes).unwrap();

        let mut store = Store::new(&engine, ());
        store.set_fuel(10_000).unwrap();
        let instance = Linker::new(&engine).instantiate(&mut store, &module).unwrap();
        let add = instance
            .get_typed_func::<(i32, i32), i32>(&mut store, "add")
            .unwrap();
        assert_eq!(add.call(&mut store, (2, 5)).unwrap(), 7);
    }

    #[test]
    fn wasm_cache_key_is_sha256_hex_with_cwasm_ext() {
        let bytes = wat::parse_str(echo_wat()).unwrap();
        let expected = format!("{}.cwasm", crate::bundle::sha256_hex(&bytes));
        assert_eq!(wasm_cache_key(&bytes), expected);
        // Different bytes → different key.
        let other = wat::parse_str(action_wat()).unwrap();
        assert_ne!(wasm_cache_key(&other), wasm_cache_key(&bytes));
    }

    #[test]
    fn compile_cache_writes_one_deserializable_cwasm() {
        let bytes = wat::parse_str(echo_wat()).unwrap();
        let engine = cache_test_engine();
        let dir = unique_cache_dir();

        let module = compile_module_cached(&engine, &bytes, Some(&dir)).unwrap();
        assert!(export_names(&module).contains(&"execute".to_string()));

        // Exactly one file, named by the content hash.
        let entries: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap()).collect();
        assert_eq!(entries.len(), 1);
        let cwasm = dir.join(wasm_cache_key(&bytes));
        assert!(cwasm.is_file());

        // The written bytes are a genuine wasmtime artifact: a fresh engine
        // with the same config deserialises them into the same module.
        let fresh = cache_test_engine();
        let restored = unsafe { Module::deserialize_file(&fresh, &cwasm) }.unwrap();
        assert!(export_names(&restored).contains(&"execute".to_string()));

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn compile_cache_hit_loads_from_disk_not_recompile() {
        // A module whose export set is distinguishable from echo_wat's, so we
        // can tell which one we got back.
        let marker_wat = r#"(module (func (export "marker_export")))"#;
        let echo_bytes = wat::parse_str(echo_wat()).unwrap();
        let engine = cache_test_engine();
        let dir = unique_cache_dir();
        std::fs::create_dir_all(&dir).unwrap();

        // Plant the marker module's cwasm AT echo's cache key. If the hit
        // path is taken, asking to compile echo's bytes must return the
        // marker module (read from disk) — never echo (recompiled).
        let marker = compile_module_cached(&engine, &wat::parse_str(marker_wat).unwrap(), None)
            .unwrap();
        let planted = dir.join(wasm_cache_key(&echo_bytes));
        std::fs::write(&planted, marker.serialize().unwrap()).unwrap();

        let got = compile_module_cached(&engine, &echo_bytes, Some(&dir)).unwrap();
        let names = export_names(&got);
        assert!(names.contains(&"marker_export".to_string()), "expected disk hit, got {names:?}");
        assert!(!names.contains(&"execute".to_string()), "recompiled echo instead of hitting cache");

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn compile_without_cache_dir_writes_nothing() {
        let bytes = wat::parse_str(echo_wat()).unwrap();
        let engine = cache_test_engine();
        let module = compile_module_cached(&engine, &bytes, None).unwrap();
        assert!(export_names(&module).contains(&"execute".to_string()));
    }

    #[test]
    fn http_request_spec_deserialises() {
        let spec: super::HttpRequestSpec = serde_json::from_str(
            r#"{"method":"POST","url":"http://x.local/api","headers":{"Authorization":"Bearer t"},"body":"{}"}"#,
        )
        .unwrap();
        assert_eq!(spec.method, "POST");
        assert_eq!(spec.url, "http://x.local/api");
        assert_eq!(spec.headers.get("Authorization").map(String::as_str), Some("Bearer t"));
        assert_eq!(spec.body.as_deref(), Some("{}"));
    }

    #[test]
    fn http_request_spec_defaults_missing_fields() {
        let spec: super::HttpRequestSpec =
            serde_json::from_str(r#"{"method":"GET","url":"https://x/y"}"#).unwrap();
        assert!(spec.headers.is_empty());
        assert!(spec.body.is_none());
    }

    #[test]
    fn redirect_decision_blocks_internal_hosts() {
        let cfg = super::HttpConfig::strict();
        // public -> internal metadata endpoint must be stopped
        assert_eq!(
            super::redirect_decision(&cfg, &url::Url::parse("http://169.254.169.254/").unwrap(), 0),
            super::RedirectDecision::Stop
        );
        // https public is fine
        assert_eq!(
            super::redirect_decision(&cfg, &url::Url::parse("https://example.com/").unwrap(), 0),
            super::RedirectDecision::Follow
        );
        // private RFC1918 LAN target (e.g. Home Assistant) is allowed to follow
        assert_eq!(
            super::redirect_decision(&cfg, &url::Url::parse("http://192.168.1.50:8123/").unwrap(), 0),
            super::RedirectDecision::Follow
        );
        // full budget: hops == max_redirects is still within budget and follows
        let max = cfg.max_redirects as usize;
        assert_eq!(
            super::redirect_decision(&cfg, &url::Url::parse("https://example.com/").unwrap(), max),
            super::RedirectDecision::Follow
        );
        // one past budget is too many
        assert_eq!(
            super::redirect_decision(&cfg, &url::Url::parse("https://example.com/").unwrap(), max + 1),
            super::RedirectDecision::TooMany
        );
    }

    /// Build a minimal `AriExtension` for tests without going through YAML.
    fn fake_ari(custom_score: bool) -> AriExtension {
        AriExtension {
            display_name: None,
            starter: None,
            id: "ai.example.test".to_string(),
            version: "0.1.0".to_string(),
            author: None,
            homepage: None,
            engine: ">=0.3".to_string(),
            capabilities: Vec::<Capability>::new(),
            platforms: None,
            languages: vec!["en".to_string()],
            skill_type: SkillType::Skill,
            specificity: SpecificityLevel::High,
            matching: Some(Matching {
                patterns: vec![MatchPattern::Keywords {
                    words: vec!["hex".to_string()],
                    weight: 0.9,
                }],
                custom_score,
            }),
            behaviour: Some(Behaviour::Wasm(WasmBehaviour {
                module: "skill.wasm".to_string(),
                memory_limit_mb: 1,
            })),
            assistant: None,
            examples: Vec::new(),
            suggest: Vec::new(),
            settings: Vec::new(),
            fallback: None,
        }
    }

    fn behaviour(ext: &AriExtension) -> &WasmBehaviour {
        match &ext.behaviour {
            Some(Behaviour::Wasm(w)) => w,
            _ => unreachable!(),
        }
    }

    /// A WAT module that:
    /// - exports memory, ari_alloc (one-shot bump @ 1024), score, execute
    /// - score returns 0.42 regardless of input
    /// - execute writes "hello from wasm" at offset 2048 and returns its
    ///   packed pointer/length
    /// - logs once via the imported ari::log
    fn echo_wat() -> &'static str {
        r#"(module
  (import "ari" "log" (func $log (param i32 i32 i32)))
  (memory (export "memory") 1)
  (data (i32.const 2048) "hello from wasm")
  (data (i32.const 4096) "wasm log line")
  (global $bump (mut i32) (i32.const 1024))

  (func (export "ari_alloc") (param $size i32) (result i32)
    (local $p i32)
    local.get $size
    i32.const 0
    i32.lt_s
    if (result i32)
      i32.const 0
    else
      global.get $bump
      local.set $p
      global.get $bump
      local.get $size
      i32.add
      global.set $bump
      local.get $p
    end)

  (func (export "score") (param $ptr i32) (param $len i32) (result f32)
    f32.const 0.42)

  (func (export "execute") (param $ptr i32) (param $len i32) (result i64)
    ;; log "wasm log line" at info level
    i32.const 2
    i32.const 4096
    i32.const 13
    call $log
    ;; pack (2048 << 32) | 15
    i64.const 2048
    i64.const 32
    i64.shl
    i64.const 15
    i64.or)
)"#
    }

    fn build_skill(custom_score: bool, sink: Arc<dyn LogSink>) -> WasmSkill {
        let bytes = wat::parse_str(echo_wat()).unwrap();
        let ari = fake_ari(custom_score);
        WasmSkill::from_module_bytes(
            &ari,
            "",
            behaviour(&ari),
            &bytes,
            &test_options(sink, HostCapabilities::all(), HttpConfig::strict()),
        )
        .unwrap()
    }

    #[test]
    fn validates_required_exports_at_construction() {
        let _ = build_skill(false, Arc::new(NullLogSink));
        // No assertion beyond "build_skill did not panic" — the validator runs
        // inside from_module_bytes and would error if any export was missing.
    }

    #[test]
    fn fallback_tier_threads_through_from_parts() {
        use ari_core::Skill;
        // A real WasmSkill (built from in-memory WAT via the standard
        // from_module_bytes seam) must surface the manifest's parsed
        // `metadata.ari.fallback` verbatim from `fallback_tier()`.
        let bytes = wat::parse_str(echo_wat()).unwrap();
        let mut ari = fake_ari(false);
        ari.fallback = Some(ari_core::FallbackTier {
            requires_setting: Some("base_url".into()),
        });
        let skill = WasmSkill::from_module_bytes(
            &ari,
            "",
            behaviour(&ari),
            &bytes,
            &test_options(Arc::new(NullLogSink), HostCapabilities::all(), HttpConfig::strict()),
        )
        .unwrap();
        assert_eq!(
            skill.fallback_tier(),
            Some(ari_core::FallbackTier {
                requires_setting: Some("base_url".into()),
            })
        );
        assert_eq!(
            skill.fallback_tier().and_then(|t| t.requires_setting).as_deref(),
            Some("base_url")
        );
    }

    #[test]
    fn fallback_tier_none_when_manifest_omits_it() {
        use ari_core::Skill;
        // A manifest with no `metadata.ari.fallback` yields None — the
        // default for a non-fallback skill.
        let skill = build_skill(false, Arc::new(NullLogSink));
        assert_eq!(skill.fallback_tier(), None);
    }

    #[test]
    fn rejects_module_missing_memory() {
        let wat = r#"(module
          (func (export "ari_alloc") (param i32) (result i32) i32.const 0)
          (func (export "score") (param i32 i32) (result f32) f32.const 0)
          (func (export "execute") (param i32 i32) (result i64) i64.const 0)
        )"#;
        let bytes = wat::parse_str(wat).unwrap();
        let ari = fake_ari(false);
        let err = WasmSkill::from_module_bytes(
            &ari,
            "",
            behaviour(&ari),
            &bytes,
            &test_options(Arc::new(NullLogSink), HostCapabilities::all(), HttpConfig::strict()),
        )
        .unwrap_err();
        assert!(matches!(err, WasmError::MissingExport("memory")));
    }

    #[test]
    fn rejects_module_with_wrong_score_signature() {
        let wat = r#"(module
          (memory (export "memory") 1)
          (func (export "ari_alloc") (param i32) (result i32) i32.const 0)
          ;; score returns i32 instead of f32
          (func (export "score") (param i32 i32) (result i32) i32.const 0)
          (func (export "execute") (param i32 i32) (result i64) i64.const 0)
        )"#;
        let bytes = wat::parse_str(wat).unwrap();
        let ari = fake_ari(false);
        let err = WasmSkill::from_module_bytes(
            &ari,
            "",
            behaviour(&ari),
            &bytes,
            &test_options(Arc::new(NullLogSink), HostCapabilities::all(), HttpConfig::strict()),
        )
        .unwrap_err();
        assert!(matches!(err, WasmError::BadExportSignature("score")));
    }

    #[test]
    fn declarative_score_path_uses_native_pattern_matcher() {
        // custom_score=false → score() does NOT enter the WASM module. It runs
        // the same native keyword scorer the declarative adapter uses, against
        // the manifest's `metadata.ari.matching` block.
        let skill = build_skill(false, Arc::new(NullLogSink));
        let ctx = SkillContext::default();
        // fake_ari has one keyword pattern: ["hex"] @ 0.9
        assert_eq!(skill.score("convert ff to hex", &ctx), 0.9);
        assert_eq!(skill.score("anything else", &ctx), 0.0);
        // whole-word matching, "hexagonal" must NOT match "hex"
        assert_eq!(skill.score("hexagonal numbers", &ctx), 0.0);
    }

    #[test]
    fn custom_score_path_calls_into_wasm() {
        // custom_score=true → score() goes through the module, which returns 0.42
        let skill = build_skill(true, Arc::new(NullLogSink));
        let ctx = SkillContext::default();
        assert_eq!(skill.score("anything", &ctx), 0.42);
    }

    #[test]
    fn execute_returns_text_from_wasm_memory() {
        let skill = build_skill(false, Arc::new(NullLogSink));
        let ctx = SkillContext::default();
        match skill.execute("convert ff to decimal", &ctx) {
            Response::Text(t) => assert_eq!(t, "hello from wasm"),
            _ => panic!("expected text response"),
        }
    }

    #[test]
    fn execute_decode_return_unpacks_tag_ptr_len() {
        // Text: tag = 0, ptr = 2048, len = 15 — the exact shape every legacy
        // WAT fixture in this file produces. Top byte is zero by construction
        // so legacy skills transparently continue to return Response::Text.
        let packed = (2048_i64 << 32) | 15;
        assert_eq!(decode_execute_return(packed), (0x00, 2048, 15));

        // Action: tag = 1, ptr = 4096, len = 42
        let packed = (1_i64 << 56) | (4096_i64 << 32) | 42;
        assert_eq!(decode_execute_return(packed), (0x01, 4096, 42));

        // A ptr that would overflow 24 bits: tag 0, ptr = 0x00FFFFFF (max)
        let packed = (0x00FF_FFFF_i64 << 32) | 7;
        assert_eq!(decode_execute_return(packed), (0x00, 0x00FF_FFFF, 7));
    }

    #[test]
    fn decode_settings_result_options_and_error() {
        let ok = super::decode_settings_result(
            r#"{"ok":true,"options":[{"value":"conversation.x","label":"X"}]}"#);
        assert_eq!(ok.ok, true);
        assert_eq!(ok.options.len(), 1);
        assert_eq!(ok.options[0].value, "conversation.x");
        let err = super::decode_settings_result(r#"{"ok":false,"error":"bad token"}"#);
        assert_eq!(err.ok, false);
        assert_eq!(err.error.as_deref(), Some("bad token"));
        // malformed → ok:false, never panics
        let bad = super::decode_settings_result("not json");
        assert_eq!(bad.ok, false);
    }

    #[test]
    fn decode_settings_result_reads_refresh() {
        let with = super::decode_settings_result(
            r#"{"ok":true,"message":"done","refresh":true}"#,
        );
        assert_eq!(with.refresh, true);
        let without = super::decode_settings_result(r#"{"ok":true,"message":"done"}"#);
        assert_eq!(without.refresh, false);
    }

    /// WAT fixture that emits an action response: tag byte 0x01 in the high
    /// byte of the packed return, pointing at a canned JSON payload.
    fn action_wat() -> &'static str {
        r#"(module
  (memory (export "memory") 1)
  (data (i32.const 2048) "{\"action\":\"debug.echo\",\"speak\":\"ok\"}")
  (global $bump (mut i32) (i32.const 1024))
  (func (export "ari_alloc") (param $size i32) (result i32)
    (local $p i32)
    global.get $bump
    local.set $p
    global.get $bump
    local.get $size
    i32.add
    global.set $bump
    local.get $p)
  (func (export "score") (param i32 i32) (result f32) f32.const 0.95)
  (func (export "execute") (param i32 i32) (result i64)
    ;; (1 << 56) | (2048 << 32) | 36  — JSON is 36 bytes
    i64.const 1
    i64.const 56
    i64.shl
    i64.const 2048
    i64.const 32
    i64.shl
    i64.or
    i64.const 36
    i64.or)
)"#
    }

    #[test]
    fn execute_returns_action_from_wasm_memory_via_tag_byte() {
        let bytes = wat::parse_str(action_wat()).unwrap();
        let ari = fake_ari(false);
        let skill = WasmSkill::from_module_bytes(
            &ari,
            "",
            behaviour(&ari),
            &bytes,
            &test_options(Arc::new(NullLogSink), HostCapabilities::all(), HttpConfig::strict()),
        )
        .unwrap();
        match skill.execute("whatever", &SkillContext::default()) {
            Response::Action(value) => {
                assert_eq!(value["action"], "debug.echo");
                assert_eq!(value["speak"], "ok");
            }
            other => panic!("expected Action, got {other:?}"),
        }
    }

    #[test]
    fn execute_unknown_tag_is_fallback() {
        // Fixture whose high byte is 0xFF — reserved. Host must not silently
        // reinterpret as text; it must return the (skill error) fallback.
        let wat = r#"(module
          (memory (export "memory") 1)
          (data (i32.const 2048) "doesnt matter")
          (func (export "ari_alloc") (param i32) (result i32) i32.const 0)
          (func (export "score") (param i32 i32) (result f32) f32.const 0)
          (func (export "execute") (param i32 i32) (result i64)
            i64.const 0x7F00000000000000
            i64.const 0x7F00000000000000
            i64.or
            i64.const 2048 i64.const 32 i64.shl i64.or
            i64.const 13 i64.or))"#;
        let bytes = wat::parse_str(wat).unwrap();
        let ari = fake_ari(false);
        let skill = WasmSkill::from_module_bytes(
            &ari,
            "",
            behaviour(&ari),
            &bytes,
            &test_options(Arc::new(NullLogSink), HostCapabilities::all(), HttpConfig::strict()),
        )
        .unwrap();
        match skill.execute("x", &SkillContext::default()) {
            Response::Text(t) => assert_eq!(t, "(skill error)"),
            other => panic!("expected fallback, got {other:?}"),
        }
    }

    /// WAT that calls ari::now_ms and ari::rand_u64 and returns them as
    /// space-separated decimal digits. Used to verify the unconditional
    /// imports are wired and reachable without declaring any capability.
    fn time_and_rand_wat() -> &'static str {
        r#"(module
  (import "ari" "now_ms" (func $now (result i64)))
  (import "ari" "rand_u64" (func $rnd (result i64)))
  (memory (export "memory") 1)
  (data (i32.const 4096) "ok")
  (global $bump (mut i32) (i32.const 1024))
  (func (export "ari_alloc") (param $size i32) (result i32)
    (local $p i32)
    global.get $bump local.set $p
    global.get $bump local.get $size i32.add global.set $bump local.get $p)
  (func (export "score") (param i32 i32) (result f32) f32.const 0.95)
  (func (export "execute") (param i32 i32) (result i64)
    ;; Force both imports to be called so wasmtime actually instantiates them.
    call $now drop
    call $rnd drop
    ;; Tag 0, ptr 4096, len 2
    i64.const 4096 i64.const 32 i64.shl i64.const 2 i64.or)
)"#
    }

    #[test]
    fn now_ms_and_rand_u64_imports_are_unconditional() {
        let bytes = wat::parse_str(time_and_rand_wat()).unwrap();
        let ari = fake_ari(false); // no caps declared
        let skill = WasmSkill::from_module_bytes(
            &ari,
            "",
            behaviour(&ari),
            &bytes,
            // pure_frontend doesn't grant http / storage
            &test_options(Arc::new(NullLogSink), HostCapabilities::pure_frontend(), HttpConfig::strict()),
        )
        .unwrap();
        match skill.execute("x", &SkillContext::default()) {
            Response::Text(t) => assert_eq!(t, "ok"),
            _ => panic!(),
        }
    }

    #[test]
    fn host_log_import_delivers_to_sink() {
        let sink = CapturingLogSink::new();
        let skill = build_skill(false, Arc::new(sink.clone()));
        let _ = skill.execute("anything", &SkillContext::default());
        let lines = sink.lines();
        assert_eq!(lines.len(), 1);
        assert!(matches!(lines[0].0, LogLevel::Info));
        assert_eq!(lines[0].1, "wasm log line");
    }

    #[test]
    fn id_and_specificity_are_propagated() {
        let skill = build_skill(false, Arc::new(NullLogSink));
        assert_eq!(skill.id(), "ai.example.test");
        assert_eq!(skill.specificity(), Specificity::High);
    }

    #[test]
    fn fuel_exhaustion_returns_fallback_response() {
        // Module whose execute() loops forever via an unbounded br loop.
        let wat = r#"(module
          (memory (export "memory") 1)
          (func (export "ari_alloc") (param i32) (result i32) i32.const 0)
          (func (export "score") (param i32 i32) (result f32) f32.const 0)
          (func (export "execute") (param i32 i32) (result i64)
            (loop $forever
              br $forever)
            i64.const 0)
        )"#;
        let bytes = wat::parse_str(wat).unwrap();
        let ari = fake_ari(false);
        let skill = WasmSkill::from_module_bytes(
            &ari,
            "",
            behaviour(&ari),
            &bytes,
            &test_options(Arc::new(NullLogSink), HostCapabilities::all(), HttpConfig::strict()),
        )
        .unwrap();
        match skill.execute("anything", &SkillContext::default()) {
            Response::Text(t) => assert_eq!(t, "(skill error)"),
            _ => panic!("expected fallback text"),
        }
    }

    #[test]
    fn install_rejects_skill_needing_unprovided_capability() {
        let bytes = wat::parse_str(echo_wat()).unwrap();
        let mut ari = fake_ari(false);
        ari.capabilities = vec![Capability::Http, Capability::Notifications];
        let host = HostCapabilities::pure_frontend(); // grants notifications, not http
        let err = WasmSkill::from_module_bytes(
            &ari,
            "",
            behaviour(&ari),
            &bytes,
            &test_options(Arc::new(NullLogSink), host.clone(), HttpConfig::strict()),
        )
        .unwrap_err();
        match err {
            WasmError::MissingCapabilities { missing } => {
                assert_eq!(missing, vec![Capability::Http]);
            }
            other => panic!("expected MissingCapabilities, got {other:?}"),
        }
    }

    #[test]
    fn install_succeeds_when_all_declared_caps_are_granted() {
        let bytes = wat::parse_str(echo_wat()).unwrap();
        let mut ari = fake_ari(false);
        ari.capabilities = vec![Capability::Notifications, Capability::LaunchApp];
        let skill = WasmSkill::from_module_bytes(
            &ari,
            "",
            behaviour(&ari),
            &bytes,
            &test_options(Arc::new(NullLogSink), HostCapabilities::pure_frontend(), HttpConfig::strict()),
        )
        .unwrap();
        let caps = skill.granted_capabilities();
        assert!(caps.contains(&Capability::Notifications));
        assert!(caps.contains(&Capability::LaunchApp));
    }

    /// A WAT module that on `execute` queries `ari::get_capability` for
    /// "notifications" and returns "yes" or "no" as a UTF-8 string.
    fn capability_query_wat() -> &'static str {
        r#"(module
  (import "ari" "get_capability" (func $gc (param i32 i32) (result i32)))
  (memory (export "memory") 1)
  (data (i32.const 256) "notifications")
  (data (i32.const 2048) "yes")
  (data (i32.const 2052) "no")
  (global $bump (mut i32) (i32.const 1024))
  (func (export "ari_alloc") (param $size i32) (result i32)
    (local $p i32)
    global.get $bump
    local.set $p
    global.get $bump
    local.get $size
    i32.add
    global.set $bump
    local.get $p)
  (func (export "score") (param i32 i32) (result f32)
    f32.const 0.95)
  (func (export "execute") (param i32 i32) (result i64)
    i32.const 256
    i32.const 13
    call $gc
    if (result i64)
      i64.const 2048
      i64.const 32
      i64.shl
      i64.const 3
      i64.or
    else
      i64.const 2052
      i64.const 32
      i64.shl
      i64.const 2
      i64.or
    end)
)"#
    }

    fn build_capability_skill(declared: Vec<Capability>, host: HostCapabilities) -> WasmSkill {
        let bytes = wat::parse_str(capability_query_wat()).unwrap();
        let mut ari = fake_ari(false);
        ari.capabilities = declared;
        WasmSkill::from_module_bytes(
            &ari,
            "",
            behaviour(&ari),
            &bytes,
            &test_options(Arc::new(NullLogSink), host.clone(), HttpConfig::strict()),
        )
        .unwrap()
    }

    #[test]
    fn get_capability_returns_yes_when_declared_and_granted() {
        let skill = build_capability_skill(
            vec![Capability::Notifications],
            HostCapabilities::pure_frontend(),
        );
        match skill.execute("anything", &SkillContext::default()) {
            Response::Text(t) => assert_eq!(t, "yes"),
            _ => panic!(),
        }
    }

    #[test]
    fn get_capability_returns_no_when_skill_did_not_declare_it() {
        // Host grants notifications, but skill didn't declare it. The sneak
        // guard kicks in: get_capability answers 0 ("no") so the skill can't
        // use a capability it never asked the user's consent for.
        let skill = build_capability_skill(vec![], HostCapabilities::pure_frontend());
        match skill.execute("anything", &SkillContext::default()) {
            Response::Text(t) => assert_eq!(t, "no"),
            _ => panic!(),
        }
    }

    /// A WAT module that imports `ari::http_fetch` and uses it on `execute`
    /// to GET a hardcoded URL stored at offset 256.
    fn http_fetch_wat(url: &str) -> String {
        // We bake the URL into the data segment so the WAT is self-contained.
        // The URL goes at offset 256, length is `url.len()`.
        format!(r#"(module
  (import "ari" "http_fetch" (func $fetch (param i32 i32) (result i64)))
  (memory (export "memory") 1)
  (data (i32.const 256) "{url}")
  (global $bump (mut i32) (i32.const 8192))
  (func (export "ari_alloc") (param $size i32) (result i32)
    (local $p i32)
    global.get $bump
    local.set $p
    global.get $bump
    local.get $size
    i32.add
    global.set $bump
    local.get $p)
  (func (export "score") (param i32 i32) (result f32) f32.const 0.95)
  (func (export "execute") (param i32 i32) (result i64)
    i32.const 256
    i32.const {len}
    call $fetch)
)"#, url = url, len = url.len())
    }

    #[test]
    fn sneak_guard_rejects_undeclared_http_import() {
        // Module imports ari::http_fetch but the manifest declares no caps.
        // Even with HostCapabilities::all() granting http, the import scan
        // catches the mismatch and refuses to load.
        let bytes = wat::parse_str(&http_fetch_wat("https://example.com")).unwrap();
        let ari = fake_ari(false); // capabilities: []
        let err = WasmSkill::from_module_bytes(
            &ari,
            "",
            behaviour(&ari),
            &bytes,
            &test_options(Arc::new(NullLogSink), HostCapabilities::all(), HttpConfig::strict()),
        )
        .unwrap_err();
        match err {
            WasmError::UndeclaredCapability { import, required } => {
                assert_eq!(import, "http_fetch");
                assert_eq!(required, Capability::Http);
            }
            other => panic!("expected UndeclaredCapability, got {other:?}"),
        }
    }

    #[test]
    fn unknown_host_import_is_rejected() {
        let wat = r#"(module
          (import "ari" "telepathy" (func $t (param i32) (result i32)))
          (memory (export "memory") 1)
          (func (export "ari_alloc") (param i32) (result i32) i32.const 0)
          (func (export "score") (param i32 i32) (result f32) f32.const 0)
          (func (export "execute") (param i32 i32) (result i64) i64.const 0)
        )"#;
        let bytes = wat::parse_str(wat).unwrap();
        let ari = fake_ari(false);
        let err = WasmSkill::from_module_bytes(
            &ari,
            "",
            behaviour(&ari),
            &bytes,
            &test_options(Arc::new(NullLogSink), HostCapabilities::all(), HttpConfig::strict()),
        )
        .unwrap_err();
        assert!(matches!(err, WasmError::UnknownHostImport(ref n) if n == "telepathy"));
    }

    #[test]
    fn http_fetch_against_local_server_returns_status_and_body() {
        let server = TestServer::start("HTTP/1.1 200 OK\r\nContent-Length: 13\r\n\r\nhello, world!");
        let url = format!("http://{}/", server.addr);

        let bytes = wat::parse_str(&http_fetch_wat(&url)).unwrap();
        let mut ari = fake_ari(false);
        ari.capabilities = vec![Capability::Http];
        let skill = WasmSkill::from_module_bytes(
            &ari,
            "",
            behaviour(&ari),
            &bytes,
            &test_options(Arc::new(NullLogSink), HostCapabilities::all(), HttpConfig::permissive_for_tests()),
        )
        .unwrap();

        let resp = skill.execute("doesn't matter", &SkillContext::default());
        let text = match resp {
            Response::Text(t) => t,
            other => panic!("expected text, got {other:?}"),
        };
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(v["status"], 200);
        assert_eq!(v["body"], "hello, world!");
    }

    #[test]
    fn http_fetch_rejects_disallowed_scheme() {
        // Under the new `allows_url` policy plain-http to a *private* host is
        // permitted (LAN Home Assistant), so to exercise the rejection path we
        // point at a public http host: plain-http to a public host is still
        // blocked. The error arrives as a JSON envelope with status 0 and no
        // request is dispatched (no server needed).
        let url = "http://example.com/".to_string();

        let bytes = wat::parse_str(&http_fetch_wat(&url)).unwrap();
        let mut ari = fake_ari(false);
        ari.capabilities = vec![Capability::Http];
        let skill = WasmSkill::from_module_bytes(
            &ari,
            "",
            behaviour(&ari),
            &bytes,
            // https only
            &test_options(Arc::new(NullLogSink), HostCapabilities::all(), HttpConfig::strict()),
        )
        .unwrap();

        let text = match skill.execute("x", &SkillContext::default()) {
            Response::Text(t) => t,
            other => panic!("expected text, got {other:?}"),
        };
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(v["status"], 0);
        assert!(v["error"].as_str().unwrap().contains("scheme/host not allowed"));
    }

    #[test]
    fn http_fetch_propagates_real_status_codes() {
        // 404 should come back as status: 404, not as an error.
        let server = TestServer::start("HTTP/1.1 404 Not Found\r\nContent-Length: 9\r\n\r\nnot here!");
        let url = format!("http://{}/", server.addr);

        let bytes = wat::parse_str(&http_fetch_wat(&url)).unwrap();
        let mut ari = fake_ari(false);
        ari.capabilities = vec![Capability::Http];
        let skill = WasmSkill::from_module_bytes(
            &ari,
            "",
            behaviour(&ari),
            &bytes,
            &test_options(Arc::new(NullLogSink), HostCapabilities::all(), HttpConfig::permissive_for_tests()),
        )
        .unwrap();

        let text = match skill.execute("x", &SkillContext::default()) {
            Response::Text(t) => t,
            _ => panic!(),
        };
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(v["status"], 404);
        assert_eq!(v["body"], "not here!");
    }

    #[test]
    fn http_fetch_enforces_body_size_cap() {
        let big_body = "X".repeat(2048);
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{}",
            big_body.len(),
            big_body
        );
        let server = TestServer::start(&response);
        let url = format!("http://{}/", server.addr);

        let bytes = wat::parse_str(&http_fetch_wat(&url)).unwrap();
        let mut ari = fake_ari(false);
        ari.capabilities = vec![Capability::Http];
        let mut config = HttpConfig::permissive_for_tests();
        config.max_body_bytes = 1024;
        let skill = WasmSkill::from_module_bytes(
            &ari,
            "",
            behaviour(&ari),
            &bytes,
            &test_options(Arc::new(NullLogSink), HostCapabilities::all(), config.clone()),
        )
        .unwrap();

        let text = match skill.execute("x", &SkillContext::default()) {
            Response::Text(t) => t,
            _ => panic!(),
        };
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(v["status"], 0);
        assert!(v["error"].as_str().unwrap().contains("byte limit"));
    }

    #[test]
    fn http_fetch_import_not_wired_when_skill_lacks_http_grant() {
        // Skill manifest declares nothing. Module imports ari::http_fetch.
        // The sneak guard catches it before we even get to the linker, so
        // this is the same scenario as `sneak_guard_rejects_undeclared_http_import`
        // — kept as a regression test under a friendlier name.
        let bytes = wat::parse_str(&http_fetch_wat("http://localhost/")).unwrap();
        let ari = fake_ari(false);
        assert!(WasmSkill::from_module_bytes(
            &ari,
            "",
            behaviour(&ari),
            &bytes,
            // pure_frontend does not grant http
            &test_options(Arc::new(NullLogSink), HostCapabilities::pure_frontend(), HttpConfig::permissive_for_tests()),
        )
        .is_err());
    }

    #[test]
    fn fresh_store_per_call_means_no_state_leak_between_calls() {
        // The bump allocator in echo_wat starts at 1024 and grows. If state
        // leaked, repeated calls would push the bump pointer up until it
        // overran the data we hardcoded at offset 2048. With per-call fresh
        // stores, every call is identical.
        let skill = build_skill(false, Arc::new(NullLogSink));
        let ctx = SkillContext::default();
        for _ in 0..50 {
            match skill.execute("ping", &ctx) {
                Response::Text(t) => assert_eq!(t, "hello from wasm"),
                _ => panic!(),
            }
        }
    }

    /// A WAT module that on `execute`:
    ///   1. calls `storage_get("counter")`
    ///   2. if it returned 0 (not found), writes "1" to memory at offset 4096
    ///      and stores it via `storage_set("counter", "1")`
    ///   3. otherwise reads the stored byte (we use a single-digit counter to
    ///      keep WAT brutally simple), increments it, writes the new digit at
    ///      offset 4097, and calls `storage_set("counter", "<digit>")`
    ///   4. returns the new digit as a one-byte string
    ///
    /// Hardcoded data:
    ///   "counter" at offset 256 (length 7)
    ///   bump allocator starts at 8192 to leave the host plenty of room above
    fn counter_wat() -> &'static str {
        r#"(module
  (import "ari" "storage_get" (func $get (param i32 i32) (result i64)))
  (import "ari" "storage_set" (func $set (param i32 i32 i32 i32) (result i32)))
  (memory (export "memory") 1)
  (data (i32.const 256) "counter")
  (global $bump (mut i32) (i32.const 8192))

  (func (export "ari_alloc") (param $size i32) (result i32)
    (local $p i32)
    global.get $bump
    local.set $p
    global.get $bump
    local.get $size
    i32.add
    global.set $bump
    local.get $p)

  (func (export "score") (param i32 i32) (result f32) f32.const 0.95)

  (func (export "execute") (param i32 i32) (result i64)
    (local $packed i64)
    (local $existing_ptr i32)
    (local $byte i32)
    (local $new_byte i32)
    ;; storage_get("counter")
    i32.const 256
    i32.const 7
    call $get
    local.set $packed

    local.get $packed
    i64.const 0
    i64.eq
    if (result i64)
      ;; not found: write '1' at 4097, store it, return (4097 << 32) | 1
      i32.const 4097
      i32.const 49 ;; ASCII '1'
      i32.store8
      i32.const 256 i32.const 7 i32.const 4097 i32.const 1
      call $set
      drop
      i64.const 4097 i64.const 32 i64.shl i64.const 1 i64.or
    else
      ;; found: read existing byte from packed pointer (high 32 bits),
      ;; increment, write new byte at 4097, store, return packed.
      local.get $packed
      i64.const 32
      i64.shr_u
      i32.wrap_i64
      local.set $existing_ptr
      local.get $existing_ptr
      i32.load8_u
      local.set $byte
      ;; if byte >= '9', wrap to '1' so we don't go past ASCII digits
      local.get $byte
      i32.const 57 ;; '9'
      i32.ge_s
      if (result i32)
        i32.const 49 ;; '1'
      else
        local.get $byte
        i32.const 1
        i32.add
      end
      local.set $new_byte
      i32.const 4097
      local.get $new_byte
      i32.store8
      i32.const 256 i32.const 7 i32.const 4097 i32.const 1
      call $set
      drop
      i64.const 4097 i64.const 32 i64.shl i64.const 1 i64.or
    end)
)"#
    }

    fn build_storage_skill(storage: StorageConfig) -> WasmSkill {
        let bytes = wat::parse_str(counter_wat()).unwrap();
        let mut ari = fake_ari(false);
        ari.capabilities = vec![Capability::StorageKv];
        WasmSkill::from_module_bytes(
            &ari,
            "",
            behaviour(&ari),
            &bytes,
            &crate::LoadOptions {
                log_sink: Arc::new(NullLogSink),
                host_capabilities: HostCapabilities::all(),
                http_config: HttpConfig::strict(),
                storage_config: storage.clone(),
                tasks_provider: Arc::new(crate::NullTasksProvider),
                calendar_provider: Arc::new(crate::NullCalendarProvider),
                location_provider: Arc::new(crate::platform_capabilities::NullLocationProvider),
                media_services_provider: Arc::new(crate::platform_capabilities::NullMediaServicesProvider),
            contacts_provider: Arc::new(crate::platform_capabilities::NullContactsProvider),
            live_conversations_provider: Arc::new(
                crate::platform_capabilities::NullLiveConversationsProvider,
            ),
                local_clock: Arc::new(crate::UtcLocalClock),
                config_store: Arc::new(crate::assistant::MemoryConfigStore::new()),
                locale_provider: Arc::new(crate::EnglishLocaleProvider),
                setting_writer: Arc::new(crate::NullSettingWriter),
                authorize_provider: Arc::new(crate::NullAuthorizeProvider),
                compile_cache_dir: None,
            },
        )
        .unwrap()
    }

    #[test]
    fn storage_round_trip_counter() {
        let storage = test_storage_config();
        let skill = build_storage_skill(storage.clone());
        let ctx = SkillContext::default();

        for expected in &["1", "2", "3", "4"] {
            match skill.execute("tick", &ctx) {
                Response::Text(t) => assert_eq!(&t, *expected),
                _ => panic!(),
            }
        }
    }

    #[test]
    fn storage_persists_across_skill_instances() {
        let storage = test_storage_config();

        // First instance: tick three times.
        {
            let skill = build_storage_skill(storage.clone());
            for _ in 0..3 {
                let _ = skill.execute("tick", &SkillContext::default());
            }
        }

        // Second instance, same storage_config → same on-disk file. Should
        // continue from "4".
        let skill = build_storage_skill(storage);
        match skill.execute("tick", &SkillContext::default()) {
            Response::Text(t) => assert_eq!(t, "4"),
            _ => panic!(),
        }
    }

    #[test]
    fn sneak_guard_rejects_undeclared_storage_import() {
        let bytes = wat::parse_str(counter_wat()).unwrap();
        let ari = fake_ari(false); // capabilities: []
        let err = WasmSkill::from_module_bytes(
            &ari,
            "",
            behaviour(&ari),
            &bytes,
            &test_options(Arc::new(NullLogSink), HostCapabilities::all(), HttpConfig::strict()),
        )
        .unwrap_err();
        match err {
            WasmError::UndeclaredCapability { import, required } => {
                // Either storage_get or storage_set will be the first
                // problematic import the scanner finds.
                assert!(import == "storage_get" || import == "storage_set");
                assert_eq!(required, Capability::StorageKv);
            }
            other => panic!("expected UndeclaredCapability, got {other:?}"),
        }
    }

    #[test]
    fn storage_set_failure_when_value_exceeds_per_value_cap() {
        // A WAT module that calls storage_set with a 100-byte value, against
        // a config with max_value_bytes = 10. Returns the set return code as
        // a one-byte ASCII digit.
        let wat = r#"(module
          (import "ari" "storage_set" (func $set (param i32 i32 i32 i32) (result i32)))
          (memory (export "memory") 1)
          (data (i32.const 256) "k")
          (data (i32.const 512) "abcdefghijabcdefghijabcdefghijabcdefghijabcdefghijabcdefghijabcdefghijabcdefghijabcdefghijabcdefghij")
          (global $bump (mut i32) (i32.const 8192))
          (func (export "ari_alloc") (param i32) (result i32)
            (local $p i32) global.get $bump local.set $p
            global.get $bump local.get 0 i32.add global.set $bump local.get $p)
          (func (export "score") (param i32 i32) (result f32) f32.const 0.95)
          (func (export "execute") (param i32 i32) (result i64)
            (local $rc i32)
            i32.const 256 i32.const 1 i32.const 512 i32.const 100
            call $set
            local.set $rc
            ;; write the rc as ASCII digit at 4096
            i32.const 4096
            local.get $rc
            i32.const 48 ;; '0'
            i32.add
            i32.store8
            i64.const 4096 i64.const 32 i64.shl i64.const 1 i64.or)
        )"#;
        let bytes = wat::parse_str(wat).unwrap();
        let mut ari = fake_ari(false);
        ari.capabilities = vec![Capability::StorageKv];
        let storage = test_storage_config().with_max_value_bytes(10);
        let skill = WasmSkill::from_module_bytes(
            &ari,
            "",
            behaviour(&ari),
            &bytes,
            &crate::LoadOptions {
                log_sink: Arc::new(NullLogSink),
                host_capabilities: HostCapabilities::all(),
                http_config: HttpConfig::strict(),
                storage_config: storage.clone(),
                tasks_provider: Arc::new(crate::NullTasksProvider),
                calendar_provider: Arc::new(crate::NullCalendarProvider),
                location_provider: Arc::new(crate::platform_capabilities::NullLocationProvider),
                media_services_provider: Arc::new(crate::platform_capabilities::NullMediaServicesProvider),
            contacts_provider: Arc::new(crate::platform_capabilities::NullContactsProvider),
            live_conversations_provider: Arc::new(
                crate::platform_capabilities::NullLiveConversationsProvider,
            ),
                local_clock: Arc::new(crate::UtcLocalClock),
                config_store: Arc::new(crate::assistant::MemoryConfigStore::new()),
                locale_provider: Arc::new(crate::EnglishLocaleProvider),
                setting_writer: Arc::new(crate::NullSettingWriter),
                authorize_provider: Arc::new(crate::NullAuthorizeProvider),
                compile_cache_dir: None,
            },
        )
        .unwrap();
        match skill.execute("x", &SkillContext::default()) {
            Response::Text(t) => assert_eq!(t, "6"), // rc 6 = max_value_bytes exceeded
            _ => panic!(),
        }
    }

    #[test]
    fn storage_get_returns_zero_for_missing_key() {
        // Module that just calls storage_get and returns 1 if it found
        // something, 0 otherwise (encoded as ASCII).
        let wat = r#"(module
          (import "ari" "storage_get" (func $get (param i32 i32) (result i64)))
          (memory (export "memory") 1)
          (data (i32.const 256) "nope")
          (global $bump (mut i32) (i32.const 8192))
          (func (export "ari_alloc") (param i32) (result i32)
            (local $p i32) global.get $bump local.set $p
            global.get $bump local.get 0 i32.add global.set $bump local.get $p)
          (func (export "score") (param i32 i32) (result f32) f32.const 0.95)
          (func (export "execute") (param i32 i32) (result i64)
            (local $packed i64)
            i32.const 256 i32.const 4
            call $get
            local.set $packed
            i32.const 4096
            local.get $packed
            i64.const 0
            i64.eq
            if (result i32) i32.const 48 else i32.const 49 end
            i32.store8
            i64.const 4096 i64.const 32 i64.shl i64.const 1 i64.or)
        )"#;
        let bytes = wat::parse_str(wat).unwrap();
        let mut ari = fake_ari(false);
        ari.capabilities = vec![Capability::StorageKv];
        let skill = WasmSkill::from_module_bytes(
            &ari,
            "",
            behaviour(&ari),
            &bytes,
            &test_options(Arc::new(NullLogSink), HostCapabilities::all(), HttpConfig::strict()),
        )
        .unwrap();
        match skill.execute("x", &SkillContext::default()) {
            Response::Text(t) => assert_eq!(t, "0"),
            _ => panic!(),
        }
    }

    /// Tiny single-shot HTTP server for tests. Binds to 127.0.0.1:0, accepts
    /// connections in a background thread, drains the request, and writes the
    /// configured raw HTTP response back. No dependency on a real HTTP crate
    /// — we just need something to point reqwest at.
    struct TestServer {
        addr: std::net::SocketAddr,
        _thread: std::thread::JoinHandle<()>,
    }

    impl TestServer {
        fn start(raw_response: &str) -> Self {
            use std::io::{Read, Write};
            use std::net::TcpListener;
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.set_nonblocking(false).unwrap();
            let addr = listener.local_addr().unwrap();
            let response = raw_response.to_string();
            let thread = std::thread::spawn(move || {
                // Serve a single request, then exit. Good enough for tests
                // that fire one fetch.
                if let Ok((mut stream, _)) = listener.accept() {
                    // Drain the request headers (read until \r\n\r\n).
                    let mut buf = [0u8; 1024];
                    let mut acc: Vec<u8> = Vec::new();
                    loop {
                        let n = match stream.read(&mut buf) {
                            Ok(0) => break,
                            Ok(n) => n,
                            Err(_) => break,
                        };
                        acc.extend_from_slice(&buf[..n]);
                        if acc.windows(4).any(|w| w == b"\r\n\r\n") {
                            break;
                        }
                    }
                    let _ = stream.write_all(response.as_bytes());
                    let _ = stream.flush();
                }
            });
            Self {
                addr,
                _thread: thread,
            }
        }
    }

    #[test]
    fn media_services_is_a_known_gated_import() {
        let found = HOST_IMPORT_CAPABILITY_TABLE
            .iter()
            .find(|(name, _)| *name == "media_services");
        assert_eq!(found, Some(&("media_services", Some(Capability::MediaServices))));
        let found = HOST_IMPORT_CAPABILITY_TABLE
            .iter()
            .find(|(name, _)| *name == "media_service_details");
        assert_eq!(found, Some(&("media_service_details", Some(Capability::MediaServices))));
    }

    #[test]
    fn media_service_details_say_which_play_in_the_browser() {
        struct Here;
        impl crate::platform_capabilities::MediaServicesProvider for Here {
            fn installed_services(&self) -> Vec<String> {
                vec!["spotify".into()]
            }
            fn web_services(&self) -> Vec<String> {
                vec!["tidal".into()]
            }
        }
        assert_eq!(
            super::media_service_details_json(&Here),
            r#"[{"id":"spotify","web":false},{"id":"tidal","web":true}]"#
        );
    }
}

#[cfg(test)]
mod nonce_tests {
    use super::{inject_nonce, mint_nonce, verify_and_strip_nonce};
    use url::Url;

    fn state_of(url: &str) -> Option<String> {
        Url::parse(url)
            .unwrap()
            .query_pairs()
            .find(|(k, _)| k == "state")
            .map(|(_, v)| v.into_owned())
    }

    #[test]
    fn inject_appends_to_existing_state() {
        let out = inject_nonce(
            "https://ha.test/auth?client_id=x&state=ABC&foo=1",
            "NONCE123",
        );
        assert_eq!(state_of(&out).as_deref(), Some("ABC.NONCE123"));
        // other params preserved
        let u = Url::parse(&out).unwrap();
        assert_eq!(
            u.query_pairs()
                .find(|(k, _)| k == "foo")
                .map(|(_, v)| v.into_owned())
                .as_deref(),
            Some("1")
        );
    }

    #[test]
    fn inject_adds_state_when_absent() {
        let out = inject_nonce("https://ha.test/auth?client_id=x", "NONCE123");
        assert_eq!(state_of(&out).as_deref(), Some("NONCE123"));
    }

    #[test]
    fn verify_strips_nonce_from_compound_state() {
        let mut params = vec![
            ("code".to_string(), "C".to_string()),
            ("state".to_string(), "ABC.NONCE123".to_string()),
        ];
        assert!(verify_and_strip_nonce(&mut params, "NONCE123"));
        assert_eq!(params.iter().find(|(k, _)| k == "state").unwrap().1, "ABC");
    }

    #[test]
    fn verify_strips_nonce_only_state() {
        let mut params = vec![("state".to_string(), "NONCE123".to_string())];
        assert!(verify_and_strip_nonce(&mut params, "NONCE123"));
        assert_eq!(params.iter().find(|(k, _)| k == "state").unwrap().1, "");
    }

    #[test]
    fn verify_rejects_wrong_nonce() {
        let mut params = vec![("state".to_string(), "ABC.WRONG".to_string())];
        assert!(!verify_and_strip_nonce(&mut params, "NONCE123"));
    }

    #[test]
    fn verify_rejects_missing_state() {
        let mut params = vec![("code".to_string(), "C".to_string())];
        assert!(!verify_and_strip_nonce(&mut params, "NONCE123"));
    }

    #[test]
    fn mint_nonce_is_32_lowercase_hex() {
        let n = mint_nonce();
        assert_eq!(n.len(), 32);
        assert!(n
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
    }

    #[test]
    fn verify_strips_nonce_preserving_dotted_original_state() {
        let mut params = vec![
            ("code".to_string(), "C".to_string()),
            ("state".to_string(), "a.b.NONCE123".to_string()),
        ];
        assert!(verify_and_strip_nonce(&mut params, "NONCE123"));
        assert_eq!(params.iter().find(|(k, _)| k == "state").unwrap().1, "a.b");
    }
}
