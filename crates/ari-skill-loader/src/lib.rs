pub mod assistant;
pub mod bundle;
pub mod declarative;
pub mod host_capabilities;
pub mod http_config;
pub mod formatters;
pub mod loader;
pub mod localized_manifest;
pub mod localized_strings;
pub mod manifest;
pub mod models;
pub mod platform_capabilities;
pub mod scoring;
pub mod suggest;
pub mod registry;
pub mod signature;
pub mod storage_config;
pub mod store;
mod tls;
pub mod wasm;

pub use assistant::{AssistantApiError, Audience, ConfigStore, MemoryConfigStore, WebSearch, call_assistant_api};
pub use models::{ModelCatalog, ModelCatalogError, TierModel};
pub use bundle::{install_from_bytes, sha256_hex, BundleError, InstalledBundle};
pub use declarative::{AdapterError, DeclarativeSkill};
pub use signature::{SignatureError, TrustRoot, VERIFYING_KEY_LENGTH};
pub use host_capabilities::{ALL_CAPABILITIES, capability_name, parse_capability, HostCapabilities};
pub use http_config::HttpConfig;
pub use loader::{
    load_single_skill_dir, load_single_skill_dir_with, load_skill_directory,
    load_skill_directory_with, AssistantEntry, LoadFailure, LoadFailureKind, LoadOptions,
    LoadReport,
};
pub use manifest::{
    ApiConfig, AriExtension, AssistantManifest, AssistantProvider, AuthScheme, Behaviour,
    Capability, ConfigField, ConfigFieldType, DeclarativeBehaviour, ManifestError, MatchPattern,
    Matching, PathSegment, Privacy, RequestFormat, ResponseSpec, SelectOption, SkillExample,
    SkillType, Skillfile, SpecificityLevel, WasmBehaviour, engine_supports, extract_by_path,
    parse_response_path, SKILL_API_VERSION,
};
pub use registry::{
    check_updates, install_by_id, install_update, AvailableUpdate, Index, IndexEntry,
    RegistryClient, RegistryError, REGISTRY_BASE_URL, REGISTRY_INDEX_URL, REGISTRY_TRUST_KEY,
};
pub use localized_manifest::{
    parse_skill_directory, LocalizedManifestError, LocalizedManifestSet, CANONICAL_LOCALE,
};
pub use localized_strings::{
    parse_strings_directory, LocalizedStrings, LocalizedStringsError,
};
pub use platform_capabilities::{
    AuthorizeInput, AuthorizeOutput, AuthorizeProvider, Calendar, CalendarEventRow,
    CalendarProvider, Contact, ContactChannel, ContactsProvider, EnglishLocaleProvider,
    InsertCalendarEventParams, InsertTaskParams,
    LiveConversationsProvider, LocalClock, LocalTimeComponents, LocaleProvider,
    LocationProvider, LocationResult,
    LocationStatus, MediaService, MediaServicesProvider, NullAuthorizeProvider, NullCalendarProvider,
    NullContactsProvider, NullLiveConversationsProvider, NullLocationProvider, NullMediaServicesProvider, NullSettingWriter,
    NullTasksProvider,
    SettingWriter, TaskList, TaskRow, TasksProvider, UtcLocalClock,
};
pub use storage_config::StorageConfig;
pub use store::{InstalledSkill, SkillStore, StoreError};
pub use wasm::{CapturingLogSink, LogLevel, LogSink, NullLogSink, WasmError, WasmSkill};
