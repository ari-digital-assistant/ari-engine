//! Host-provided platform capabilities.
//!
//! Skills reach these through WASM host imports (`ari::tasks_*`,
//! `ari::calendar_*`, `ari::local_now_components`, …). The engine
//! doesn't implement any of them — frontends do. On Android the
//! implementations are content-provider wrappers; on the Linux desktop
//! they talk CalDAV to the account set up in Preferences; on the CLI
//! engine they default to the `Null*` no-op impls in this module.
//!
//! One trait per OS subsystem, named for the capability the host
//! wraps rather than the skill that happens to use it first. A
//! reminder skill, a shopping-list skill, a recipe skill, a
//! meeting-scheduler — anything that reads or writes tasks / calendar
//! events — all go through the same trait. The skill author only
//! writes WASM; the frontend author only writes platform wrappers.
//!
//! Additive: new capabilities join this module without touching
//! existing skills. Removing a trait is a breaking change to the
//! skill ABI and must be treated as such.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Debug;

// `alloc` is used so downstream `no_std`-ish crates can still consume
// these types; the engine workspace itself is std, but keeping the
// import shape consistent with the rest of the crate makes re-using
// these types in skill-side code cleaner.
extern crate alloc;

// ── Tasks ──────────────────────────────────────────────────────────────

/// One row from the host's task-list table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskList {
    /// Opaque provider id, stable across calls within a session.
    pub id: u64,
    pub display_name: String,
    /// Disambiguator when two lists share a display name (e.g. "Personal"
    /// under two CalDAV accounts). Empty string if the host has no such
    /// concept.
    pub account_name: String,
}

/// Parameters for [`TasksProvider::insert`]. Separate struct rather than
/// positional args so future fields don't break the ABI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InsertTaskParams {
    pub list_id: u64,
    pub title: String,
    /// UTC epoch ms for the due datetime. `None` for untimed tasks
    /// (shopping-list use case).
    pub due_ms: Option<i64>,
    /// When true, `due_ms` is interpreted as a wall-clock date and the
    /// time portion is discarded by the provider. When false, it's a
    /// precise instant.
    pub due_all_day: bool,
    /// IANA timezone id (e.g. `"Europe/London"`). Required by some
    /// providers (OpenTasks / Tasks.org) when `due_ms` is an instant;
    /// ignored for all-day tasks.
    pub tz_id: Option<String>,
}

/// One row from a `query_in_range` lookup. Strict subset of the
/// info `insert` puts in: enough to render a "what's on my list"
/// summary, not enough to round-trip back into another insert. If a
/// future skill needs richer data (notes, recurrence info, …) it goes
/// on a sibling row type, not this one — kept narrow so the host
/// query stays cheap.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskRow {
    /// Provider row id (same identifier `delete` accepts).
    pub id: u64,
    pub title: String,
    /// UTC epoch ms for the task's due time.
    pub due_ms: i64,
    /// True when only the date portion of `due_ms` is meaningful.
    pub due_all_day: bool,
    pub list_id: u64,
}

/// Host-supplied access to the platform's task provider. On Android
/// this wraps the OpenTasks `ContentResolver`; on Linux, a CalDAV account.
pub trait TasksProvider: Send + Sync {
    /// Is any tasks provider available on this host right now? False
    /// means the host has no suitable backend installed — the skill
    /// should degrade gracefully rather than calling other methods.
    fn is_provider_installed(&self) -> bool;

    /// All user-visible task lists the skill can write to.
    fn list_lists(&self) -> Vec<TaskList>;

    /// Insert a task. Returns the provider's row id on success; `None`
    /// on permission failure / invalid list / IO error. Failures are
    /// expected to be logged by the host-side impl.
    fn insert(&self, params: InsertTaskParams) -> Option<u64>;

    /// Hard-delete a task by its row id. Returns true if the row
    /// existed and was removed.
    fn delete(&self, id: u64) -> bool;

    /// Tasks with a due time in `[start_ms, end_ms)`, ordered by due
    /// time ascending and capped at `limit` rows. Untimed tasks (no
    /// due date) are deliberately excluded — they don't fit a date-
    /// range query. Returns an empty Vec when the provider isn't
    /// installed or the range is empty.
    fn query_in_range(
        &self,
        start_ms: i64,
        end_ms: i64,
        limit: u32,
    ) -> Vec<TaskRow>;
}

/// No-op default used by the CLI engine and tests. Reports no provider
/// available and drops every write.
pub struct NullTasksProvider;

impl TasksProvider for NullTasksProvider {
    fn is_provider_installed(&self) -> bool {
        false
    }
    fn list_lists(&self) -> Vec<TaskList> {
        Vec::new()
    }
    fn insert(&self, _params: InsertTaskParams) -> Option<u64> {
        None
    }
    fn delete(&self, _id: u64) -> bool {
        false
    }
    fn query_in_range(&self, _start_ms: i64, _end_ms: i64, _limit: u32) -> Vec<TaskRow> {
        Vec::new()
    }
}

// ── Calendar ───────────────────────────────────────────────────────────

/// One writable calendar the user can target.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Calendar {
    pub id: u64,
    pub display_name: String,
    pub account_name: String,
    /// Calendar colour as ARGB (Android's native format). `None` when
    /// the host doesn't expose one.
    pub color_argb: Option<i32>,
}

/// Parameters for [`CalendarProvider::insert`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InsertCalendarEventParams {
    pub calendar_id: u64,
    pub title: String,
    /// UTC epoch ms the event starts at.
    pub start_ms: i64,
    /// Event length. Providers usually require a non-zero duration.
    pub duration_minutes: u32,
    /// Reminder offset — the event fires a notification this many
    /// minutes before `start_ms`. 0 = no reminder; the provider still
    /// stores the event.
    pub reminder_minutes_before: u32,
    /// IANA timezone id for the provider's `EVENT_TIMEZONE` field.
    pub tz_id: String,
}

/// One event instance from a `query_in_range` lookup. Recurring
/// events expand into multiple rows — one per concrete instance whose
/// start falls within the queried window — matching the way
/// `CalendarContract.Instances` works on Android.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CalendarEventRow {
    pub id: u64,
    pub title: String,
    /// UTC epoch ms the instance starts at.
    pub start_ms: i64,
    /// UTC epoch ms the instance ends at. May equal `start_ms` for
    /// providers that don't store a duration.
    pub end_ms: i64,
    pub all_day: bool,
    pub calendar_id: u64,
}

/// Host-supplied access to the platform's calendar provider.
pub trait CalendarProvider: Send + Sync {
    /// Has the host been granted WRITE access? Implementations that
    /// use a runtime permission (Android `WRITE_CALENDAR`) return the
    /// live permission state; implementations that can't fail to
    /// write (tests, a hypothetical user-owned store) return true.
    fn has_write_permission(&self) -> bool;

    /// All writable calendars the skill can target.
    fn list_calendars(&self) -> Vec<Calendar>;

    /// Insert an event + its reminder row. Returns the event id on
    /// success, `None` otherwise.
    fn insert(&self, params: InsertCalendarEventParams) -> Option<u64>;

    /// Delete an event by id. Cascades to the provider's reminder
    /// rows where applicable (CalendarContract does this
    /// automatically). Returns true if the row existed.
    fn delete(&self, id: u64) -> bool;

    /// Event instances starting in `[start_ms, end_ms)`, ordered by
    /// start time ascending and capped at `limit`. Recurring events
    /// expand to one row per instance in range. Returns an empty Vec
    /// when read permission is missing or the range is empty.
    fn query_in_range(
        &self,
        start_ms: i64,
        end_ms: i64,
        limit: u32,
    ) -> Vec<CalendarEventRow>;
}

/// No-op default used by the CLI engine and tests.
pub struct NullCalendarProvider;

impl CalendarProvider for NullCalendarProvider {
    fn has_write_permission(&self) -> bool {
        false
    }
    fn list_calendars(&self) -> Vec<Calendar> {
        Vec::new()
    }
    fn insert(&self, _params: InsertCalendarEventParams) -> Option<u64> {
        None
    }
    fn delete(&self, _id: u64) -> bool {
        false
    }
    fn query_in_range(
        &self,
        _start_ms: i64,
        _end_ms: i64,
        _limit: u32,
    ) -> Vec<CalendarEventRow> {
        Vec::new()
    }
}

// ── Location ───────────────────────────────────────────────────────────

/// Typed outcome of a location request. `Ok` is the only status with
/// meaningful coordinates; every other status carries zeroed fields so
/// a skill that ignores `status` still gets safe (if useless) numbers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LocationStatus {
    Ok,
    PermissionDenied,
    Unavailable,
    Timeout,
}

impl LocationStatus {
    /// The wire string used in the host-import JSON and the SDK.
    pub fn as_str(self) -> &'static str {
        match self {
            LocationStatus::Ok => "ok",
            LocationStatus::PermissionDenied => "permission_denied",
            LocationStatus::Unavailable => "unavailable",
            LocationStatus::Timeout => "timeout",
        }
    }
}

/// A coarse location fix (or the reason there isn't one).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocationResult {
    pub status: LocationStatus,
    /// Decimal degrees. Valid only when `status == Ok`.
    pub lat: f64,
    pub lon: f64,
    /// Horizontal accuracy estimate in metres.
    pub accuracy_m: f64,
    /// UTC epoch ms the fix was taken. 0 when `status != Ok`.
    pub timestamp_ms: i64,
}

impl LocationResult {
    /// A non-`Ok` result with zeroed coordinates.
    pub fn err(status: LocationStatus) -> Self {
        LocationResult { status, lat: 0.0, lon: 0.0, accuracy_m: 0.0, timestamp_ms: 0 }
    }
}

/// Host-supplied access to the device's coarse location.
pub trait LocationProvider: Send + Sync {
    /// Return a coarse fix. Implementations should return a cached
    /// last-known fix no older than `max_age_ms`, else request a single
    /// fix and give up after `timeout_ms` (returning `Timeout`). Never
    /// blocks longer than `timeout_ms`. Coarse accuracy only.
    fn current(&self, max_age_ms: i64, timeout_ms: i64) -> LocationResult;
}

/// Default provider for hosts without a location implementation, such
/// as the CLI engine. Always `Unavailable`.
pub struct NullLocationProvider;

impl LocationProvider for NullLocationProvider {
    fn current(&self, _max_age_ms: i64, _timeout_ms: i64) -> LocationResult {
        LocationResult::err(LocationStatus::Unavailable)
    }
}

// ── Media services ───────────────────────────────────────────────────────

/// Host-supplied list of which music services this device can play. Returns
/// the canonical ids the host recognises (e.g. `"spotify"`,
/// `"youtube_music"`). The engine treats the ids as opaque; the mapping from
/// id to package/app lives entirely on the host side.
pub trait MediaServicesProvider: Send + Sync {
    /// The services with an app installed here.
    fn installed_services(&self) -> Vec<String>;

    /// The services with no app here that the host plays in the browser
    /// instead, such as Tidal on Linux, which has no app. None by default.
    fn web_services(&self) -> Vec<String> {
        Vec::new()
    }

    /// Every service the host can play: the apps, then the web ones.
    fn available(&self) -> Vec<MediaService> {
        let mut available: Vec<MediaService> = self
            .installed_services()
            .into_iter()
            .map(|id| MediaService { id, web: false })
            .collect();
        for id in self.web_services() {
            if !available.iter().any(|service| service.id == id) {
                available.push(MediaService { id, web: true });
            }
        }
        available
    }
}

/// A music service the host can play, and whether it plays in the browser
/// rather than an app.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MediaService {
    pub id: String,
    pub web: bool,
}

/// Default for hosts without a media implementation (CLI, tests): nothing
/// installed.
pub struct NullMediaServicesProvider;

impl MediaServicesProvider for NullMediaServicesProvider {
    fn installed_services(&self) -> Vec<String> {
        Vec::new()
    }
}

// ── Contacts ───────────────────────────────────────────────────────────

/// One way to reach a person. `service` is a canonical id — "sms",
/// "whatsapp", "telegram" — and `id` is whatever that service addresses
/// them by (a phone number, a handle). Ids are opaque to the engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContactChannel {
    pub service: String,
    pub id: String,
}

/// A person the user could message, and the ways they can be reached.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Contact {
    pub display_name: String,
    pub channels: Vec<ContactChannel>,
}

/// Read-only, **lookup-only** access to the user's address book.
///
/// There is deliberately no "list every contact". A skill asks about a name
/// it already heard the user say and gets back the matches; it can never walk
/// the address book. That matters more here than for any other capability —
/// this is the most sensitive data a skill can reach, and a sandbox that can
/// enumerate contacts *and* make HTTPS calls is the exact shape of a scraper.
pub trait ContactsProvider: Send + Sync {
    /// Whether the host currently holds the platform permission. Skills
    /// should check this before scoring themselves as able to help, so a
    /// refusal costs nothing rather than failing deep in execution.
    fn has_permission(&self) -> bool;

    /// Contacts whose name matches `query`. Matching is the host's business
    /// — it knows about nicknames, given/family name splits and the user's
    /// collation. Implementations should cap what they return; a spoken name
    /// matching hundreds of people is a disambiguation failure, not a list.
    fn lookup(&self, query: &str) -> Vec<Contact>;
}

/// Default for hosts with no address book (CLI, Linux, tests). Reports no
/// permission so skills take their degraded path rather than assuming an
/// empty address book means "no such person".
pub struct NullContactsProvider;

impl ContactsProvider for NullContactsProvider {
    fn has_permission(&self) -> bool {
        false
    }

    fn lookup(&self, _query: &str) -> Vec<Contact> {
        Vec::new()
    }
}

// ── Live conversations ─────────────────────────────────────────────────

/// Conversations the user could be replied into right now.
///
/// Deliberately narrow: display names, nothing else. The frontend reads
/// notifications to know this, and everything it learns doing so stays there
/// — a skill never sees a notification, a message body, or an app package,
/// only who there is a live thread with.
pub trait LiveConversationsProvider: Send + Sync {
    fn names(&self) -> Vec<String>;
}

/// Default for hosts with no notification access (CLI, Linux, tests).
pub struct NullLiveConversationsProvider;

impl LiveConversationsProvider for NullLiveConversationsProvider {
    fn names(&self) -> Vec<String> {
        Vec::new()
    }
}

// ── Local clock ────────────────────────────────────────────────────────

/// Components of the current local datetime, as seen by the host.
///
/// A skill needs this to interpret "today", "next Friday", "on the
/// 27th" relative to the user's timezone — which the skill can't
/// compute itself from `ari::now_ms()` alone because WASM has no TZ
/// database. The host reads its own locale and hands back fully
/// resolved components.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalTimeComponents {
    pub year: i32,
    /// 1..=12
    pub month: u8,
    /// 1..=31
    pub day: u8,
    /// 0..=23
    pub hour: u8,
    /// 0..=59
    pub minute: u8,
    /// 0..=59. Rarely needed but cheap to include.
    pub second: u8,
    /// ISO weekday: 0=Monday..6=Sunday.
    pub weekday: u8,
    /// IANA timezone id (`"Europe/London"`, `"America/New_York"`).
    pub tz_id: String,
}

/// Host-supplied wall-clock reader. Separate from `ari::now_ms()`
/// (which is always UTC epoch ms and needs no host-specific logic)
/// because breaking a timestamp into local components requires the
/// host's TZ database.
pub trait LocalClock: Send + Sync {
    fn now_components(&self) -> LocalTimeComponents;
    fn timezone_id(&self) -> String;
}

/// UTC-only fallback used when the host doesn't supply a real clock.
/// Returns components computed against UTC (so skills still function
/// deterministically in tests), and reports "UTC" as the zone id.
pub struct UtcLocalClock;

impl LocalClock for UtcLocalClock {
    fn now_components(&self) -> LocalTimeComponents {
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        let (year, month, day) = days_to_ymd((secs.div_euclid(86_400)) as i64);
        let tod = secs.rem_euclid(86_400);
        let hour = (tod / 3_600) as u8;
        let minute = ((tod % 3_600) / 60) as u8;
        let second = (tod % 60) as u8;
        // 1970-01-01 was a Thursday → Unix day 0. ISO weekday 3 (Thu).
        // `day_of_week = (unix_day + 3) mod 7`.
        let weekday = ((secs.div_euclid(86_400) + 3).rem_euclid(7)) as u8;
        LocalTimeComponents {
            year,
            month,
            day,
            hour,
            minute,
            second,
            weekday,
            tz_id: "UTC".into(),
        }
    }

    fn timezone_id(&self) -> String {
        "UTC".into()
    }
}

/// Convert a Unix-day count (days since 1970-01-01) to a
/// `(year, month, day)` triple in the proleptic Gregorian calendar.
/// Shamelessly lifted from the "civil_from_days" algorithm in Howard
/// Hinnant's date library — public-domain, branchless, leap-year-safe
/// across the full range of i64 days.
pub(crate) fn days_to_ymd(z: i64) -> (i32, u8, u8) {
    // Shift so day 0 is 0000-03-01 (the "era" boundary — start of a
    // 400-year cycle). Every era has exactly 146_097 days.
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp.wrapping_sub(9) };
    let year = if m <= 2 { y + 1 } else { y };
    (year as i32, m as u8, d as u8)
}

// ── Locale ─────────────────────────────────────────────────────────────

/// Host-supplied access to the user's currently-active language.
///
/// The frontend's settings store is the single source of truth for
/// locale (per the multi-language architecture decision). Engine code
/// that needs to dispatch on language — text normalisers, LLM prompt
/// selection, skill regex filtering — reads through this trait rather
/// than threading a parameter manually.
///
/// Implementations are read on every utterance, so they should be
/// cheap. The host typically caches the latest value via a `StateFlow`
/// or atomic, updated by a background coroutine that watches the
/// settings store.
pub trait LocaleProvider: Send + Sync {
    /// ISO 639-1 lowercase language code (e.g. `"en"`, `"it"`). The
    /// engine treats this as opaque; mapping rules between region
    /// variants ("en-GB" → "en") live on the host side.
    fn current_locale(&self) -> String;
}

/// Default locale provider used when no host has supplied one. Always
/// returns `"en"`. Used by the CLI engine and tests so engine code can
/// call `current_locale()` unconditionally without first checking that
/// a real provider has been wired up.
pub struct EnglishLocaleProvider;

impl LocaleProvider for EnglishLocaleProvider {
    fn current_locale(&self) -> String {
        "en".into()
    }
}

// ── Setting writer ─────────────────────────────────────────────────────

/// Host-backed persistence of a skill's *own* settings (the same store
/// `setting_get` reads). Frontend impls write through to durable,
/// possibly-encrypted storage AND update the in-memory mirror so a later
/// `setting_get` in the same process sees the new value. Scoped to the
/// calling skill's id by the host import — the trait takes `skill_id`
/// explicitly so a single impl serves every skill.
pub trait SettingWriter: Send + Sync {
    /// Persist `value` under `(skill_id, key)`. `is_secret` reflects the
    /// skill manifest's field type (`ConfigFieldType::Secret`) so the host
    /// can route to encrypted vs plain storage. Returns true on success.
    fn set_value(&self, skill_id: &str, key: &str, value: &str, is_secret: bool) -> bool;
}

/// No-op default for CLI/tests: nothing persists.
pub struct NullSettingWriter;

impl SettingWriter for NullSettingWriter {
    fn set_value(&self, _skill_id: &str, _key: &str, _value: &str, _is_secret: bool) -> bool {
        false
    }
}

// ── Authorize (OAuth browser round-trip) ───────────────────────────────

/// Request for [`AuthorizeProvider::authorize`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthorizeInput {
    /// Fully-built authorization URL to open in the system browser.
    pub auth_url: String,
    /// Exact redirect URI the host should expect the browser to return to.
    /// The host MUST validate the inbound redirect's scheme+host+path
    /// against this before returning.
    pub redirect_uri: String,
    /// How long to wait for the redirect before giving up, in milliseconds.
    /// The concrete provider decides behaviour on expiry (close the browser tab,
    /// return `error: "timeout"`, etc.). Callers always pass an explicit value —
    /// the OAuth flow uses 5 minutes (300_000 ms). The `#[serde(default)]` 0 on
    /// the wire-side struct is a last-resort fallback meaning "provider's
    /// discretion"; it is never intentionally sent by the SDK/skill.
    pub timeout_ms: u64,
}

/// Result of an authorize round-trip.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthorizeOutput {
    pub ok: bool,
    /// Callback query params (`code`, `state`, or `error`/`error_description`)
    /// when `ok`. Empty on failure.
    pub params: Vec<(String, String)>,
    /// One of `cancelled`, `timeout`, `no_browser`, `mismatch` on failure.
    pub error: Option<String>,
}

/// Host-supplied browser round-trip. Carries NO OAuth protocol knowledge —
/// it opens `auth_url`, waits for the redirect to `redirect_uri`, and hands
/// back the callback params. The skill builds the URL and interprets `code`.
pub trait AuthorizeProvider: Send + Sync {
    fn authorize(&self, input: AuthorizeInput) -> AuthorizeOutput;
    /// The canonical redirect URI this host intercepts (e.g. the verified
    /// App Link on Android). Skills read it via `ari::oauth_redirect_uri()`
    /// instead of hardcoding a domain. Empty when the host has no browser.
    fn redirect_uri(&self) -> String;
}

/// No-op default: no browser available (CLI/tests).
pub struct NullAuthorizeProvider;

impl AuthorizeProvider for NullAuthorizeProvider {
    fn authorize(&self, _input: AuthorizeInput) -> AuthorizeOutput {
        AuthorizeOutput {
            ok: false,
            params: Vec::new(),
            error: Some("no_browser".to_string()),
        }
    }
    fn redirect_uri(&self) -> String {
        String::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn null_tasks_provider_is_empty() {
        let p = NullTasksProvider;
        assert!(!p.is_provider_installed());
        assert!(p.list_lists().is_empty());
        assert!(p.insert(InsertTaskParams {
            list_id: 1,
            title: "x".into(),
            due_ms: None,
            due_all_day: false,
            tz_id: None,
        })
        .is_none());
        assert!(!p.delete(42));
    }

    #[test]
    fn null_calendar_provider_is_empty() {
        let p = NullCalendarProvider;
        assert!(!p.has_write_permission());
        assert!(p.list_calendars().is_empty());
        assert!(p
            .insert(InsertCalendarEventParams {
                calendar_id: 1,
                title: "x".into(),
                start_ms: 0,
                duration_minutes: 30,
                reminder_minutes_before: 5,
                tz_id: "UTC".into(),
            })
            .is_none());
        assert!(!p.delete(42));
    }


    #[test]
    fn null_setting_writer_reports_failure_with_secret_flag() {
        let w = NullSettingWriter;
        assert_eq!(w.set_value("skill", "k", "v", true), false);
        assert_eq!(w.set_value("skill", "k", "v", false), false);
    }

    #[test]
    fn null_authorize_provider_reports_no_browser() {
        let p = NullAuthorizeProvider;
        let out = p.authorize(AuthorizeInput {
            auth_url: "https://x/authorize".into(),
            redirect_uri: "https://x/cb".into(),
            timeout_ms: 1000,
        });
        assert_eq!(out.ok, false);
        assert_eq!(out.error.as_deref(), Some("no_browser"));
        assert!(out.params.is_empty());
    }

    #[test]
    fn utc_clock_returns_plausible_components() {
        let c = UtcLocalClock.now_components();
        // Anything from 2020 to 2100 is "plausible enough" without
        // hardcoding a timestamp that'd make the test flaky.
        assert!(c.year >= 2020 && c.year <= 2100, "year={}", c.year);
        assert!((1..=12).contains(&c.month), "month={}", c.month);
        assert!((1..=31).contains(&c.day), "day={}", c.day);
        assert!(c.hour <= 23);
        assert!(c.minute <= 59);
        assert!(c.second <= 59);
        assert!(c.weekday <= 6);
        assert_eq!(c.tz_id, "UTC");
    }

    #[test]
    fn utc_clock_weekday_on_known_date() {
        // Not testing "now" (flaky) but the helper on known dates.
        // 1970-01-01 was a Thursday → weekday 3.
        let (_, _, _) = days_to_ymd(0);
        let weekday_1970_01_01 = ((0_i64 + 3).rem_euclid(7)) as u8;
        assert_eq!(weekday_1970_01_01, 3);
        // 2026-04-22 is a Wednesday → weekday 2.
        // Unix day = (2026-04-22) - (1970-01-01).
        let unix_day_2026_04_22 = 20_565_i64; // precomputed
        assert_eq!(days_to_ymd(unix_day_2026_04_22), (2026, 4, 22));
        assert_eq!(((unix_day_2026_04_22 + 3).rem_euclid(7)) as u8, 2);
    }

    #[test]
    fn english_locale_provider_returns_en() {
        assert_eq!(EnglishLocaleProvider.current_locale(), "en");
    }

    #[test]
    fn null_location_provider_is_unavailable() {
        let p = NullLocationProvider;
        let r = p.current(600_000, 5_000);
        assert_eq!(r.status, LocationStatus::Unavailable);
        assert_eq!(r.lat, 0.0);
        assert_eq!(r.lon, 0.0);
        assert_eq!(r.accuracy_m, 0.0);
        assert_eq!(r.timestamp_ms, 0);
    }

    #[test]
    fn null_media_services_provider_is_empty() {
        let p = NullMediaServicesProvider;
        assert!(p.installed_services().is_empty());
        assert!(p.available().is_empty());
    }

    #[test]
    fn available_media_services_are_the_apps_then_the_web_ones() {
        struct Some2;
        impl MediaServicesProvider for Some2 {
            fn installed_services(&self) -> Vec<String> {
                vec!["spotify".into(), "apple_music".into()]
            }
            // An app here as well: it plays in the app.
            fn web_services(&self) -> Vec<String> {
                vec!["tidal".into(), "spotify".into()]
            }
        }
        let service = |id: &str, web| MediaService { id: id.into(), web };
        assert_eq!(
            Some2.available(),
            vec![service("spotify", false), service("apple_music", false), service("tidal", true)]
        );
    }

    #[test]
    fn null_contacts_provider_reports_no_permission_not_no_contacts() {
        // The distinction a skill acts on: "I can't look" is a different
        // answer to the user than "nobody by that name".
        let p = NullContactsProvider;
        assert!(!p.has_permission());
        assert!(p.lookup("gail").is_empty());
    }
}

#[cfg(test)]
mod authorize_provider_tests {
    use super::*;

    #[test]
    fn null_provider_has_empty_redirect_uri() {
        assert_eq!(NullAuthorizeProvider.redirect_uri(), "");
    }
}
