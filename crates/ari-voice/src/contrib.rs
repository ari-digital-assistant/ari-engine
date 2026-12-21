//! Sharing recordings to help train Ari, moved from ari-android's `contrib/`:
//! which capture directories each kind of recording is drawn from, which clips
//! a run sends, and the two calls to the contribution endpoint on heyari.dev.
//!
//! Two steps to send, for the same reason the bug reporter has three: the app
//! never holds a storage credential. A run describes its clips, gets back one
//! pre-signed PUT per file, and writes straight to storage. A key that was
//! never minted cannot be written to, and a URL that was minted expires.
//!
//! The frontend keeps the switches, each capture directory's watermark and the
//! contributor id, and decides when a run happens (Android: every six hours on
//! an unmetered network with the battery not low). [`ContribHost`] is how the
//! engine reads and writes what it keeps.
//!
//! Blocking: callers run it off the main thread.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use reqwest::blocking::Client;
use reqwest::header::CONTENT_TYPE;
use serde_json::{Map, Value};

use crate::pipeline::LogLevel;
use crate::session::captures::{UTTERANCE_DIR, WAKE_ACCEPTED_DIR, WAKE_REJECTED_DIR, WAKE_SILENT_DIR};

const ENDPOINT: &str = "https://heyari.dev/api/contrib";

/// How much one run may send. Generous enough to clear a normal day in a
/// single Wi-Fi window, small enough that a phone that has been offline for a
/// month does not upload 50 MB in one go.
const MAX_CLIPS_PER_RUN: usize = 25;
const MAX_BYTES_PER_RUN: i64 = 8 * 1024 * 1024;

const CONNECT_TIMEOUT: Duration = Duration::from_secs(15);

/// The Android client allowed 30 s per read on a POST and 60 s on an upload,
/// after a 15 s connect. reqwest's blocking client has no per-read timeout, so
/// each whole request gets both.
const POST_TIMEOUT: Duration = Duration::from_secs(45);
const PUT_TIMEOUT: Duration = Duration::from_secs(75);

/// A kind of recording the user can choose to share, and the capture
/// directories it is drawn from.
///
/// There is no conversation category: sharing everything is an umbrella over
/// these three, as keeping everything is over the three capture switches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Category {
    /// Confirmed true positives: the wake fired and the turn was accepted.
    Wake,
    /// Hard negatives. Both directories go under one category because the
    /// difference between them (nobody spoke, or the transcript carried no
    /// name token) is recorded in each clip's sidecar, and a reviewer needs
    /// the sidecar anyway before either can enter a training set.
    FalseTrigger,
    /// What the user said to Ari, and every transcript the recogniser produced.
    Command,
}

impl Category {
    pub const ALL: [Self; 3] = [Self::Wake, Self::FalseTrigger, Self::Command];

    /// The path segment under the contributor's prefix in the bucket, so
    /// renaming one splits a category's corpus in two.
    pub fn slug(self) -> &'static str {
        match self {
            Self::Wake => "wake",
            Self::FalseTrigger => "false-trigger",
            Self::Command => "command",
        }
    }

    pub fn dir_names(self) -> &'static [&'static str] {
        match self {
            Self::Wake => &[WAKE_ACCEPTED_DIR],
            Self::FalseTrigger => &[WAKE_SILENT_DIR, WAKE_REJECTED_DIR],
            Self::Command => &[UTTERANCE_DIR],
        }
    }
}

/// One set of recording choices: which categories it covers. The same shape
/// answers both questions the feature asks, what is being kept and what may be
/// shared. Sharing a category that is not kept is meaningless, so the two are
/// always compared rather than read on their own.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Choices {
    pub wake: bool,
    pub false_trigger: bool,
    pub command: bool,
    pub everything: bool,
}

impl Choices {
    pub fn covers(&self, category: Category) -> bool {
        self.everything
            || match category {
                Category::Wake => self.wake,
                Category::FalseTrigger => self.false_trigger,
                Category::Command => self.command,
            }
    }

    /// Nothing is chosen at all. With nothing shared there is no run to
    /// schedule.
    pub fn is_empty(&self) -> bool {
        !self.wake && !self.false_trigger && !self.command && !self.everything
    }
}

/// What sharing needs from the frontend: the contributor id and each capture
/// directory's watermark, which it keeps, and its log.
pub trait ContribHost {
    /// The contributor's anonymous id, minted and kept the first time it is
    /// asked for. Never the install id bug reports carry: that would tie
    /// somebody's voice to the issues they filed.
    fn contributor_id(&self) -> String;
    /// The newest stem in `dir_name` already dealt with (sent, dropped or
    /// sealed), or `None` when nothing has been.
    fn watermark(&self, dir_name: &str) -> Option<String>;
    fn set_watermark(&self, dir_name: &str, stem: &str);
    /// Something reached the corpus, so there is now something to delete.
    fn shared(&self);
    fn log(&self, level: LogLevel, message: &str);
}

/// What one run did. The frontend tries again early on `Retry` and nothing
/// else.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SweepOutcome {
    /// Nothing is shared, or nothing new was waiting.
    Idle,
    /// This many clips reached the corpus.
    Sent(usize),
    /// The network or the server let us down. Try again next window.
    Retry,
}

/// What became of a request to erase everything a contributor has shared.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeleteOutcome {
    /// The server erased this many files.
    Erased(u64),
    /// The server refused, with its reason, and would refuse again.
    Refused(String),
    /// Network or server trouble.
    Failed(String),
}

/// Send the clips recorded since each directory's watermark in every category
/// both kept and shared, up to a run's limit, and move the watermarks past
/// what went.
pub fn sweep(files_dir: &Path, keep: &Choices, share: &Choices, locale: &str, host: &dyn ContribHost) -> SweepOutcome {
    sweep_to(ENDPOINT, files_dir, keep, share, locale, host)
}

/// Mark everything `enabled` covers that is on disk now as not for sending:
/// each of its directories' watermarks moves to the newest clip there.
///
/// Called the moment a share switch goes on, which is what makes "only
/// recordings made after you agreed" true. Without it the first run would
/// find no watermark and send the whole directory, recorded while the user
/// was keeping but explicitly not sharing.
///
/// It seals on every enable rather than only the first, so switching sharing
/// off and on again does not hand over the clips made in between. The cost is
/// a handful of clips that were waiting to go when the switch was flicked,
/// which is the right way round for this to err.
pub fn seal(files_dir: &Path, enabled: &Choices, host: &dyn ContribHost) {
    for category in Category::ALL.into_iter().filter(|c| enabled.covers(*c)) {
        for dir_name in category.dir_names() {
            let Some(newest) = pending_clips(&files_dir.join(dir_name), None).pop() else { continue };
            host.set_watermark(dir_name, &newest.stem);
            host.log(LogLevel::Info, &format!("sealed {dir_name} at {}", newest.stem));
        }
    }
}

/// Erase everything stored under `contributor_id`. The id is the only
/// credential: whoever holds it can delete that prefix and nothing else,
/// which is what lets somebody delete from a phone they no longer own.
pub fn delete_all(contributor_id: &str) -> DeleteOutcome {
    delete_all_at(ENDPOINT, contributor_id)
}

/// The contributor id `code` stands for, or `None` when it isn't one. Only a
/// lowercase UUID is: that is what a frontend mints and all the bucket
/// accepts. A pasted code keeps whatever case and spacing it came with, and
/// a typo caught here costs the user a message rather than a run of uploads
/// that never arrive.
pub fn parse_contributor_code(code: &str) -> Option<String> {
    let id = code.trim().to_lowercase();
    let groups: Vec<&str> = id.split('-').collect();
    let shaped = groups.iter().map(|g| g.len()).eq([8, 4, 4, 4, 12]);
    let hex = groups.iter().all(|g| g.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));
    (shaped && hex).then_some(id)
}

fn sweep_to(
    endpoint: &str,
    files_dir: &Path,
    keep: &Choices,
    share: &Choices,
    locale: &str,
    host: &dyn ContribHost,
) -> SweepOutcome {
    let categories = contributable(keep, share);
    if categories.is_empty() {
        return SweepOutcome::Idle;
    }
    let contributor_id = host.contributor_id();
    let batches = plan(files_dir, &categories, host);
    if batches.is_empty() {
        return SweepOutcome::Idle;
    }

    let client = http_client();
    let mut sent = 0;
    let mut failed = false;
    for batch in &batches {
        let count = batch.clips.len();
        let dir_name = batch.dir_name;
        let outcome = match &client {
            Ok(client) => send(client, endpoint, &contributor_id, locale, batch),
            Err(error) => Err(error.clone()),
        };
        match outcome {
            Ok(()) => {
                host.set_watermark(dir_name, batch.last_stem());
                host.shared();
                sent += count;
                host.log(LogLevel::Info, &format!("sent {count} clip(s) from {dir_name}"));
            }
            Err(CallError::Refused(reason)) => {
                // The server will say the same thing next time, so step the
                // mark past this batch rather than retrying it for ever.
                // Rate limiting answers 429 and lands on Failed.
                host.set_watermark(dir_name, batch.last_stem());
                host.log(LogLevel::Warn, &format!("dropped {count} clip(s) from {dir_name}: {reason}"));
            }
            Err(CallError::Failed(reason)) => {
                failed = true;
                host.log(LogLevel::Warn, &format!("could not send from {dir_name}: {reason}"));
            }
        }
    }

    if failed {
        SweepOutcome::Retry
    } else if sent > 0 {
        SweepOutcome::Sent(sent)
    } else {
        SweepOutcome::Idle
    }
}

fn delete_all_at(endpoint: &str, contributor_id: &str) -> DeleteOutcome {
    let body = format!(r#"{{"contributorId":{}}}"#, json_string(contributor_id));
    let reply = http_client().and_then(|client| post_json(&client, &format!("{endpoint}/delete"), body));
    match reply {
        Ok(reply) => DeleteOutcome::Erased(reply.and_then(|r| r.get("deleted").and_then(Value::as_u64)).unwrap_or(0)),
        Err(CallError::Refused(reason)) => DeleteOutcome::Refused(reason),
        Err(CallError::Failed(reason)) => DeleteOutcome::Failed(reason),
    }
}

/// The categories that may actually be sent: kept and shared.
///
/// Checked at every run as well as by the frontend's switches on purpose. A
/// share switch left on while its keep switch goes off must not resurrect
/// clips still on disk from when the user was keeping them.
fn contributable(keep: &Choices, share: &Choices) -> Vec<Category> {
    Category::ALL.into_iter().filter(|c| keep.covers(*c) && share.covers(*c)).collect()
}

/// One recording: the audio, its sidecar, and the stem they share.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Clip {
    stem: String,
    audio: PathBuf,
    sidecar: PathBuf,
}

/// Clips in `dir` newer than `watermark`, oldest first, each with the sidecar
/// that shares its stem.
///
/// Stems are fixed-width timestamp prefixes (see `captures::clip_stem`), so a
/// string comparison against the watermark is a comparison of capture times.
/// A clock that jumps backwards can strand a clip below the mark for good,
/// which is acceptable for a corpus that is opportunistic by design. A clip
/// whose sidecar is missing is skipped rather than sent alone: audio with no
/// record of what was heard is not worth a byte of anybody's bandwidth.
fn pending_clips(dir: &Path, watermark: Option<&str>) -> Vec<Clip> {
    let Ok(entries) = fs::read_dir(dir) else { return Vec::new() };
    let mut clips: Vec<Clip> = entries
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "wav"))
        .filter_map(|audio| {
            let stem = audio.file_stem()?.to_string_lossy().into_owned();
            if watermark.is_some_and(|mark| stem.as_str() <= mark) {
                return None;
            }
            let sidecar = dir.join(format!("{stem}.txt"));
            sidecar.is_file().then_some(Clip { stem, audio, sidecar })
        })
        .collect();
    clips.sort_by(|a, b| a.stem.cmp(&b.stem));
    clips
}

/// A run's worth of clips from one capture directory.
#[derive(Debug)]
struct Batch {
    category: Category,
    dir_name: &'static str,
    clips: Vec<Clip>,
}

impl Batch {
    /// What the directory's watermark moves to once the batch is dealt with:
    /// its own last clip, never something recomputed from the directory, so
    /// the mark cannot pass a clip the batch left behind.
    fn last_stem(&self) -> &str {
        self.clips.last().map_or("", |c| c.stem.as_str())
    }

    /// Every file the batch declares: each clip's audio, then its sidecar.
    fn files(&self) -> impl Iterator<Item = &Path> {
        self.clips.iter().flat_map(|c| [c.audio.as_path(), c.sidecar.as_path()])
    }
}

/// What a run sends: one batch for each directory of `categories` with
/// anything new, in order, within the run's limits.
fn plan(files_dir: &Path, categories: &[Category], host: &dyn ContribHost) -> Vec<Batch> {
    let mut slots = MAX_CLIPS_PER_RUN;
    let mut budget = MAX_BYTES_PER_RUN;
    let mut batches = Vec::new();
    for &category in categories {
        for &dir_name in category.dir_names() {
            if slots == 0 || budget <= 0 {
                break;
            }
            let watermark = host.watermark(dir_name);
            let mut clips = Vec::new();
            for clip in pending_clips(&files_dir.join(dir_name), watermark.as_deref()) {
                if slots == 0 {
                    break;
                }
                let size = (file_len(&clip.audio) + file_len(&clip.sidecar)) as i64;
                // Always take one, even an oversized clip, so a single fat
                // recording can never wedge the queue behind it.
                if size > budget && !clips.is_empty() {
                    break;
                }
                clips.push(clip);
                slots -= 1;
                budget -= size;
            }
            if !clips.is_empty() {
                batches.push(Batch { category, dir_name, clips });
            }
        }
    }
    batches
}

/// Why a call to the endpoint or to storage did not go through.
#[derive(Debug, Clone, PartialEq, Eq)]
enum CallError {
    /// Refused, and it would be refused identically next time: a malformed
    /// request, an over-size clip. Retrying wastes the user's battery.
    Refused(String),
    /// Network or server trouble. Worth another go on the next window.
    Failed(String),
}

fn failed(e: reqwest::Error) -> CallError {
    CallError::Failed(format!("request failed: {e}"))
}

/// One pre-signed PUT the server offered, and the file it is for.
#[derive(Debug, PartialEq, Eq)]
struct Upload<'a> {
    url: String,
    content_type: String,
    file: &'a Path,
}

fn send(client: &Client, endpoint: &str, contributor_id: &str, locale: &str, batch: &Batch) -> Result<(), CallError> {
    let reply = post_json(client, endpoint, mint_body(contributor_id, locale, batch))?;
    for upload in uploads(reply, batch)? {
        put(client, &upload)?;
    }
    Ok(())
}

/// The body of `POST /api/contrib`: the category, name and byte count of each
/// file, never the bytes, which go straight to storage on the pre-signed URLs
/// that come back.
///
/// The locale rides along because it is what sorts the corpus: a wake clip is
/// only useful next to the other clips in the same language, and the wake
/// sidecar does not record one. There is deliberately nothing else: no device
/// model, no app version, no install id, and no timestamp beyond the one
/// already in each filename. The contributor id is the only thing tying these
/// clips together, which is the entire point of it.
///
/// Written out by hand to keep the keys in the order the Android client has
/// always sent them, which `serde_json`'s map would sort.
fn mint_body(contributor_id: &str, locale: &str, batch: &Batch) -> String {
    let files: Vec<String> = batch
        .files()
        .map(|file| {
            format!(
                r#"{{"category":{},"name":{},"bytes":{}}}"#,
                json_string(batch.category.slug()),
                json_string(&file_name(file)),
                file_len(file)
            )
        })
        .collect();
    format!(
        r#"{{"contributorId":{},"locale":{},"files":[{}]}}"#,
        json_string(contributor_id),
        json_string(locale),
        files.join(",")
    )
}

/// The pre-signed PUTs in a mint's reply, each matched to the file it is for.
/// A reply that names a file the batch never declared is the server's
/// trouble, not the batch's, so it is worth another go.
fn uploads<'a>(reply: Option<Map<String, Value>>, batch: &'a Batch) -> Result<Vec<Upload<'a>>, CallError> {
    let reply = reply
        .ok_or_else(|| CallError::Failed("the server accepted the batch but offered nowhere to put it".into()))?;
    let offered = reply
        .get("uploads")
        .and_then(Value::as_array)
        .ok_or_else(|| CallError::Failed("the server's reply lists no uploads".into()))?;
    offered
        .iter()
        .map(|entry| {
            let field = |key: &str| {
                entry
                    .get(key)
                    .and_then(Value::as_str)
                    .ok_or_else(|| CallError::Failed(format!("an upload in the server's reply has no {key}")))
            };
            let name = field("name")?;
            let file = batch.files().find(|f| file_name(f) == name).ok_or_else(|| {
                CallError::Failed(format!("the server offered an upload for {name}, which was never sent"))
            })?;
            Ok(Upload { url: field("url")?.to_string(), content_type: field("contentType")?.to_string(), file })
        })
        .collect()
}

/// Straight to storage, never back through the endpoint.
///
/// The byte count was signed into the URL, so a file that changed since the
/// mint is refused by storage rather than stored truncated. One evicted since
/// the mint cannot be read, and the batch goes again next run without it.
///
/// Storage that is down, slow or busy (5xx, 408, 429) leaves the batch for
/// the next run, as the endpoint's own trouble does; only a refusal that
/// would come back the same drops it.
fn put(client: &Client, upload: &Upload) -> Result<(), CallError> {
    let name = file_name(upload.file);
    let bytes = fs::read(upload.file).map_err(|e| CallError::Failed(format!("could not read {name}: {e}")))?;
    let response = client
        .put(&upload.url)
        .header(CONTENT_TYPE, &upload.content_type)
        .timeout(PUT_TIMEOUT)
        .body(bytes)
        .send()
        .map_err(failed)?;
    let status = response.status().as_u16();
    if (200..300).contains(&status) {
        return Ok(());
    }
    if status == 408 || status == 429 || status >= 500 {
        return Err(CallError::Failed(format!("storage couldn't take {name} ({status})")));
    }
    Err(CallError::Refused(format!("upload of {name} refused ({status})")))
}

/// `Ok(None)` when the server answered with no body. A 4xx is the request's
/// own fault and would be refused identically next time, so it is
/// [`CallError::Refused`] rather than something to retry.
fn post_json(client: &Client, url: &str, body: String) -> Result<Option<Map<String, Value>>, CallError> {
    let response = client
        .post(url)
        .header(CONTENT_TYPE, "application/json; charset=utf-8")
        .timeout(POST_TIMEOUT)
        .body(body)
        .send()
        .map_err(failed)?;
    let status = response.status().as_u16();
    // Rate limiting is the one 4xx worth coming back for: the request is fine,
    // there has just been too much of it today.
    if status == 429 {
        return Err(CallError::Failed("the contribution service is rate limiting".into()));
    }
    if (400..500).contains(&status) {
        return Err(CallError::Refused(refusal_reason(&response.text().unwrap_or_default())));
    }
    if !(200..300).contains(&status) {
        return Err(CallError::Failed(format!("the contribution service is unavailable ({status})")));
    }
    let text = response.text().map_err(failed)?;
    if text.trim().is_empty() {
        return Ok(None);
    }
    serde_json::from_str(&text)
        .map(Some)
        .map_err(|e| CallError::Failed(format!("the contribution service sent an unreadable reply: {e}")))
}

/// The server's own words for a refusal (`{"error": "..."}`), or a generic
/// line when it gave none.
fn refusal_reason(body: &str) -> String {
    serde_json::from_str::<Map<String, Value>>(body)
        .ok()
        .and_then(|reply| reply.get("error").and_then(Value::as_str).map(str::to_string))
        .filter(|reason| !reason.trim().is_empty())
        .unwrap_or_else(|| "the contribution was refused".to_string())
}

/// A client trusting the bundled webpki-roots CA set, as every other reqwest
/// client in the engine does: reqwest's own `rustls` setup needs JNI
/// initialisation on Android before its first handshake (`cloud_stt` and
/// `ari-skill-loader`'s `tls.rs` have the full story). The `ring` provider is
/// pinned because two providers are linked into the binary and rustls refuses
/// to pick between them.
fn http_client() -> Result<Client, CallError> {
    let mut roots = rustls::RootCertStore::empty();
    roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    let tls = rustls::ClientConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider()))
        .with_safe_default_protocol_versions()
        .expect("rustls ring provider supports TLS 1.2 + 1.3")
        .with_root_certificates(roots)
        .with_no_client_auth();
    Client::builder().use_preconfigured_tls(tls).connect_timeout(CONNECT_TIMEOUT).build().map_err(failed)
}

fn json_string(s: &str) -> String {
    Value::from(s).to_string()
}

fn file_name(path: &Path) -> String {
    path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

/// Zero for a file that has gone, as Java's `File.length()` gave.
fn file_len(path: &Path) -> u64 {
    fs::metadata(path).map(|m| m.len()).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::captures::clip_stem;
    use std::cell::{Cell, RefCell};
    use std::collections::HashMap;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;
    use std::thread;

    const ID: &str = "8b1d4e70-9c2a-4f31-8e55-0d6a7b9c1e23";

    /// An endpoint nobody listens on: a run that reaches the network here
    /// fails, which is how a test proves it never did.
    fn nowhere() -> String {
        let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        format!("http://127.0.0.1:{port}/api/contrib")
    }

    #[derive(Default)]
    struct FakeHost {
        watermarks: RefCell<HashMap<String, String>>,
        asked_for_id: Cell<bool>,
        shared: Cell<bool>,
        logs: RefCell<Vec<String>>,
    }

    impl FakeHost {
        fn with_watermark(dir_name: &str, stem: &str) -> Self {
            let host = Self::default();
            host.set_watermark(dir_name, stem);
            host
        }

        fn mark(&self, dir_name: &str) -> Option<String> {
            self.watermarks.borrow().get(dir_name).cloned()
        }
    }

    impl ContribHost for FakeHost {
        fn contributor_id(&self) -> String {
            self.asked_for_id.set(true);
            ID.to_string()
        }
        fn watermark(&self, dir_name: &str) -> Option<String> {
            self.mark(dir_name)
        }
        fn set_watermark(&self, dir_name: &str, stem: &str) {
            self.watermarks.borrow_mut().insert(dir_name.to_string(), stem.to_string());
        }
        fn shared(&self) {
            self.shared.set(true);
        }
        fn log(&self, _: LogLevel, message: &str) {
            self.logs.borrow_mut().push(message.to_string());
        }
    }

    /// A clip and sidecar pair as the capture stores write them.
    fn clip(dir: &Path, timestamp_ms: i64, slug: &str) -> String {
        clip_sized(dir, timestamp_ms, slug, 64)
    }

    fn clip_sized(dir: &Path, timestamp_ms: i64, slug: &str, audio_bytes: u64) -> String {
        fs::create_dir_all(dir).unwrap();
        let stem = clip_stem("wake", timestamp_ms, slug);
        fs::File::create(dir.join(format!("{stem}.wav"))).unwrap().set_len(audio_bytes).unwrap();
        fs::write(dir.join(format!("{stem}.txt")), "when: whenever\n").unwrap();
        stem
    }

    fn stems(clips: &[Clip]) -> Vec<String> {
        clips.iter().map(|c| c.stem.clone()).collect()
    }

    const WAKE: Choices = Choices { wake: true, false_trigger: false, command: false, everything: false };
    const FALSE_TRIGGER: Choices = Choices { wake: false, false_trigger: true, command: false, everything: false };
    const COMMAND: Choices = Choices { wake: false, false_trigger: false, command: true, everything: false };
    const EVERYTHING: Choices = Choices { wake: false, false_trigger: false, command: false, everything: true };

    // Which clips are waiting.

    #[test]
    fn no_watermark_offers_every_clip_oldest_first() {
        let dir = tempfile::tempdir().unwrap();
        let third = clip(dir.path(), 3_000, "silent");
        let first = clip(dir.path(), 1_000, "silent");
        let second = clip(dir.path(), 2_000, "silent");

        assert_eq!(stems(&pending_clips(dir.path(), None)), [first, second, third]);
    }

    #[test]
    fn a_watermark_excludes_itself_and_everything_older() {
        let dir = tempfile::tempdir().unwrap();
        clip(dir.path(), 1_000, "silent");
        let mark = clip(dir.path(), 2_000, "silent");
        let newer = clip(dir.path(), 3_000, "silent");

        assert_eq!(stems(&pending_clips(dir.path(), Some(&mark))), [newer]);
    }

    #[test]
    fn a_watermark_newer_than_everything_on_disk_offers_nothing() {
        let dir = tempfile::tempdir().unwrap();
        clip(dir.path(), 1_000, "silent");
        let mark = clip(dir.path(), 2_000, "silent");

        assert_eq!(pending_clips(dir.path(), Some(&mark)), []);
    }

    #[test]
    fn audio_with_no_sidecar_is_skipped_rather_than_sent_alone() {
        let dir = tempfile::tempdir().unwrap();
        let orphan = clip_stem("wake", 1_000, "silent");
        fs::write(dir.path().join(format!("{orphan}.wav")), [0u8; 64]).unwrap();
        let whole = clip(dir.path(), 2_000, "silent");

        assert_eq!(stems(&pending_clips(dir.path(), None)), [whole]);
    }

    #[test]
    fn a_sidecar_with_no_audio_is_not_a_clip() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join(format!("{}.txt", clip_stem("wake", 1_000, "silent"))), "when: whenever\n").unwrap();

        assert_eq!(pending_clips(dir.path(), None), []);
    }

    #[test]
    fn a_directory_that_was_never_created_offers_nothing() {
        let base = tempfile::tempdir().unwrap();

        assert_eq!(pending_clips(&base.path().join(UTTERANCE_DIR), None), []);
    }

    #[test]
    fn each_clip_carries_the_two_files_that_share_its_stem() {
        let dir = tempfile::tempdir().unwrap();
        let stem = clip(dir.path(), 5_000, "answered");

        assert_eq!(
            pending_clips(dir.path(), None),
            [Clip {
                stem: stem.clone(),
                audio: dir.path().join(format!("{stem}.wav")),
                sidecar: dir.path().join(format!("{stem}.txt")),
            }]
        );
    }

    // Categories and choices.

    #[test]
    fn false_trigger_draws_on_both_the_silent_and_the_quarantined_directory() {
        assert_eq!(Category::FalseTrigger.dir_names(), ["wake-captures", "wake-captures-rejected"]);
        assert_eq!(Category::Wake.dir_names(), ["wake-captures-accepted"]);
        assert_eq!(Category::Command.dir_names(), ["utterance-captures"]);
    }

    #[test]
    fn the_slugs_are_the_buckets_path_segments() {
        assert_eq!(Category::ALL.map(Category::slug), ["wake", "false-trigger", "command"]);
    }

    #[test]
    fn everything_covers_every_category_and_nothing_covers_none() {
        assert!(Category::ALL.iter().all(|c| EVERYTHING.covers(*c)));
        assert!(Category::ALL.iter().all(|c| !Choices::default().covers(*c)));
        assert!(WAKE.covers(Category::Wake));
        assert!(!WAKE.covers(Category::FalseTrigger));
        assert!(!WAKE.covers(Category::Command));
    }

    #[test]
    fn only_no_choice_at_all_is_empty() {
        assert!(Choices::default().is_empty());
        for choices in [WAKE, FALSE_TRIGGER, COMMAND, EVERYTHING] {
            assert!(!choices.is_empty(), "{choices:?}");
        }
    }

    #[test]
    fn a_category_is_contributable_only_when_it_is_both_kept_and_shared() {
        let keep = Choices { wake: true, false_trigger: true, ..Choices::default() };
        let share = Choices { false_trigger: true, command: true, ..Choices::default() };

        assert_eq!(contributable(&keep, &share), [Category::FalseTrigger]);
    }

    #[test]
    fn keeping_everything_makes_any_shared_category_contributable() {
        let share = Choices { wake: true, command: true, ..Choices::default() };

        assert_eq!(contributable(&EVERYTHING, &share), [Category::Wake, Category::Command]);
    }

    #[test]
    fn sharing_everything_still_only_sends_what_is_being_kept() {
        assert_eq!(contributable(&COMMAND, &EVERYTHING), [Category::Command]);
    }

    #[test]
    fn nothing_kept_means_nothing_to_contribute_however_much_is_shared() {
        let share = Choices { wake: true, false_trigger: true, command: true, everything: true };

        assert_eq!(contributable(&Choices::default(), &share), []);
    }

    // Sealing.

    #[test]
    fn sealing_at_the_newest_clip_leaves_only_later_ones_to_send() {
        let base = tempfile::tempdir().unwrap();
        let dir = base.path().join(WAKE_SILENT_DIR);
        clip(&dir, 1_000, "silent");
        let newest = clip(&dir, 2_000, "silent");
        let host = FakeHost::default();

        seal(base.path(), &FALSE_TRIGGER, &host);

        assert_eq!(host.mark(WAKE_SILENT_DIR), Some(newest.clone()));
        assert_eq!(pending_clips(&dir, Some(&newest)), []);
        let after_consent = clip(&dir, 3_000, "silent");
        assert_eq!(stems(&pending_clips(&dir, Some(&newest))), [after_consent]);
    }

    #[test]
    fn an_empty_directory_has_nothing_to_seal_so_the_next_clip_still_goes() {
        let base = tempfile::tempdir().unwrap();
        fs::create_dir_all(base.path().join(WAKE_ACCEPTED_DIR)).unwrap();
        let host = FakeHost::default();

        seal(base.path(), &WAKE, &host);

        assert_eq!(host.mark(WAKE_ACCEPTED_DIR), None);
        let first = clip(&base.path().join(WAKE_ACCEPTED_DIR), 1_000, "accepted");
        assert_eq!(stems(&pending_clips(&base.path().join(WAKE_ACCEPTED_DIR), None)), [first]);
    }

    #[test]
    fn sealing_covers_only_the_switch_that_went_on() {
        let base = tempfile::tempdir().unwrap();
        let silent = clip(&base.path().join(WAKE_SILENT_DIR), 1_000, "silent");
        let rejected = clip(&base.path().join(WAKE_REJECTED_DIR), 2_000, "rejected");
        clip(&base.path().join(WAKE_ACCEPTED_DIR), 3_000, "accepted");
        clip(&base.path().join(UTTERANCE_DIR), 4_000, "answered");
        let host = FakeHost::default();

        seal(base.path(), &FALSE_TRIGGER, &host);

        assert_eq!(
            *host.watermarks.borrow(),
            HashMap::from([(WAKE_SILENT_DIR.to_string(), silent), (WAKE_REJECTED_DIR.to_string(), rejected)])
        );
    }

    #[test]
    fn sealing_everything_seals_all_four_directories() {
        let base = tempfile::tempdir().unwrap();
        for (i, dir) in [WAKE_SILENT_DIR, WAKE_REJECTED_DIR, WAKE_ACCEPTED_DIR, UTTERANCE_DIR].into_iter().enumerate() {
            clip(&base.path().join(dir), 1_000 + i as i64, "x");
        }
        let host = FakeHost::default();

        seal(base.path(), &EVERYTHING, &host);

        assert_eq!(host.watermarks.borrow().len(), 4);
    }

    #[test]
    fn sealing_again_moves_the_mark_past_clips_made_while_sharing_was_off() {
        let base = tempfile::tempdir().unwrap();
        let dir = base.path().join(UTTERANCE_DIR);
        let host = FakeHost::with_watermark(UTTERANCE_DIR, &clip(&dir, 1_000, "answered"));
        let while_off = clip(&dir, 2_000, "answered");

        seal(base.path(), &COMMAND, &host);

        assert_eq!(host.mark(UTTERANCE_DIR), Some(while_off));
    }

    // What a run picks.

    #[test]
    fn a_run_takes_one_batch_per_directory_in_category_order() {
        let base = tempfile::tempdir().unwrap();
        let command = clip(&base.path().join(UTTERANCE_DIR), 1_000, "answered");
        let rejected = clip(&base.path().join(WAKE_REJECTED_DIR), 2_000, "rejected");
        let silent = clip(&base.path().join(WAKE_SILENT_DIR), 3_000, "silent");
        let accepted = clip(&base.path().join(WAKE_ACCEPTED_DIR), 4_000, "accepted");

        let batches = plan(base.path(), &Category::ALL, &FakeHost::default());

        let picked: Vec<(Category, &str, Vec<String>)> =
            batches.iter().map(|b| (b.category, b.dir_name, stems(&b.clips))).collect();
        assert_eq!(
            picked,
            [
                (Category::Wake, WAKE_ACCEPTED_DIR, vec![accepted]),
                (Category::FalseTrigger, WAKE_SILENT_DIR, vec![silent]),
                (Category::FalseTrigger, WAKE_REJECTED_DIR, vec![rejected]),
                (Category::Command, UTTERANCE_DIR, vec![command]),
            ]
        );
    }

    #[test]
    fn a_run_reads_each_directorys_own_watermark() {
        let base = tempfile::tempdir().unwrap();
        let dir = base.path().join(UTTERANCE_DIR);
        let host = FakeHost::with_watermark(UTTERANCE_DIR, &clip(&dir, 1_000, "answered"));
        let newer = clip(&dir, 2_000, "answered");
        let silent = clip(&base.path().join(WAKE_SILENT_DIR), 500, "silent");

        let batches = plan(base.path(), &[Category::FalseTrigger, Category::Command], &host);

        assert_eq!(batches.iter().map(|b| stems(&b.clips)).collect::<Vec<_>>(), [vec![silent], vec![newer]]);
    }

    #[test]
    fn a_run_sends_at_most_25_clips_across_directories() {
        let base = tempfile::tempdir().unwrap();
        for i in 0..20 {
            clip(&base.path().join(WAKE_ACCEPTED_DIR), i, "accepted");
            clip(&base.path().join(UTTERANCE_DIR), i, "answered");
        }

        let batches = plan(base.path(), &[Category::Wake, Category::Command], &FakeHost::default());

        assert_eq!(batches.iter().map(|b| b.clips.len()).collect::<Vec<_>>(), [20, 5]);
        assert_eq!(batches[1].last_stem(), clip_stem("wake", 4, "answered"));
    }

    #[test]
    fn a_run_stops_taking_from_a_directory_past_8_mib() {
        let base = tempfile::tempdir().unwrap();
        let dir = base.path().join(UTTERANCE_DIR);
        let first = clip_sized(&dir, 1_000, "answered", 3 * 1024 * 1024);
        let second = clip_sized(&dir, 2_000, "answered", 3 * 1024 * 1024);
        clip_sized(&dir, 3_000, "answered", 3 * 1024 * 1024);

        let batches = plan(base.path(), &[Category::Command], &FakeHost::default());

        assert_eq!(batches.iter().map(|b| stems(&b.clips)).collect::<Vec<_>>(), [vec![first, second]]);
    }

    #[test]
    fn an_oversized_clip_still_goes_alone_so_it_cannot_wedge_the_queue() {
        let base = tempfile::tempdir().unwrap();
        let dir = base.path().join(UTTERANCE_DIR);
        let fat = clip_sized(&dir, 1_000, "answered", 9 * 1024 * 1024);
        clip(&dir, 2_000, "answered");

        let batches = plan(base.path(), &[Category::Command], &FakeHost::default());

        assert_eq!(batches.iter().map(|b| stems(&b.clips)).collect::<Vec<_>>(), [vec![fat]]);
    }

    #[test]
    fn a_spent_budget_takes_nothing_from_later_directories() {
        let base = tempfile::tempdir().unwrap();
        clip_sized(&base.path().join(WAKE_ACCEPTED_DIR), 1_000, "accepted", 9 * 1024 * 1024);
        clip(&base.path().join(UTTERANCE_DIR), 2_000, "answered");

        let batches = plan(base.path(), &[Category::Wake, Category::Command], &FakeHost::default());

        assert_eq!(batches.iter().map(|b| b.dir_name).collect::<Vec<_>>(), [WAKE_ACCEPTED_DIR]);
    }

    #[test]
    fn a_directory_with_budget_left_always_gets_its_first_clip() {
        let base = tempfile::tempdir().unwrap();
        let six = clip_sized(&base.path().join(WAKE_ACCEPTED_DIR), 1_000, "accepted", 6 * 1024 * 1024);
        let five = clip_sized(&base.path().join(UTTERANCE_DIR), 2_000, "answered", 5 * 1024 * 1024);

        let batches = plan(base.path(), &[Category::Wake, Category::Command], &FakeHost::default());

        assert_eq!(batches.iter().map(|b| stems(&b.clips)).collect::<Vec<_>>(), [vec![six], vec![five]]);
    }

    // The mint request.

    fn batch(base: &Path, category: Category, clips: &[(&str, i64, u64)]) -> Batch {
        let dir_name = category.dir_names()[0];
        let dir = base.join(dir_name);
        for &(slug, at, audio_bytes) in clips {
            clip_sized(&dir, at, slug, audio_bytes);
        }
        Batch { category, dir_name, clips: pending_clips(&dir, None) }
    }

    #[test]
    fn the_body_is_the_bytes_android_has_always_sent() {
        let base = tempfile::tempdir().unwrap();
        let batch = batch(base.path(), Category::FalseTrigger, &[("silent", 9, 128)]);

        assert_eq!(
            mint_body(ID, "en", &batch),
            format!(
                r#"{{"contributorId":"{ID}","locale":"en","files":[{{"category":"false-trigger","name":"wake-00000000000000009-silent.wav","bytes":128}},{{"category":"false-trigger","name":"wake-00000000000000009-silent.txt","bytes":15}}]}}"#
            )
        );
    }

    #[test]
    fn the_body_names_the_contributor_and_the_language() {
        let base = tempfile::tempdir().unwrap();
        let batch = batch(base.path(), Category::Wake, &[("accepted", 1, 64)]);

        let json: Value = serde_json::from_str(&mint_body(ID, "it", &batch)).unwrap();

        assert_eq!(json["contributorId"], ID);
        assert_eq!(json["locale"], "it");
    }

    #[test]
    fn several_clips_are_listed_in_the_order_they_are_sent() {
        let base = tempfile::tempdir().unwrap();
        let batch = batch(base.path(), Category::Command, &[("answered", 2, 20), ("answered", 1, 10)]);

        let json: Value = serde_json::from_str(&mint_body(ID, "en", &batch)).unwrap();

        let files: Vec<(&str, &str, u64)> = json["files"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| (f["category"].as_str().unwrap(), f["name"].as_str().unwrap(), f["bytes"].as_u64().unwrap()))
            .collect();
        assert_eq!(
            files,
            [
                ("command", "wake-00000000000000001-answered.wav", 10),
                ("command", "wake-00000000000000001-answered.txt", 15),
                ("command", "wake-00000000000000002-answered.wav", 20),
                ("command", "wake-00000000000000002-answered.txt", 15),
            ]
        );
    }

    #[test]
    fn nothing_identifying_the_device_or_the_install_goes_on_the_wire() {
        let base = tempfile::tempdir().unwrap();
        let batch = batch(base.path(), Category::Wake, &[("accepted", 1, 64)]);

        let json: Map<String, Value> = serde_json::from_str(&mint_body(ID, "en", &batch)).unwrap();

        let keys = |object: &Map<String, Value>| {
            let mut keys: Vec<String> = object.keys().cloned().collect();
            keys.sort();
            keys
        };
        assert_eq!(keys(&json), ["contributorId", "files", "locale"]);
        assert_eq!(keys(json["files"][0].as_object().unwrap()), ["bytes", "category", "name"]);
    }

    #[test]
    fn strings_on_the_wire_are_escaped() {
        assert_eq!(json_string(r#"a"b\c"#), r#""a\"b\\c""#);
    }

    // Reading the mint's reply.

    fn reply(json: &str) -> Option<Map<String, Value>> {
        Some(serde_json::from_str(json).unwrap())
    }

    #[test]
    fn each_offered_upload_is_matched_to_its_file() {
        let base = tempfile::tempdir().unwrap();
        let batch = batch(base.path(), Category::Wake, &[("accepted", 1, 64)]);
        let wav = &batch.clips[0].audio;
        let txt = &batch.clips[0].sidecar;

        let offered = uploads(
            reply(
                r#"{"uploads":[
                    {"name":"wake-00000000000000001-accepted.txt","url":"https://s/t","contentType":"text/plain"},
                    {"name":"wake-00000000000000001-accepted.wav","url":"https://s/w","contentType":"audio/wav"}]}"#,
            ),
            &batch,
        )
        .unwrap();

        assert_eq!(
            offered,
            [
                Upload { url: "https://s/t".into(), content_type: "text/plain".into(), file: txt },
                Upload { url: "https://s/w".into(), content_type: "audio/wav".into(), file: wav },
            ]
        );
    }

    #[test]
    fn a_reply_that_cannot_be_acted_on_is_worth_another_go() {
        let base = tempfile::tempdir().unwrap();
        let batch = batch(base.path(), Category::Wake, &[("accepted", 1, 64)]);

        for (answer, reason) in [
            (None, "the server accepted the batch but offered nowhere to put it"),
            (reply(r#"{"files":[]}"#), "the server's reply lists no uploads"),
            (
                reply(r#"{"uploads":[{"name":"other.wav","url":"u","contentType":"audio/wav"}]}"#),
                "the server offered an upload for other.wav, which was never sent",
            ),
            (
                reply(r#"{"uploads":[{"name":"wake-00000000000000001-accepted.wav","contentType":"audio/wav"}]}"#),
                "an upload in the server's reply has no url",
            ),
        ] {
            assert_eq!(uploads(answer, &batch), Err(CallError::Failed(reason.into())));
        }
    }

    #[test]
    fn a_refusal_carries_the_servers_reason_or_a_generic_one() {
        assert_eq!(refusal_reason(r#"{"error":"clip too large"}"#), "clip too large");
        assert_eq!(refusal_reason(r#"{"error":"  "}"#), "the contribution was refused");
        assert_eq!(refusal_reason("<html>Bad Request</html>"), "the contribution was refused");
        assert_eq!(refusal_reason(""), "the contribution was refused");
    }

    // Contributor codes.

    #[test]
    fn a_code_is_taken_trimmed_and_lowercased() {
        assert_eq!(parse_contributor_code(&format!("  {}\n", ID.to_uppercase())), Some(ID.to_string()));
        assert_eq!(parse_contributor_code(ID), Some(ID.to_string()));
    }

    #[test]
    fn anything_but_a_uuid_is_not_a_code() {
        for code in [
            "",
            "not a code",
            "8b1d4e70-9c2a-4f31-8e55-0d6a7b9c1e2",
            "8b1d4e70-9c2a-4f31-8e55-0d6a7b9c1e234",
            "8b1d4e709c2a4f318e550d6a7b9c1e23",
            "8b1d4e70-9c2a-4f31-8e55-0d6a7b9c1e2g",
            "{8b1d4e70-9c2a-4f31-8e55-0d6a7b9c1e23}",
            "8b1d4e70-9c2a-4f31-8e55-0d6a-7b9c1e23",
            "8b1d4e70 9c2a 4f31 8e55 0d6a7b9c1e23",
        ] {
            assert_eq!(parse_contributor_code(code), None, "{code}");
        }
    }

    // Against a server on localhost.

    #[derive(Debug)]
    struct Request {
        head: String,
        body: Vec<u8>,
    }

    fn header(head: &str, name: &str) -> Option<String> {
        head.lines().find_map(|l| {
            let (key, value) = l.split_once(':')?;
            key.eq_ignore_ascii_case(name).then(|| value.trim().to_string())
        })
    }

    impl Request {
        fn line(&self) -> &str {
            self.head.lines().next().unwrap_or("")
        }

        fn header(&self, name: &str) -> Option<String> {
            header(&self.head, name)
        }

        fn json(&self) -> Value {
            serde_json::from_slice(&self.body).unwrap()
        }
    }

    struct Server {
        listener: TcpListener,
    }

    impl Server {
        fn new() -> Self {
            Self { listener: TcpListener::bind("127.0.0.1:0").unwrap() }
        }

        fn url(&self, path: &str) -> String {
            format!("http://{}{path}", self.listener.local_addr().unwrap())
        }

        /// Answers one request per reply, in turn, and hands back the
        /// requests as they arrived.
        fn answer(self, replies: Vec<(&'static str, String)>) -> thread::JoinHandle<Vec<Request>> {
            thread::spawn(move || {
                replies
                    .into_iter()
                    .map(|(status, reply)| {
                        let (mut stream, _) = self.listener.accept().unwrap();
                        let mut reader = BufReader::new(stream.try_clone().unwrap());
                        let mut head = String::new();
                        loop {
                            let mut line = String::new();
                            reader.read_line(&mut line).unwrap();
                            if line == "\r\n" {
                                break;
                            }
                            head.push_str(&line);
                        }
                        let length: usize = header(&head, "content-length").map_or(0, |v| v.parse().unwrap());
                        let mut body = vec![0; length];
                        reader.read_exact(&mut body).unwrap();
                        write!(
                            stream,
                            "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                            reply.len()
                        )
                        .unwrap();
                        Request { head, body }
                    })
                    .collect()
            })
        }
    }

    /// A mint reply offering a PUT on `server` for each of `names`.
    fn offer(server: &Server, names: &[&str]) -> String {
        let uploads: Vec<Value> = names
            .iter()
            .map(|name| {
                serde_json::json!({"name": name, "url": server.url(&format!("/bucket/{name}")), "contentType": "audio/wav"})
            })
            .collect();
        serde_json::json!({ "uploads": uploads }).to_string()
    }

    #[test]
    fn a_run_mints_puts_every_file_and_moves_the_watermark() {
        let base = tempfile::tempdir().unwrap();
        let stem = clip(&base.path().join(UTTERANCE_DIR), 1_000, "answered");
        let (wav, txt) = (format!("{stem}.wav"), format!("{stem}.txt"));
        let server = Server::new();
        let endpoint = server.url("/api/contrib");
        let replies = vec![("200 OK", offer(&server, &[&wav, &txt])), ("200 OK", String::new()), ("200 OK", String::new())];
        let requests = server.answer(replies);
        let host = FakeHost::default();

        let outcome = sweep_to(&endpoint, base.path(), &COMMAND, &COMMAND, "en", &host);

        assert_eq!(outcome, SweepOutcome::Sent(1));
        assert_eq!(host.mark(UTTERANCE_DIR), Some(stem.clone()));
        assert!(host.shared.get());
        let requests = requests.join().unwrap();
        assert_eq!(requests[0].line(), "POST /api/contrib HTTP/1.1");
        assert_eq!(requests[0].header("content-type").as_deref(), Some("application/json; charset=utf-8"));
        assert_eq!(requests[0].json()["files"][0]["name"], wav);
        assert_eq!(requests[1].line(), format!("PUT /bucket/{wav} HTTP/1.1"));
        assert_eq!(requests[1].header("content-type").as_deref(), Some("audio/wav"));
        assert_eq!(requests[1].header("content-length").as_deref(), Some("64"));
        assert_eq!(requests[1].body, vec![0; 64]);
        assert_eq!(requests[2].line(), format!("PUT /bucket/{txt} HTTP/1.1"));
        assert_eq!(requests[2].body, b"when: whenever\n");
        assert_eq!(*host.logs.borrow(), ["sent 1 clip(s) from utterance-captures"]);
    }

    #[test]
    fn a_batch_the_server_refuses_is_dropped_and_not_tried_again() {
        let base = tempfile::tempdir().unwrap();
        let stem = clip(&base.path().join(UTTERANCE_DIR), 1_000, "answered");
        let server = Server::new();
        let endpoint = server.url("/api/contrib");
        let requests = server.answer(vec![("400 Bad Request", r#"{"error":"clip too large"}"#.into())]);
        let host = FakeHost::default();

        let outcome = sweep_to(&endpoint, base.path(), &COMMAND, &COMMAND, "en", &host);

        assert_eq!(outcome, SweepOutcome::Idle);
        assert_eq!(host.mark(UTTERANCE_DIR), Some(stem));
        assert!(!host.shared.get());
        assert_eq!(*host.logs.borrow(), ["dropped 1 clip(s) from utterance-captures: clip too large"]);
        requests.join().unwrap();
    }

    #[test]
    fn an_upload_storage_refuses_drops_the_batch() {
        let base = tempfile::tempdir().unwrap();
        let stem = clip(&base.path().join(UTTERANCE_DIR), 1_000, "answered");
        let wav = format!("{stem}.wav");
        let server = Server::new();
        let endpoint = server.url("/api/contrib");
        let replies = vec![("200 OK", offer(&server, &[&wav])), ("403 Forbidden", String::new())];
        let requests = server.answer(replies);
        let host = FakeHost::default();

        let outcome = sweep_to(&endpoint, base.path(), &COMMAND, &COMMAND, "en", &host);

        assert_eq!(outcome, SweepOutcome::Idle);
        assert_eq!(host.mark(UTTERANCE_DIR), Some(stem));
        assert!(!host.shared.get());
        assert_eq!(
            *host.logs.borrow(),
            [format!("dropped 1 clip(s) from utterance-captures: upload of {wav} refused (403)")]
        );
        requests.join().unwrap();
    }

    #[test]
    fn storage_that_is_down_or_busy_leaves_the_batch_for_next_time() {
        for status in ["408 Request Timeout", "429 Too Many Requests", "500 Internal Server Error", "503 Service Unavailable"] {
            let base = tempfile::tempdir().unwrap();
            let stem = clip(&base.path().join(UTTERANCE_DIR), 1_000, "answered");
            let wav = format!("{stem}.wav");
            let server = Server::new();
            let endpoint = server.url("/api/contrib");
            let replies = vec![("200 OK", offer(&server, &[&wav])), (status, String::new())];
            let requests = server.answer(replies);
            let host = FakeHost::default();

            let outcome = sweep_to(&endpoint, base.path(), &COMMAND, &COMMAND, "en", &host);

            assert_eq!(outcome, SweepOutcome::Retry, "{status}");
            assert_eq!(host.mark(UTTERANCE_DIR), None, "{status}");
            assert!(!host.shared.get(), "{status}");
            requests.join().unwrap();
        }
    }

    #[test]
    fn rate_limiting_and_server_errors_leave_the_batch_for_next_time() {
        for status in ["429 Too Many Requests", "500 Internal Server Error", "503 Service Unavailable"] {
            let base = tempfile::tempdir().unwrap();
            clip(&base.path().join(UTTERANCE_DIR), 1_000, "answered");
            let server = Server::new();
            let endpoint = server.url("/api/contrib");
            let requests = server.answer(vec![(status, String::new())]);
                let host = FakeHost::default();

            let outcome = sweep_to(&endpoint, base.path(), &COMMAND, &COMMAND, "en", &host);

            assert_eq!(outcome, SweepOutcome::Retry, "{status}");
            assert_eq!(host.mark(UTTERANCE_DIR), None, "{status}");
            assert!(!host.shared.get(), "{status}");
            requests.join().unwrap();
        }
    }

    #[test]
    fn a_mint_with_nowhere_to_put_the_files_is_tried_again() {
        let base = tempfile::tempdir().unwrap();
        clip(&base.path().join(UTTERANCE_DIR), 1_000, "answered");
        let server = Server::new();
        let endpoint = server.url("/api/contrib");
        let requests = server.answer(vec![("204 No Content", String::new())]);
        let host = FakeHost::default();

        assert_eq!(sweep_to(&endpoint, base.path(), &COMMAND, &COMMAND, "en", &host), SweepOutcome::Retry);
        assert_eq!(host.mark(UTTERANCE_DIR), None);
        requests.join().unwrap();
    }

    #[test]
    fn one_directory_failing_does_not_stop_the_next() {
        let base = tempfile::tempdir().unwrap();
        clip(&base.path().join(WAKE_SILENT_DIR), 1_000, "silent");
        let rejected = clip(&base.path().join(WAKE_REJECTED_DIR), 2_000, "rejected");
        let server = Server::new();
        let endpoint = server.url("/api/contrib");
        let wav = format!("{rejected}.wav");
        let replies = vec![("502 Bad Gateway", String::new()), ("200 OK", offer(&server, &[&wav])), ("200 OK", String::new())];
        let requests = server.answer(replies);
        let host = FakeHost::default();

        let outcome = sweep_to(&endpoint, base.path(), &FALSE_TRIGGER, &FALSE_TRIGGER, "en", &host);

        assert_eq!(outcome, SweepOutcome::Retry);
        assert_eq!(host.mark(WAKE_SILENT_DIR), None);
        assert_eq!(host.mark(WAKE_REJECTED_DIR), Some(rejected));
        assert!(host.shared.get());
        assert_eq!(requests.join().unwrap().len(), 3);
    }

    #[test]
    fn nobody_listening_is_tried_again() {
        let base = tempfile::tempdir().unwrap();
        clip(&base.path().join(UTTERANCE_DIR), 1_000, "answered");
        let host = FakeHost::default();

        assert_eq!(sweep_to(&nowhere(), base.path(), &COMMAND, &COMMAND, "en", &host), SweepOutcome::Retry);
        assert_eq!(host.mark(UTTERANCE_DIR), None);
    }

    #[test]
    fn nothing_both_kept_and_shared_sends_nothing_and_mints_no_id() {
        let base = tempfile::tempdir().unwrap();
        clip(&base.path().join(UTTERANCE_DIR), 1_000, "answered");
        let host = FakeHost::default();

        assert_eq!(sweep_to(&nowhere(), base.path(), &COMMAND, &WAKE, "en", &host), SweepOutcome::Idle);
        assert!(!host.asked_for_id.get());
        assert_eq!(host.mark(UTTERANCE_DIR), None);
    }

    #[test]
    fn nothing_new_since_the_watermark_sends_nothing() {
        let base = tempfile::tempdir().unwrap();
        let host = FakeHost::with_watermark(UTTERANCE_DIR, &clip(&base.path().join(UTTERANCE_DIR), 1_000, "answered"));

        assert_eq!(sweep_to(&nowhere(), base.path(), &COMMAND, &COMMAND, "en", &host), SweepOutcome::Idle);
        assert!(!host.shared.get());
    }

    // Deleting.

    #[test]
    fn deleting_posts_the_contributor_id_and_reports_what_was_erased() {
        let server = Server::new();
        let endpoint = server.url("/api/contrib");
        let requests = server.answer(vec![("200 OK", r#"{"deleted":12}"#.into())]);

        assert_eq!(delete_all_at(&endpoint, ID), DeleteOutcome::Erased(12));
        let requests = requests.join().unwrap();
        assert_eq!(requests[0].line(), "POST /api/contrib/delete HTTP/1.1");
        assert_eq!(requests[0].header("content-type").as_deref(), Some("application/json; charset=utf-8"));
        assert_eq!(requests[0].body, format!(r#"{{"contributorId":"{ID}"}}"#).into_bytes());
    }

    #[test]
    fn a_deletion_with_no_count_erased_nothing_countable() {
        for (status, body) in [("204 No Content", ""), ("200 OK", "{}")] {
            let server = Server::new();
            let endpoint = server.url("/api/contrib");
            let requests = server.answer(vec![(status, body.into())]);

            assert_eq!(delete_all_at(&endpoint, ID), DeleteOutcome::Erased(0), "{status} {body}");
            requests.join().unwrap();
        }
    }

    #[test]
    fn a_refused_deletion_carries_the_servers_reason() {
        let server = Server::new();
        let endpoint = server.url("/api/contrib");
        let requests = server.answer(vec![("400 Bad Request", r#"{"error":"not a contributor id"}"#.into())]);

        assert_eq!(delete_all_at(&endpoint, ID), DeleteOutcome::Refused("not a contributor id".into()));
        requests.join().unwrap();
    }

    #[test]
    fn a_deletion_that_did_not_get_through_failed() {
        for (status, body) in [("429 Too Many Requests", ""), ("500 Internal Server Error", ""), ("200 OK", "[1]")] {
            let server = Server::new();
            let endpoint = server.url("/api/contrib");
            let requests = server.answer(vec![(status, body.into())]);

            assert!(matches!(delete_all_at(&endpoint, ID), DeleteOutcome::Failed(_)), "{status} {body}");
            requests.join().unwrap();
        }
        assert!(matches!(delete_all_at(&nowhere(), ID), DeleteOutcome::Failed(_)));
    }
}
