//! Bug reports, moved from ari-android's `bugreport/`: what a report carries
//! and how it goes on the wire, what it offers to attach, the log scrubber,
//! the recordings bundle, the three calls that send it, and the reports a
//! device has filed.
//!
//! The frontend gathers what only it can (its log, a screenshot, the
//! conversation, the device's facts), keeps the filed reports, and decides
//! when the reply check runs. Everything here is blocking: callers run it off
//! the main thread.

pub mod filed;
pub mod recordings;
pub mod scrub;
pub mod send;

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};

/// A diagnostic file the reporter agreed to send. The wire name is what the
/// server validates against; anything else is refused before a URL is signed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AttachmentKind {
    /// The frontend's own log, scrubbed. Named for Android's logcat on the
    /// wire, whichever frontend sends it.
    Log,
    Screenshot,
    Conversation,
    Commands,
    WakeAudio,
    /// Everything [`Commands`](Self::Commands) and
    /// [`WakeAudio`](Self::WakeAudio) hold, for a tester who would rather
    /// hand over the lot than pick.
    AllAudio,
}

impl AttachmentKind {
    pub const ALL: [Self; 6] =
        [Self::Log, Self::Screenshot, Self::Conversation, Self::Commands, Self::WakeAudio, Self::AllAudio];

    pub fn wire_name(self) -> &'static str {
        match self {
            Self::Log => "logcat",
            Self::Screenshot => "screenshot",
            Self::Conversation => "conversation",
            Self::Commands => "commands",
            Self::WakeAudio => "wake-audio",
            Self::AllAudio => "all-audio",
        }
    }

    pub fn content_type(self) -> &'static str {
        match self {
            Self::Log => "text/plain",
            Self::Screenshot => "image/png",
            Self::Conversation => "application/json",
            Self::Commands | Self::WakeAudio | Self::AllAudio => "application/zip",
        }
    }

    /// The staged file's name: its wire name and the extension the server
    /// stores it under.
    pub fn file_name(self) -> String {
        let extension = match self {
            Self::Log => "txt",
            Self::Screenshot => "png",
            Self::Conversation => "json",
            Self::Commands | Self::WakeAudio | Self::AllAudio => "zip",
        };
        format!("{}.{extension}", self.wire_name())
    }

    fn is_audio(self) -> bool {
        matches!(self, Self::Commands | Self::WakeAudio | Self::AllAudio)
    }
}

/// Which Ari the report comes from, which decides where it is filed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Platform {
    Android,
    Linux,
}

impl Platform {
    fn wire_name(self) -> &'static str {
        match self {
            Self::Android => "android",
            Self::Linux => "linux",
        }
    }
}

/// Staged on disk rather than held in memory: the audio bundles run to
/// megabytes, and the upload goes straight from the file to storage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Attachment {
    pub kind: AttachmentKind,
    pub path: PathBuf,
}

impl Attachment {
    /// Zero for a file that has gone.
    pub fn bytes(&self) -> u64 {
        fs::metadata(&self.path).map(|m| m.len()).unwrap_or(0)
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AppInfo {
    pub version: String,
    pub build_type: String,
    pub commit: Option<String>,
    pub engine_version: Option<String>,
    pub locale: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SetupInfo {
    pub assistant: Option<String>,
    pub model: Option<String>,
    pub stt: Option<String>,
    pub tts: Option<String>,
    pub wake: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DeviceInfo {
    pub model: String,
    /// The Android release, or the computer's system: its distribution,
    /// kernel, desktop and session.
    pub system: String,
    /// The system-on-chip or processor.
    pub chip: Option<String>,
    /// CPU features LiteRT-LM's CPU kernels can use, such as "dot product".
    pub cpu_features: Vec<String>,
    /// Android's build fingerprint, which is how a GrapheneOS or de-Googled
    /// phone announces itself.
    pub fingerprint: Option<String>,
    pub ram_free_mb: Option<u64>,
    pub storage_free_mb: Option<u64>,
    pub network: Option<String>,
    pub battery_exempt: Option<bool>,
    pub permissions: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillInfo {
    pub id: String,
    pub version: Option<String>,
}

/// Everything the reporter agreed to send, as the review showed it.
///
/// `description` is published verbatim on a public GitHub issue, and the
/// field that collects it says so. `private_note` never leaves the private
/// bucket, which is the whole reason it exists: free text cannot be
/// scrubbed, so the only honest answer is to give people somewhere else to
/// put it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BugReport {
    pub install_id: String,
    pub platform: Platform,
    pub description: String,
    pub private_note: Option<String>,
    pub stack_trace: Option<String>,
    pub app: AppInfo,
    pub setup: SetupInfo,
    pub device: DeviceInfo,
    pub skills: Vec<SkillInfo>,
    pub attachments: Vec<Attachment>,
}

impl BugReport {
    /// The body of `POST /api/bug`.
    ///
    /// Absent fields are omitted rather than sent as empty strings or zeroes,
    /// so "not recorded" reads as absent on the issue instead of as a
    /// measurement of nothing. Only the byte count of each attachment goes
    /// here: the files themselves go straight to storage on the pre-signed
    /// URLs that come back.
    pub fn wire_json(&self) -> Value {
        let mut body = Map::new();
        body.insert("installId".into(), json!(self.install_id));
        body.insert("platform".into(), json!(self.platform.wire_name()));
        body.insert("description".into(), json!(self.description));
        put(&mut body, "privateNote", self.private_note.as_deref().filter(|n| !n.trim().is_empty()));
        put(&mut body, "stackTrace", self.stack_trace.as_deref().filter(|t| !t.trim().is_empty()));

        let mut app = Map::new();
        app.insert("version".into(), json!(self.app.version));
        app.insert("buildType".into(), json!(self.app.build_type));
        put(&mut app, "commit", self.app.commit.as_deref());
        put(&mut app, "engineVersion", self.app.engine_version.as_deref());
        put(&mut app, "locale", self.app.locale.as_deref());
        body.insert("app".into(), Value::Object(app));

        let mut setup = Map::new();
        put(&mut setup, "assistant", self.setup.assistant.as_deref());
        put(&mut setup, "model", self.setup.model.as_deref());
        put(&mut setup, "stt", self.setup.stt.as_deref());
        put(&mut setup, "tts", self.setup.tts.as_deref());
        put(&mut setup, "wake", self.setup.wake.as_deref());
        body.insert("setup".into(), Value::Object(setup));

        let device = &self.device;
        let mut wire = Map::new();
        wire.insert("model".into(), json!(device.model));
        let system = match self.platform {
            Platform::Android => "androidVersion",
            Platform::Linux => "os",
        };
        wire.insert(system.into(), json!(device.system));
        put(&mut wire, "chip", device.chip.as_deref());
        wire.insert("cpuFeatures".into(), json!(device.cpu_features));
        put(&mut wire, "fingerprint", device.fingerprint.as_deref());
        put(&mut wire, "ramFreeMb", device.ram_free_mb);
        put(&mut wire, "storageFreeMb", device.storage_free_mb);
        put(&mut wire, "network", device.network.as_deref());
        put(&mut wire, "batteryExempt", device.battery_exempt);
        wire.insert("permissions".into(), json!(device.permissions));
        body.insert("device".into(), Value::Object(wire));

        let skills: Vec<Value> = self
            .skills
            .iter()
            .map(|skill| {
                let mut entry = Map::new();
                entry.insert("id".into(), json!(skill.id));
                put(&mut entry, "version", skill.version.as_deref());
                Value::Object(entry)
            })
            .collect();
        body.insert("skills".into(), Value::Array(skills));

        let attachments: Vec<Value> = self
            .attachments
            .iter()
            .map(|a| json!({ "kind": a.kind.wire_name(), "bytes": a.bytes() }))
            .collect();
        body.insert("attachments".into(), Value::Array(attachments));
        Value::Object(body)
    }
}

fn put<T: Into<Value>>(map: &mut Map<String, Value>, key: &str, value: Option<T>) {
    if let Some(value) = value {
        map.insert(key.into(), value.into());
    }
}

/// A diagnostic file the form can offer, with what it would cost to send, so
/// the reporter consents to a real size next to a real name instead of to
/// "recordings".
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Offer {
    pub kind: AttachmentKind,
    pub files: u64,
    /// Zero where it isn't known until the file is written.
    pub bytes: u64,
    /// Ticked to begin with: never for anything carrying speech or the
    /// conversation.
    pub ticked: bool,
}

/// What there is to attach: the scrubbed log's size, whether a screenshot
/// was taken, how many messages the conversation holds, and the directory
/// the voice session keeps its recordings in, if it keeps any.
///
/// A kind with nothing behind it is left out entirely rather than offered as
/// an empty tick: there is no point asking somebody to consent to sending
/// nothing.
pub fn offers(log_bytes: u64, screenshot: bool, messages: u64, captures: Option<&Path>) -> Vec<Offer> {
    let mut offers = vec![Offer { kind: AttachmentKind::Log, files: 1, bytes: log_bytes, ticked: true }];
    if screenshot {
        offers.push(Offer { kind: AttachmentKind::Screenshot, files: 1, bytes: 0, ticked: true });
    }
    if messages > 0 {
        offers.push(Offer { kind: AttachmentKind::Conversation, files: messages, bytes: 0, ticked: false });
    }
    if let Some(captures) = captures {
        for kind in [AttachmentKind::Commands, AttachmentKind::WakeAudio, AttachmentKind::AllAudio] {
            let held = recordings::held(captures, kind);
            if held.clips > 0 {
                offers.push(Offer { kind, files: held.clips, bytes: held.bytes, ticked: false });
            }
        }
    }
    offers
}

/// The ticks once `kind` is ticked or unticked. All recordings is the union
/// of the other two audio kinds, so ticking it unticks them and the other
/// way round: sending both would upload every clip twice and spend the
/// tester's daily allowance on it.
pub fn toggle(ticked: &[AttachmentKind], kind: AttachmentKind) -> Vec<AttachmentKind> {
    if ticked.contains(&kind) {
        return ticked.iter().copied().filter(|&k| k != kind).collect();
    }
    let clashes = |other: AttachmentKind| {
        kind.is_audio() && other.is_audio() && (kind == AttachmentKind::AllAudio) != (other == AttachmentKind::AllAudio)
    };
    let mut after: Vec<AttachmentKind> = ticked.iter().copied().filter(|&k| !clashes(k)).collect();
    after.push(kind);
    after.sort();
    after
}

/// What is sent: the ticked files only with consent, which the form asks
/// for once for all of them.
pub fn sending(consented: bool, ticked: &[AttachmentKind]) -> Vec<AttachmentKind> {
    if consented { ticked.to_vec() } else { Vec::new() }
}

/// Who said a line of the conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Speaker {
    User,
    Ari,
    /// A line the frontend added itself, such as "Timer cancelled".
    Note,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Line {
    pub from: Speaker,
    pub text: String,
}

/// The conversation attachment: `[{"from": "user", "text": ...}, ...]`.
pub fn conversation_json(lines: &[Line]) -> String {
    let lines: Vec<Value> = lines
        .iter()
        .map(|line| {
            let from = match line.from {
                Speaker::User => "user",
                Speaker::Ari => "ari",
                Speaker::Note => "note",
            };
            json!({ "from": from, "text": line.text })
        })
        .collect();
    Value::Array(lines).to_string()
}

/// What the frontend gathered for the files it can be asked to attach.
#[derive(Debug, Clone, Copy)]
pub struct Gathered<'a> {
    /// The frontend's log, already scrubbed.
    pub log: &'a str,
    pub screenshot: Option<&'a [u8]>,
    pub conversation: &'a [Line],
    /// The directory the voice session keeps its recordings in, if any.
    pub captures: Option<&'a Path>,
}

/// Write each of `kinds` into `staging`, emptied first, and return what was
/// written.
///
/// A kind that produces nothing, or fails to write, is dropped rather than
/// uploaded empty: the byte count is signed into the upload URL, so a
/// zero-length file would be refused by storage and take the whole report
/// down with it.
pub fn stage(staging: &Path, kinds: &[AttachmentKind], gathered: &Gathered) -> Vec<Attachment> {
    clear_staging(staging);
    if fs::create_dir_all(staging).is_err() {
        return Vec::new();
    }
    kinds
        .iter()
        .filter_map(|&kind| {
            let path = staging.join(kind.file_name());
            let written = match kind {
                AttachmentKind::Log => fs::write(&path, gathered.log),
                AttachmentKind::Screenshot => match gathered.screenshot {
                    Some(png) => fs::write(&path, png),
                    None => return None,
                },
                AttachmentKind::Conversation => fs::write(&path, conversation_json(gathered.conversation)),
                AttachmentKind::Commands | AttachmentKind::WakeAudio | AttachmentKind::AllAudio => {
                    recordings::bundle(gathered.captures?, kind, &path)
                }
            };
            let attachment = Attachment { kind, path };
            (written.is_ok() && attachment.bytes() > 0).then_some(attachment)
        })
        .collect()
}

/// Drop the staged copies once a report is filed. They have served their
/// purpose the moment the issue exists, and leaving megabytes of somebody's
/// audio lying about would be careless.
pub fn clear_staging(staging: &Path) {
    let Ok(entries) = fs::read_dir(staging) else { return };
    for entry in entries.flatten() {
        let _ = fs::remove_file(entry.path());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn report() -> BugReport {
        BugReport {
            install_id: "a3f1c9d2-4e5b-4a71-9f00-1c2d3e4f5a6b".into(),
            platform: Platform::Android,
            description: "Ari couldn't reach Home Assistant".into(),
            private_note: None,
            stack_trace: None,
            app: AppInfo {
                version: "0.9.3".into(),
                build_type: "beta".into(),
                commit: Some("a1b2c3d".into()),
                locale: Some("en".into()),
                ..AppInfo::default()
            },
            setup: SetupInfo::default(),
            device: DeviceInfo { model: "Pixel 8".into(), system: "16".into(), ..DeviceInfo::default() },
            skills: Vec::new(),
            attachments: Vec::new(),
        }
    }

    #[test]
    fn a_phones_report_carries_what_the_server_requires() {
        let json = report().wire_json();
        assert_eq!("a3f1c9d2-4e5b-4a71-9f00-1c2d3e4f5a6b", json["installId"]);
        assert_eq!("android", json["platform"]);
        assert_eq!("Ari couldn't reach Home Assistant", json["description"]);
        assert_eq!(json!({"version": "0.9.3", "buildType": "beta", "commit": "a1b2c3d", "locale": "en"}), json["app"]);
        assert_eq!(json!({"model": "Pixel 8", "androidVersion": "16", "cpuFeatures": [], "permissions": []}), json["device"]);
    }

    #[test]
    fn a_computers_report_names_its_system_instead_of_an_android_version() {
        let mut computer = report();
        computer.platform = Platform::Linux;
        computer.device = DeviceInfo {
            model: "LENOVO ThinkPad X1".into(),
            system: "Arch Linux · 7.3.10 · Hyprland · wayland".into(),
            chip: Some("Intel Core Ultra 7".into()),
            ..DeviceInfo::default()
        };
        let json = computer.wire_json();
        assert_eq!("linux", json["platform"]);
        assert_eq!(
            json!({
                "model": "LENOVO ThinkPad X1",
                "os": "Arch Linux · 7.3.10 · Hyprland · wayland",
                "chip": "Intel Core Ultra 7",
                "cpuFeatures": [],
                "permissions": [],
            }),
            json["device"]
        );
    }

    #[test]
    fn it_carries_the_chip_and_its_cpu_features() {
        let mut phone = report();
        phone.setup.model = Some("gemma4-e2b-q4".into());
        phone.device.chip = Some("Google Tensor G5".into());
        phone.device.cpu_features = vec!["dot product".into(), "int8 matrix multiply".into()];
        let json = phone.wire_json();
        assert_eq!(json!({"model": "gemma4-e2b-q4"}), json["setup"]);
        assert_eq!("Google Tensor G5", json["device"]["chip"]);
        assert_eq!(json!(["dot product", "int8 matrix multiply"]), json["device"]["cpuFeatures"]);
    }

    #[test]
    fn absent_fields_are_left_out_rather_than_sent_blank() {
        let json = report().wire_json();
        let mut keys: Vec<&str> = json.as_object().unwrap().keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(
            vec!["app", "attachments", "description", "device", "installId", "platform", "setup", "skills"],
            keys
        );
        assert_eq!(json!({}), json["setup"]);
    }

    #[test]
    fn a_blank_private_note_or_stack_trace_is_none() {
        let mut blank = report();
        blank.private_note = Some("   ".into());
        blank.stack_trace = Some("\n".into());
        assert!(blank.wire_json().get("privateNote").is_none());
        assert!(blank.wire_json().get("stackTrace").is_none());
        blank.private_note = Some("my HA host".into());
        assert_eq!("my HA host", blank.wire_json()["privateNote"]);
    }

    #[test]
    fn false_and_zero_are_findings_and_survive() {
        // Absent means unknown and the issue says so. Being outside the
        // battery exemption, or out of storage, is a finding, not a gap.
        let mut phone = report();
        phone.device.battery_exempt = Some(false);
        phone.device.storage_free_mb = Some(0);
        let json = phone.wire_json();
        assert_eq!(json!(false), json["device"]["batteryExempt"]);
        assert_eq!(json!(0), json["device"]["storageFreeMb"]);
    }

    #[test]
    fn the_private_note_stays_out_of_every_public_field() {
        let mut phone = report();
        phone.private_note = Some("my HA is at ha.example.internal".into());
        let json = phone.wire_json();
        let mut public = json.clone();
        public.as_object_mut().unwrap().remove("privateNote");
        assert!(!public.to_string().contains("ha.example"));
        assert_eq!("my HA is at ha.example.internal", json["privateNote"]);
    }

    #[test]
    fn each_attachment_is_declared_by_wire_name_and_real_size() {
        let dir = tempfile::tempdir().unwrap();
        let staged = |kind: AttachmentKind, size: usize| {
            let path = dir.path().join(kind.file_name());
            fs::write(&path, vec![0u8; size]).unwrap();
            Attachment { kind, path }
        };
        let mut phone = report();
        phone.attachments = vec![staged(AttachmentKind::Log, 1234), staged(AttachmentKind::WakeAudio, 4096)];
        assert_eq!(
            json!([{"kind": "logcat", "bytes": 1234}, {"kind": "wake-audio", "bytes": 4096}]),
            phone.wire_json()["attachments"]
        );
        assert_eq!(json!([]), report().wire_json()["attachments"]);
    }

    #[test]
    fn wire_names_content_types_and_file_names_match_the_server() {
        // Kept in step with ATTACHMENT_KINDS in ari-web's report.mjs. A rename
        // on either side is a 400 the app cannot recover from.
        let described: Vec<(&str, &str, String)> =
            AttachmentKind::ALL.iter().map(|k| (k.wire_name(), k.content_type(), k.file_name())).collect();
        assert_eq!(
            vec![
                ("logcat", "text/plain", "logcat.txt".to_string()),
                ("screenshot", "image/png", "screenshot.png".into()),
                ("conversation", "application/json", "conversation.json".into()),
                ("commands", "application/zip", "commands.zip".into()),
                ("wake-audio", "application/zip", "wake-audio.zip".into()),
                ("all-audio", "application/zip", "all-audio.zip".into()),
            ],
            described
        );
    }

    #[test]
    fn skills_carry_a_version_and_survive_one_that_is_missing() {
        let mut phone = report();
        phone.skills = vec![
            SkillInfo { id: "dev.heyari.home-assistant".into(), version: Some("0.4.1".into()) },
            SkillInfo { id: "dev.heyari.sideloaded".into(), version: None },
        ];
        assert_eq!(
            json!([{"id": "dev.heyari.home-assistant", "version": "0.4.1"}, {"id": "dev.heyari.sideloaded"}]),
            phone.wire_json()["skills"]
        );
    }

    #[test]
    fn the_whole_body_stays_well_under_the_servers_cap() {
        let mut phone = report();
        phone.stack_trace =
            Some("\tat dev.heyari.ari.voice.VoiceSession.stop(VoiceSession.kt:187)\n".repeat(60));
        phone.skills =
            (1..=20).map(|n| SkillInfo { id: format!("dev.heyari.skill{n}"), version: Some("1.0.0".into()) }).collect();
        phone.device.fingerprint = Some("google/shiba/shiba:16/BP41.250725.006/13456789:user/release-keys".into());
        phone.device.permissions = vec!["mic".into(), "notifications".into(), "location".into()];
        // MAX_BODY_BYTES on the server is 64 KiB.
        assert!(phone.wire_json().to_string().len() < 64 * 1024);
    }

    #[test]
    fn only_what_there_is_is_offered_and_only_the_log_and_screenshot_are_ticked() {
        let captures = tempfile::tempdir().unwrap();
        let wake = captures.path().join(crate::session::captures::WAKE_REJECTED_DIR);
        fs::create_dir_all(&wake).unwrap();
        fs::write(wake.join("wake-1.wav"), [0u8; 100]).unwrap();
        fs::write(wake.join("wake-1.txt"), [0u8; 10]).unwrap();
        assert_eq!(
            vec![
                Offer { kind: AttachmentKind::Log, files: 1, bytes: 500, ticked: true },
                Offer { kind: AttachmentKind::Screenshot, files: 1, bytes: 0, ticked: true },
                Offer { kind: AttachmentKind::Conversation, files: 3, bytes: 0, ticked: false },
                Offer { kind: AttachmentKind::WakeAudio, files: 1, bytes: 100, ticked: false },
                Offer { kind: AttachmentKind::AllAudio, files: 1, bytes: 100, ticked: false },
            ],
            offers(500, true, 3, Some(captures.path()))
        );
        assert_eq!(
            vec![Offer { kind: AttachmentKind::Log, files: 1, bytes: 0, ticked: true }],
            offers(0, false, 0, None)
        );
    }

    #[test]
    fn all_recordings_and_the_two_it_covers_untick_each_other() {
        use AttachmentKind::*;
        assert_eq!(vec![Log, AllAudio], toggle(&[Log, Commands, WakeAudio], AllAudio));
        assert_eq!(vec![Log, Commands], toggle(&[Log, AllAudio], Commands));
        assert_eq!(vec![Commands, WakeAudio], toggle(&[Commands], WakeAudio));
        assert_eq!(vec![Log, Screenshot], toggle(&[Log], Screenshot));
        assert_eq!(vec![Log], toggle(&[Log, Screenshot], Screenshot));
    }

    #[test]
    fn the_conversation_says_who_said_each_line() {
        let lines = [
            Line { from: Speaker::User, text: "set a timer".into() },
            Line { from: Speaker::Ari, text: "For how long?".into() },
            Line { from: Speaker::Note, text: "Timer cancelled".into() },
        ];
        assert_eq!(
            conversation_json(&lines),
            r#"[{"from":"user","text":"set a timer"},{"from":"ari","text":"For how long?"},{"from":"note","text":"Timer cancelled"}]"#
        );
    }

    #[test]
    fn staging_writes_each_kind_and_drops_what_comes_out_empty() {
        let staging = tempfile::tempdir().unwrap();
        fs::write(staging.path().join("left-over.zip"), b"last time").unwrap();
        let captures = tempfile::tempdir().unwrap();
        let lines = [Line { from: Speaker::User, text: "hi".into() }];
        let gathered = Gathered { log: "the log", screenshot: None, conversation: &lines, captures: Some(captures.path()) };

        let staged = stage(
            staging.path(),
            &[AttachmentKind::Log, AttachmentKind::Screenshot, AttachmentKind::Conversation, AttachmentKind::Commands],
            &gathered,
        );

        assert_eq!(staged.iter().map(|a| a.kind).collect::<Vec<_>>(), [AttachmentKind::Log, AttachmentKind::Conversation]);
        assert_eq!(fs::read_to_string(&staged[0].path).unwrap(), "the log");
        assert_eq!(staged[1].path, staging.path().join("conversation.json"));
        assert!(!staging.path().join("left-over.zip").exists());
        assert!(stage(staging.path(), &[AttachmentKind::Log], &Gathered { log: "", ..gathered }).is_empty());

        clear_staging(staging.path());
        assert_eq!(fs::read_dir(staging.path()).unwrap().count(), 0);
    }

    #[test]
    fn without_consent_nothing_is_attached() {
        use AttachmentKind::*;
        assert_eq!(Vec::<AttachmentKind>::new(), sending(false, &[Log, Screenshot]));
        assert_eq!(vec![Log, Screenshot], sending(true, &[Log, Screenshot]));
    }
}
