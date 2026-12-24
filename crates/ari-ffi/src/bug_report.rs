//! [`ari_voice::bug_report`] and [`ari_voice::content_report`] across the
//! UniFFI boundary: what a bug report carries and offers to attach, the log
//! scrubber, staging, the calls that send and withdraw it, the reports a
//! device has filed, and reporting an answer or a skill.
//!
//! Every call that reaches the network blocks: call it off the main thread.

use std::path::{Path, PathBuf};

use ari_voice::bug_report::filed::{self, FiledReport};
use ari_voice::bug_report::scrub::{KnownSecret, Scrubber};
use ari_voice::bug_report::send::{self, SendOutcome, Withdrawal};
use ari_voice::bug_report::{
    self as bug, AppInfo, Attachment, AttachmentKind, BugReport, DeviceInfo, Gathered, Line, Platform, SetupInfo,
    SkillInfo, Speaker,
};
use ari_voice::content_report::{self, Category, ContentReport, Delivery, ReportKind};

/// See [`AttachmentKind`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiAttachmentKind {
    Log,
    Screenshot,
    Conversation,
    Commands,
    WakeAudio,
    AllAudio,
}

impl From<FfiAttachmentKind> for AttachmentKind {
    fn from(kind: FfiAttachmentKind) -> Self {
        match kind {
            FfiAttachmentKind::Log => Self::Log,
            FfiAttachmentKind::Screenshot => Self::Screenshot,
            FfiAttachmentKind::Conversation => Self::Conversation,
            FfiAttachmentKind::Commands => Self::Commands,
            FfiAttachmentKind::WakeAudio => Self::WakeAudio,
            FfiAttachmentKind::AllAudio => Self::AllAudio,
        }
    }
}

impl From<AttachmentKind> for FfiAttachmentKind {
    fn from(kind: AttachmentKind) -> Self {
        match kind {
            AttachmentKind::Log => Self::Log,
            AttachmentKind::Screenshot => Self::Screenshot,
            AttachmentKind::Conversation => Self::Conversation,
            AttachmentKind::Commands => Self::Commands,
            AttachmentKind::WakeAudio => Self::WakeAudio,
            AttachmentKind::AllAudio => Self::AllAudio,
        }
    }
}

fn kinds(kinds: &[FfiAttachmentKind]) -> Vec<AttachmentKind> {
    kinds.iter().map(|&k| k.into()).collect()
}

fn ffi_kinds(kinds: Vec<AttachmentKind>) -> Vec<FfiAttachmentKind> {
    kinds.into_iter().map(Into::into).collect()
}

/// A value to take out of the log wherever it appears, and the label it is
/// replaced with ([`KnownSecret`]).
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FfiKnownSecret {
    pub label: String,
    pub value: String,
}

/// `text` with the known secrets and anything shaped like personal data
/// taken out ([`Scrubber::scrub`]).
#[uniffi::export]
pub fn bug_report_scrub(text: String, secrets: Vec<FfiKnownSecret>) -> String {
    let secrets: Vec<KnownSecret> =
        secrets.into_iter().map(|s| KnownSecret { label: s.label, value: s.value }).collect();
    Scrubber::new(&secrets).scrub(&text)
}

/// See [`bug::Offer`].
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FfiAttachmentOffer {
    pub kind: FfiAttachmentKind,
    pub files: u64,
    pub bytes: u64,
    pub ticked: bool,
}

/// What there is to attach ([`bug::offers`]). `captures_dir` is where the
/// voice session keeps its recordings, if it keeps any.
#[uniffi::export]
pub fn bug_report_offers(
    log_bytes: u64,
    screenshot: bool,
    messages: u64,
    captures_dir: Option<String>,
) -> Vec<FfiAttachmentOffer> {
    bug::offers(log_bytes, screenshot, messages, captures_dir.as_deref().map(Path::new))
        .into_iter()
        .map(|o| FfiAttachmentOffer { kind: o.kind.into(), files: o.files, bytes: o.bytes, ticked: o.ticked })
        .collect()
}

/// The ticks once `kind` is ticked or unticked ([`bug::toggle`]).
#[uniffi::export]
pub fn bug_report_toggle(ticked: Vec<FfiAttachmentKind>, kind: FfiAttachmentKind) -> Vec<FfiAttachmentKind> {
    ffi_kinds(bug::toggle(&kinds(&ticked), kind.into()))
}

/// What is sent: the ticked files only with consent ([`bug::sending`]).
#[uniffi::export]
pub fn bug_report_sending(consented: bool, ticked: Vec<FfiAttachmentKind>) -> Vec<FfiAttachmentKind> {
    ffi_kinds(bug::sending(consented, &kinds(&ticked)))
}

/// See [`Speaker`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiSpeaker {
    User,
    Ari,
    Note,
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FfiConversationLine {
    pub from: FfiSpeaker,
    pub text: String,
}

/// A staged file ([`Attachment`]).
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FfiAttachment {
    pub kind: FfiAttachmentKind,
    pub path: String,
}

/// Write each of `kinds` into `staging_dir`, emptied first, and return what
/// was written ([`bug::stage`]). `log` is already scrubbed.
#[uniffi::export]
pub fn bug_report_stage(
    staging_dir: String,
    kinds: Vec<FfiAttachmentKind>,
    log: String,
    screenshot: Option<Vec<u8>>,
    conversation: Vec<FfiConversationLine>,
    captures_dir: Option<String>,
) -> Vec<FfiAttachment> {
    let lines: Vec<Line> = conversation
        .into_iter()
        .map(|line| Line {
            from: match line.from {
                FfiSpeaker::User => Speaker::User,
                FfiSpeaker::Ari => Speaker::Ari,
                FfiSpeaker::Note => Speaker::Note,
            },
            text: line.text,
        })
        .collect();
    let gathered = Gathered {
        log: &log,
        screenshot: screenshot.as_deref(),
        conversation: &lines,
        captures: captures_dir.as_deref().map(Path::new),
    };
    bug::stage(Path::new(&staging_dir), &self::kinds(&kinds), &gathered)
        .into_iter()
        .map(|a| FfiAttachment { kind: a.kind.into(), path: a.path.to_string_lossy().into_owned() })
        .collect()
}

/// Drop the staged copies once a report is filed ([`bug::clear_staging`]).
#[uniffi::export]
pub fn bug_report_clear_staging(staging_dir: String) {
    bug::clear_staging(Path::new(&staging_dir));
}

/// See [`Platform`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiPlatform {
    Android,
    Linux,
}

/// See [`AppInfo`].
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FfiAppInfo {
    pub version: String,
    pub build_type: String,
    #[uniffi(default = None)]
    pub commit: Option<String>,
    #[uniffi(default = None)]
    pub engine_version: Option<String>,
    #[uniffi(default = None)]
    pub locale: Option<String>,
}

/// See [`SetupInfo`].
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FfiSetupInfo {
    #[uniffi(default = None)]
    pub assistant: Option<String>,
    #[uniffi(default = None)]
    pub model: Option<String>,
    #[uniffi(default = None)]
    pub stt: Option<String>,
    #[uniffi(default = None)]
    pub tts: Option<String>,
    #[uniffi(default = None)]
    pub wake: Option<String>,
}

/// See [`DeviceInfo`]. `system` is the Android release on a phone.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FfiDeviceInfo {
    pub model: String,
    pub system: String,
    #[uniffi(default = None)]
    pub chip: Option<String>,
    #[uniffi(default = [])]
    pub cpu_features: Vec<String>,
    #[uniffi(default = None)]
    pub fingerprint: Option<String>,
    #[uniffi(default = None)]
    pub ram_free_mb: Option<u64>,
    #[uniffi(default = None)]
    pub storage_free_mb: Option<u64>,
    #[uniffi(default = None)]
    pub network: Option<String>,
    #[uniffi(default = None)]
    pub battery_exempt: Option<bool>,
    #[uniffi(default = [])]
    pub permissions: Vec<String>,
}

/// See [`SkillInfo`].
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FfiSkillInfo {
    pub id: String,
    pub version: Option<String>,
}

/// See [`BugReport`].
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FfiBugReport {
    pub install_id: String,
    pub platform: FfiPlatform,
    pub description: String,
    #[uniffi(default = None)]
    pub private_note: Option<String>,
    #[uniffi(default = None)]
    pub stack_trace: Option<String>,
    pub app: FfiAppInfo,
    pub setup: FfiSetupInfo,
    pub device: FfiDeviceInfo,
    #[uniffi(default = [])]
    pub skills: Vec<FfiSkillInfo>,
    #[uniffi(default = [])]
    pub attachments: Vec<FfiAttachment>,
}

impl From<FfiBugReport> for BugReport {
    fn from(r: FfiBugReport) -> Self {
        let device = r.device;
        Self {
            install_id: r.install_id,
            platform: match r.platform {
                FfiPlatform::Android => Platform::Android,
                FfiPlatform::Linux => Platform::Linux,
            },
            description: r.description,
            private_note: r.private_note,
            stack_trace: r.stack_trace,
            app: AppInfo {
                version: r.app.version,
                build_type: r.app.build_type,
                commit: r.app.commit,
                engine_version: r.app.engine_version,
                locale: r.app.locale,
            },
            setup: SetupInfo {
                assistant: r.setup.assistant,
                model: r.setup.model,
                stt: r.setup.stt,
                tts: r.setup.tts,
                wake: r.setup.wake,
            },
            device: DeviceInfo {
                model: device.model,
                system: device.system,
                chip: device.chip,
                cpu_features: device.cpu_features,
                fingerprint: device.fingerprint,
                ram_free_mb: device.ram_free_mb,
                storage_free_mb: device.storage_free_mb,
                network: device.network,
                battery_exempt: device.battery_exempt,
                permissions: device.permissions,
            },
            skills: r.skills.into_iter().map(|s| SkillInfo { id: s.id, version: s.version }).collect(),
            attachments: r
                .attachments
                .into_iter()
                .map(|a| Attachment { kind: a.kind.into(), path: PathBuf::from(a.path) })
                .collect(),
        }
    }
}

/// A report this device has filed ([`FiledReport`]).
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FfiFiledReport {
    pub report_id: String,
    pub delete_token: String,
    pub issue_number: u64,
    pub issue_url: String,
    pub title: String,
    pub filed_at_ms: i64,
    pub seen_replies: u64,
}

impl From<FiledReport> for FfiFiledReport {
    fn from(r: FiledReport) -> Self {
        Self {
            report_id: r.report_id,
            delete_token: r.delete_token,
            issue_number: r.issue_number,
            issue_url: r.issue_url,
            title: r.title,
            filed_at_ms: r.filed_at_ms,
            seen_replies: r.seen_replies,
        }
    }
}

impl From<FfiFiledReport> for FiledReport {
    fn from(r: FfiFiledReport) -> Self {
        Self {
            report_id: r.report_id,
            delete_token: r.delete_token,
            issue_number: r.issue_number,
            issue_url: r.issue_url,
            title: r.title,
            filed_at_ms: r.filed_at_ms,
            seen_replies: r.seen_replies,
        }
    }
}

fn records(reports: Vec<FfiFiledReport>) -> Vec<FiledReport> {
    reports.into_iter().map(Into::into).collect()
}

fn ffi_records(reports: Vec<FiledReport>) -> Vec<FfiFiledReport> {
    reports.into_iter().map(Into::into).collect()
}

/// See [`SendOutcome`]. A filed report comes back as the record My Reports
/// keeps, titled from its description.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Enum)]
pub enum FfiSendOutcome {
    Filed { report: FfiFiledReport },
    Rejected { reason: String },
    Failed { reason: String },
}

/// File `report` ([`send::send`]). Blocking, network included.
#[uniffi::export]
pub fn bug_report_send(report: FfiBugReport, now_ms: i64) -> FfiSendOutcome {
    let report = BugReport::from(report);
    match send::send(&report) {
        SendOutcome::Filed(filed) => {
            FfiSendOutcome::Filed { report: FiledReport::new(filed, &report.description, now_ms).into() }
        }
        SendOutcome::Rejected(reason) => FfiSendOutcome::Rejected { reason },
        SendOutcome::Failed(reason) => FfiSendOutcome::Failed { reason },
    }
}

/// See [`Withdrawal`].
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Enum)]
pub enum FfiWithdrawal {
    Withdrawn,
    Refused { reason: String },
    Failed { reason: String },
}

/// Withdraw `report` ([`filed::withdraw`]). Remove the record on
/// `Withdrawn` only. Blocking, network included.
#[uniffi::export]
pub fn filed_report_withdraw(report: FfiFiledReport, now_ms: i64) -> FfiWithdrawal {
    match filed::withdraw(&report.into(), now_ms) {
        Withdrawal::Withdrawn => FfiWithdrawal::Withdrawn,
        Withdrawal::Refused(reason) => FfiWithdrawal::Refused { reason },
        Withdrawal::Failed(reason) => FfiWithdrawal::Failed { reason },
    }
}

/// See [`FiledReport::expires_at_ms`].
#[uniffi::export]
pub fn filed_report_expires_at_ms(report: FfiFiledReport) -> i64 {
    FiledReport::from(report).expires_at_ms()
}

/// See [`FiledReport::is_expired`].
#[uniffi::export]
pub fn filed_report_is_expired(report: FfiFiledReport, now_ms: i64) -> bool {
    FiledReport::from(report).is_expired(now_ms)
}

/// The stored list ([`filed::decode`]).
#[uniffi::export]
pub fn filed_reports_decode(stored: String) -> Vec<FfiFiledReport> {
    ffi_records(filed::decode(&stored))
}

/// The list as it is stored ([`filed::encode`]).
#[uniffi::export]
pub fn filed_reports_encode(reports: Vec<FfiFiledReport>) -> String {
    filed::encode(&records(reports))
}

/// See [`filed::remember`].
#[uniffi::export]
pub fn filed_reports_remember(reports: Vec<FfiFiledReport>, report: FfiFiledReport) -> Vec<FfiFiledReport> {
    ffi_records(filed::remember(&records(reports), report.into()))
}

/// See [`filed::forget`].
#[uniffi::export]
pub fn filed_reports_forget(reports: Vec<FfiFiledReport>, report_id: String) -> Vec<FfiFiledReport> {
    ffi_records(filed::forget(&records(reports), &report_id))
}

/// See [`filed::set_seen`].
#[uniffi::export]
pub fn filed_reports_set_seen(reports: Vec<FfiFiledReport>, report_id: String, replies: u64) -> Vec<FfiFiledReport> {
    ffi_records(filed::set_seen(&records(reports), &report_id, replies))
}

/// See [`filed::ReplyCheck`].
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FfiReplyCheck {
    pub changed: Vec<FfiFiledReport>,
    pub replied: Vec<FfiFiledReport>,
    pub retry: bool,
}

/// Ask how many people have replied on each unexpired report
/// ([`filed::check_replies`]). Blocking, network included.
#[uniffi::export]
pub fn filed_reports_check_replies(reports: Vec<FfiFiledReport>, now_ms: i64) -> FfiReplyCheck {
    let check = filed::check_replies(&records(reports), now_ms);
    FfiReplyCheck { changed: ffi_records(check.changed), replied: ffi_records(check.replied), retry: check.retry }
}

/// See [`ReportKind`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiContentReportKind {
    Response,
    Skill,
}

/// See [`Category`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiContentReportCategory {
    Offensive,
    Harmful,
    Wrong,
    Other,
}

/// See [`ContentReport`].
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FfiContentReport {
    pub kind: FfiContentReportKind,
    pub category: FfiContentReportCategory,
    pub text: String,
    #[uniffi(default = None)]
    pub prompt: Option<String>,
    #[uniffi(default = None)]
    pub note: Option<String>,
    #[uniffi(default = None)]
    pub skill_id: Option<String>,
    #[uniffi(default = None)]
    pub app_version: Option<String>,
}

/// See [`Delivery`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiDelivery {
    Delivered,
    Refused,
    Retry,
}

/// Send one content report ([`content_report::send`]). Blocking, network
/// included.
#[uniffi::export]
pub fn content_report_send(report: FfiContentReport) -> FfiDelivery {
    let report = ContentReport {
        kind: match report.kind {
            FfiContentReportKind::Response => ReportKind::Response,
            FfiContentReportKind::Skill => ReportKind::Skill,
        },
        category: match report.category {
            FfiContentReportCategory::Offensive => Category::Offensive,
            FfiContentReportCategory::Harmful => Category::Harmful,
            FfiContentReportCategory::Wrong => Category::Wrong,
            FfiContentReportCategory::Other => Category::Other,
        },
        text: report.text,
        prompt: report.prompt,
        note: report.note,
        skill_id: report.skill_id,
        app_version: report.app_version,
    };
    match content_report::send(&report) {
        Delivery::Delivered => FfiDelivery::Delivered,
        Delivery::Refused => FfiDelivery::Refused,
        Delivery::Retry => FfiDelivery::Retry,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(id: &str) -> FfiFiledReport {
        FfiFiledReport {
            report_id: id.into(),
            delete_token: "t".into(),
            issue_number: 1,
            issue_url: "https://github.com/example/ari/issues/1".into(),
            title: "Timers".into(),
            filed_at_ms: 0,
            seen_replies: 0,
        }
    }

    #[test]
    fn the_filed_list_crosses_and_comes_back() {
        let list = filed_reports_remember(vec![record("a")], record("b"));
        assert_eq!(filed_reports_decode(filed_reports_encode(list.clone())), list);
        assert_eq!(filed_reports_forget(list.clone(), "b".into()), [record("a")]);
        assert_eq!(filed_reports_set_seen(list, "a".into(), 2)[1].seen_replies, 2);
    }

    #[test]
    fn the_ticks_and_the_scrubber_cross() {
        use FfiAttachmentKind::*;
        assert_eq!(bug_report_toggle(vec![Log, Commands], AllAudio), [Log, AllAudio]);
        assert_eq!(bug_report_sending(false, vec![Log]), []);
        let secret = FfiKnownSecret { label: "ha_token".into(), value: "abcdefgh12345678".into() };
        assert_eq!(bug_report_scrub("token abcdefgh12345678".into(), vec![secret]), "token <redacted: ha_token>");
    }

    #[test]
    fn a_report_crosses_whole() {
        let report = FfiBugReport {
            install_id: "i".into(),
            platform: FfiPlatform::Linux,
            description: "d".into(),
            private_note: None,
            stack_trace: None,
            app: FfiAppInfo { version: "1".into(), build_type: "debug".into(), commit: None, engine_version: None, locale: None },
            setup: FfiSetupInfo { assistant: None, model: None, stt: None, tts: None, wake: None },
            device: FfiDeviceInfo {
                model: "m".into(),
                system: "Arch Linux".into(),
                chip: None,
                cpu_features: vec![],
                fingerprint: None,
                ram_free_mb: Some(512),
                storage_free_mb: None,
                network: None,
                battery_exempt: None,
                permissions: vec![],
            },
            skills: vec![],
            attachments: vec![FfiAttachment { kind: FfiAttachmentKind::Log, path: "/nowhere/logcat.txt".into() }],
        };
        let json = BugReport::from(report).wire_json();
        assert_eq!(json["platform"], "linux");
        assert_eq!(json["device"]["os"], "Arch Linux");
        assert_eq!(json["device"]["ramFreeMb"], 512);
        assert_eq!(json["attachments"][0]["kind"], "logcat");
    }
}
