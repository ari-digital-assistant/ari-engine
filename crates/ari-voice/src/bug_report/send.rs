//! The calls to the bug-report endpoint on heyari.dev.
//!
//! Sending takes three steps rather than one: create the report and get
//! somewhere to put the files, upload them straight to storage, then
//! finalise, which is what files the public issue. Split that way, an issue
//! is never filed pointing at attachments that failed to upload: an issue
//! linking to evidence that does not exist is worse than no issue at all.

use std::fs::File;
use std::time::Duration;

use reqwest::blocking::{Body, Client};
use reqwest::header::CONTENT_TYPE;
use serde_json::{Map, Value, json};

use super::{Attachment, BugReport};

pub(crate) const BASE: &str = "https://heyari.dev/api/bug";

const CONNECT_TIMEOUT: Duration = Duration::from_secs(15);

/// The Android client allowed 30 s per read on a POST and 60 s on an upload,
/// after a 15 s connect. reqwest's blocking client has no per-read timeout,
/// so each whole request gets both.
const POST_TIMEOUT: Duration = Duration::from_secs(45);
const PUT_TIMEOUT: Duration = Duration::from_secs(75);

/// A filed report, as the confirmation shows it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Filed {
    pub report_id: String,
    /// The only thing that can withdraw the report. The server keeps a hash
    /// of it and nothing more.
    pub delete_token: String,
    pub issue_number: u64,
    pub issue_url: String,
}

/// Three outcomes rather than a nullable success, because each needs
/// something different from the reporter: nothing, a correction, or a retry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SendOutcome {
    Filed(Filed),
    /// The server refused the report itself, with its reason. Sending it
    /// again changes nothing.
    Rejected(String),
    /// Network, TLS, a 5xx. Worth another go.
    Failed(String),
}

/// What became of a request to withdraw a report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Withdrawal {
    /// The stored files are erased and the public issue redacted.
    Withdrawn,
    /// The server refused, with its reason: most often it no longer knows
    /// the report.
    Refused(String),
    /// Network or server trouble.
    Failed(String),
}

/// How many people have replied on a report's issue.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Replies {
    Count(u64),
    /// The server no longer knows the report: withdrawn, or past its 90
    /// days.
    Forgotten,
    /// Network or server trouble. Worth asking again later.
    Failed(String),
}

/// File `report`.
pub fn send(report: &BugReport) -> SendOutcome {
    send_to(BASE, report)
}

/// Withdraw a report: the server erases the files it holds and redacts the
/// public issue.
pub fn withdraw(report_id: &str, delete_token: &str) -> Withdrawal {
    withdraw_at(BASE, report_id, delete_token)
}

/// How many people have replied on the report's issue. The server leaves
/// bots' comments out of the count.
pub fn replies(report_id: &str, delete_token: &str) -> Replies {
    replies_at(BASE, report_id, delete_token)
}

/// Why a call did not go through.
#[derive(Debug, Clone, PartialEq, Eq)]
enum CallError {
    /// The request's own fault, refused identically next time.
    Rejected(String),
    Failed(String),
}

fn failed(e: reqwest::Error) -> CallError {
    CallError::Failed(format!("request failed: {e}"))
}

fn client() -> Result<Client, CallError> {
    crate::https::builder().connect_timeout(CONNECT_TIMEOUT).build().map_err(failed)
}

pub(crate) fn send_to(base: &str, report: &BugReport) -> SendOutcome {
    let filed = client().and_then(|client| {
        let (created, uploads) = create(&client, base, report)?;
        for (attachment, upload) in uploads {
            put(&client, attachment, &upload)?;
        }
        finalise(&client, base, created)
    });
    match filed {
        Ok(filed) => SendOutcome::Filed(filed),
        Err(CallError::Rejected(reason)) => SendOutcome::Rejected(reason),
        Err(CallError::Failed(reason)) => SendOutcome::Failed(reason),
    }
}

pub(crate) fn withdraw_at(base: &str, report_id: &str, delete_token: &str) -> Withdrawal {
    let body = json!({ "deleteToken": delete_token });
    match client().and_then(|client| post_json(&client, &format!("{base}/{report_id}/delete"), &body)) {
        Ok(_) => Withdrawal::Withdrawn,
        Err(CallError::Rejected(reason)) => Withdrawal::Refused(reason),
        Err(CallError::Failed(reason)) => Withdrawal::Failed(reason),
    }
}

pub(crate) fn replies_at(base: &str, report_id: &str, delete_token: &str) -> Replies {
    let body = json!({ "deleteToken": delete_token });
    match client().and_then(|client| post_json(&client, &format!("{base}/{report_id}/status"), &body)) {
        Ok(Some(reply)) => Replies::Count(reply.get("replies").and_then(Value::as_u64).unwrap_or(0)),
        Ok(None) | Err(CallError::Rejected(_)) => Replies::Forgotten,
        Err(CallError::Failed(reason)) => Replies::Failed(reason),
    }
}

/// What the server said when the report was created: an id and the token
/// that can later withdraw it.
struct Created {
    report_id: String,
    delete_token: String,
}

/// One pre-signed PUT the server offered.
struct Upload {
    url: String,
    content_type: String,
}

fn create<'a>(
    client: &Client,
    base: &str,
    report: &'a BugReport,
) -> Result<(Created, Vec<(&'a Attachment, Upload)>), CallError> {
    let reply = post_json(client, base, &report.wire_json())?
        .ok_or_else(|| CallError::Failed("the server accepted the report but said nothing back".into()))?;
    let field = |entry: &Map<String, Value>, key: &str| {
        entry
            .get(key)
            .and_then(Value::as_str)
            .map(str::to_string)
            .ok_or_else(|| CallError::Failed(format!("the server's reply has no {key}")))
    };
    let created = Created { report_id: field(&reply, "reportId")?, delete_token: field(&reply, "deleteToken")? };
    let offered = reply
        .get("uploads")
        .and_then(Value::as_array)
        .ok_or_else(|| CallError::Failed("the server's reply has no uploads".into()))?;
    let uploads = offered
        .iter()
        .map(|entry| {
            let entry = entry
                .as_object()
                .ok_or_else(|| CallError::Failed("an upload in the server's reply is not an object".into()))?;
            let kind = field(entry, "kind")?;
            let attachment = report.attachments.iter().find(|a| a.kind.wire_name() == kind).ok_or_else(|| {
                CallError::Failed(format!("the server offered an upload for {kind}, which was never sent"))
            })?;
            Ok((attachment, Upload { url: field(entry, "url")?, content_type: field(entry, "contentType")? }))
        })
        .collect::<Result<_, CallError>>()?;
    Ok((created, uploads))
}

/// Straight to storage, never back through the endpoint.
///
/// The byte count was signed into the URL, so a file that changed size since
/// it was staged is refused by storage rather than stored truncated. Storage
/// that is down, slow or busy (5xx, 408, 429) is worth another go; any other
/// refusal would come back the same.
fn put(client: &Client, attachment: &Attachment, upload: &Upload) -> Result<(), CallError> {
    let name = attachment.kind.wire_name();
    let file = File::open(&attachment.path).map_err(|e| CallError::Failed(format!("could not read {name}: {e}")))?;
    let length = file.metadata().map_err(|e| CallError::Failed(format!("could not read {name}: {e}")))?.len();
    let response = client
        .put(&upload.url)
        .header(CONTENT_TYPE, &upload.content_type)
        .timeout(PUT_TIMEOUT)
        .body(Body::sized(file, length))
        .send()
        .map_err(failed)?;
    let status = response.status().as_u16();
    if (200..300).contains(&status) {
        return Ok(());
    }
    if status == 408 || status == 429 || status >= 500 {
        return Err(CallError::Failed(format!("storage couldn't take {name} ({status})")));
    }
    Err(CallError::Rejected(format!("upload of {name} refused ({status})")))
}

fn finalise(client: &Client, base: &str, created: Created) -> Result<Filed, CallError> {
    let reply = post_json(client, &format!("{base}/{}/finalise", created.report_id), &json!({}))?
        .ok_or_else(|| CallError::Failed("the report was finalised but no issue came back".into()))?;
    let issue_number = reply
        .get("issueNumber")
        .and_then(Value::as_u64)
        .ok_or_else(|| CallError::Failed("the server's reply has no issueNumber".into()))?;
    let issue_url = reply
        .get("issueUrl")
        .and_then(Value::as_str)
        .ok_or_else(|| CallError::Failed("the server's reply has no issueUrl".into()))?;
    Ok(Filed {
        report_id: created.report_id,
        delete_token: created.delete_token,
        issue_number,
        issue_url: issue_url.to_string(),
    })
}

/// `Ok(None)` when the server answered with no body, which the withdrawal
/// does. A 4xx is the report's own fault and would be refused identically
/// next time, so it is [`CallError::Rejected`] rather than something to
/// retry.
fn post_json(client: &Client, url: &str, body: &Value) -> Result<Option<Map<String, Value>>, CallError> {
    let response = client
        .post(url)
        .header(CONTENT_TYPE, "application/json; charset=utf-8")
        .timeout(POST_TIMEOUT)
        .body(body.to_string())
        .send()
        .map_err(failed)?;
    let status = response.status().as_u16();
    if (400..500).contains(&status) {
        return Err(CallError::Rejected(refusal_reason(&response.text().unwrap_or_default())));
    }
    if !(200..300).contains(&status) {
        return Err(CallError::Failed(format!("the reporting service is unavailable ({status})")));
    }
    let text = response.text().map_err(failed)?;
    if text.trim().is_empty() {
        return Ok(None);
    }
    serde_json::from_str(&text)
        .map(Some)
        .map_err(|e| CallError::Failed(format!("the reporting service sent an unreadable reply: {e}")))
}

/// The server's own words where it gave any. It never echoes what was sent,
/// so this cannot reflect the reporter's text back at them.
fn refusal_reason(body: &str) -> String {
    serde_json::from_str::<Map<String, Value>>(body)
        .ok()
        .and_then(|reply| reply.get("error").and_then(Value::as_str).map(str::to_string))
        .filter(|reason| !reason.trim().is_empty())
        .unwrap_or_else(|| "the report was refused".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bug_report::{AppInfo, AttachmentKind, DeviceInfo, Platform, SetupInfo};
    use crate::test_server::{Server, nowhere};
    use std::fs;
    use std::path::Path;

    fn report(dir: &Path, attachments: &[(AttachmentKind, &[u8])]) -> BugReport {
        BugReport {
            install_id: "a3f1c9d2-4e5b-4a71-9f00-1c2d3e4f5a6b".into(),
            platform: Platform::Linux,
            description: "Ari couldn't reach Home Assistant".into(),
            private_note: None,
            stack_trace: None,
            app: AppInfo { version: "0.3.0".into(), build_type: "debug".into(), ..AppInfo::default() },
            setup: SetupInfo::default(),
            device: DeviceInfo { model: "ThinkPad".into(), system: "Arch Linux".into(), ..DeviceInfo::default() },
            skills: Vec::new(),
            attachments: attachments
                .iter()
                .map(|&(kind, bytes)| {
                    let path = dir.join(kind.file_name());
                    fs::write(&path, bytes).unwrap();
                    Attachment { kind, path }
                })
                .collect(),
        }
    }

    fn created(server: &Server, kinds: &[&str]) -> String {
        let uploads: Vec<Value> = kinds
            .iter()
            .map(|kind| json!({"kind": kind, "url": server.url(&format!("/bucket/{kind}")), "contentType": "text/plain"}))
            .collect();
        json!({"reportId": "r-1", "deleteToken": "t-1", "uploads": uploads}).to_string()
    }

    const FINALISED: &str = r#"{"issueNumber":42,"issueUrl":"https://github.com/example/ari/issues/42"}"#;

    #[test]
    fn a_report_is_created_uploaded_and_then_filed() {
        let dir = tempfile::tempdir().unwrap();
        let report = report(dir.path(), &[(AttachmentKind::Log, b"the log")]);
        let server = Server::new();
        let base = server.url("/api/bug");
        let replies =
            vec![("201 Created", created(&server, &["logcat"])), ("200 OK", String::new()), ("200 OK", FINALISED.into())];
        let requests = server.answer(replies);

        let outcome = send_to(&base, &report);

        assert_eq!(
            outcome,
            SendOutcome::Filed(Filed {
                report_id: "r-1".into(),
                delete_token: "t-1".into(),
                issue_number: 42,
                issue_url: "https://github.com/example/ari/issues/42".into(),
            })
        );
        let requests = requests.join().unwrap();
        assert_eq!(requests[0].line(), "POST /api/bug HTTP/1.1");
        assert_eq!(requests[0].header("content-type").as_deref(), Some("application/json; charset=utf-8"));
        assert_eq!(requests[0].json(), report.wire_json());
        assert_eq!(requests[1].line(), "PUT /bucket/logcat HTTP/1.1");
        assert_eq!(requests[1].header("content-type").as_deref(), Some("text/plain"));
        assert_eq!(requests[1].header("content-length").as_deref(), Some("7"));
        assert_eq!(requests[1].body, b"the log");
        assert_eq!(requests[2].line(), "POST /api/bug/r-1/finalise HTTP/1.1");
        assert_eq!(requests[2].json(), json!({}));
    }

    #[test]
    fn a_refusal_carries_the_servers_reason_and_nothing_more_is_sent() {
        let dir = tempfile::tempdir().unwrap();
        let report = report(dir.path(), &[(AttachmentKind::Log, b"the log")]);
        let server = Server::new();
        let base = server.url("/api/bug");
        let requests = server.answer(vec![("400 Bad Request", r#"{"error":"description is too long"}"#.into())]);

        assert_eq!(send_to(&base, &report), SendOutcome::Rejected("description is too long".into()));
        assert_eq!(requests.join().unwrap().len(), 1);
    }

    #[test]
    fn an_upload_storage_refuses_stops_the_report_before_it_is_filed() {
        let dir = tempfile::tempdir().unwrap();
        let report = report(dir.path(), &[(AttachmentKind::Log, b"the log")]);
        let server = Server::new();
        let base = server.url("/api/bug");
        let replies = vec![("201 Created", created(&server, &["logcat"])), ("403 Forbidden", String::new())];
        let requests = server.answer(replies);

        assert_eq!(send_to(&base, &report), SendOutcome::Rejected("upload of logcat refused (403)".into()));
        assert_eq!(requests.join().unwrap().len(), 2);
    }

    #[test]
    fn storage_that_is_busy_is_worth_another_go() {
        let dir = tempfile::tempdir().unwrap();
        let report = report(dir.path(), &[(AttachmentKind::Log, b"the log")]);
        let server = Server::new();
        let base = server.url("/api/bug");
        let replies = vec![("201 Created", created(&server, &["logcat"])), ("503 Service Unavailable", String::new())];
        let requests = server.answer(replies);

        assert_eq!(send_to(&base, &report), SendOutcome::Failed("storage couldn't take logcat (503)".into()));
        requests.join().unwrap();
    }

    #[test]
    fn an_upload_for_something_never_sent_is_the_servers_trouble() {
        let dir = tempfile::tempdir().unwrap();
        let report = report(dir.path(), &[(AttachmentKind::Log, b"the log")]);
        let server = Server::new();
        let base = server.url("/api/bug");
        let replies = vec![("201 Created", created(&server, &["screenshot"]))];
        let requests = server.answer(replies);

        assert_eq!(
            send_to(&base, &report),
            SendOutcome::Failed("the server offered an upload for screenshot, which was never sent".into())
        );
        requests.join().unwrap();
    }

    #[test]
    fn a_server_that_is_down_or_says_nothing_is_worth_another_go() {
        let dir = tempfile::tempdir().unwrap();
        let report = report(dir.path(), &[]);
        for (status, body, reason) in [
            ("502 Bad Gateway", "", "the reporting service is unavailable (502)"),
            ("204 No Content", "", "the server accepted the report but said nothing back"),
            ("201 Created", r#"{"deleteToken":"t"}"#, "the server's reply has no reportId"),
        ] {
            let server = Server::new();
            let base = server.url("/api/bug");
            let requests = server.answer(vec![(status, body.into())]);

            assert_eq!(send_to(&base, &report), SendOutcome::Failed(reason.into()), "{status}");
            requests.join().unwrap();
        }
        assert!(matches!(send_to(&nowhere(), &report), SendOutcome::Failed(_)));
    }

    #[test]
    fn a_report_with_nothing_attached_goes_straight_to_finalise() {
        let dir = tempfile::tempdir().unwrap();
        let report = report(dir.path(), &[]);
        let server = Server::new();
        let base = server.url("/api/bug");
        let replies = vec![("201 Created", created(&server, &[])), ("200 OK", FINALISED.into())];
        let requests = server.answer(replies);

        assert!(matches!(send_to(&base, &report), SendOutcome::Filed(_)));
        assert_eq!(requests.join().unwrap()[1].line(), "POST /api/bug/r-1/finalise HTTP/1.1");
    }

    #[test]
    fn withdrawing_posts_the_token() {
        let server = Server::new();
        let base = server.url("/api/bug");
        let requests = server.answer(vec![("204 No Content", String::new())]);

        assert_eq!(withdraw_at(&base, "r-1", "t-1"), Withdrawal::Withdrawn);
        let requests = requests.join().unwrap();
        assert_eq!(requests[0].line(), "POST /api/bug/r-1/delete HTTP/1.1");
        assert_eq!(requests[0].json(), json!({"deleteToken": "t-1"}));
    }

    #[test]
    fn a_withdrawal_can_be_refused_or_fail() {
        let server = Server::new();
        let base = server.url("/api/bug");
        let requests = server.answer(vec![("404 Not Found", r#"{"error":"no such report"}"#.into())]);
        assert_eq!(withdraw_at(&base, "r-1", "t-1"), Withdrawal::Refused("no such report".into()));
        requests.join().unwrap();

        // Android let this one escape as an exception.
        assert!(matches!(withdraw_at(&nowhere(), "r-1", "t-1"), Withdrawal::Failed(_)));
    }

    #[test]
    fn the_reply_count_comes_back_or_the_report_is_forgotten() {
        for (status, body, expected) in [
            ("200 OK", r#"{"replies":3}"#, Replies::Count(3)),
            ("200 OK", "{}", Replies::Count(0)),
            ("204 No Content", "", Replies::Forgotten),
            ("404 Not Found", r#"{"error":"no such report"}"#, Replies::Forgotten),
            ("500 Internal Server Error", "", Replies::Failed("the reporting service is unavailable (500)".into())),
        ] {
            let server = Server::new();
            let base = server.url("/api/bug");
            let requests = server.answer(vec![(status, body.into())]);

            assert_eq!(replies_at(&base, "r-1", "t-1"), expected, "{status} {body}");
            let requests = requests.join().unwrap();
            assert_eq!(requests[0].line(), "POST /api/bug/r-1/status HTTP/1.1");
            assert_eq!(requests[0].json(), json!({"deleteToken": "t-1"}));
        }
    }

    #[test]
    fn a_refusal_without_a_reason_gets_a_generic_one() {
        assert_eq!(refusal_reason(r#"{"error":"too many reports today"}"#), "too many reports today");
        assert_eq!(refusal_reason(r#"{"error":" "}"#), "the report was refused");
        assert_eq!(refusal_reason("<html>Bad Request</html>"), "the report was refused");
    }
}
