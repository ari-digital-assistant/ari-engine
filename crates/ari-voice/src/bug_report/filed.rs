//! The reports a device has filed, as My Reports lists them, and the two
//! things done with them later: checking for replies and withdrawing.
//!
//! The frontend stores the list as the string [`encode`] gives, and nowhere
//! but on the device. It holds the delete tokens, the only thing that can
//! withdraw a report, and nothing on the server can rebuild it: that is why
//! the consent text says plainly that uninstalling Ari leaves only the
//! automatic 90-day deletion.

use serde_json::{Map, Value, json};

use super::send::{self, Filed, Replies, Withdrawal};

/// How long the server keeps a report's files, whether or not anybody asks.
pub const RETENTION_DAYS: i64 = 90;
const RETENTION_MS: i64 = RETENTION_DAYS * 24 * 60 * 60 * 1000;

/// Keeps the list finite on a device that reports a lot.
pub const MAX_RECORDS: usize = 50;

const TITLE_CHARS: usize = 80;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FiledReport {
    pub report_id: String,
    pub delete_token: String,
    pub issue_number: u64,
    pub issue_url: String,
    pub title: String,
    pub filed_at_ms: i64,
    /// Replies already announced, so the reply check only announces new
    /// ones.
    pub seen_replies: u64,
}

impl FiledReport {
    /// The record of a report just filed, titled from its description.
    pub fn new(filed: Filed, description: &str, now_ms: i64) -> Self {
        Self {
            report_id: filed.report_id,
            delete_token: filed.delete_token,
            issue_number: filed.issue_number,
            issue_url: filed.issue_url,
            title: title(description),
            filed_at_ms: now_ms,
            seen_replies: 0,
        }
    }

    /// When the stored files go. Worked out rather than stored, so it can
    /// never disagree with the server's own rule.
    pub fn expires_at_ms(&self) -> i64 {
        self.filed_at_ms + RETENTION_MS
    }

    pub fn is_expired(&self, now_ms: i64) -> bool {
        now_ms >= self.expires_at_ms()
    }
}

/// The first line of the description, cut to 80 characters.
pub fn title(description: &str) -> String {
    description.trim().lines().next().unwrap_or("").chars().take(TITLE_CHARS).collect()
}

/// The list as the frontend stores it.
pub fn encode(reports: &[FiledReport]) -> String {
    let entries: Vec<Value> = reports
        .iter()
        .map(|r| {
            json!({
                "id": r.report_id,
                "token": r.delete_token,
                "issue": r.issue_number,
                "url": r.issue_url,
                "title": r.title,
                "at": r.filed_at_ms,
                "seen": r.seen_replies,
            })
        })
        .collect();
    Value::Array(entries).to_string()
}

/// The stored list, or none of it when the string is corrupt.
///
/// Losing the list costs a tester the ability to withdraw by hand; the
/// 90-day deletion still runs. Dropping it beats failing the settings page
/// on a corrupt string. An entry with no id or no issue link is dropped on
/// its own.
pub fn decode(stored: &str) -> Vec<FiledReport> {
    let Ok(Value::Array(entries)) = serde_json::from_str::<Value>(stored) else { return Vec::new() };
    entries
        .iter()
        .filter_map(Value::as_object)
        .filter_map(|entry| {
            let text = |key: &str| entry.get(key).and_then(Value::as_str).unwrap_or("").to_string();
            let report_id = text("id");
            let issue_url = text("url");
            if report_id.trim().is_empty() || issue_url.trim().is_empty() {
                return None;
            }
            Some(FiledReport {
                report_id,
                delete_token: text("token"),
                issue_number: number(entry, "issue"),
                issue_url,
                title: text("title"),
                filed_at_ms: entry.get("at").and_then(Value::as_i64).unwrap_or(0),
                seen_replies: number(entry, "seen"),
            })
        })
        .collect()
}

fn number(entry: &Map<String, Value>, key: &str) -> u64 {
    entry.get(key).and_then(Value::as_u64).unwrap_or(0)
}

/// The list with `report` at the top, any older record of it gone, and
/// trimmed to [`MAX_RECORDS`].
pub fn remember(reports: &[FiledReport], report: FiledReport) -> Vec<FiledReport> {
    let older: Vec<FiledReport> = forget(reports, &report.report_id);
    std::iter::once(report).chain(older).take(MAX_RECORDS).collect()
}

/// The list without `report_id`.
pub fn forget(reports: &[FiledReport], report_id: &str) -> Vec<FiledReport> {
    reports.iter().filter(|r| r.report_id != report_id).cloned().collect()
}

/// The list with `report_id`'s announced replies set to `replies`.
pub fn set_seen(reports: &[FiledReport], report_id: &str, replies: u64) -> Vec<FiledReport> {
    reports
        .iter()
        .map(|r| if r.report_id == report_id { FiledReport { seen_replies: replies, ..r.clone() } } else { r.clone() })
        .collect()
}

/// What a reply check found.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReplyCheck {
    /// Reports whose count changed, with the new count. The frontend applies
    /// each with [`set_seen`] to whatever list it holds by then. Lower counts
    /// too, when a reply was deleted, so the next one still counts as new.
    pub changed: Vec<FiledReport>,
    /// The reports with replies nobody has been told about: announce these.
    pub replied: Vec<FiledReport>,
    /// The check stopped on network or server trouble. What it found before
    /// that still stands; ask again later.
    pub retry: bool,
}

/// Ask how many people have replied on each unexpired report. A report the
/// server no longer knows, withdrawn or expired, is skipped.
pub fn check_replies(reports: &[FiledReport], now_ms: i64) -> ReplyCheck {
    check_replies_at(send::BASE, reports, now_ms)
}

/// Withdraw `report`. An expired one is withdrawn without asking: its files
/// are already gone and the server has forgotten the id, so a call could
/// only ever be answered "no such report".
///
/// Remove the record on [`Withdrawal::Withdrawn`] only. Removing it on
/// anything else would strand a report the server still holds, with the
/// only token that could withdraw it thrown away.
pub fn withdraw(report: &FiledReport, now_ms: i64) -> Withdrawal {
    withdraw_at(send::BASE, report, now_ms)
}

fn check_replies_at(base: &str, reports: &[FiledReport], now_ms: i64) -> ReplyCheck {
    let mut check = ReplyCheck::default();
    for report in reports.iter().filter(|r| !r.is_expired(now_ms)) {
        let replies = match send::replies_at(base, &report.report_id, &report.delete_token) {
            Replies::Count(replies) => replies,
            Replies::Forgotten => continue,
            Replies::Failed(_) => {
                check.retry = true;
                break;
            }
        };
        if replies == report.seen_replies {
            continue;
        }
        let updated = FiledReport { seen_replies: replies, ..report.clone() };
        if replies > report.seen_replies {
            check.replied.push(updated.clone());
        }
        check.changed.push(updated);
    }
    check
}

fn withdraw_at(base: &str, report: &FiledReport, now_ms: i64) -> Withdrawal {
    if report.is_expired(now_ms) {
        return Withdrawal::Withdrawn;
    }
    send::withdraw_at(base, &report.report_id, &report.delete_token)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_server::{Server, nowhere};

    const DAY_MS: i64 = 24 * 60 * 60 * 1000;

    fn record(id: &str, seen: u64) -> FiledReport {
        FiledReport {
            report_id: id.into(),
            delete_token: format!("token-{id}"),
            issue_number: 7,
            issue_url: format!("https://github.com/example/ari/issues/{id}"),
            title: "Ari couldn't reach Home Assistant".into(),
            filed_at_ms: 1_000,
            seen_replies: seen,
        }
    }

    #[test]
    fn a_new_record_is_titled_from_the_first_line_of_the_description() {
        let filed = Filed { report_id: "r".into(), delete_token: "t".into(), issue_number: 3, issue_url: "u".into() };
        let report = FiledReport::new(filed, "\n  Timers never ring\nwhen the screen is off", 5);
        assert_eq!(report.title, "Timers never ring");
        assert_eq!(report.filed_at_ms, 5);
        assert_eq!(report.seen_replies, 0);
        assert_eq!(title(&"é".repeat(100)).chars().count(), 80);
        assert_eq!(title("   "), "");
    }

    #[test]
    fn a_report_expires_ninety_days_after_it_was_filed() {
        let report = record("a", 0);
        assert!(!report.is_expired(1_000 + 90 * DAY_MS - 1));
        assert!(report.is_expired(1_000 + 90 * DAY_MS));
    }

    #[test]
    fn the_list_survives_a_round_trip() {
        let reports = vec![record("a", 2), record("b", 0)];
        assert_eq!(decode(&encode(&reports)), reports);
    }

    #[test]
    fn the_list_android_stored_still_reads() {
        let stored = r#"[{"id":"a","token":"t","issue":12,"url":"https://github.com/example/ari/issues/12","title":"Timers","at":1700000000000,"seen":1}]"#;
        assert_eq!(
            decode(stored),
            [FiledReport {
                report_id: "a".into(),
                delete_token: "t".into(),
                issue_number: 12,
                issue_url: "https://github.com/example/ari/issues/12".into(),
                title: "Timers".into(),
                filed_at_ms: 1_700_000_000_000,
                seen_replies: 1,
            }]
        );
    }

    #[test]
    fn a_corrupt_list_reads_as_empty_and_a_broken_entry_is_dropped() {
        assert_eq!(decode(""), []);
        assert_eq!(decode("not json"), []);
        assert_eq!(decode(r#"{"id":"a"}"#), []);
        let stored = r#"[{"id":"","url":"u"},{"id":"b"},7,{"id":"c","url":"u"}]"#;
        assert_eq!(decode(stored).iter().map(|r| r.report_id.as_str()).collect::<Vec<_>>(), ["c"]);
    }

    #[test]
    fn remembering_puts_the_newest_first_once_and_keeps_fifty() {
        let older: Vec<FiledReport> = (0..50).map(|n| record(&n.to_string(), 0)).collect();
        let list = remember(&older, record("new", 0));
        assert_eq!(list.len(), 50);
        assert_eq!(list[0].report_id, "new");
        assert_eq!(list[49].report_id, "48");

        let again = remember(&list, record("7", 3));
        assert_eq!(again.iter().filter(|r| r.report_id == "7").count(), 1);
        assert_eq!(again[0], record("7", 3));
    }

    #[test]
    fn forgetting_and_marking_touch_only_their_own_report() {
        let list = vec![record("a", 0), record("b", 0)];
        assert_eq!(forget(&list, "a"), [record("b", 0)]);
        assert_eq!(set_seen(&list, "b", 4), [record("a", 0), record("b", 4)]);
    }

    #[test]
    fn new_replies_are_announced_and_a_lower_count_is_still_recorded() {
        let server = Server::new();
        let base = server.url("/api/bug");
        let requests = server.answer(vec![
            ("200 OK", r#"{"replies":2}"#.into()),
            ("200 OK", r#"{"replies":1}"#.into()),
            ("200 OK", r#"{"replies":4}"#.into()),
        ]);
        let list = vec![record("more", 1), record("same", 1), record("fewer", 5)];

        let check = check_replies_at(&base, &list, 2_000);

        assert_eq!(check.replied, [record("more", 2)]);
        assert_eq!(check.changed, [record("more", 2), record("fewer", 4)]);
        assert!(!check.retry);
        let lines: Vec<String> = requests.join().unwrap().iter().map(|r| r.line().to_string()).collect();
        assert_eq!(
            lines,
            [
                "POST /api/bug/more/status HTTP/1.1",
                "POST /api/bug/same/status HTTP/1.1",
                "POST /api/bug/fewer/status HTTP/1.1",
            ]
        );
    }

    #[test]
    fn expired_and_forgotten_reports_are_skipped() {
        let server = Server::new();
        let base = server.url("/api/bug");
        let requests = server.answer(vec![("404 Not Found", String::new())]);
        let mut expired = record("old", 0);
        expired.filed_at_ms = -90 * DAY_MS;

        let check = check_replies_at(&base, &[expired, record("gone", 0)], 0);

        assert_eq!(check, ReplyCheck::default());
        assert_eq!(requests.join().unwrap().len(), 1);
    }

    #[test]
    fn trouble_stops_the_check_and_keeps_what_it_found() {
        let server = Server::new();
        let base = server.url("/api/bug");
        let requests =
            server.answer(vec![("200 OK", r#"{"replies":1}"#.into()), ("503 Service Unavailable", String::new())]);

        let check = check_replies_at(&base, &[record("a", 0), record("b", 0), record("c", 0)], 2_000);

        assert_eq!(check.replied, [record("a", 1)]);
        assert!(check.retry);
        assert_eq!(requests.join().unwrap().len(), 2);
    }

    #[test]
    fn an_expired_report_is_withdrawn_without_asking() {
        let report = record("a", 0);
        assert_eq!(withdraw_at(&nowhere(), &report, report.expires_at_ms()), Withdrawal::Withdrawn);
        assert!(matches!(withdraw_at(&nowhere(), &report, 2_000), Withdrawal::Failed(_)));
    }
}
