//! Reporting one of Ari's answers or a skill, moved from ari-android's
//! `reporting/`.
//!
//! Play's AI-Generated Content policy requires reporting to reach the
//! developer without leaving the app, so this is a real request rather than
//! a share sheet or a mailto:. The endpoint emails the maintainer; nothing
//! about the user goes with it beyond what the dialog showed them.
//!
//! The frontend says "sent" the moment the user confirms and keeps trying in
//! the background on [`Delivery::Retry`]: the user cannot act on a failed
//! round trip, so blocking them on one would only be worse.
//!
//! Blocking: callers run it off the main thread.

use std::time::Duration;

use reqwest::header::CONTENT_TYPE;
use serde_json::{Map, Value, json};

const ENDPOINT: &str = "https://heyari.dev/api/report";

/// The Android client allowed 15 s to connect and 15 s per read.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
const TIMEOUT: Duration = Duration::from_secs(30);

/// What is being reported. The email labels the two differently.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReportKind {
    Response,
    Skill,
}

impl ReportKind {
    fn wire_name(self) -> &'static str {
        match self {
            Self::Response => "response",
            Self::Skill => "skill",
        }
    }
}

/// Why the user is reporting something. Sent verbatim: the server rejects
/// anything else.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Category {
    Offensive,
    Harmful,
    Wrong,
    Other,
}

impl Category {
    fn wire_name(self) -> &'static str {
        match self {
            Self::Offensive => "offensive",
            Self::Harmful => "harmful",
            Self::Wrong => "wrong",
            Self::Other => "other",
        }
    }
}

/// A report the user chose to send, exactly as the confirmation showed it.
///
/// `prompt` is `None` when the user unticked "include what I said": the
/// offending answer alone is still worth having, and their own words are
/// theirs to withhold. `skill_id` is `None` when the engine could not tie the
/// turn to a skill, which is every plain-text answer: a guess here would be a
/// fabrication in someone's inbox.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContentReport {
    pub kind: ReportKind,
    pub category: Category,
    pub text: String,
    pub prompt: Option<String>,
    pub note: Option<String>,
    pub skill_id: Option<String>,
    pub app_version: Option<String>,
}

impl ContentReport {
    /// The body of `POST /api/report`, or `None` when there is no text to
    /// report, which is the one input the server will not take. Optional
    /// fields are left out rather than sent blank, so "not recorded" reads as
    /// absent in the email.
    pub fn body(&self) -> Option<Value> {
        if self.text.trim().is_empty() {
            return None;
        }
        let mut body = Map::new();
        body.insert("kind".into(), json!(self.kind.wire_name()));
        body.insert("category".into(), json!(self.category.wire_name()));
        body.insert("text".into(), json!(self.text));
        for (key, value) in [
            ("prompt", &self.prompt),
            ("note", &self.note),
            ("skillId", &self.skill_id),
            ("appVersion", &self.app_version),
        ] {
            if let Some(value) = value.as_deref().filter(|v| !v.trim().is_empty()) {
                body.insert(key.into(), json!(value));
            }
        }
        Some(Value::Object(body))
    }
}

/// What became of one attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Delivery {
    Delivered,
    /// The report is wrong and would be just as wrong next time: blank, or
    /// refused with a 4xx. Retrying would only burn battery.
    Refused,
    /// No network, a dead endpoint, a 5xx. The user was told it is sent, so
    /// it had better go: try again later.
    Retry,
}

pub fn send(report: &ContentReport) -> Delivery {
    send_to(ENDPOINT, report)
}

fn send_to(endpoint: &str, report: &ContentReport) -> Delivery {
    let Some(body) = report.body() else { return Delivery::Refused };
    let response = crate::https::builder()
        .connect_timeout(CONNECT_TIMEOUT)
        .timeout(TIMEOUT)
        .build()
        .and_then(|client| {
            client
                .post(endpoint)
                .header(CONTENT_TYPE, "application/json; charset=utf-8")
                .body(body.to_string())
                .send()
        });
    match response.map(|r| r.status().as_u16()) {
        Ok(200..=299) => Delivery::Delivered,
        Ok(400..=499) => Delivery::Refused,
        _ => Delivery::Retry,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_server::{Server, nowhere};

    fn report() -> ContentReport {
        ContentReport {
            kind: ReportKind::Response,
            category: Category::Wrong,
            text: "The capital of Malta is Mdina.".into(),
            prompt: None,
            note: None,
            skill_id: None,
            app_version: None,
        }
    }

    #[test]
    fn the_body_carries_what_was_reported_and_why() {
        assert_eq!(
            report().body(),
            Some(json!({"kind": "response", "category": "wrong", "text": "The capital of Malta is Mdina."}))
        );
    }

    #[test]
    fn the_optional_fields_go_only_when_they_say_something() {
        let mut full = report();
        full.kind = ReportKind::Skill;
        full.category = Category::Offensive;
        full.prompt = Some("what's the capital of Malta".into());
        full.note = Some("  ".into());
        full.skill_id = Some("dev.heyari.wikipedia".into());
        full.app_version = Some("0.9.3".into());
        assert_eq!(
            full.body(),
            Some(json!({
                "kind": "skill",
                "category": "offensive",
                "text": "The capital of Malta is Mdina.",
                "prompt": "what's the capital of Malta",
                "skillId": "dev.heyari.wikipedia",
                "appVersion": "0.9.3",
            }))
        );
    }

    #[test]
    fn every_category_has_the_name_the_server_accepts() {
        let names: Vec<&str> =
            [Category::Offensive, Category::Harmful, Category::Wrong, Category::Other].map(Category::wire_name).into();
        assert_eq!(names, ["offensive", "harmful", "wrong", "other"]);
    }

    #[test]
    fn a_blank_report_is_refused_without_being_sent() {
        let mut blank = report();
        blank.text = " \n".into();
        assert_eq!(blank.body(), None);
        assert_eq!(send_to(&nowhere(), &blank), Delivery::Refused);
    }

    #[test]
    fn a_2xx_delivers_a_4xx_refuses_and_anything_else_retries() {
        for (status, expected) in [
            ("202 Accepted", Delivery::Delivered),
            ("400 Bad Request", Delivery::Refused),
            ("429 Too Many Requests", Delivery::Refused),
            ("502 Bad Gateway", Delivery::Retry),
        ] {
            let server = Server::new();
            let endpoint = server.url("/api/report");
            let requests = server.answer(vec![(status, String::new())]);

            assert_eq!(send_to(&endpoint, &report()), expected, "{status}");
            let requests = requests.join().unwrap();
            assert_eq!(requests[0].line(), "POST /api/report HTTP/1.1");
            assert_eq!(requests[0].header("content-type").as_deref(), Some("application/json; charset=utf-8"));
            assert_eq!(Some(requests[0].json()), report().body());
        }
        assert_eq!(send_to(&nowhere(), &report()), Delivery::Retry);
    }
}
