//! Credentials and personal details taken out of a log before it leaves the
//! device, moved from ari-android's `LogScrubber.kt`.
//!
//! Two passes, in this order. First the values the frontend actually holds
//! (stored secrets, configured endpoints, saved place names), because those
//! are exact and can be redacted with certainty. Then a short list of patterns
//! for things nobody stored but a log can still carry.
//!
//! Deliberately conservative. Over-eager scrubbing destroys the diagnostic
//! value that made the log worth collecting: a rule that ate router confidence
//! scores or timestamps would leave a redacted log nobody can debug from. Bare
//! local phone numbers and unrecognised addresses survive this, which is
//! exactly why a scrubbed log still goes to private storage and never into a
//! public issue, and why the report form offers a separate private note
//! rather than asking people to trust the scrubber with free text.

use std::sync::LazyLock;

use regex::{Captures, Regex};

/// A value the frontend stored and therefore knows is sensitive, with the
/// name it should be replaced by.
///
/// The label is the point. `<redacted: home-assistant_token>` still tells a
/// maintainer which credential was in play at that line, which a row of
/// asterisks does not.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KnownSecret {
    pub label: String,
    pub value: String,
}

/// Below this, a stored value is more likely to be a locale or a unit than a
/// credential, and redacting "en" everywhere would be worse than useless.
const MIN_LENGTH: usize = 8;

pub struct Scrubber {
    known: Vec<KnownSecret>,
}

impl Scrubber {
    pub fn new(secrets: &[KnownSecret]) -> Self {
        let mut known: Vec<KnownSecret> = Vec::new();
        for secret in secrets.iter().flat_map(|s| [Some(s.clone()), host_of(s)]).flatten() {
            if secret.value.chars().count() >= MIN_LENGTH && !known.iter().any(|k| k.value == secret.value) {
                known.push(secret);
            }
        }
        // Longest first. A short secret that happens to be a substring of a
        // longer one would otherwise chop the longer one in half and leave
        // its tail in the clear.
        known.sort_by_key(|k| std::cmp::Reverse(k.value.chars().count()));
        Self { known }
    }

    pub fn scrub(&self, text: &str) -> String {
        let mut out = text.to_string();
        for secret in &self.known {
            out = out.replace(&secret.value, &redacted(&secret.label));
        }
        for rule in RULES.iter() {
            out = rule.apply(&out);
        }
        out
    }
}

fn redacted(label: &str) -> String {
    format!("<redacted: {label}>")
}

/// A stored endpoint is usually logged as a full URL, but not always: the
/// bare host turns up in DNS failures and certificate errors on its own.
fn host_of(secret: &KnownSecret) -> Option<KnownSecret> {
    let rest = secret.value.strip_prefix("https://").or_else(|| secret.value.strip_prefix("http://"))?;
    let authority = rest.split(['/', '?', '#']).next()?;
    let host_port = authority.rsplit('@').next()?;
    let host = match host_port.strip_prefix('[') {
        Some(bracketed) => bracketed.split(']').next()?,
        None => host_port.split(':').next()?,
    };
    (!host.is_empty()).then(|| KnownSecret { label: secret.label.clone(), value: host.to_string() })
}

struct Rule {
    label: &'static str,
    regex: Regex,
    /// Which capture group holds the sensitive part. Zero redacts the whole
    /// match. Anything else must be the final group in the pattern, because
    /// everything from its start to the end of the match is replaced: that
    /// is what keeps `Authorization:` readable while its value goes.
    group: usize,
}

impl Rule {
    fn new(label: &'static str, pattern: &str, group: usize) -> Self {
        Self { label, regex: Regex::new(pattern).expect("scrub patterns are valid"), group }
    }

    fn apply(&self, text: &str) -> String {
        self.regex
            .replace_all(text, |caps: &Captures| {
                let whole = caps.get(0).expect("a match has group 0");
                if self.group == 0 {
                    return redacted(self.label);
                }
                match caps.get(self.group) {
                    Some(part) => format!("{}{}", &text[whole.start()..part.start()], redacted(self.label)),
                    None => whole.as_str().to_string(),
                }
            })
            .into_owned()
    }
}

static RULES: LazyLock<Vec<Rule>> = LazyLock::new(|| {
    vec![
        Rule::new("email", r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", 0),
        Rule::new("jwt", r"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]+", 0),
        // Keeps the field name so the line still says what was missing. The
        // optional scheme word is part of group 2 on purpose: in
        // `Authorization: Bearer ghp_...` the secret is the third token, and
        // a rule that stopped at "Bearer" would redact the scheme and publish
        // the credential.
        Rule::new(
            "credential",
            r#"(?i)\b(bearer|token|api[_-]?key|apikey|password|secret|authorization)\b(["']?\s*[:=]\s*["']?(?:(?:bearer|basic)\s+)?)([^\s"',}]+)"#,
            3,
        ),
        // A scheme with no field name in front of it, as most HTTP clients
        // log it. Runs after the rule above so it cannot fire a second time
        // on what that one already redacted.
        Rule::new("credential", r"(?i)\b(?:bearer|basic)\s+([A-Za-z0-9._~+/=-]{8,})", 1),
        Rule::new("ip address", r"\b\d{1,3}(?:\.\d{1,3}){3}\b(?::\d{1,5})?", 0),
        Rule::new("mac address", r"\b(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}\b", 0),
        // Only with an explicit country prefix. Eight bare digits is also a
        // timestamp, a byte count and a version code, and redacting those
        // would gut the log.
        Rule::new("phone number", r"\+\d[\d\s-]{7,}\d", 0),
        // A pair, never a lone decimal: routing confidences are decimals, and
        // they are frequently the whole reason the log was collected.
        Rule::new("coordinates", r"-?\d{1,3}\.\d{4,}\s*,\s*-?\d{1,3}\.\d{4,}", 0),
    ]
});

#[cfg(test)]
mod tests {
    use super::*;

    fn secret(label: &str, value: &str) -> KnownSecret {
        KnownSecret { label: label.into(), value: value.into() }
    }

    fn scrubber() -> Scrubber {
        Scrubber::new(&[
            secret("ha_token", "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.abcdefghij.signature"),
            secret("ha_base_url", "https://ha.example.org"),
            secret("cloud_stt_api_key", "sk-proj-9f2a7c14bd8e"),
        ])
    }

    #[test]
    fn a_stored_secret_is_replaced_by_its_label() {
        assert_eq!("auth <redacted: cloud_stt_api_key> failed", scrubber().scrub("auth sk-proj-9f2a7c14bd8e failed"));
    }

    #[test]
    fn a_stored_url_takes_its_bare_host_with_it() {
        assert_eq!(
            "dns lookup for <redacted: ha_base_url> timed out",
            scrubber().scrub("dns lookup for ha.example.org timed out")
        );
    }

    #[test]
    fn a_full_url_is_redacted_whole_not_just_the_host() {
        assert_eq!("POST <redacted: ha_base_url>/api/states", scrubber().scrub("POST https://ha.example.org/api/states"));
    }

    #[test]
    fn a_url_with_a_port_and_a_user_still_gives_up_its_host() {
        let scrubber = Scrubber::new(&[secret("caldav_url", "https://me@dav.example.org:8443/cal")]);
        assert_eq!("cert for <redacted: caldav_url> expired", scrubber.scrub("cert for dav.example.org expired"));
    }

    #[test]
    fn the_longest_secret_wins_so_no_tail_survives() {
        let nested = Scrubber::new(&[secret("short", "abcd1234"), secret("long", "abcd1234efgh5678")]);
        assert_eq!("<redacted: long>", nested.scrub("abcd1234efgh5678"));
    }

    #[test]
    fn short_stored_values_are_left_alone() {
        let locale = Scrubber::new(&[secret("active_locale", "en")]);
        assert_eq!("engine started, locale en", locale.scrub("engine started, locale en"));
    }

    #[test]
    fn a_credential_keeps_its_field_name() {
        assert_eq!(
            "Authorization: Bearer <redacted: credential>",
            scrubber().scrub("Authorization: Bearer ghp_A1b2C3d4E5f6G7h8")
        );
    }

    #[test]
    fn a_bare_scheme_without_a_field_name_is_caught() {
        assert_eq!(
            "retrying with Bearer <redacted: credential>",
            scrubber().scrub("retrying with Bearer ghp_A1b2C3d4E5f6G7h8")
        );
    }

    #[test]
    fn a_credential_in_json_is_caught() {
        assert_eq!(
            r#"{"api_key":"<redacted: credential>","model":"whisper"}"#,
            scrubber().scrub(r#"{"api_key":"9f2a7c14bd8e0011","model":"whisper"}"#)
        );
    }

    #[test]
    fn an_unknown_jwt_is_caught_by_pattern() {
        let out = scrubber().scrub("token eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NSJ9.QWxhZGRpbg");
        assert!(!out.contains("eyJzdWIiOiIxMjM0NSJ9"), "{out}");
    }

    #[test]
    fn an_email_address_is_removed() {
        assert_eq!("signed in as <redacted: email>", scrubber().scrub("signed in as someone@example.com"));
    }

    #[test]
    fn ip_and_mac_addresses_are_removed() {
        assert_eq!(
            "peer <redacted: ip address> via <redacted: mac address>",
            scrubber().scrub("peer 192.168.1.44:8123 via AA:BB:CC:DD:EE:FF")
        );
    }

    #[test]
    fn an_international_phone_number_is_removed() {
        assert_eq!("calling <redacted: phone number> now", scrubber().scrub("calling +356 7912 3456 now"));
    }

    #[test]
    fn a_coordinate_pair_is_removed() {
        assert_eq!(
            "geofence at <redacted: coordinates> entered",
            scrubber().scrub("geofence at 35.899200, 14.514400 entered")
        );
    }

    #[test]
    fn a_routing_confidence_survives() {
        let line = "FunctionGemma routed to dev.heyari.timer with confidence 0.87342";
        assert_eq!(line, scrubber().scrub(line));
    }

    #[test]
    fn timestamps_and_versions_survive() {
        let line = "14:08:02 engine 0.7.1 build 1756819682 started in 1243 ms";
        assert_eq!(line, scrubber().scrub(line));
    }

    #[test]
    fn a_stack_trace_survives_intact() {
        let trace = "java.lang.IllegalStateException: no active session\n    at dev.heyari.ari.voice.VoiceSession.stop(VoiceSession.kt:187)\n    at dev.heyari.ari.voice.VoiceSession.access$stop(VoiceSession.kt:42)";
        assert_eq!(trace, scrubber().scrub(trace));
    }

    #[test]
    fn with_no_secrets_the_patterns_still_apply() {
        assert_eq!("from <redacted: email>", Scrubber::new(&[]).scrub("from someone@example.com"));
    }
}
