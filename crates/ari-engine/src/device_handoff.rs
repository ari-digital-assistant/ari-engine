//! Handing the conversation to another of the user's paired devices:
//! "continue this on my phone". Called device handoff in this crate, where
//! "handoff" is already the on-device assistant's offer of a cloud one. See
//! `docs/superpowers/specs/2026-12-09-handoff-design.md`.

use ari_core::normalize_input;

use crate::strip_command_prefix;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceKind {
    Phone,
    Computer,
}

/// One of the user's devices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HandoffDevice {
    pub id: String,
    pub name: String,
    pub kind: DeviceKind,
}

/// One exchange of the conversation: what the user said, and Ari's answer,
/// with the answer's markdown when it had formatting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Exchange {
    pub user: String,
    pub answer: String,
    pub markdown: Option<String>,
}

/// Why a handoff didn't reach the device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HandoffFailure {
    NotInTouch,
    NoAnswer,
    /// Even the latest exchange is too large to send.
    TooLarge,
}

/// The user's paired devices, as the engine asks for them. `ari-runtime`
/// joins this to `ari-devices`.
pub trait PairedDevices: Send + Sync {
    fn this_device(&self) -> HandoffDevice;
    fn paired(&self) -> Vec<HandoffDevice>;
    /// Hand `exchanges`, oldest first, to device `id`, and wait for it to
    /// say it has them. Blocks for up to ten seconds.
    fn hand_off(&self, id: &str, exchanges: &[Exchange]) -> Result<(), HandoffFailure>;
}

/// What became of a request to hand the conversation off.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Handoff {
    /// The device has it: what to say.
    Done(String),
    /// It didn't happen: why, to say.
    Not(String),
}

// Whole utterances after normalising, with the device's name after them.
// it: DRAFT, needs native review (see plan Global Constraints).
fn prefixes(locale: &str) -> &'static [&'static str] {
    match locale {
        "it" => &[
            "continua questa conversazione sul ",
            "continua questa conversazione sulla ",
            "continua questa conversazione su ",
            "continua sul ",
            "continua sulla ",
            "continua su ",
            "sposta questa conversazione sul ",
            "sposta questa conversazione sulla ",
            "sposta questa conversazione su ",
            "sposta questo sul ",
            "sposta questo sulla ",
            "sposta questo su ",
        ],
        _ => &[
            "continue this conversation on ",
            "continue the conversation on ",
            "continue this on ",
            "continue on ",
            "carry on this conversation on ",
            "carry on on ",
            "move this conversation to ",
            "move this to ",
        ],
    }
}

/// Words before a device's name that aren't part of it.
fn fillers(locale: &str) -> &'static [&'static str] {
    match locale {
        "it" => &["mio ", "mia ", "il ", "la "],
        _ => &["my ", "the "],
    }
}

fn kind_named(said: &str, locale: &str) -> Option<DeviceKind> {
    let (phones, computers): (&[&str], &[&str]) = match locale {
        "it" => (
            &["telefono", "cellulare", "smartphone"],
            &["computer", "portatile", "pc", "laptop", "fisso"],
        ),
        _ => (
            &["phone", "mobile", "mobile phone"],
            &["computer", "laptop", "desktop", "pc"],
        ),
    };
    if phones.contains(&said) {
        Some(DeviceKind::Phone)
    } else if computers.contains(&said) {
        Some(DeviceKind::Computer)
    } else {
        None
    }
}

/// The device a request to hand the conversation off names, as said, or
/// None when `normalized` isn't one.
pub(crate) fn asked_for<'a>(normalized: &'a str, locale: &str) -> Option<&'a str> {
    let said = strip_command_prefix(normalized, prefixes(locale))?;
    let said = fillers(locale)
        .iter()
        .find_map(|f| said.strip_prefix(f))
        .unwrap_or(said)
        .trim();
    (!said.is_empty()).then_some(said)
}

/// The devices `said` names: those of the kind it's a word for, or those
/// with every word of it in their name.
fn named<'a>(said: &str, devices: &'a [HandoffDevice], locale: &str) -> Vec<&'a HandoffDevice> {
    if let Some(kind) = kind_named(said, locale) {
        return devices.iter().filter(|d| d.kind == kind).collect();
    }
    devices
        .iter()
        .filter(|d| {
            let name = normalize_input(&d.name, locale);
            let name: Vec<&str> = name.split_whitespace().collect();
            said.split_whitespace().all(|word| name.contains(&word))
        })
        .collect()
}

/// Hand `conversation` to the paired device `said` names.
pub(crate) fn hand_off(
    said: &str,
    devices: &dyn PairedDevices,
    conversation: &[Exchange],
    locale: &str,
) -> Handoff {
    let paired = devices.paired();
    let to = match named(said, &paired, locale).as_slice() {
        [] if !named(said, &[devices.this_device()], locale).is_empty() => {
            return Handoff::Not(already_here(locale).to_string());
        }
        [] => return Handoff::Not(no_such_device(said, locale)),
        [one] => (*one).clone(),
        several => {
            let names: Vec<&str> = several.iter().map(|d| d.name.as_str()).collect();
            return Handoff::Not(which_one(&names, locale));
        }
    };
    if conversation.is_empty() {
        return Handoff::Not(nothing_to_continue(locale).to_string());
    }
    match devices.hand_off(&to.id, conversation) {
        Ok(()) => Handoff::Done(handed_off(&to.name, locale)),
        Err(HandoffFailure::TooLarge) => Handoff::Not(too_long(locale).to_string()),
        Err(HandoffFailure::NotInTouch | HandoffFailure::NoAnswer) => {
            Handoff::Not(unreachable(&to.name, locale))
        }
    }
}

fn handed_off(name: &str, locale: &str) -> String {
    match locale {
        "it" => format!("Fatto, è su {name}."),
        _ => format!("Done, it's on {name}."),
    }
}

fn unreachable(name: &str, locale: &str) -> String {
    match locale {
        "it" => format!("Non riesco a raggiungere {name}."),
        _ => format!("I couldn't reach {name}."),
    }
}

fn no_such_device(said: &str, locale: &str) -> String {
    match locale {
        "it" => format!("Non hai un dispositivo chiamato {said}."),
        _ => format!("You don't have a device called {said}."),
    }
}

fn which_one(names: &[&str], locale: &str) -> String {
    let (or, ask) = match locale {
        "it" => (" o ", "Quale"),
        _ => (" or ", "Which one"),
    };
    let (last, rest) = names.split_last().expect("several names");
    format!("{ask}: {}{or}{last}?", rest.join(", "))
}

fn already_here(locale: &str) -> &'static str {
    match locale {
        "it" => "Lo stai già usando.",
        _ => "You're already on it.",
    }
}

fn nothing_to_continue(locale: &str) -> &'static str {
    match locale {
        "it" => "Non c'è nessuna conversazione da continuare.",
        _ => "There's no conversation to continue.",
    }
}

fn too_long(locale: &str) -> &'static str {
    match locale {
        "it" => "Quella risposta è troppo lunga da passare.",
        _ => "That answer is too long to hand off.",
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;

    fn device(id: &str, name: &str, kind: DeviceKind) -> HandoffDevice {
        HandoffDevice {
            id: id.into(),
            name: name.into(),
            kind,
        }
    }

    /// A laptop paired with the devices given, each answering as `answer`
    /// says.
    struct Laptop {
        paired: Vec<HandoffDevice>,
        answer: Result<(), HandoffFailure>,
        handed: Mutex<Vec<(String, Vec<Exchange>)>>,
    }

    impl Laptop {
        fn with(paired: Vec<HandoffDevice>, answer: Result<(), HandoffFailure>) -> Self {
            Self {
                paired,
                answer,
                handed: Mutex::default(),
            }
        }
    }

    impl PairedDevices for Laptop {
        fn this_device(&self) -> HandoffDevice {
            device("laptop", "Keith's ThinkPad", DeviceKind::Computer)
        }
        fn paired(&self) -> Vec<HandoffDevice> {
            self.paired.clone()
        }
        fn hand_off(&self, id: &str, exchanges: &[Exchange]) -> Result<(), HandoffFailure> {
            self.handed
                .lock()
                .unwrap()
                .push((id.into(), exchanges.to_vec()));
            self.answer
        }
    }

    fn pixel() -> HandoffDevice {
        device("pixel", "Pixel 10 Pro Fold", DeviceKind::Phone)
    }

    fn conversation() -> Vec<Exchange> {
        vec![Exchange {
            user: "suggest three books about the sea".into(),
            answer: "Moby-Dick.".into(),
            markdown: None,
        }]
    }

    fn said(utterance: &str) -> Handoff {
        said_to(&Laptop::with(vec![pixel()], Ok(())), utterance)
    }

    fn said_to(laptop: &Laptop, utterance: &str) -> Handoff {
        let normalized = normalize_input(utterance, "en");
        let asked = asked_for(&normalized, "en").expect("a handoff request");
        hand_off(asked, laptop, &conversation(), "en")
    }

    #[test]
    fn the_ways_of_asking_name_the_device_after_them() {
        for (utterance, device) in [
            ("Continue this on my Pixel.", "pixel"),
            ("continue on my phone", "phone"),
            ("continue this conversation on the laptop", "laptop"),
            ("carry on on my phone", "phone"),
            ("move this to my Pixel 10", "pixel 10"),
        ] {
            assert_eq!(
                asked_for(&normalize_input(utterance, "en"), "en"),
                Some(device),
                "{utterance}"
            );
        }
        assert_eq!(
            asked_for("continua sul mio telefono", "it"),
            Some("telefono")
        );
        for other in [
            "continue",
            "continue this on",
            "send this to my phone",
            "what time is it",
        ] {
            assert_eq!(asked_for(other, "en"), None, "{other}");
        }
    }

    #[test]
    fn a_device_is_named_by_its_kind_or_words_of_its_name() {
        for utterance in [
            "continue this on my phone",
            "continue this on my mobile",
            "continue this on my pixel",
            "continue this on pixel ten pro",
        ] {
            assert_eq!(
                said(utterance),
                Handoff::Done("Done, it's on Pixel 10 Pro Fold.".into()),
                "{utterance}"
            );
        }
    }

    #[test]
    fn the_conversation_goes_to_the_device_named() {
        let laptop = Laptop::with(vec![pixel()], Ok(()));
        said_to(&laptop, "continue this on my phone");
        assert_eq!(
            *laptop.handed.lock().unwrap(),
            [("pixel".to_string(), conversation())]
        );
    }

    #[test]
    fn a_device_not_paired_is_said_so() {
        assert_eq!(
            said("continue this on my tablet"),
            Handoff::Not("You don't have a device called tablet.".into())
        );
    }

    #[test]
    fn the_device_it_s_said_on_is_already_on_it() {
        assert_eq!(
            said("continue this on my laptop"),
            Handoff::Not("You're already on it.".into())
        );
        assert_eq!(
            said("continue this on my thinkpad"),
            Handoff::Not("You're already on it.".into())
        );
    }

    #[test]
    fn two_devices_of_the_kind_named_are_asked_between() {
        let laptop = Laptop::with(
            vec![pixel(), device("p8", "Pixel 8", DeviceKind::Phone)],
            Ok(()),
        );
        assert_eq!(
            said_to(&laptop, "continue this on my phone"),
            Handoff::Not("Which one: Pixel 10 Pro Fold or Pixel 8?".into())
        );
        assert_eq!(
            said_to(&laptop, "continue this on my pixel 8"),
            Handoff::Done("Done, it's on Pixel 8.".into())
        );
        assert!(
            laptop
                .handed
                .lock()
                .unwrap()
                .iter()
                .all(|(id, _)| id == "p8")
        );
    }

    #[test]
    fn with_nothing_remembered_there_s_nothing_to_continue() {
        let laptop = Laptop::with(vec![pixel()], Ok(()));
        assert_eq!(
            hand_off("phone", &laptop, &[], "en"),
            Handoff::Not("There's no conversation to continue.".into())
        );
        assert!(laptop.handed.lock().unwrap().is_empty());
    }

    #[test]
    fn a_device_that_can_t_be_reached_is_said_so() {
        for failure in [HandoffFailure::NotInTouch, HandoffFailure::NoAnswer] {
            let laptop = Laptop::with(vec![pixel()], Err(failure));
            assert_eq!(
                said_to(&laptop, "continue this on my phone"),
                Handoff::Not("I couldn't reach Pixel 10 Pro Fold.".into())
            );
        }
        let laptop = Laptop::with(vec![pixel()], Err(HandoffFailure::TooLarge));
        assert_eq!(
            said_to(&laptop, "continue this on my phone"),
            Handoff::Not("That answer is too long to hand off.".into())
        );
    }
}
