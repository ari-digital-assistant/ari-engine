//! A skill's message on a computer, which can't text and has none of the
//! messaging apps: a paired phone sends it, on `ari-devices`' [`Network`],
//! the same for every frontend. Email is the exception, as a computer has a
//! mail app of its own.

use ari_core::envelope::MessageAction;
use ari_devices::contacts::{ContactsError, Person};
use ari_devices::sending::{Draft, DraftOutcome, SendError};
use ari_devices::{DeviceId, Kind, Network};
use percent_encoding::{AsciiSet, NON_ALPHANUMERIC, utf8_percent_encode};

use crate::contacts::phones;

/// Where a message got to, for the frontend to say. `phone` is one by name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Delivery {
    /// The phone has it, and did this with it.
    OnPhone { phone: String, outcome: DraftOutcome },
    /// A phone was given it and hasn't said what came of it: it may still
    /// go, so it isn't sent again.
    Unconfirmed,
    /// The phone isn't in touch, so it hasn't gone.
    OutOfTouch { phone: String },
    /// It takes a phone, and none is paired.
    NoPhone,
}

/// What a link has to spell out.
const IN_LINK: &AsciiSet = &NON_ALPHANUMERIC.remove(b'-').remove(b'.').remove(b'_').remove(b'~');

/// The same for an address, but for its @: mail apps differ on "%40".
const IN_ADDRESS: &AsciiSet = &IN_LINK.remove(b'@');

/// The `mailto:` link that opens `message` in the computer's mail app, ready
/// to send, or `None` if it isn't an email and is [`send`]'s to deal with.
pub fn email_link(message: &MessageAction) -> Option<String> {
    if message.service.as_deref() != Some("email") {
        return None;
    }
    let address = message.recipient_id.as_deref().unwrap_or_default();
    let address = utf8_percent_encode(address, IN_ADDRESS);
    // A line break in a `mailto:` link is a carriage return and a line feed.
    let text = message.text.replace("\r\n", "\n").replace('\n', "\r\n");
    Some(format!("mailto:{address}?body={}", utf8_percent_encode(&text, IN_LINK)))
}

/// Send `message` through a paired phone. Blocks until the phone says what
/// came of it, or too long has passed.
pub fn send(network: &Network, message: &MessageAction) -> Delivery {
    let Some((id, phone)) = phone_for(network, message) else {
        let phone = network.device(|device| {
            let mut paired = device.paired().into_iter();
            paired.find(|member| member.kind == Kind::Phone).map(|member| member.name.clone())
        });
        return phone.map_or(Delivery::NoPhone, |phone| Delivery::OutOfTouch { phone });
    };
    let draft = Draft {
        text: message.text.clone(),
        service: message.service.clone(),
        recipient_id: message.recipient_id.clone(),
        recipient_label: message.recipient_label.clone(),
        delivery: message.delivery.clone(),
    };
    match network.send_draft(id, draft) {
        Ok(outcome) => Delivery::OnPhone { phone, outcome },
        Err(SendError::NoAnswer) => Delivery::Unconfirmed,
        Err(SendError::NotInTouch) => Delivery::OutOfTouch { phone },
    }
}

/// The phone to send `message`, and its name: of several, the one whose
/// address book has who it's for, as a text from the user's other number
/// would puzzle them. Each is asked who that is even when there's only one:
/// a phone that has just gone can look in touch for a minute or two, and an
/// older Ari doesn't know how to send. Neither answers, so neither is given a
/// message nobody could then say had gone.
fn phone_for(network: &Network, message: &MessageAction) -> Option<(DeviceId, String)> {
    let name = message.recipient_label.as_deref().unwrap_or_default();
    let knows = |person: &Person| {
        person.channels.iter().any(|channel| {
            Some(&channel.service) == message.service.as_ref()
                && Some(&channel.id) == message.recipient_id.as_ref()
        })
    };
    let mut answered = Vec::new();
    for phone in phones(network) {
        match network.find_people(phone, name) {
            Ok(people) => answered.push((phone, people.iter().any(knows))),
            Err(ContactsError::NotAllowed) => answered.push((phone, false)),
            Err(ContactsError::NotInTouch | ContactsError::NoAnswer) => {}
        }
    }
    let (phone, _) = *answered.iter().find(|(_, knows)| *knows).or(answered.first())?;
    network.device(|device| {
        let mut paired = device.paired().into_iter();
        paired.find(|member| member.id() == phone).map(|member| (phone, member.name.clone()))
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use ari_devices::contacts::Channel;

    use super::*;
    use crate::paired::{Sent, in_touch, network, network_with, pair};

    fn message(service: &str) -> MessageAction {
        MessageAction {
            text: "On my way".into(),
            service: Some(service.into()),
            recipient_id: Some("+35699000001".into()),
            recipient_label: Some("Gail Borg".into()),
            delivery: Some("send".into()),
            chat: None,
            detour: None,
        }
    }

    fn draft() -> Draft {
        Draft {
            text: "On my way".into(),
            service: Some("sms".into()),
            recipient_id: Some("+35699000001".into()),
            recipient_label: Some("Gail Borg".into()),
            delivery: Some("send".into()),
        }
    }

    fn knows(phone: &Network, name: &'static str, number: &'static str) {
        phone.on_find_people(move |_| {
            let channels = vec![Channel { service: "sms".into(), id: number.into() }];
            Some(vec![Person { name: name.into(), channels }])
        });
    }

    #[test]
    fn a_text_goes_through_the_paired_phone() {
        let laptop = network("Laptop", Kind::Computer);
        let sent = Arc::new(Sent::default());
        let phone = network_with("Pixel", Kind::Phone, sent.clone());
        pair(&laptop, &phone);
        // Ari may not read its contacts: the message still goes.
        phone.on_find_people(|_| None);
        assert_eq!(
            send(&laptop, &message("sms")),
            Delivery::OnPhone { phone: "Pixel".into(), outcome: DraftOutcome::Sent }
        );
        assert_eq!(*sent.0.lock().unwrap(), [draft()]);
    }

    #[test]
    fn a_phone_that_doesn_t_answer_isn_t_given_the_message() {
        let laptop = network("Laptop", Kind::Computer);
        let sent = Arc::new(Sent::default());
        let phone = network_with("Pixel", Kind::Phone, sent.clone());
        pair(&laptop, &phone);
        assert_eq!(send(&laptop, &message("sms")), Delivery::OutOfTouch { phone: "Pixel".into() });
        assert_eq!(*sent.0.lock().unwrap(), []);
    }

    #[test]
    fn of_two_phones_the_one_that_knows_them_sends_it() {
        let laptop = network("Laptop", Kind::Computer);
        let (home, work) = (Arc::new(Sent::default()), Arc::new(Sent::default()));
        let home_phone = network_with("Home", Kind::Phone, home.clone());
        let work_phone = network_with("Work", Kind::Phone, work.clone());
        pair(&laptop, &home_phone);
        pair(&laptop, &work_phone);
        for (knowing, other, name, sent) in [
            (&home_phone, &work_phone, "Home", &home),
            (&work_phone, &home_phone, "Work", &work),
        ] {
            knows(knowing, "Gail Borg", "+35699000001");
            knows(other, "Gail Borg", "+35699000002");
            assert_eq!(
                send(&laptop, &message("sms")),
                Delivery::OnPhone { phone: name.into(), outcome: DraftOutcome::Sent }
            );
            assert_eq!(*sent.0.lock().unwrap(), [draft()]);
        }
    }

    #[test]
    fn a_phone_out_of_touch_is_named_and_one_never_paired_is_asked_for() {
        let (laptop, phone) = in_touch();
        drop(phone);
        assert!(crate::paired::eventually(|| laptop.connected().is_empty()));
        assert_eq!(send(&laptop, &message("sms")), Delivery::OutOfTouch { phone: "Pixel".into() });

        let alone = network("Laptop", Kind::Computer);
        assert_eq!(send(&alone, &message("sms")), Delivery::NoPhone);
    }

    #[test]
    fn an_email_is_a_link_for_the_mail_app() {
        let email = MessageAction {
            text: "Più tardi? 50% & rising\nGail".into(),
            recipient_id: Some("gail+ari@example.com".into()),
            ..message("email")
        };
        assert_eq!(
            email_link(&email).as_deref(),
            Some(
                "mailto:gail%2Bari@example.com?body=Pi%C3%B9%20tardi%3F%2050%25%20%26%20rising%0D%0AGail"
            )
        );
        let unaddressed = MessageAction { recipient_id: None, ..message("email") };
        assert_eq!(email_link(&unaddressed).as_deref(), Some("mailto:?body=On%20my%20way"));
        assert_eq!(email_link(&message("sms")), None);
    }
}
