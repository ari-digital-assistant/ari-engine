//! The paired phones' address books, for a computer that has none: the
//! engine's [`ContactsProvider`] on `ari-devices`' [`Network`], the same for
//! every frontend.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use ari_devices::contacts::{Channel, ContactsError, Person};
use ari_devices::{DeviceId, Kind, Member, Network};
use ari_skill_loader::{Contact, ContactChannel, ContactsProvider};

use crate::Runtime;

/// How long a phone that didn't answer isn't asked again. A skill looks
/// several names up for one request, and each would wait on it.
const LEAVE_ALONE: Duration = Duration::from_secs(60);

/// Join the paired devices to `runtime`'s address book: a computer asking
/// this phone who goes by a name hears what a skill here would. Held weakly,
/// so either can end first.
pub fn attach(network: &Arc<Network>, runtime: &Arc<Runtime>) {
    let runtime = Arc::downgrade(runtime);
    network.on_find_people(move |name| {
        let runtime = runtime.upgrade()?;
        let contacts = &runtime.providers.contacts;
        if !contacts.has_permission() {
            return None;
        }
        // No name asks only whether Ari may look: it would match everyone.
        if name.trim().is_empty() {
            return Some(Vec::new());
        }
        let people = contacts.lookup(name).into_iter().map(|contact| Person {
            name: contact.display_name,
            channels: contact
                .channels
                .into_iter()
                .map(|c| Channel { service: c.service, id: c.id })
                .collect(),
        });
        Some(people.collect())
    });
}

/// A computer's contacts: those of its paired phones, asked while in touch.
#[derive(Default)]
pub struct PairedContacts {
    network: OnceLock<Weak<Network>>,
    /// The phones that didn't answer, and when.
    silent: Mutex<HashMap<DeviceId, Instant>>,
}

impl PairedContacts {
    /// The paired devices, once they're running. There are no contacts until
    /// then.
    pub fn attach(&self, network: &Arc<Network>) {
        let _ = self.network.set(Arc::downgrade(network));
    }

    /// Ask the phones in touch who goes by `name`, one after the other, as
    /// far as the caller reads: the people each knows, leaving out a phone
    /// Ari may not read the address book of.
    fn ask(&self, name: &str) -> impl Iterator<Item = Vec<Person>> {
        let network = self.network.get().and_then(Weak::upgrade);
        let phones = network.iter().flat_map(|n| phones(n)).collect::<Vec<_>>();
        phones.into_iter().filter_map(move |phone| {
            let since = self.silent.lock().expect("silent").get(&phone).copied();
            if since.is_some_and(|since| since.elapsed() < LEAVE_ALONE) {
                return None;
            }
            match network.as_ref()?.find_people(phone, name) {
                Ok(people) => Some(people),
                Err(ContactsError::NoAnswer) => {
                    self.silent.lock().expect("silent").insert(phone, Instant::now());
                    None
                }
                Err(ContactsError::NotInTouch | ContactsError::NotAllowed) => None,
            }
        })
    }
}

/// The paired phones in touch.
pub(crate) fn phones(network: &Network) -> Vec<DeviceId> {
    let connected = network.connected();
    network.device(|device| {
        device
            .paired()
            .into_iter()
            .filter(|member| member.kind == Kind::Phone)
            .map(Member::id)
            .filter(|id| connected.contains(id))
            .collect()
    })
}

impl ContactsProvider for PairedContacts {
    fn has_permission(&self) -> bool {
        self.ask("").next().is_some()
    }

    fn lookup(&self, query: &str) -> Vec<Contact> {
        let people = self.ask(query).find(|people| !people.is_empty());
        people
            .unwrap_or_default()
            .into_iter()
            .map(|person| Contact {
                display_name: person.name,
                channels: person
                    .channels
                    .into_iter()
                    .map(|c| ContactChannel { service: c.service, id: c.id })
                    .collect(),
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Providers;
    use crate::paired::{in_touch, network, pair};

    /// A phone's address book, which finds everyone for no name at all, as
    /// one that doesn't check for that would.
    struct Book {
        allowed: bool,
        people: &'static [(&'static str, &'static str)],
    }

    impl ContactsProvider for Book {
        fn has_permission(&self) -> bool {
            self.allowed
        }

        fn lookup(&self, query: &str) -> Vec<Contact> {
            self.people
                .iter()
                .filter(|(name, _)| name.to_lowercase().contains(&query.to_lowercase()))
                .map(|(name, number)| contact(name, number))
                .collect()
        }
    }

    fn contact(name: &str, number: &str) -> Contact {
        Contact {
            display_name: name.into(),
            channels: vec![ContactChannel { service: "sms".into(), id: number.into() }],
        }
    }

    /// `phone`'s engine, with `people` in its address book.
    fn engine(
        phone: &Arc<Network>,
        allowed: bool,
        people: &'static [(&'static str, &'static str)],
    ) -> Arc<Runtime> {
        let runtime = Arc::new(Runtime::new(Providers {
            contacts: Arc::new(Book { allowed, people }),
            ..Providers::default()
        }));
        attach(phone, &runtime);
        runtime
    }

    fn contacts(laptop: &Arc<Network>) -> PairedContacts {
        let contacts = PairedContacts::default();
        contacts.attach(laptop);
        contacts
    }

    #[test]
    fn a_computer_finds_the_people_in_its_phone_s_address_book() {
        let (laptop, phone) = in_touch();
        let _engine = engine(
            &phone,
            true,
            &[("Gail Borg", "+35699000001"), ("Mario Rossi", "+35699000002")],
        );
        let contacts = contacts(&laptop);
        assert!(contacts.has_permission());
        assert_eq!(contacts.lookup("gail"), [contact("Gail Borg", "+35699000001")]);
        assert_eq!(contacts.lookup("sam"), []);
    }

    #[test]
    fn asking_for_no_name_lists_nobody() {
        let (laptop, phone) = in_touch();
        let _engine = engine(&phone, true, &[("Gail Borg", "+35699000001")]);
        let id = phone.device(ari_devices::Device::id);
        assert_eq!(laptop.find_people(id, " "), Ok(Vec::new()));
    }

    #[test]
    fn a_phone_ari_may_not_read_the_contacts_of_gives_no_permission() {
        let (laptop, phone) = in_touch();
        let _engine = engine(&phone, false, &[("Gail Borg", "+35699000001")]);
        let contacts = contacts(&laptop);
        assert!(!contacts.has_permission());
        assert_eq!(contacts.lookup("gail"), []);
    }

    #[test]
    fn a_computer_with_no_phone_in_touch_has_no_contacts() {
        let contacts = PairedContacts::default();
        assert!(!contacts.has_permission());
        contacts.attach(&network("Laptop", Kind::Computer));
        assert!(!contacts.has_permission());
        assert_eq!(contacts.lookup("gail"), []);
    }

    #[test]
    fn someone_only_one_of_two_phones_knows_is_found() {
        let (laptop, home) = in_touch();
        let work = network("Work", Kind::Phone);
        pair(&laptop, &work);
        let _home = engine(&home, true, &[("Gail Borg", "+35699000001")]);
        let _work = engine(&work, true, &[("Mario Rossi", "+35699000002")]);
        let contacts = contacts(&laptop);
        assert_eq!(contacts.lookup("gail"), [contact("Gail Borg", "+35699000001")]);
        assert_eq!(contacts.lookup("mario"), [contact("Mario Rossi", "+35699000002")]);
    }

    #[test]
    fn a_phone_that_doesn_t_answer_is_waited_on_once() {
        // With no engine attached it says nothing, as an older Ari would.
        let (laptop, _phone) = in_touch();
        let contacts = contacts(&laptop);
        assert!(!contacts.has_permission());
        let started = Instant::now();
        assert_eq!(contacts.lookup("gail"), []);
        assert!(started.elapsed() < Duration::from_secs(1));
    }
}
