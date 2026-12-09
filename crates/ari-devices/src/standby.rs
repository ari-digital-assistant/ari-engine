//! Alarms and timers a computer keeps on standby on its phone, so they still
//! ring once the computer is shut or the user has left it. See
//! `docs/superpowers/specs/2026-12-09-alarm-standby-design.md`.
//!
//! The computer lists what it has on standby, and the phone holds the list.
//! When the computer goes away, the phone takes the items over and rings them
//! itself. When one is due with the computer awake, the computer decides
//! where it rings. A timer that moved is cancelled on both sides when it's
//! cancelled on either.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::DeviceId;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ItemKind {
    Timer,
    Alarm,
}

/// One timer, or one ring of an alarm, on standby.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Item {
    /// Its card's id, the same on both devices.
    pub id: String,
    pub kind: ItemKind,
    /// What the user knows it as: "Pasta timer", "Alarm".
    pub title: String,
    /// When it's due, in milliseconds since 1970.
    pub due: i64,
    /// The skill whose card it is: its `asset:` references are in that
    /// skill's bundle, and the phone's copy of it may take the item over.
    pub skill: String,
    /// The presentation envelope the phone shows once it takes the item
    /// over: the card counting down to `due`, with its alert.
    pub envelope: String,
}

/// Where an item rings, now it's due, as the computer decides.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Due {
    /// Ring it here.
    Here,
    /// The phone has it: don't.
    Moved,
}

/// What a device keeps of the alarms and timers on standby, with the rest of
/// its state, so a restart keeps them.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Standby {
    /// On a phone: what each computer has on standby here.
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub held: HashMap<DeviceId, Vec<Item>>,
    /// On a computer: the ids each phone has said it holds.
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub acknowledged: HashMap<DeviceId, Vec<String>>,
    /// Timers that moved from a computer to a phone, on both of them, by
    /// card id. On the phone, alarms that moved too.
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub moved: HashMap<String, Moved>,
    /// On a computer: items a phone held that came off standby before they
    /// were due, by id, with when they were due. A phone that took one over
    /// before it heard, out of touch, is told to cancel it.
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub withdrawn: HashMap<String, i64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Moved {
    /// The member on the other side.
    pub with: DeviceId,
    pub due: i64,
}

impl Standby {
    pub fn is_empty(&self) -> bool {
        self.held.is_empty()
            && self.acknowledged.is_empty()
            && self.moved.is_empty()
            && self.withdrawn.is_empty()
    }

    /// The phone holding item `id`, on a computer.
    pub fn holder(&self, id: &str) -> Option<DeviceId> {
        self.acknowledged
            .iter()
            .find(|(_, ids)| ids.iter().any(|held| held == id))
            .map(|(phone, _)| *phone)
    }

    /// Forget what was due before `before`: rung, or no longer worth
    /// ringing. Whether anything went.
    pub fn prune(&mut self, before: i64) -> bool {
        let was = self.clone();
        for items in self.held.values_mut() {
            items.retain(|item| item.due >= before);
        }
        self.held.retain(|_, items| !items.is_empty());
        self.moved.retain(|_, moved| moved.due >= before);
        self.withdrawn.retain(|_, due| *due >= before);
        *self != was
    }
}

/// Who rings an item the phone holds, now it's due.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Ringer {
    Computer,
    /// The phone, which took it over when it lost touch.
    Phone,
    /// The phone, once it's asked.
    AskPhone,
}

/// Who rings an item the phone holds: the computer if someone is using it
/// or the phone is near, so the user is probably at the computer. Otherwise
/// the phone, which took it over if they've lost touch.
pub(crate) fn ringer(in_touch: bool, near: bool, in_use: bool) -> Ringer {
    if in_use || (in_touch && near) {
        Ringer::Computer
    } else if in_touch {
        Ringer::AskPhone
    } else {
        Ringer::Phone
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn someone_using_the_computer_hears_it_there_wherever_the_phone_is() {
        for (in_touch, near) in [(true, true), (true, false), (false, false)] {
            assert_eq!(ringer(in_touch, near, true), Ringer::Computer);
        }
    }

    #[test]
    fn a_phone_near_the_computer_leaves_it_to_the_computer() {
        assert_eq!(ringer(true, true, false), Ringer::Computer);
    }

    #[test]
    fn a_phone_away_from_an_unused_computer_is_asked_to_ring_it() {
        assert_eq!(ringer(true, false, false), Ringer::AskPhone);
    }

    #[test]
    fn a_phone_out_of_touch_already_has_it() {
        assert_eq!(ringer(false, false, false), Ringer::Phone);
    }

    fn item(id: &str, due: i64) -> Item {
        Item {
            id: id.into(),
            kind: ItemKind::Timer,
            title: "Timer".into(),
            due,
            skill: "dev.heyari.timer".into(),
            envelope: "{}".into(),
        }
    }

    #[test]
    fn pruning_forgets_only_what_was_due_before() {
        let computer = DeviceId([1; 16]);
        let mut standby = Standby::default();
        standby
            .held
            .insert(computer, vec![item("old", 100), item("new", 300)]);
        standby.moved.insert(
            "gone".into(),
            Moved {
                with: computer,
                due: 100,
            },
        );
        standby.moved.insert(
            "kept".into(),
            Moved {
                with: computer,
                due: 300,
            },
        );

        assert!(standby.prune(200));
        assert_eq!(standby.held[&computer], [item("new", 300)]);
        assert_eq!(
            standby.moved.keys().collect::<Vec<_>>(),
            [&"kept".to_string()]
        );
        assert!(!standby.prune(200));
    }

    #[test]
    fn what_a_device_keeps_reads_back() {
        let phone = DeviceId([2; 16]);
        let mut standby = Standby::default();
        standby.held.insert(phone, vec![item("t_1", 500)]);
        standby.acknowledged.insert(phone, vec!["t_1".into()]);
        let json = serde_json::to_string(&standby).unwrap();
        assert_eq!(serde_json::from_str::<Standby>(&json).unwrap(), standby);
        assert_eq!(standby.holder("t_1"), Some(phone));
        assert_eq!(standby.holder("t_2"), None);
    }
}
