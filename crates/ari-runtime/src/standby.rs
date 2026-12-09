//! Alarms and timers on standby between paired devices: what a computer puts
//! on standby for its phone, and the phone taking an item over with its own
//! copy of the skill, the same for every frontend. See
//! `docs/superpowers/specs/2026-12-09-alarm-standby-design.md`.

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use ari_core::envelope::PresentationEnvelope;
use ari_devices::Network;
use ari_devices::standby::{Item, ItemKind};
use ari_engine::Engine;
use serde_json::{Value, json};

use crate::Runtime;

/// An item due this soon is ringing: the phone rings the computer's card
/// rather than take it over, as there's nothing left to cancel.
const RINGING_MS: i64 = 5_000;

/// Join the paired devices to `runtime`'s engine: an item this phone takes
/// over is taken over by its own copy of the skill where it can be. Held
/// weakly, so either can end first.
pub fn attach(network: &Arc<Network>, runtime: &Arc<Runtime>) {
    let runtime = Arc::downgrade(runtime);
    network.on_take_over(move |item| {
        let runtime = runtime.upgrade()?;
        let engine = runtime.engine();
        take(&engine, item)
    });
}

/// What a computer puts on standby for `card`, as skill `skill_id` sent it:
/// the card as its phone shows it should it take it over, cancelled there
/// by dismissing it, since its own Cancel runs the skill on the computer.
/// None for a card that counts down to nothing that rings.
pub fn item(kind: ItemKind, skill_id: &str, card: &Value) -> Option<Item> {
    let parsed = PresentationEnvelope::from_value(&json!({"v": 1, "cards": [card]}), skill_id)?
        .cards
        .into_iter()
        .next()?;
    let due = parsed.countdown_to_ts_ms?;
    let on_complete = parsed.on_complete.as_ref()?;
    let alert = on_complete.alert.as_ref()?;
    let mut card = card.clone();
    card["on_cancel"] = json!({
        "v": 1,
        "dismiss": {
            "cards": [parsed.id],
            "notifications": on_complete.dismiss_notifications,
            "alerts": [alert.id],
        },
    });
    Some(Item {
        id: parsed.id,
        kind,
        title: parsed.title,
        due,
        skill: skill_id.to_string(),
        envelope: json!({"v": 1, "cards": [card]}).to_string(),
    })
}

/// Take `item` over with this phone's own copy of its skill: the card's
/// `adopt` utterance, run through that skill alone, so the skill's voice
/// commands reach it here. The envelope it answers with, when that holds the
/// same card. Otherwise None, to show the item's own, or, when the phone
/// hasn't the skill, the item's own with the system's sound in place of the
/// skill's sounds and icons.
fn take(engine: &Engine, item: &Item) -> Option<String> {
    let envelope: Value = serde_json::from_str(&item.envelope).ok()?;
    if engine.skill_by_id(&item.skill).is_none() {
        return Some(without_assets(envelope).to_string());
    }
    if item.due <= now() + RINGING_MS {
        return None;
    }
    let adopt = envelope["cards"][0]["adopt"].as_str()?;
    let adopted = engine.adopt_card(&item.skill, adopt)?;
    holds_card(&adopted, &item.id).then(|| adopted.to_string())
}

fn holds_card(envelope: &Value, id: &str) -> bool {
    envelope["cards"]
        .as_array()
        .is_some_and(|cards| cards.iter().any(|card| card["id"] == id))
}

/// `envelope` without the `asset:` icons, and with the system's alarm in
/// place of `asset:` sounds: they're in a skill this phone hasn't got.
fn without_assets(mut envelope: Value) -> Value {
    let is_asset = |value: &Value| value.as_str().is_some_and(|s| s.starts_with("asset:"));
    let drop_icon = |object: &mut Value| {
        if let Some(object) = object.as_object_mut()
            && object.get("icon").is_some_and(is_asset)
        {
            object.remove("icon");
        }
    };
    for card in envelope["cards"].as_array_mut().into_iter().flatten() {
        drop_icon(card);
        if let Some(alert) = card.pointer_mut("/on_complete/alert") {
            drop_icon(alert);
            if alert.get("sound").is_some_and(is_asset) {
                alert["sound"] = "system.alarm".into();
            }
        }
    }
    envelope
}

fn now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as i64)
}

#[cfg(test)]
mod tests {
    use ari_core::{Response, Skill, SkillContext, Specificity};

    use super::*;

    /// The timer skill's card, as the computer holds it.
    fn timer_card(id: &str, due: i64) -> Value {
        json!({
            "id": id,
            "title": "Pasta timer",
            "icon": "asset:timer_icon.png",
            "countdown_to_ts_ms": due,
            "actions": [{"id": "cancel", "label": "Cancel", "utterance": "aricanceltimer t_1", "style": "destructive"}],
            "adopt": "aritimeradopt 600000 0 t_1 pasta",
            "on_complete": {
                "alert": {"id": "alert_t_1", "title": "Pasta timer done", "urgency": "critical", "sound": "asset:timer.mp3", "icon": "asset:timer_icon.png"},
                "dismiss_card": true,
                "dismiss_notifications": ["notif_t_1"]
            }
        })
    }

    #[test]
    fn a_timer_goes_on_standby_cancelled_on_the_phone_by_dismissing_it() {
        let card = timer_card("card_t_1", 600_000);
        let item = item(ItemKind::Timer, "dev.heyari.timer", &card).unwrap();
        assert_eq!(item.id, "card_t_1");
        assert_eq!(item.title, "Pasta timer");
        assert_eq!(item.due, 600_000);
        assert_eq!(item.skill, "dev.heyari.timer");
        let envelope: Value = serde_json::from_str(&item.envelope).unwrap();
        let mut expected = card;
        expected["on_cancel"] = json!({
            "v": 1,
            "dismiss": {"cards": ["card_t_1"], "notifications": ["notif_t_1"], "alerts": ["alert_t_1"]},
        });
        assert_eq!(envelope, json!({"v": 1, "cards": [expected]}));
    }

    #[test]
    fn a_card_that_rings_nothing_isn_t_put_on_standby() {
        let mut no_alert = timer_card("card_t_1", 600_000);
        no_alert["on_complete"] = json!({"dismiss_card": true});
        assert_eq!(item(ItemKind::Timer, "dev.heyari.timer", &no_alert), None);
        let mut no_countdown = timer_card("card_t_1", 600_000);
        no_countdown
            .as_object_mut()
            .unwrap()
            .remove("countdown_to_ts_ms");
        assert_eq!(
            item(ItemKind::Timer, "dev.heyari.timer", &no_countdown),
            None
        );
    }

    /// The phone's timer skill, answering an `adopt` with `answer`.
    struct Timer {
        answer: Value,
    }

    impl Skill for Timer {
        fn id(&self) -> &str {
            "dev.heyari.timer"
        }
        fn has_capability(&self, name: &str) -> bool {
            name == "critical_alert"
        }
        fn specificity(&self) -> Specificity {
            Specificity::High
        }
        fn score(&self, _: &str, _: &SkillContext) -> f32 {
            0.0
        }
        fn execute(&self, _: &str, _: &SkillContext) -> Response {
            Response::Action(self.answer.clone())
        }
    }

    fn phone_with_timer_skill(answer: Value) -> Engine {
        let mut engine = Engine::new();
        engine.register_skill(Box::new(Timer { answer }));
        engine
    }

    fn standby(due: i64) -> Item {
        item(
            ItemKind::Timer,
            "dev.heyari.timer",
            &timer_card("card_t_1", due),
        )
        .unwrap()
    }

    #[test]
    fn the_phone_s_timer_skill_takes_a_timer_over_as_its_own() {
        let own = json!({"v": 1, "cards": [timer_card("card_t_1", now() + 600_000)], "notifications": [{"id": "notif_t_1", "title": "Pasta timer"}]});
        let engine = phone_with_timer_skill(own.clone());
        let taken = take(&engine, &standby(now() + 600_000)).unwrap();
        assert_eq!(serde_json::from_str::<Value>(&taken).unwrap(), own);
    }

    #[test]
    fn a_skill_that_answers_with_some_other_card_leaves_the_computer_s() {
        let engine = phone_with_timer_skill(json!({"v": 1, "speak": "No timers to cancel."}));
        assert_eq!(take(&engine, &standby(now() + 600_000)), None);
    }

    #[test]
    fn a_timer_ringing_now_is_rung_from_the_computer_s_card() {
        let own = json!({"v": 1, "cards": [timer_card("card_t_1", now())]});
        let engine = phone_with_timer_skill(own);
        assert_eq!(take(&engine, &standby(now())), None);
    }

    #[test]
    fn a_phone_without_the_skill_rings_the_system_alarm_and_shows_no_skill_icons() {
        let engine = Engine::new();
        let taken: Value =
            serde_json::from_str(&take(&engine, &standby(now() + 600_000)).unwrap()).unwrap();
        let card = &taken["cards"][0];
        assert_eq!(card.get("icon"), None);
        assert_eq!(card["on_complete"]["alert"]["sound"], "system.alarm");
        assert_eq!(card["on_complete"]["alert"].get("icon"), None);
        assert_eq!(card["title"], "Pasta timer");
    }
}
