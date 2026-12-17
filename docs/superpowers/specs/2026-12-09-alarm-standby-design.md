# Alarms and timers on standby

**Date:** 2026-12-09
**Status:** Approved, 2026-12-09
**Repos touched:** `ari-engine`, `ari-desktop`, `ari-android`, `ari-skills` (the timer skill)
**Follows:** `ari-desktop/backlog.md` (was `dev.md`), Stage 7 (the two alarm tasks); `2026-12-02-paired-devices-design.md`

## Problem

An alarm or timer set on the laptop rings at an empty desk once the user has
left with their phone, and doesn't ring at all once the laptop is shut: a
sleeping computer can't wake itself to ring. The phone is the device that
goes with the user and stays awake.

## How it works today

- **Timers** come from the timer skill (`dev.heyari.timer`) as a card with a
  countdown, whose `on_complete` holds the alert. The skill keeps its timers
  in its own storage, on each device separately. Both frontends ring card
  alerts themselves: the desktop from `cards.json` on a glib timeout, Android
  through `CardAlarmScheduler` (AlarmManager) and `AlertService`.
- **Alarms** come from the alarm skill as an `alarm` slot (hour, minute,
  message, days) with no id. The desktop keeps them itself (`alarms.json`)
  and rings them with `alarm_alert()`. Android hands them to the Clock app,
  and Ari never sees them again.
- **The engine** shares the envelope types, the card button rules and the
  "stop" matching, but keeps no list of what's pending: each frontend does.
- **`ari-devices`** tells callers only which members are connected. It
  doesn't note when it last heard a member over Bluetooth (the paired devices
  design planned it, for this task), and it only scans while a member is out
  of touch, so while the laptop and phone talk over Wi-Fi it can't tell
  whether they're near each other.

## What the user sees

- **Setting one.** Nothing changes. A timer or alarm set on a computer is
  copied to its paired phone, which keeps it on standby, out of sight.
  Changing or cancelling it on the computer changes the copy.
- **When it's due, with the computer awake:**
  - It rings on the computer if the phone is within Bluetooth range (the user
    is probably nearby) or someone is using the computer (unlocked, typing or
    pointer movement in the last 30 seconds, as for the wake vote).
  - Otherwise the phone takes it over and rings it, showing "Moved from
    ThinkPad" as below. If the phone doesn't answer within 10 seconds, the
    computer rings it.
  - A computer without Bluetooth counts the phone as near whenever they're in
    touch.
- **When the computer goes away** (shut, asleep, or out of touch):
  - The phone takes over everything on standby from it at once, and shows a
    notification, "Moved from ThinkPad", listing them ("Pasta timer, ends
    12:40", "Alarm, 7:00"). Each becomes the phone's own: a card in the chat
    with Cancel, a countdown notification for a timer, and Ari's alert when
    due, full screen when locked, with Stop. Saying "stop" while it rings
    works, as for the phone's own timers.
  - A timer that moved is the phone's timer skill's own, so everything said
    about timers works on it there: "cancel the timer", "cancel the pasta
    timer", Ari asking which when there are two.
  - A computer about to sleep tells the phone first, so shutting the lid moves
    them within a few seconds. Otherwise the phone notices the computer has
    gone within about a minute and a half.
  - A minute before each one is due, the phone also checks that the computer
    is still there. If it doesn't answer within 10 seconds, the phone takes
    that one over.
- **Once moved, it stays on the phone.** The phone tells the computer what it
  took, straight away if they can still talk, or else when they next meet.
  One that came due while the computer was asleep isn't reported as missed
  there: the phone had it.
  - **A moved timer** stays listed on the computer, marked with the phone's
    name, and the computer doesn't ring it. Cancelling it there, by voice
    ("cancel the timer") or on the Timers & Alarms page, cancels it on the
    phone, and cancelling it on the phone cancels it on the computer: at once
    when they're in touch, or else when they next meet.
  - **A moved alarm** leaves the computer.
  - **Cancelled on the computer before it heard.** A timer or alarm cancelled
    on the computer after the phone took it over, but before the computer
    heard that it had, is cancelled on the phone when the phone's `taken`
    arrives.
- **A computer out of touch with the phone** when one is due rings it only if
  someone is using the computer, since the phone will have taken it over.
- **A computer deciding late**, more than 5 seconds after one was due (it
  was asleep, or stalled), leaves it to the phone even if someone is using
  it or the phone is near: the phone has rung it already or rings it now.
- **A computer that went to sleep** leaves what it had on standby to the
  phone when it wakes, even if the phone's `taken` hasn't arrived: the
  network often goes down before it can. That lasts until the phone says it
  took them or still holds them. A phone listed again what it already took
  doesn't hold it again.
- **Repeating alarms** move one ring at a time: the phone takes the next ring,
  and the computer keeps the alarm and copies the following ring once they
  meet again.

## Not in this step

- Alarms and timers set on the phone don't move to the computer (the phone's
  alarms belong to the Clock app).
- Cancelling, from the computer, an alarm that has moved. Alarms can't be
  cancelled by voice anywhere yet: the alarm skill opens the list instead.
- Two paired phones: each keeps a copy and both may ring. Built and checked
  for one.
- Waking a sleeping computer to ring.

## Known limits

- The phone answers `ring` once its engine has taken the item over. If the
  engine is busy with a long turn (an on-device assistant answer, say) for
  more than 10 seconds, the answer is late and both devices ring. Two rings
  beat none.

## Messages

New types on the sessions paired devices already have:

- `standby`: computer to phone, every item it has on standby there, replacing
  the last list. Sent when the list changes and when a session opens. Each
  item has an id, its kind (timer or alarm), its title, when it's due, the
  skill whose card it is, and the envelope to show when it moves: the card,
  with its alert.
- `standing-by`: the phone's answer, with the ids it now holds. Only these
  count as held: one set while out of touch isn't, and the computer rings it
  as before.
- `check`: phone to computer, a minute before an item is due. The computer
  answers with `standby`, which also proves it's awake. No answer within 10
  seconds and the phone takes that item over.
- `ring`: computer to phone, when one is due and the phone should ring it.
  Answered with `taken` once the phone shows it, or the computer rings it
  after 10 seconds. One the phone took over before is answered at once.
- `taken`: phone to computer, the ids the phone has taken over. Waits for the
  next session if they're apart.
- `away`: computer to phone, just before the computer sleeps. The phone takes
  everything over and answers with `taken` at once, before it shows them: the
  computer waits only 3 seconds.
- `cancel`: either way, a moved timer's card id, when it's cancelled on one
  side before it's due. The other side cancels it too. Waits for the next
  session if they're apart. The computer also answers a `taken` with
  `cancel` for each item it took off standby before it was due, timer or
  alarm.

## Moved cards

What moves is a card the phone already knows how to ring: a countdown to
when it's due, and an `on_complete` alert.

- **Timer:** taken over by the phone's own timer skill, so its voice
  commands work there. A card gains an optional field, `adopt`: an utterance
  that takes the card over on another device. The timer skill sets it on its
  cards (`aritimeradopt <ends> <created> <id> <name>`), and on the phone the
  engine runs it through that skill alone, never the router, so an older
  skill or a missing one can't send it to the assistant. The skill stores the
  timer under the same id and answers with its usual card and countdown
  notification, so both devices' cards share an id.
  - Without the timer skill, or with a version that has no `adopt`, the
    phone shows the computer's card as it is, with Cancel as an `on_cancel`
    envelope dismissing it on the phone. Voice commands don't reach it then,
    and there's no countdown notification, but the card and its alert work.
    The card's `asset:` icon is dropped and an `asset:` sound becomes
    `system.alarm`, since the phone lacks the skill's bundle.
  - One already ringing (due within 5 seconds) isn't adopted: the phone rings
    the computer's card, as there's nothing left to cancel.
- **Alarm:** a card titled with the alarm's message, or "Alarm", showing the
  time, whose alert is the one the desktop rings today (`alarm_alert()`),
  full screen when locked. The desktop builds the card itself, with its own
  translated strings, and lists it like any other; `alarm_alert()` stays in
  the desktop.

## Where the code goes

**Engine:**

- `ari-devices`:
  - The messages. The standby list each phone holds, and which ids each
    computer's phone has acknowledged, kept with the device state so a
    restart keeps them.
  - When it last heard each member over Bluetooth, and a scan burst a
    computer runs from a minute before each due time, so it knows whether
    the phone is near when it's due.
  - Losing touch with a computer hands its standby items to the phone's
    frontend (`Host::take_over`). `Network::away()` sends `away` and waits a
    few seconds for `taken`.
  - Which cards moved, and where, on both sides. A frontend reports a card
    cancelled before it's due (`card_cancelled`); for a moved one, `cancel`
    goes to the other side, whose frontend presses that card's Cancel
    quietly (`Host::cancel_card`).
  - Tested with two `Network`s on the in-memory link: listed, acknowledged,
    checked, rung, taken on losing touch, taken on `away`, `taken` delivered
    at the next session.
  - Who rings, when one is due (`standby::ringer`, behind `Network::due`):
    the computer, or `ring` to the phone. It lives here because it needs the
    touch and Bluetooth state the link holds.
- `ari-runtime` (`standby`):
  - What goes on standby (`standby::item`): a card that counts down to an
    alert, turned into an item whose Cancel dismisses it on the phone.
  - Taking an item over through the phone's own copy of its skill
    (`adopt`, run by `Engine::adopt_card`, held to the skill's declared
    capabilities), or the item's own envelope.
  - Unit tests for each rule above.
- `ari-core`: the card's `adopt` field.
- `ari-ffi`, for the phone: `FfiDevicesHost::standby_wake(at)`,
  `take_over(from, items)` and `cancel_card(id)`; `FfiDevices::check_standby`
  and `card_cancelled(id)`. A desktop uses `ari-devices` and `ari-runtime`
  directly.

**Skills (`ari-skills`, by pull request):** the timer skill sets `adopt` on
its cards and handles `aritimeradopt`, as a new version.

**Desktop:**

- Giving the engine its pending cards and alarms whenever they change, and
  asking it, when one is due, whether to ring it.
- Telling the engine before the computer sleeps: a logind delay inhibitor,
  released once `away` is answered or after a few seconds.
- What the phone took: a timer stays listed, marked with the phone's name,
  and isn't rung; a one-off alarm is deleted, a repeating one moved on to its
  next ring; none is called missed.
- Reporting a card cancelled before it's due, and pressing Cancel on one when
  asked.

**Android:**

- An exact alarm a minute before each standby item is due, to run the check.
- Taking over: the envelopes through `PresentationCoordinator`, as if a
  skill had sent them, and the "Moved from" notification, whether the
  computer went away or asked the phone to ring one. The alert itself is the
  skill's, unchanged.
- Reporting a card cancelled before it's due, and pressing Cancel on one when
  asked.

## Checks

On the laptop and the phone, paired and in touch, the phone locked unless a
check says otherwise, and hands off the laptop:

1. On the laptop, "Hey Ari, set a timer for 5 minutes". Shut the lid. Within
   a few seconds the phone shows "Moved from thor" with the timer, and its
   card is in the phone's chat. When it's due it rings on the phone, full
   screen; Stop stops it. Open the laptop: no timer listed, no "Missed".
2. On the laptop, set a timer for 3 minutes, with the phone in another room,
   out of Bluetooth range but on the same Wi-Fi. When it's due the phone rings
   it and shows "Moved from thor"; the laptop stays quiet and no longer lists
   it.
3. The same with the phone next to the laptop: the laptop rings it, the phone
   stays quiet.
4. The same with the phone in another room, but typing on the laptop when
   it's due: the laptop rings it.
5. On the laptop, "Hey Ari, set an alarm for" two minutes from now. Shut the
   lid. Once "Moved from thor" shows, tap Cancel on the alarm's card in the
   phone's chat: it doesn't ring. Open the laptop: the alarm isn't listed.
6. On the laptop, set a timer for 3 minutes. With about 1 minute 20 seconds
   left, turn the laptop's Wi-Fi and Bluetooth off. The phone rings it on
   time, and the laptop stays quiet.
7. On the laptop, "Hey Ari, set a pasta timer for 10 minutes". Shut the lid
   until "Moved from thor" shows, then open it. The laptop's Timers & Alarms
   page lists the pasta timer, marked with the phone's name. On the phone,
   "Hey Ari, cancel the pasta timer": it's gone from the phone, and within a
   few seconds from the laptop.
8. The same, but cancel it on the laptop with "Hey Ari, cancel the timer":
   within a few seconds it's gone from the phone's chat and notifications,
   and it doesn't ring.

## Order of work

1. **Engine:** the messages, the standby list, Bluetooth "heard at" and the
   scan before a due time, and `away`, in `ari-devices`.
2. **Engine:** moved cards, `adopt`, cancelling across and who rings, in
   `ari-core` and `ari-runtime`; `ari-ffi`. The timer skill's `adopt`, by
   pull request to `ari-skills`.
3. **Desktop:** pending items to the engine, asking when one is due, the
   sleep notice, dropping what moved.
4. **Android:** waking for the checks, taking over, the notifications. Then
   the checks.
