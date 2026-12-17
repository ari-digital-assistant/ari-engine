# Handoff to another device

**Date:** 2026-12-09
**Status:** Approved, 2026-12-09
**Repos touched:** `ari-engine`, `ari-desktop`, `ari-android`
**Follows:** `ari-desktop/backlog.md` (was `dev.md`), Stage 7 ("Handoff"); `2026-12-02-paired-devices-design.md`

`ari-engine` already uses "handoff" for the on-device assistant's offer of
a cloud one (`HANDOFF_SENTINEL`, `set_handoff_enabled`). There, the new code
says "device handoff" to keep the two apart; everywhere else it's handoff.

## Problem

The user is talking to Ari on the laptop and wants to carry on with the
phone in hand, or the other way round. Today they start again from nothing.

## What the user sees

- **Saying it.** "Continue this on my Pixel", "continue on my phone", "move
  this to the laptop", typed or spoken, on any paired device.
- **What moves.** The conversation Ari remembers for follow-ups: the same
  exchanges, the same number (the user's conversation length setting) and
  only while Ari still remembers them. The questions as asked, and the
  answers as written, with their formatting. Cards and other attachments
  stay behind: they belong to skills on the sending device. Outside "let's
  talk", Ari remembers only its assistant's answers, not skill replies
  ("what time is it"), so those don't move either.
- **On the sending device.** Ari says "Done, it's on Pixel 10 Pro Fold" once
  the other device has it, and the session ends. The conversation stays here
  too.
- **On the receiving device.** The exchanges join the end of its chat,
  marked as coming from the sending device, and Ari there remembers them, so
  "tell me more about the second one" works at once. Nothing is spoken.
  - Phone: if it's in use (screen on and unlocked), Ari's chat opens.
    Otherwise a notification, "Conversation from <laptop's name>", opens it
    when tapped.
  - Computer: Ari's window opens on the Conversation page.
- **When it can't.**
  - Nothing remembered (no conversation yet, it lapsed, or conversation
    memory is off): "There's no conversation to continue."
  - The device isn't in touch, or doesn't answer within 10 seconds: "I
    couldn't reach Pixel 10 Pro Fold." Nothing waits to be delivered later:
    a conversation arriving hours afterwards is no use.
  - No paired device by that name: "You don't have a device called tablet."
  - The device it's said on: "You're already on it."
  - Two devices match ("my phone" with two phones paired): "Which one:
    Pixel 10 Pro Fold or Pixel 8?" The user says it again with the name.

## Recognising it

Whole utterances, after normalising, like "clear history" and "let's talk":
`continue (this|this conversation)? on <device>`, `carry on (this
conversation)? on <device>`, `move (this|this conversation) to <device>`,
and the Italian equivalents (drafted, as for the other built-in phrases).
"Send this to" is left out: "send this to Mark" is a message.

`<device>` drops a leading "my" or "the", then matches a paired device when
it's a word for the device's kind (phone, mobile; computer, laptop,
desktop, PC), or when every word of it is in the device's name, ignoring
case: "my Pixel" matches "Pixel 10 Pro Fold". The list of words for each
kind is per language, like the phrases.

## Messages

Two new types on the sessions paired devices already have:

- `handoff`: the exchanges, oldest first, each the user's words and Ari's
  answer, with the answer's markdown when it had any.
- `handed-off`: the reply, sent once the receiving device has passed the
  exchanges on.

A message must fit one encrypted frame, 64 KB. The longest conversation
setting is 20 exchanges, and long cloud answers could pass that, so the
oldest exchanges are left out until it fits. The paired devices design
planned splitting large messages for this; dropping the oldest instead is
far less code, and the newest exchanges are the ones that matter.

## Where the code goes

**Engine:**

- `ari-devices`: the two messages, and `Network::hand_off(member,
  exchanges)`, which sends them and waits up to 10 seconds for the reply.
  A received `handoff` goes to a handler `ari-runtime` sets (the engine),
  then to the frontend through `Host::handed_off`, and is answered once
  both have it. Tested with two `Network`s on the
  in-memory link: delivered, not in touch, no reply in time, trimmed to fit.
- `ari-engine`: the phrases and kind words, matching the device, the
  replies, and adopting received exchanges as the conversation to follow
  up on. Recorded exchanges keep their answer's markdown. The engine asks
  for the paired devices through a small trait (who they are; send these
  exchanges to that one), so it needn't depend on `ari-devices`. Unit
  tests for matching and every reply above.
- `ari-runtime`: the trait over `Network`, and the handler, which gives a
  received conversation to the engine (`handoff::attach`).
- `ari-ffi`: the same for Android: `FfiDevicesHost::handed_off`, and
  `FfiVoicePipeline::attach_devices`, which joins the vote and handoff
  once the devices and the engine have both started.

**Frontends:** adding the exchanges to the conversation log, marked as
coming from the other device; opening the chat (the desktop's window, the
phone's chat when in use) or posting the phone's notification; the
notification's wording.

## Checks

On the laptop and the phone, paired and in touch, with an assistant set up
on both:

1. On the laptop, ask the assistant something with a list in the answer
   ("Hey Ari, suggest three books about the sea"). Then "Hey Ari, continue
   this on my phone", with the phone's screen off. The laptop says it's
   on the phone; the phone shows the notification; tapping it opens the
   chat with the exchange, the list formatted as on the laptop.
2. On the phone, "Hey Ari, tell me more about the second one". It answers
   about the second book.
3. Phone unlocked in hand, then on the laptop "continue this on my phone"
   again: the phone's chat opens at once.
4. On the phone, "continue this on my laptop": the laptop's window opens on
   the Conversation page with the exchanges.
5. "Continue this on my tablet": "You don't have a device called tablet."
6. Phone's Wi-Fi and Bluetooth off, on the laptop "continue this on my
   phone": "I couldn't reach" the phone, within 10 seconds.

## Order of work

1. **Engine:** the messages and `hand_off` in `ari-devices`.
2. **Engine:** recognising, matching and adopting in `ari-engine`;
   `ari-runtime` joining them; `ari-ffi`.
3. **Desktop**, then **Android**: showing it, opening the chat, the
   phone's notification. Then the checks.
