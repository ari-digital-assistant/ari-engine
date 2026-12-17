# Wake vote

**Date:** 2026-12-08
**Status:** Approved, 2026-12-08
**Repos touched:** `ari-engine`, `ari-desktop`, `ari-android`
**Follows:** `ari-desktop/backlog.md` (was `dev.md`), Stage 7; `2026-12-02-paired-devices-design.md`

## Problem

With the laptop and the phone paired, both hear "Hey Ari" and both answer.
Only one should: the one the user is using, or failing that the one nearest.

## What the user sees

- **One answer.** When two paired devices hear the wake word, one answers and
  the other shows and plays nothing. Its wake word is back on at once.
- **Which one.** A device in a conversation with the user keeps it: the others
  don't answer while it lasts. Otherwise a device in use wins: the laptop
  unlocked with typing or pointer movement in the last 30 seconds, or the
  phone with its screen on and unlocked. Otherwise the one that heard the user
  most clearly.
- **No slower than now.** A wake already listens unseen until the name check
  passes, about a second, and the vote runs inside that time.
- **Out of touch.** A device with no paired device in touch answers at once,
  as now. If the vote can't happen in time, each device that heard the wake
  word answers.
- **Not a false wake.** Losing a vote is logged as such and never counts
  towards the false-wake count or tuning.

## The rules

Each device that hears the wake word makes a claim, and the best claim wins:

1. **In a conversation.** A device whose session is open (waiting for the
   user's answer, or in "let's talk") tells the members it's in touch with
   when the session starts and when it ends. While any member is in one, the
   others lose every vote without making a claim.
2. **In use.** A claim from a device in use beats one from a device that
   isn't. The frontend says whether it is (below).
3. **Clearest.** How far the wake phrase stood above the device's own
   background, in decibels: the loud frames of the last second against the
   quiet frames of the second before, from the audio the pipeline already
   keeps. Against its own background, so a microphone's gain doesn't count,
   and a device next to a running tap or television loses to one in a quiet
   corner, as it should.
4. **Ties.** Within 2 dB, the device with the lower id wins. Every device
   works this out the same way, so they agree without talking again.

## How a vote runs

1. The wake word fires. If no member is in touch, there's no vote.
2. The device measures its claim and sends it on every open session.
3. It keeps listening unseen, as a quiet wake does now, for at least 400 ms.
   Claims that arrived up to 1.5 s before its own wake count too, since
   another device may have heard it first.
4. When the name check passes, or the 400 ms are up if that's later, it
   compares the claims it has. If one beats its own, it stops listening
   unseen and its wake word goes back on. Otherwise it shows itself, plays
   the chime and goes on as now.

Claims are matched by when they arrive on the device that reads them, so the
devices' clocks don't need to agree. Over Wi-Fi a claim takes a few
milliseconds; over Bluetooth up to about 100. The 400 ms covers that and the
difference in when each device's wake word fires.

**What can go wrong.** A claim that arrives after the deciding moment is too
late: then both devices answer, as now. If the winner's name check turns its
wake away, nobody answers, though the loser heard it too; with both hearing
"Hey Ari" clearly enough to fire, the clearer one's check should pass. The
wake log records each vote: won, lost and to whom, or no claims heard.

## Messages

Two new types on the sessions paired devices already have:

- `wake`: a claim. Whether the device is in use, and how clearly it heard.
- `conversation`: whether the device's session is open. Sent when that
  changes and when a session with a member opens, so a member that comes into
  touch mid-conversation knows. A member that drops out of touch no longer
  counts as in one.

## Where the code goes

**Engine:**

- `ari-devices`: the two messages, and the vote itself as a plain state
  machine fed claims and a clock: the window, the rules and the ties. Tested
  on its own, and with two `Network`s passing claims over the in-memory link.
- `ari-voice`: measuring the claim when the wake word fires, the session
  waiting on the vote before it shows itself, telling the vote when a
  conversation starts and ends, and the new wake outcome, `LostVote`, which
  is not a false wake. Scenario tests in `session/scenarios.rs`: winning,
  losing, losing while still unseen, no members, and a cold start that loses.
- `ari-voice` defines what the session asks of a vote, and `ari-runtime`
  joins it to `ari-devices`, so the desktop and Android use the same few
  lines. `ari-runtime` gains `ari-devices` for it.

**Frontends:** whether the device is in use, asked at the moment of the claim.
The phone: screen on and unlocked. The desktop: unlocked, with input in the
last 30 seconds, which the alarm rule in Stage 7 needs as well. How the
desktop finds that out on GNOME, KDE and Hyprland is settled when it's built.

## Checks

On the laptop and the phone, paired and in touch, both listening:

1. Say "Hey Ari, what time is it" next to the laptop: the laptop answers, the
   phone shows nothing.
2. Say it next to the phone, away from the laptop: the phone answers.
3. Typing on the laptop, say it next to the phone: the laptop answers.
4. Start "let's talk" on the phone, then say "Hey Ari" near the laptop: the
   laptop doesn't answer.
5. Phone's Wi-Fi and Bluetooth off: both answer, as now.

## Order of work

1. **Engine:** the vote in `ari-devices`, with its tests.
2. **Engine:** the claim's measurement and the session's waiting in
   `ari-voice`, with scenario tests; `ari-runtime` joining them.
3. **Desktop**, then **Android**: in use, and wiring the vote in. Then the
   checks.
