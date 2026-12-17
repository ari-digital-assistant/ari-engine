# Paired devices

**Date:** 2026-12-02
**Status:** Approved, 2026-12-02
**Repos touched:** `ari-engine`, `ari-desktop`, `ari-android`
**Follows:** `ari-desktop/backlog.md` (was `dev.md`), Stage 7

## Problem

A household with Ari on a laptop and a phone has two assistants that know
nothing of each other. Both answer "Hey Ari" when both hear it. A conversation
started on one can't move to the other. An alarm set on the laptop rings at an
empty desk once the laptop's owner has left the room with their phone.

Siri and Alexa solve this through a cloud account. Ari has no cloud, so the
devices talk to each other directly: over Bluetooth Low Energy when they are
near each other, over the local network when they share one. Stage 7 decided
both, from one QR code, with Bluetooth range deciding where an alarm rings.

## What the user sees

- **Pairing.** Any device can show a QR code: on the computer, Preferences,
  Devices, Pair a Device. The phone scans it from Settings, Devices; each then
  lists the other by name. Whichever way round, the device already in a group
  brings the other in, so a new computer shows its code and the phone scans
  it. Two devices already in groups with others don't merge.
- **Pairing by a short code.** Two computers can't scan each other, so a
  computer can also show an 8-digit code for the other to type.
- **Names.** Each device has a name, editable on that device, defaulting to
  the computer's hostname or the phone's model. The user says these names:
  "continue this on my Pixel".
- **Removing.** Removing a device on any member removes it from all of them,
  and the removed device can no longer read anything the others send.
- Nothing else changes until the vote, handoff and alarm tasks use the link.

## Trust model

The user's paired devices form a **group**. A device belongs to at most one
group.

- **Device identity.** Each device makes an X25519 key pair once. Its public
  key is its identity; its id is the first 16 bytes of the key's SHA-256.
- **Members.** Every member holds the list of members: id, public key, name,
  kind (phone or computer). Members are equal: any member can pair a new
  device or remove one.
- **Beacon key.** A 32-byte group secret, used only to make and recognise the
  short beacons devices broadcast to find each other (below). It isn't used to
  encrypt messages.
- **Sessions.** Two members talk over a [Noise] `IK` session: the caller
  knows the answerer's public key from the member list, and the answerer
  learns the caller's from the first message and checks it against the list
  before replying. Each proves who it is, and every session has its own keys,
  so a key taken from one device later can't read old traffic.
- **Removal.** The remover marks the member removed, makes a new beacon key,
  and sends both to each remaining member over its own session, and the
  removal alone to the removed device, which leaves the group. The removed
  device's sessions stop being accepted at once, since every session checks
  the peer's key against the member list.

## Pairing

The device showing the code holds
`ari-pair:1:` followed by base64url of: its public key, a one-time 32-byte
secret, its name, and the local addresses it listens on. The code is valid for
five minutes and for one pairing.

The scanning device reaches it by whichever link answers first: the listed
addresses on the local network, or a pairing beacon over Bluetooth derived
from the one-time secret. They run Noise `IKpsk1`: the scanner already knows
the other's public key from the code, and the one-time secret is the
pre-shared key, mixed in before the first message's payload. Nothing changes
unless the first message opens with that secret, so a device that didn't scan
the code can't pair, and a code photographed later is already spent.

The scanner's first message carries its name and kind, and its group when
it's in one with other devices. The answer carries the group both now belong
to: the shower's, with the scanner added, or the scanner's, with the shower
added. Either way, the member that was already in the group tells every other
member about the new one over their own sessions. When both are already in
groups with others, the answer refuses instead.

### By a short code

A computer can show an 8-digit code instead, valid for five minutes, and
ended by one wrong attempt. The two find each other on the local network (or
Bluetooth, once it's built), and run SPAKE2 (`spake2`, RustCrypto) over the
code: it turns the short code into a strong shared key, so an eavesdropper
learns nothing and an attacker gets one guess in a hundred million. That key
and the shower's public key stand in for what a QR code holds, and the
pairing above runs as before: a public key swapped on the way fails it, since
whoever swapped it doesn't have the key.

## Finding each other

Every member broadcasts a **beacon**: an HMAC of the beacon key, the current
15-minute period and its own id, truncated to eight bytes. It's per member
because opening a session means knowing whose key to call. Members recognise
each other's beacons for this period and the last, under the current beacon
key or the one before, so a member that was away when the key changed is
still found and catches up. Anyone else sees a value that changes four times
an hour and identifies nothing.

- **Local network.** DNS-SD service `_ari._tcp`, the instance named by the
  beacon, on the port the device listens on. A member that finds one connects
  over TCP and opens an `IK` session. Either side may connect: a desktop
  firewall often refuses incoming connections, but the phone has none, so the
  desktop connecting out usually works where the reverse wouldn't.
- **Bluetooth.** An advertisement with Ari's 128-bit service UUID, the beacon
  in its service data, and a GATT service carrying `IK` session frames. A
  legacy advertisement leaves about ten bytes of service data, enough for a
  beacon and, during a vote, a score. See below.

## The Bluetooth link

Bluetooth Low Energy carries the same `IK` sessions as the local network, for
devices near each other when a network keeps them apart, and its
advertisements are how a device knows another is near.

- **The service.** UUID `05bce408-8241-45b7-af46-511c64943d6f`, with two
  characteristics: one the connecting device writes to
  (`030259dc-5c92-4891-a0ff-a1d045ed3cb7`), and one the other notifies on
  (`4c0291e1-14a0-48b2-a9a0-f4cf2b9b2388`). Together they're an ordered stream
  of bytes each way, carrying the local network's frames, a two-byte length
  and the bytes, so the sessions run on it unchanged. The frontend splits what
  it sends to the connection's MTU and keeps its writes in order.
- **Advertisements.** Every member advertises the service UUID with a kind
  byte and its eight-byte beacon in the service data. A device showing a QR
  code advertises a pairing beacon as well: an HMAC of the code's secret, so
  the device that scanned it finds it without a network. A device showing a
  short code advertises that it is, for the device typing it to find.
- **Roles.** Every device advertises and runs the GATT server. A device that
  hears a member's beacon, or the pairing beacon of a code it scanned,
  connects as the central; if both do, the link keeps the session that opened
  last, as on the network.
- **Battery.** Advertising runs all the time at the lowest rate. Scanning runs
  only while a member is out of touch on every link, in the same bursts as
  DNS-SD, and while pairing. An open Bluetooth connection costs more than an
  idle network one, so a session on Bluetooth moves to the network when it
  can: each side sends its network addresses when the session opens and
  whenever they change, and the other tries them. The device that accepts the
  network session closes the Bluetooth one (the one with the later id waits a
  few seconds before trying, so both rarely do). Network sessions send TCP
  keepalive probes, so a device that drops off the network is noticed within
  about a minute and a half and looked for, Bluetooth included.
- **Near.** The engine notes when it last heard each member's beacon over
  Bluetooth, which the alarm rule reads.
- **Where the code goes.** The engine decides what to advertise, when to scan
  and whom to connect to, and runs the sessions; it tells the frontend through
  the host (advertise, scan, connect, send, close), and the frontend tells it
  what it hears, opens, receives and loses. The frontends run the radio:
  Android's `BluetoothLeAdvertiser`, `BluetoothLeScanner` and GATT server and
  client, with the Nearby devices permission (scanning declared as not for
  location); BlueZ over D-Bus on Linux, through `zbus`, already in the
  desktop's tree.

## Messages

Each message is one encrypted Noise transport frame holding JSON
`{ "type": ..., "body": ... }`. The first types are `member`, the latest
record of one member (paired, renamed or removed, stamped with when it
changed, the newer record winning, so members agree whatever order records
reach them in), `beacon-key`, and `addresses`, where the sender listens on the
network, sent over Bluetooth sessions only. When a session opens, each side sends every
record it holds and its beacon key, so whatever one missed while they were
apart reaches it then; a message for a member out of touch also waits for its
next session. The local-network link puts a two-byte length before each
frame. Acknowledgements come with the first messages that aren't records
(handoff, alarms), as does splitting a message too large for one frame; the
vote, handoff and alarm tasks add their own types.

A device that removes another sends the removal over their open session and
leaves it for the removed device to close: closing it at once could reset it
with the removal still unread.

## Where the code goes

**Engine, a new crate `ari-devices`:** keys, the member list, the Noise
sessions, framing and acknowledgement, the pairing state machine, beacons, and
the local-network link (DNS-SD and TCP), which is the same code on every OS.
Later the vote, handoff and alarm rules. `ari-ffi` exposes it to Android; the
desktop calls it directly.

**Frontends:**

- Showing and scanning the QR code.
- The Bluetooth radio: Android's `BluetoothLeAdvertiser`, scanner and GATT
  server; BlueZ over D-Bus on Linux. The radio only moves bytes the engine
  hands it and hands back what it hears.
- Keeping the device's state, which includes its private key: the desktop in
  the keyring, as it keeps API keys; Android encrypted with a Keystore key.
  The engine hands the frontend one blob to keep and takes it back at start.
- The Devices settings, permissions (Android's Nearby devices; the local
  network permission newer Android versions ask for), and notifications.

## New dependencies

Each is vetted (latest version, maintenance, dependency tree, licence) when
it's added, and Keith approves it then:

- Engine: `snow` (Noise), `mdns-sd` (DNS-SD).
- Desktop: `qrcode` (drawing the code), and BlueZ through `zbus`, already in
  the tree, or `bluer`.
- Android: CameraX and a ZXing decoder for Ari's own scanner, which works on
  every phone, where a camera app may not open a link that isn't a web
  address.

## Order of work

1. **Engine:** keys, members, pairing and messages, tested over an in-memory
   link.
2. **Engine:** the local-network link, tested with two engines on one machine.
3. **Pairing screens** on both apps, pairing over the local network, which
   Keith's office network allows.
4. **Bluetooth link:** the engine's side first, tested with two engines
   passing Bluetooth bytes in memory; then BlueZ on the desktop; then Android.
   Check: pair with the phone's Wi-Fi off, and rename over Bluetooth.
5. The vote, then handoff, then alarms, each with its own short design.

[Noise]: https://noiseprotocol.org/noise.html
