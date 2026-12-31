# Ari Architecture — End to End

How a user utterance becomes a response, from wake word to output.

## The boundary

Audio goes in, events come out. The frontend opens the microphone and pushes
its audio into the engine; the engine detects the wake word, transcribes, and
runs the voice session, telling the frontend what to show, what to play and
say, and which actions to run. Typed input from a chat takes the same steps
without the audio. What stays in each frontend is what each OS does its own
way: the microphone and its source, the overlay and all UI, speech output,
running action envelopes (cards, alerts, intents), the conversation log,
settings storage, model downloads, and user-facing strings. A frontend
without a platform voice (the desktop) speaks with the engine's Piper voices
(`ari_voice::tts`), and plays what they make itself. One without an echo
canceller to listen through hands the engine what it plays
(`VoicePipeline::push_playback`), and the engine takes it out of the
microphone's audio (`ari_voice::echo`).

A frontend implements two callback interfaces in `ari-ffi`: `FfiVoiceHost`
(model files, wakes, locale, the cloud service, logs) and `FfiSessionHost` (the
session's state for the overlay, cues and speech, actions, the alerts and cards
a spoken or typed answer can reach, the log, typed turns' answers). Android's
are `VoiceEngine.kt` and `VoiceSession.kt`. A frontend written in Rust skips
`ari-ffi`: it builds an `ari_runtime::Runtime` with its platform providers and
implements `ari_voice`'s `VoiceHost` and `SessionHost` itself.

### Where new code goes

Every feature is placed against this boundary before it is written. The test:
would a second frontend have to do this the same way? Then it belongs in the
engine, and frontends reach it through `ari-ffi` or, from Rust, directly. If
each OS does it its own way, it stays in the frontend.

- Decision logic in a frontend (what a reply means, whether to listen, how to
  match what was said) is the sign that code sits on the wrong side.
- Engine logic is never copied into a frontend. A missing hook is added to
  `FfiVoiceHost` or `FfiSessionHost`, and a change to the session gets a
  scenario in `ari-voice/src/session/scenarios.rs`.
- Logic moves with its tests. JVM unit tests can't call the engine, so a rule
  tested in Kotlin is a rule that lives in Kotlin.
- A change that spans both sides lands in the engine first.

## The pipeline

```
User speaks
    │
    ▼
1. Wake word detection (openWakeWord or microWakeWord, always listening)
    │
    ▼
2. Speech to text (on-device sherpa-onnx, or a cloud Whisper endpoint)
    │
    ▼
3. Input normalisation
    │
    ▼
4. Keyword/regex scoring — runs FIRST, for everyone (fast, free)
    │ matched
    ├──────────► Skill executes → response to user. Done.
    │
    │ no match
    ▼
5a. Example phrases — the skills' own phrasings, matched directly.
    │ Offline, instant, free. No model.
    │
    ├─ a phrase matches ─────────► Skill executes. Done.
    └─ nothing matches ──────────► step 5b
    ▼
5b. The assistant routes what's left
    │
    ├─ Cloud assistant, English → ONE-SHOT call to the cloud:
    │      routes to a skill ─────► Skill executes. Done.
    │      otherwise ─────────────► cloud answers directly. Done.
    │
    ├─ Non-English → the assistant (cloud or on-device) picks from the
    │  catalogue:
    │      picks a skill ─────────► Skill executes. Done.
    │      none ──────────────────► step 6
    │
    └─ English, no cloud assistant → nobody else routes; the on-device LLM
       is far too slow at it. Straight to step 6.
    ▼
6. Answer the leftover (a general question, not a skill request)
    │ on-device LLM or cloud assistant answers
    ├──────────► Response to user. Done.
    │
    │ no assistant → NotUnderstood
    ▼
7. STT retry (two additional passes with different audio slicing)
    │ retries re-enter at step 3
    │
    │ all retries exhausted
    ▼
8. "Sorry, I didn't understand that."
```

## Step by step

### 1. Wake word detection

The frontend opens the microphone and pushes every 30 ms read into the engine
with `ari_voice_push_audio`, a plain C call (on Android, a JNI entry point in
`libari_ffi.so`). `ari-voice`'s `VoicePipeline` runs the wake word on it, treats
detections within 4 seconds of each other as one, and with the speech check on
lets a detection through only if Silero VAD heard speech in the second before
it. A wake goes back to the frontend through `FfiVoiceHost::wake_detected`, and
every wake, drop and listening spell goes into the wake log. The frontend
decides whether it can show itself, then starts a turn with `start_turn`.

The engines are C++ in `native/voice/`, built as `libari_voice_native.so`
(`ari_voice_native.dll` on Windows) and opened at run time: openWakeWord on ONNX Runtime for `hey_ari_oww` (the
default), microWakeWord on TFLite Micro for `ok_ari` and `hey_jarvis`, and
Silero VAD for the speech check. The models and their licences are in
`assets/voice/`; the frontend reads them and hands the engine the bytes. User
picks a wake word in Settings.

On Android the microphone belongs to a foreground service (`WakeWordService`).
The engine keeps the last 2 seconds of it, and the same feed serves STT — no
handover, no gap. When the wake word fires, the listen arms the engine's feed,
which hands it the 2-second ring (pre-roll) as 100 ms slices, then live audio. The voice overlay
activity launches over the lock screen via the SYSTEM_ALERT_WINDOW BAL
privilege.

### 2. Speech to text

The user picks on-device or cloud; which *model* serves on-device is decided
by their locale, not by them (`SttModelRegistry.onDeviceFor`). Three paths
result:

- **On-device streaming** (English → Kroko zipformer2): decodes in 100ms
  batches from the 2-second pre-roll, emitting partials as the user speaks.
- **On-device buffered** (everything else → Whisper-turbo): no partials; the
  whole utterance is decoded in one shot at end of speech. Kroko is
  English-only, so this is the only local option for other languages.
- **Cloud**: the utterance is buffered the same way, then POSTed to any
  OpenAI-compatible `/audio/transcriptions` endpoint — OpenAI's, or a
  self-hosted `faster-whisper` (Home Assistant's Whisper add-on among them).

Whichever path ran, the wake phrase is stripped from the transcript via regex
(`ari-voice/src/wake_phrase.rs`).

Endpoint detection is custom, because sherpa's built-in endpoint is disabled
(it freezes the stream on fire, and `reset()` destroys encoder context). The
streaming path ends an utterance when the partial text has been unchanged for
1500ms **and** the silero VAD has heard no speech for 1000ms — stability alone
measures the *decoder* going quiet, which in noise diverges from the user
going quiet, and amputated utterances. A 4s stability override stops
continuous speech-like noise (a television) from vetoing the endpoint forever,
and a 30s hard cap backstops both. The buffered paths use RMS silence
detection instead, having no partials to watch.

Model choice matters more than any of this. Nemotron 0.6B int8 was retired
after `ari-tools/scripts/stt_bench.py` replayed captured audio through it and
the 71 MB Kroko: identical input, "how's the weather" → "how's the weat"
versus the full phrase. Run the bench before changing pipeline code to chase a
transcription bug.

### The voice session

`ari-voice`'s `session` module runs a voice turn from start to finish, on a
thread of its own (`session/runner.rs`) driving a plain state machine
(`session/core.rs`). A wake turn is verified first: the whole transcript must
hold an "Ari"-ish name, or the wake is turned away and counted as a false wake.
A quiet wake (every wake the wake service starts) shows nothing until a name
check passes: on a streaming partial, on the cloud's early check of the 2
seconds ending at the wake, or on the whole transcript. A cold start says "one
moment", loads the model and asks the user to say it again. After an answer the
session re-arms the mic for a skill's follow-up question or a "let's talk" turn,
or closes after a short dwell; with barge-in on and an echo canceller present
it listens while Ari speaks. Silence closes a wake turn after 8 seconds and any
other after 30. Dictation is a listen whose transcript goes to the chat instead
of the engine.

The session also keeps the debug captures the user opted into (wake and
utterance audio with their transcripts, `session/captures.rs`) and decides what
counts as a false wake; the frontend stores the count and raises the warning.

Its scenarios (`session/scenarios.rs`) drive the core against a fake host and a
manual clock, one per behaviour the Kotlin session had on the phone.

### 3. Input normalisation

The transcript goes to the engine's `process_input` through the session's
`TurnEngine` (`AriEngine` implements it). Typed input arrives the same way,
through `submit_text`. The engine normalises it:
- Lowercase
- Expand contractions ("what's" → "what is", "don't" → "do not", etc.)
- Strip punctuation (except math operators `+-*/.%^`)
- Convert number words to digits ("twenty five" → "25")

### 4. Keyword/regex scoring

Every registered skill (built-in + community) runs `score()` against the
normalised input. Skills declare keyword patterns and/or regex in their
manifest. The scorer computes a 0.0–1.0 confidence for each skill.

Three ranking rounds run in sequence. Each round has per-specificity
thresholds — High specificity skills get first crack, Low specificity
skills only enter in round 3:

| Round | High | Medium | Low |
|-------|------|--------|-----|
| 1     | ≥ 0.85 | excluded | excluded |
| 2     | ≥ 0.75 | ≥ 0.85 | excluded |
| 3     | ≥ 0.60 | ≥ 0.70 | ≥ 0.80 |

The first skill to clear its round's threshold wins. Its `execute()` runs
and the response is returned to the user.

This step is **fast, deterministic, and free** — no model inference, just
string matching. It handles the majority of everyday utterances.

### 5a. Example phrases

Anything the keyword scorer didn't claim is matched against the skills' own
example phrases. Every skill declares them — built-ins in
`example_utterances_for(locale)`, community skills in their manifest's
`examples:` block — and they are the oblique phrasings the keyword patterns
deliberately miss.

A phrase is a template: literal words plus `{slot}` placeholders, each of
which binds one or more words. `play {song}` matches "play hotel california"
but not "play", and not "shall i play something" — the match is anchored at
both ends, so a phrase claims the whole utterance or nothing.

Each phrase carries a **weight** on the same 0..=1 scale as
`matching.patterns`, reflecting how uniquely its wording points at one skill:
"play {song}" is 0.95, "can we have some {artist}" is 0.55, because the latter
could plausibly belong to several skills. Scoring then runs the *same* ranking
rounds the keyword tier uses, so weight and specificity arbitrate exactly as
they do there.

**It runs second, deliberately.** A `{slot}` phrase is a looser signal than an
explicit trigger, so it must never outrank one — an utterance a keyword
pattern claims never reaches this tier. A skill that wins here and then
declines (the `_ari_no_match` sentinel) falls through like any other tier.

**Runtime vocabularies.** A slot written `{list:tasks.lists}` binds only text
naming a member of a word list the frontend pushed via
`Engine::set_vocabulary` — the user's task lists today, their rooms or
contacts later. Some commands are unrecognisable without it: "add bananas to
family shopping" is a list add and "add cream to the coffee" is not, and the
only thing separating them is that one names a list this user has. It is also
what lets a phrase be loose in wording and still precise, which no keyword
pattern can be. A vocabulary nobody pushed admits nothing, so a constrained
phrase fails closed rather than degrading into a greedy one; `SkillContext`
carries them, and `phrase_matches_in` tries every split of the input rather
than the leftmost, since a constrained slot can reject a split its neighbour
would have taken.

Phrases are matched against normalised input, so they are stored normalised
too: `normalize_phrase` expands contractions in the literals while leaving
`{slot}` intact, since plain normalisation strips the braces. Manifest phrases
go through it at load; the built-in banks are static and stored pre-normalised,
with a test guarding that they stay that way. An un-normalised phrase is not an
error anywhere — it simply never matches.

> This tier replaced a fine-tuned 270M on-device routing model in September
> 2026, and inherited its training corpus as the phrase banks. The model was
> never good: on the hand-written spine it was right 50% of the time (en) and
> 38% (it) when it emitted a route at all, and its confidence could not tell
> right from wrong — correct and incorrect routes sat 0.005 apart, which is
> noise. There was no threshold to find, which is why the promotion gate had
> rejected every build for three weeks before it was removed.

### 5b. The assistant routes what's left

**Cloud assistant, English (one-shot).** A *single* call that either routes to
a skill (the model replies `SKILL: <id>`) or answers the question directly —
folding route+answer into one call avoids a second round-trip. (See
`Engine::route_or_answer`.)

**Non-English.** The engine asks the *active assistant* (cloud or on-device
LLM) to pick a skill id from the catalogue, or answer.

**No cloud assistant, any language.** Nothing else routes. The on-device LLM
takes ~22s to route because the catalogue prefill dominates, so the keyword and
phrase tiers' verdict stands and the query goes straight to step 6 to be
answered.

### 6. Answer the leftover

If routing produced no skill (no phrase matched, or the assistant said
"none"), the active assistant answers the question directly:

- **Builtin** — on-device model, a `.litertlm` or `.task` file run by
  LiteRT-LM on the CPU, or the GPU when the host asks. One-sentence
  general-knowledge answer. Lazy-loaded, 60s idle eviction.
- **API** — cloud provider (ChatGPT, Claude, Ollama, etc.) configured via a
  declarative `type: assistant` SKILL.md manifest. (For a cloud assistant the
  one-shot in step 5 already produced the answer in the same call.)
- **None** — no assistant configured. Returns `NotUnderstood` immediately.

Only one assistant can be active at a time. The user picks one in
Settings > Assistant.

### 7. STT retry

The streaming recogniser runs a second, **clean-start parallel stream** beside
the main one: it skips the pre-roll and decodes only live audio with a fresh
encoder state, so different token commits may yield a different transcript.
The engine is handed both. When the main transcript finds no skill and the
parallel one does, the engine acts on the parallel one at the point it would
otherwise reach the assistant ("reminded me to buy milk" against "remind me to
buy milk").

If the engine still returns `NotUnderstood` (no skill matched and no assistant
answered), the voice session retries:

1. **Parallel transcript** — the parallel stream's transcript on its own.
2. **Offline full-buffer** — fresh stream, entire captured PCM in one
   `acceptWaveform` + `inputFinished`. Maximum decoder context.

Streaming (on-device English) only. The buffered paths have no second decoder
to disagree with, and a cloud retry would be the same request billed twice, so
both report `parallel = null` and skip the ladder entirely.

Worth knowing before relying on this: the ladder fires on `NotUnderstood`,
which a configured assistant makes rare — it answers the mangled transcript
rather than giving up, so the retries never run. A transcript arriving wrong
but *plausible* is not rescued here.

Each retry re-enters the pipeline at step 3 (normalisation) with the new
transcript. If a retry produces a transcript that matches a skill, the
user sees the corrected response with a brief flash of the corrected
transcript.

### 8. Final fallback

If all retries also return `NotUnderstood`, Ari says "Sorry, I didn't
understand that." and returns to listening for the wake word.

## Across turns

The pipeline above answers one utterance. Three pieces of state survive between
them, all held in `ari-engine` and all owned by the frontend, which persists
them and pushes them back in on start.

**The conversation buffer.** The last 5 exchanges are replayed to the assistant
so a follow-up can say "and tomorrow?". It is dropped after 90 seconds of
inactivity, and is not kept at all when the user turns conversation memory off.
Nothing else ends it but "clear history": the assistant used to tag each answer
as continuing or starting a new topic, and Gemma 4 E2B tagged follow-ups as new,
wiping answers the user was asking about (ari-android#48).

**"Let's talk" mode.** Entered by phrase ("let us have a conversation"), left by
phrase ("goodbye", "that is all"). While active, the mic stays open across turns
and skill turns are recorded into the buffer alongside assistant ones. It
requires conversation memory; entry is refused without it.

**Remembered facts.** Explicit "remember that …" captures, up to 50, injected
into the assistant prompt as a recall block. The user can list them back or
forget them, individually or all at once. The engine holds the canonical copy;
the frontend writes them to disk when the engine flags a change.

Separately, a skill that asks the user a question parks a **pending turn** — the
next utterance is handed straight back to that skill rather than re-entering the
pipeline. It expires after 60 seconds, a safety net for a frontend that crashed
before it could cancel.

## Component locations

| Component | Location |
|-----------|----------|
| Wake word detection, debounce, speech check | `ari-engine/crates/ari-voice/src/pipeline.rs`, `detector.rs`, `speech_check.rs` |
| Wake engines and VAD (C++) | `ari-engine/native/voice/` |
| Wake log | `ari-engine/crates/ari-voice/src/wake_log.rs` |
| Microphone, and whether a wake can show itself | `ari-android/.../wakeword/WakeWordService.kt` |
| Voice session (turns, wake verification, re-arm, barge-in, dictation, typed turns) | `ari-engine/crates/ari-voice/src/session/` |
| Debug captures, false-wake rules | `ari-engine/crates/ari-voice/src/session/captures.rs`, `false_wake.rs` |
| Sharing captures for training: which clips go, sealing, the contribution endpoint | `ari-engine/crates/ari-voice/src/contrib.rs`; Android's schedule and storage in `ari-android/.../contrib/` |
| Session host: overlay state, cue, speech, actions, log | `ari-android/.../voice/VoiceSession.kt` |
| Audio ring and listen feed | `ari-engine/crates/ari-voice/src/pipeline.rs`, `ring.rs` |
| STT (sherpa-onnx's C API, cloud) | `ari-engine/crates/ari-voice/src/stt.rs`, `sherpa/`, `endpoint.rs` |
| Android's system speech service | `ari-android/.../stt/SpeechRecognizer.kt` |
| Cloud STT | `ari-engine/crates/ari-voice/src/cloud_stt.rs` |
| Piper voices for frontends without a platform voice (espeak-ng phonemes, sherpa-onnx's VITS) | `ari-engine/crates/ari-voice/src/tts.rs`, `tts_voices.rs`, `espeak.rs`, `sherpa/` |
| Wake phrase matching and name checks | `ari-engine/crates/ari-voice/src/wake_phrase.rs` |
| Wake word models, sensitivity ladders, tuning fit | `ari-engine/crates/ari-voice/src/wake_model.rs`, `ladder.rs` |
| Input normalisation | `ari-engine/crates/ari-core/src/lib.rs` |
| Keyword scoring | `ari-engine/crates/ari-skills/src/*.rs` (built-in), `ari-skill-loader` (community) |
| Phrase matching | `ari-engine/crates/ari-core/src/lib.rs` (`phrase_matches`), `ari-skill-loader/src/scoring.rs` |
| Assistant fallback | `ari-engine/crates/ari-llm/src/lib.rs` (builtin LLM), `ari-skill-loader/src/assistant.rs` (API adapter) |
| STT retry | `ari-engine/crates/ari-voice/src/session/core.rs`, `ari-engine/src/lib.rs` (`set_alternative_transcript`) |
| Engine orchestration | `ari-engine/crates/ari-engine/src/lib.rs` (`process_input_traced`) |
| Engine assembly, skill reloads, settings calls, turn replies | `ari-engine/crates/ari-runtime/src/lib.rs` (`Runtime`) |
| Skill store and registry, assistants on offer, skill settings | `ari-engine/crates/ari-runtime/src/skills.rs`, `assistants.rs`, `settings.rs` |
| FFI boundary | `ari-engine/crates/ari-ffi/src/lib.rs`, `voice_pipeline.rs` (`FfiVoicePipeline`, `FfiSessionHost`) |

## What each layer catches

| Layer | Catches | Example |
|-------|---------|---------|
| Keyword scorer (always first) | Exact keyword/regex matches | "what time is it" → CurrentTime |
| Example phrases (on-device, second) | Oblique phrasings the keyword patterns deliberately miss, in every language a skill declares phrases for | "is it morning yet" → CurrentTime; "che ore sono ormai" → CurrentTime |
| Cloud one-shot | Routes *or* answers in a single call, for what the phrase tier declined | "remind me at 5" → Reminder; "capital of France" → answered |
| Assistant | Answers the general-knowledge questions routing left behind | "what's the capital of France" → "Paris." |
| STT retry | Misheard transcripts | "wheat time" (misheard) → retried → "what time" → CurrentTime |
