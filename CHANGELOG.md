# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Removed

- `tuned_ladder_cutoff_range` and `FfiWakeDetector::process_reads`, which only the
  tuner's search in Kotlin used.
- llama.cpp, and with it GGUF models, the chat-template renderer, the per-ARM CPU builds
  and `on_device_runtime`. LiteRT-LM runs every on-device model; a GGUF path now fails
  to load with a message saying the model needs updating. `on_device_cpu_info` keeps
  only the CPU's features. Builds no longer need cmake's llama.cpp path, libclang or
  bindgen ([ari-android#52](https://github.com/ari-digital-assistant/ari-android/issues/52)).

### Added

- The engine builds and runs on Windows (x86_64, with Visual Studio's C++ tools), voice
  libraries included: `native/voice/build-host.sh` makes them there from Git Bash. Each
  native library is opened by the name its system gives it, such as `litert-lm.dll`, and
  `ari_voice::espeak::LIBRARY` is espeak-ng's, for a host that keeps its own copy.
- Skills can use plain http with a server on the home network that goes by a bare name,
  such as `http://homeassistant:8123`, as they could with a private IP address, `.local` or
  `.lan`.
- Messages through the paired phone: `ari_runtime::messages::send` has a phone in touch send
  a skill's message, or open it there in the right app, and says what came of it. Of several
  phones, the one whose contacts have the person sends it. A phone answers through
  `FfiDevicesHost::send_message`. An email doesn't go to the phone:
  `ari_runtime::messages::email_link` gives the `mailto:` link that opens it in the
  computer's mail app.
- Messages through an app on the computer that's signed in to the user's messaging services
  (`ari_engine::connected_apps`), so nobody has to press send. A skill adds `find_chat` to
  its answer, and hears which chats go by that name if a connected app sends by that
  service. If none does, its answer stands, so the same skill works on an engine without
  this. It also stands when the app has no such chat and the answer is a message, or a
  question on the way to one, that a paired phone may send. The message then says why the
  app isn't sending it, as `detour`. A message to one of those chats carries it as `chat`.
- A skill's question can name the messaging service it leads to sending by, as `sends_by` in
  `await_reply`. On a computer with no phone paired, a service that needs one and that no
  connected app sends by isn't asked about: the envelope carries `unsendable` with the
  service, and the frontend says why.
- Contacts between paired devices: a computer asks its phone who goes by a name the user
  said, and hears how each can be reached. The phone answers from the address book its
  skills use, only while Ari may read it, and never with the whole list. A phone answers
  as soon as it runs this engine; a computer hands `ari_runtime::contacts::PairedContacts`
  to its `Providers`.
- `AssistantRegistry::can_answer`: whether the active assistant can answer now, with the key
  or the model it needs, so the empty conversation only says Ari can chat when it can
  ([F-Droid review](https://gitlab.com/fdroid/fdroiddata/-/merge_requests/64021)).
- `ari_core::model_updates`: which version of a downloaded model is installed, whether a
  manifest offers an update (not a version the user skipped), and a key for the updates
  waiting, so a frontend mentions the same ones only once. Moved from Android's
  `InstalledModelMetadata.kt`, `ModelUpdateChecker.kt` and `UpdatesRepository.kt`. Through
  ari-ffi as `installed_model_record`, `installed_model_version`, `is_model_update` and
  `pending_updates_key`.
- `ari_voice::bug_report`: bug reports, moved from Android's `bugreport/` so every Ari
  files them the same way. What a report carries and how it goes on the wire (now with
  a `platform`, and the computer's system as `device.os`), what the form offers to
  attach and its ticks, the log scrubber, staging and the recordings zip, the three
  calls that file a report, withdrawing one, and the list of filed reports with the
  reply check. `ari_voice::content_report` sends a report about an answer or a skill.
  Through ari-ffi as the `bug_report_*`, `filed_report_*`, `filed_reports_*` and
  `content_report_send` functions. A withdrawal that can't reach the server now says so
  instead of failing outright.
- `ari_voice::echo`: Ari's own voice taken out of what the microphone hears, for a
  frontend with no echo canceller to listen through, so the user can talk over Ari and
  Ari doesn't wake itself. WebRTC's AEC3, through the pure-Rust `sonora` crate. The
  frontend hands `VoicePipeline::push_playback` what Ari plays as it plays; the
  microphone is cleaned only from then until a second after, so a frontend that never
  calls it is unchanged.
- `ari_core::model_memory`: whether an on-device model fits a device's memory, the size
  it was sold with, and which model to recommend, for phones (Android's figures, moved
  from `PhoneMemory.kt`) and computers. Through ari-ffi as `phone_memory_gb`,
  `phone_memory_fit`, `phone_memory_minimum_gb` and `phone_recommended_model`.
- `ari_core::settings_backup`: the settings backup file, moved from Android's
  `SettingsTransfer.kt` so every Ari reads and writes the same one, and the
  `assistant_config_<skill>_<key>` names of skill settings in it. Through ari-ffi as
  `settings_backup_encode`, `settings_backup_parse` and `split_skill_setting_name`.
  `skill_changes` decides what reading a backup does to the skills' settings: a skill the
  file lists is set as the file has it, one it doesn't list is left alone, and a file from
  the other kind of device leaves this one's calendars and task lists as they are.
  Through ari-ffi as `settings_backup_skill_changes`. `keeps_unlisted` says when a
  setting the file leaves out stays as it is: a phone reading a computer's file keeps its
  own listening modes, voice and the rest. Through ari-ffi as
  `settings_backup_keeps_unlisted`.
- `SettingsStore::remove`, so a frontend can put a skill's setting back to its default.
- `ari_voice::wake_samples`: the wake word sample recorder's measuring (level, takes,
  loudness, too quiet, the countdown, marks and the ten-minute cap) and its files and
  notes, moved from Android's `WakeSampleRecorder.kt` and `WakeSampleStore.kt`. Through
  ari-ffi as `FfiWakeSampleRecording`, `save_wake_sample` and `list_wake_samples`.
- `ari_voice::contrib`: sharing kept recordings with heyari.dev, moved from Android's
  `contrib/`: which clips a run sends, sealing what's there when sharing goes on, the
  two-step upload, deleting what's been shared and checking a contributor code. The
  frontend keeps the switches, the code and the watermarks through `ContribHost`, and
  decides when to run. Through ari-ffi as `contrib_sweep`, `contrib_seal`,
  `contrib_delete_all` and `contrib_parse_contributor_code`. Unlike Android's own client,
  an upload storage can't take for the moment (5xx, 408, 429) is tried again next run
  instead of dropped.
- `SkillRegistry::needs_setup`: whether an installed skill has a required setting still
  empty (one its settings screen shows, with no value and no default), so a frontend can
  open its settings straight after installing it. Through ari-ffi as
  `SkillRegistry::skill_needs_setup`.
- A skill can mark its spoken words as markdown, with `"speak_format": "markdown"`, when a
  model behind it wrote them, as Home Assistant's conversation agent does. The engine
  then makes `speak` plain text and keeps the markdown as the envelope's `markdown`,
  for a host that renders it, as it does for an assistant's answer; not when the skill
  set a `display`. Hosts get it through `FfiPresentationEnvelope.markdown` and hand it
  back in the new `FfiActionOutcome.markdown`, for the conversation log.
- The conversation's rules, so every app lays it out the same. `message_rows` says
  which messages group with their neighbours (same sender, a minute apart) and which
  get a divider above (more than five minutes since the last), and `elapsed_since`
  says what kind of gap the divider shows: now, minutes, hours, yesterday, days or a
  date. Each app words it in its own strings.
- `card_countdown_state`: a countdown card's label (remaining, ringing or done) and
  when its bar and digits turn urgent, from the time left and whether its alert is
  sounding.
- `AssistantRegistry::assistant_needs_key` and `SkillSettingsStore::speech_needs_key`:
  whether the active assistant is missing a required key its settings page shows,
  and whether cloud transcription is on with no key, for the conversation's notices.
- `display_name` and `starter` in a skill's manifest, each translated per
  `SKILL.{locale}.md`. `display_name` is the name people see ("Home Assistant",
  "ChatGPT") where `name` stays the identifier; skill, browse, update and assistant
  records carry it, falling back to `name`, and the validator puts it in the registry
  index. `starter` is the phrase an empty conversation offers, such as "set a timer for
  5 minutes", and can't have `{slots}`.
- The empty conversation's suggestions prefer each skill's `starter` over its first
  example, and rotate: `welcome` takes a seed, so a different few skills show each time
  rather than always the first four. "Remember my name" stays first until Ari knows it.
- What an empty conversation shows (`ari_engine::welcome`, `welcome` over the FFI): bare
  until a skill other than an assistant is installed, then a greeting by part of the day
  and by name once a remembered fact gives it, and suggestions from the installed skills'
  first examples that have no slots to fill. Moved from ari-android's `EmptyStateLogic.kt`,
  so the desktop app shows the same; Android offered "{minutes}" and the like as written.
- `ari_llm::set_library_path`, for a host that keeps `liblitert-lm.so` beside its own
  binary rather than on the loader's search path, as the voice libraries already allow.
  The desktop app uses Google's prebuilt Linux library this way.
- The on-device assistant's models (`ari_core::llm_models`, `llm_models` over the FFI):
  each tier's file, download and manifest links, sizes, measured memory and its speed
  and accuracy marks. Moved from ari-android's `LlmModel.kt`, so the desktop app offers
  the same three.
- `_ari_unavailable` in a skill's reply: it would have answered, but couldn't, such as
  Home Assistant with its server out of reach. Matched, the reply stands. As a fallback
  for something no skill claimed, it gives way to the next fallback and the assistant,
  and is said only when nothing else answers. Before, an offline Home Assistant answered
  every general question with "I couldn't reach Home Assistant."
- Music services a device plays in the browser. A host's `MediaServicesProvider` can name
  `web_services` it has no app for, and the new `media_service_details` import tells a
  skill every service it can play and which of those open in the browser.
  `media_services` stays the apps alone, so older skills never pick one they can't play.
  A setting can belong to a service (`media_service: spotify`) and is left out while the
  device can't play it, so the FFI `SkillRegistry` now takes the `FfiMediaServicesProvider`
  too. `SettingField` carries the service, for a frontend to show the field with it.
- `ari-devices`, the start of paired devices (`docs/superpowers/specs/2026-12-02-paired-devices-design.md`):
  each device's key pair; pairing by a QR code's one-time secret over Noise `IKpsk1`,
  either way round, the device already in a group bringing the other in; pairing two
  computers by an 8-digit code through SPAKE2; the group's members kept in step by
  last-change-wins records; removal with a new beacon key; members' encrypted Noise `IK`
  sessions; and `Network`, the local-network link: a TCP listener, DNS-SD announcing
  each member under a beacon only the group can read, and catching up on what a member
  missed when a session opens.
- `FfiDevices` in `ari-ffi`: a phone's identity, pairing by scanning a computer's QR code
  or typing its short code, renaming, removing, and the paired devices, with
  `FfiDevicesHost` keeping the state and hearing of changes.
- The local-network link spares a phone's battery. It looks for paired devices only while
  one is out of touch, in short bursts further apart the longer it stays away, and says
  when it needs multicast (`Host::discovering`, `FfiDevicesHost::discovering`) so a phone
  holds Wi-Fi's multicast lock only then. It listens on the port it used last, so the
  others reach it where they knew it was; tries a device that's away at growing
  intervals up to 5 minutes; opens one connection at a time to each device; waits for
  connections instead of checking for them five times a second; and checks its own
  addresses once a minute rather than every 5 seconds.
- Paired devices link over Bluetooth too, the frontend running the radio: each advertises
  its beacon in Ari's service data, and the same sessions run over a GATT connection
  whose bytes the frontend carries (`Host::bluetooth_*`, `Network::bluetooth_*`, and
  the same on `FfiDevicesHost` and `FfiDevices`). Pairing by QR code falls back to
  Bluetooth when the code's addresses don't answer, a typed short code finds the device
  showing it over Bluetooth when the network has none, and members out of touch are
  looked for over Bluetooth in the same bursts as on the network. A session on Bluetooth
  moves to the network as soon as the other device can be reached there, since an idle
  Bluetooth connection costs more battery: each tells the other its addresses when the
  session opens and whenever they change (`Message::Addresses`). Network sessions send
  TCP keepalive probes, so a device that drops off the network is noticed within about a
  minute and a half and looked for, over Bluetooth too.
- The wake vote (`docs/superpowers/specs/2026-12-08-wake-vote-design.md`): when paired
  devices hear "Hey Ari" together, only one answers. A quiet wake with a paired device in
  touch sends its claim (`Message::Wake`): whether the user is using the device
  (`SessionHost::in_use`, false unless the frontend says) and how far the wake stood
  above the device's own background (`ari_voice::vote::clarity_db`). A device in use
  wins, then the clearest, and within 2 dB the lower id. The wake listens unseen for at
  least 400 ms, and decides when it would show itself; one that loses ends unseen as
  `WakeOutcome::LostVote`, which isn't a false wake, and the wake log records each vote.
  A device whose session is in a conversation with the user (`Message::Conversation`)
  wins every vote while it lasts. `ari-runtime::vote::PairedVote` joins the session to
  the network: a frontend passes it to `VoicePipeline::attach_vote`.
- A message from a later version of Ari that a paired device doesn't know is passed over,
  rather than ending the session.
- Handoff (`docs/superpowers/specs/2026-12-09-handoff-design.md`): "continue this on my
  phone", "move this to the laptop" and the like hand the conversation Ari remembers to
  that paired device, named by its kind or words of its name. The answers go as written,
  markdown included, and the receiving engine follows up on them
  (`Engine::adopt_conversation`). Ari says when it can't: no such device, already on it,
  which one, nothing to continue, or the device couldn't be reached within 10 seconds.
  Handed off, a "let's talk" session ends. `ari-devices` carries it (`Message::Handoff`,
  answered by `Message::HandedOff`; `Network::hand_off`, leaving the oldest exchanges out
  until the rest fit one message) and tells the frontend (`Host::handed_off`);
  `ari_runtime::handoff::attach` joins it to the engine. On Android,
  `FfiVoicePipeline::attach_devices` replaces `attach_vote` and joins both, and
  `FfiDevicesHost` gains `handed_off`.
- Alarms and timers on standby (`docs/superpowers/specs/2026-12-09-alarm-standby-design.md`):
  a computer lists its timers and the next ring of each alarm to its phones
  (`Network::set_standby`), and a phone holds them out of sight until the computer is
  shut, sleeps (`Network::away`), is lost for 15 seconds, or doesn't answer a check a
  minute before one is due. Then the phone takes them over. When one is due with the
  computer awake, `Network::due` decides where it rings: here when the computer is in
  use or the phone is near it over Bluetooth, otherwise on the phone. A timer that moved
  is cancelled on both devices when it's cancelled on either (`Network::card_cancelled`,
  `Host::cancel_card`), queued if they're apart, and isn't listed to the phone again. One
  cancelled on the computer before it heard the phone took it over is cancelled on the
  phone when it hears. A phone answers `away` before it shows what it took, and a
  computer deciding more than 5 seconds late, or woken from the sleep it handed the item
  over for, leaves it to the phone. Cards gain `adopt`, the words that recreate them: the
  phone's own copy of the skill takes the item over (`Engine::adopt_card`,
  `ari_runtime::standby`), or the computer's card rings as sent.
  `FfiDevices` gains `check_standby` and `card_cancelled`, and `FfiDevicesHost` gains
  `standby_wake`, `take_over` and `cancel_card`.
- The sensitivity tuner's measuring, moved from ari-android's `SensitivityTuner.kt`:
  `ari_voice::tuning` holds the schedule a session is recorded on, the order of its takes
  (the wake phrase and a decoy in turn) and `score`, which finds each take's threshold by
  bisection through a fresh detector per step, the room replayed in front of it.
  `ari-ffi` exposes `tuning_schedule`, `tuning_take_kinds` and `score_tuning_session`.
  `WakeWordModel::files` lists the files a model's engine reads.
- A cloud assistant is told whether its answer will be spoken or read on screen. A spoken
  answer stays one short sentence; a typed turn's answer can run longer and use Markdown.
  The voice session says which for every turn, and hosts calling the engine directly set
  it with `Engine::set_answer_spoken` (spoken by default). Routing prompts and skills'
  consults get neither. The on-device assistant's prompts are unchanged.
- Speaking with Piper voices, for frontends without a platform voice (the desktop):
  `ari_voice::tts::Speaker` voices text a sentence at a time, `ari_voice::tts_voices`
  lists the voices offered per language (twelve English and two Italian), each with its
  files' checksums, a preview, its licence and the credit it asks for, and
  `ari_voice::espeak` turns text into the phonemes a Piper voice reads. The voices are
  Ari's own conversions of Piper 1.5's releases, hosted as ari-tools' `tts-voices-1`
  release; Piper 1.5's vowel clusters are spoken as one phoneme each, as Piper does. The
  `voice_sample` example says a line in a voice, which is how the previews are made. sherpa-onnx 2.0 no longer does that
  itself, so `native/voice/build-host.sh` now also builds espeak-ng (1.53.0's release
  commit, for `espeak_TextToPhonemesWithTerminator`) and its data into
  `target/voice-native/`. espeak-ng is GPL-3.0; ari-voice opens it at run time and
  Android doesn't use it.
- `ari_voice::sherpa::OfflineTts`: sherpa-onnx's VITS synthesiser through its C API,
  taking phonemes.
- `VoicePipeline::mic_opened`, for a frontend that opens the microphone only to listen: a
  turn's rewind no longer replays what the microphone heard the last time it was open.
- `ari_core::envelope`: a skill's presentation envelope parsed into types (cards, alerts,
  notifications and every action slot), with the defaults and leniency Android's
  `PresentationEnvelope.kt` had, which it replaces. `ari-ffi` exposes it as
  `parse_presentation_envelope`.
- `ari_core::envelope::card_press` (and `Card::press`): what pressing a card's button
  does, by the envelope's rules (`stop_alert`, `cancel` with the card's `on_cancel` first,
  then the button's words or a plain dismissal), moved from Android's
  `CardActionDispatcher.kt`. `ari-ffi` exposes it as `resolve_card_press`.
- `SkillRegistry::asset_path`: the file an envelope's `asset:<path>` reference names in
  the skill's `assets` directory, refusing paths that leave it, moved from Android's
  `AssetResolver.kt`. It finds the skill's directory from the store rather than guessing
  it from the id.
- `ari_voice::stt_models`: the on-device speech-to-text models on offer (Kroko, Parakeet
  Ultra, Whisper Turbo), which serve which language and which are retired, and
  `ari_core::model_manifest`, the manifest a model is downloaded by. Moved from Android's
  `SttModel.kt` and `ModelManifest.kt`; `ari-ffi` exposes them as `stt_models`,
  `stt_on_device_choices`, `stt_on_device_for`, `stt_retired_ids` and
  `parse_model_manifest`.
- `ari-runtime`, the engine as a frontend runs it, moved out of `ari-ffi`: the engine
  with its built-in and community skills, the platform providers (`Providers`),
  settings-time skill calls, the model catalog, the on-device model, and the replies
  turns get, as the voice session's `TurnEngine`; the skill store and registry
  (`skills::SkillRegistry`), the assistants on offer (`assistants::AssistantRegistry`)
  and skill settings (`settings::SettingsStore`), with the grants every install and
  reload loads with (`load_options`). A frontend written in Rust links it without
  `ari-ffi`. `AriEngine`, `SkillRegistry`, `AssistantRegistry` and
  `SkillSettingsStore` wrap them and their Kotlin API is unchanged;
  `build_engine_with_builtins` and `register_community_skills` are `ari_runtime`'s now.
- The voice session in `ari-voice`, moved from ari-android: a voice turn from the wake
  to the answer, with wake verification and quiet wakes, the early name check, the
  cold start, the retries, follow-up questions, "let's talk" and barge-in, dictation,
  the silence timeouts, the debug captures and the false-wake decision. Typed turns
  from a chat take the same steps (`submit_text`). A frontend implements
  `FfiSessionHost` to show, play and run what the session decides, starts turns with
  `start_turn`, and hands the engine over with `attach_engine`. The host's own
  transcriber (Android's system speech service) reports through `host_heard`, and the
  engine judges its words for the wake phrase.
- Speech-to-text in `ari-voice`, moved from ari-android: sherpa-onnx's streaming
  recogniser (Kroko, Nemotron) with its stability endpoint and VAD veto, the parallel
  stream and the retry decode; the buffered path for Whisper, Parakeet and the cloud; and
  the listen feed from the pipeline's ring. sherpa-onnx is reached through its C API,
  opened at run time, with struct bindings generated from 2.0.1's header; any other
  version is refused. `FfiVoicePipeline` gains `load_stt`, `unload_stt` and
  `set_cloud_mode`; the voice session starts and ends the listens.
- Wake word detection in `ari-voice`, moved from ari-android. The frontend pushes its
  microphone's audio through `ari_voice_push_audio`, and `VoicePipeline` runs the wake
  word, the 4-second debounce and the speech check, then tells the frontend through
  `FfiVoiceHost`. The engines are C++ in `native/voice/` (`libari_voice_native.so`):
  openWakeWord and microWakeWord as ari-android had them, and a Silero VAD that matches
  sherpa-onnx's scores. The wake log (`wake_log.rs`) writes the same lines as before.
  The models and their licences moved to `assets/voice/`.
- `ari-native`, which binds a C library opened at run time; LiteRT-LM's binding now
  uses it too.
- `ari-voice`, the voice pipeline every frontend shares, moving out of ari-android a step
  at a time (`docs/superpowers/plans/2026-11-22-audio-in-engine.md`). It starts with the
  rules and tables: finding the wake phrase in a transcript and the name checks on it,
  the bundled wake word models and their sensitivity ladders, ladders tuned on the phone,
  the false-wake remedy and the tuning fit. `ari-ffi` exports the ones the app still
  asks for (`wake_word_models`, `fit_tuned_ladder` and the rest), and ari-android no
  longer keeps its own copies.
- Cloud speech-to-text in `ari-voice::cloud_stt`, moved from ari-android: any
  OpenAI-compatible `/audio/transcriptions` endpoint, OpenAI's own or a self-hosted
  Whisper server, with each failure named by its cause. Plain `http://` endpoints work,
  and HTTPS is checked against the bundled Mozilla roots, as it is for skills and
  assistants.
- Assistant answers keep the markdown they were written in, for a host that renders it.
  `FfiResponse::Text` has a `markdown` field, set when an assistant answer formats
  anything, and `FfiAnswerSink::text` gets the markdown so far alongside the words.
  `body` is still the plain text, and is what gets spoken
  ([ari-android#57](https://github.com/ari-digital-assistant/ari-android/issues/57)).
- Cloud assistants can search the web for answers that need current information. An
  assistant skill's optional `web_search` block names the provider's search tool and
  whatever the search call needs that differs from the skill's own call (endpoint,
  request format, auth header, response path, instructions); older engines ignore it.
  `call_assistant_api` takes a `WebSearch`: answers allow a search, as does the one-shot
  call that may answer or hand off to a skill, while skill routing and
  `consult_assistant` round trips leave it off. A handoff requires one: the assistant is
  told to search before it answers, and OpenAI's Responses API gets a forced
  `tool_choice` (Anthropic's current models reject one and Gemini has none). Two request
  formats come with it:
  `openai_responses` (OpenAI's Responses API, sent without `temperature`, which its
  current models reject, and with `store: false`) and `gemini` (`generateContent`). An
  endpoint's `{model}` becomes the model ID. An answer that arrives in pieces is put
  back together before `response_path` runs: Claude's text after its last search or
  thinking block, a Responses reply's messages minus commentary, a Gemini candidate's
  parts minus thoughts.
- Handoff: with `set_handoff_enabled(true)`, the on-device assistant writes `QUERY:` and
  the question instead of answering when it doesn't know or the question needs live
  information, and Ari asks "Would you like me to ask Claude?". Yes sends the user's own
  words, with the conversation, to that cloud assistant, which must search the web for
  the answer; no drops it; anything else is a new request. It offers the cloud assistant
  that answered last, else the first with an API key, and none without a key.
  `handoff_assistants()` lists the ones it could offer, `last_cloud_assistant()` and
  `set_last_cloud_assistant()` let a frontend keep the last one across restarts. The
  marker and its question are never shown or spoken.
- Typed `/` commands for Ari's built-in phrases: `/clear`, `/remember …`, `/forget …`,
  `/forget-all` and `/recall` run exactly what saying "clear history", "remember …",
  "forget …", "forget everything about me" and "what do you remember about me" runs. The
  names are the same in every language. `slash_commands(locale)` lists them with a
  description in that language, for a frontend to offer as the user types.
- LiteRT-LM as a second runtime for the on-device assistant, chosen by the model file:
  `.litertlm` and `.task` files run on it, GGUF stays on llama.cpp. On a Pixel 10 Pro
  Fold it answered the same questions 1.7 times sooner on Small, 2.8 on Medium and 2.1 on
  Large, as accurately. It is opened at run time as `liblitert-lm.so`, which the host
  ships, and keeps a repacked copy of the weights beside the model for fast loads,
  removing older copies when the model file changes
  ([ari-android#52](https://github.com/ari-digital-assistant/ari-android/issues/52)).
- `on_device_runtime(model_path)` names the runtime a model file runs on, "LiteRT-LM" or
  "llama.cpp", for the host's diagnostics; `load_llm_model`'s description no longer says
  the model must be a GGUF
  ([ari-android#52](https://github.com/ari-digital-assistant/ari-android/issues/52)).
- `load_llm_model(model_path, use_gpu)` runs a LiteRT-LM model on the GPU when asked,
  falling back to the CPU when the GPU won't load it. The answer log line names what ran
  it ("LiteRT-LM GPU", or the CPU with the GPU's error). The GPU's weight caches (about
  as big as the CPU's) are removed when the model next loads on the CPU, and old ones
  when the model file changes
  ([ari-android#52](https://github.com/ari-digital-assistant/ari-android/issues/52)).
- A personality for assistant answers: the user's own description of how Ari should
  talk, added to the on-device and cloud assistants' instructions after Ari's own rules
  ([ari-android#31](https://github.com/ari-digital-assistant/ari-android/issues/31)).
- A conversation length setting: Short keeps five exchanges for 90 seconds of quiet (the
  old fixed limits), Medium ten for 5 minutes, Long twenty for 15 minutes
  ([ari-android#31](https://github.com/ari-digital-assistant/ari-android/issues/31)).
- `process_input_streaming(input, sink)` hands an on-device assistant answer to the sink
  while the model is still writing it: the words so far, for the host to show, and each
  finished sentence, so it can start speaking. Both are cleaned like the whole answer;
  an answer with no sentence to release early is spoken from the response as before
  ([ari-android#37](https://github.com/ari-digital-assistant/ari-android/issues/37)).
- "Clear history", "start over", "new conversation" and similar phrases forget the
  conversation so far (the follow-up memory and any question a skill is waiting on, but
  not remembered facts) and set `clear_conversation` on the response so the host clears
  its chat too. `clear_conversation()` does the same for a host that clears the chat
  another way. Before this, the phrases went to the assistant, which said it couldn't
  ([ari-android#40](https://github.com/ari-digital-assistant/ari-android/issues/40)).
- Store skill suggestions: when nothing installed handles what the user said and it
  matches one of a store skill's suggest phrases in their language, Ari offers that
  skill, before the assistant, as an action with `speak` and `suggest_skill: {id, name}`.
  Opt-in: a skill lists the phrases that clearly need it under `metadata.ari.suggest`
  (`{slot}` templates matched against the whole utterance, each needing a word of its
  own), and skills without a list, assistants and installed skills are never suggested.
  Matching patterns aren't used, because an uninstalled skill can't decline what its
  broad patterns catch. `ari-skill-validate --format=json` emits the lists per language
  as `suggest`, `IndexEntry` reads them, `SkillRegistry` keeps a copy of each index it
  fetches (`index_cache_path()`), and `set_skill_suggestions_path()` points the engine
  at it ([ari-android#44](https://github.com/ari-digital-assistant/ari-android/issues/44)).
- `release_llm_memory()` frees the on-device model's memory but keeps it set, so the next
  question loads it again. `unload_llm_model()` removes it, and the assistant stops
  answering until a model is set again
  ([ari-android#42](https://github.com/ari-digital-assistant/ari-android/issues/42)).

### Changed

- A store skill the frontend can't run is no longer suggested or offered: a frontend that
  can't send texts never suggests the message skill. `Engine::set_skill_suggestions_path`
  takes the host's capabilities, `IndexEntry::missing_capabilities` says what a registry
  skill needs that a host lacks, and `BrowseEntry::missing_capabilities` carries it to Browse.
- The voice session decides which words answer what is on screen: "stop" (or the
  alert's own Stop label) over a sounding alert, and a button's id or label on the
  newest card with buttons, with the endings speech recognition adds to it. The
  per-language stop phrases and endings moved here from ari-android.
  `FfiSessionHost.intercept` is replaced by `intercept_targets`, which lists the alerts
  and cards, and `stop_alert` and `press_card_button`, which act on the match.
- A spoken turn can carry a second transcript (the streaming recogniser's parallel
  stream, `Engine::set_alternative_transcript`). The engine acts on it instead when the
  first finds no skill and it does, before the assistant tier, and says which it acted
  on.
- Every on-device prompt has the model answer populations, sizes and other figures from
  what it knows, with an example, instead of calling them live information it can't
  reach ("I don't have live population data" for Australia). A model that copies the
  examples' `Response:` label no longer has it read out.
- The Medium and Large on-device models answer from what they know when asked about the
  best or most famous people and things, instead of calling it live information they
  can't reach, and answer a question about several things with a short list that covers
  every one of them. Small keeps its one-sentence prompt, which it answers better with
  ([ari-android#37](https://github.com/ari-digital-assistant/ari-android/issues/37),
  [ari-android#38](https://github.com/ari-digital-assistant/ari-android/issues/38)).
- On Android arm64, llama.cpp's CPU code ships in three builds, ARMv8.0, ARMv8.2 (dot
  product) and ARMv8.6 (int8 matrix multiply), and the on-device assistant loads the
  best one the phone supports. On a Pixel 10 Pro Fold the Medium model answers in
  3.1 s instead of 8.1 s ([ari-android#32](https://github.com/ari-digital-assistant/ari-android/issues/32)).
- `on_device_cpu_info()` reports which build loaded and the CPU's features.

### Fixed

- A question a typed turn was asked can be answered aloud: `continue_by_voice` starts a voice
  turn in the conversation on screen. `start_turn` drops the question, and the answer went to
  the assistant.
- The small on-device model (Gemma 3 1B) loads in a LiteRT-LM built from its public source,
  such as the F-Droid app's, which can't read the settings in Google's file. The fallback
  download is now Ari's copy with those settings replaced, as the manifest's is. The model
  and its answers are the same.
- A skill whose `engine` range leaves this engine out is no longer offered as an update,
  listed in Browse unless it is installed, or suggested, and installing it fails with
  `UnsupportedEngine` before anything is downloaded
  ([ari-android#59](https://github.com/ari-digital-assistant/ari-android/issues/59)).
  The range was required but never checked, so a beta was offered Music 0.3, which calls
  a host import that beta lacks, and every attempt failed. Ranges are checked against
  `SKILL_API_VERSION`, now 0.6, which goes up whenever skills gain something an older
  engine refuses. The registry index carries each skill's range as `engine`, and
  `ari-skill-validate` emits it and fails a range this engine isn't in.
- The time skill no longer answers "what time does Tesco close", "what time is the
  match" or "a che ora chiude il supermercato" with the time now: those are the time of
  something else, so they go on to the assistant. "What time is it", "what time do you
  have" and "che ore sono" still get the time.
- The Open skill only launches when "open", "launch", "start" or "run" begins the
  request, after an optional "please" or "can you". "Is the museum open on Sundays" no
  longer tries to launch an app called "on sundays", and "is the shop open" no longer
  gets "What would you like me to open?".
- A host that can't launch apps, such as the desktop app, no longer has the built-in
  Open skill. With no apps of the host's to check a name against, it took anything after
  "run", "start", "lancia" or "esegui" as an app: "lancia una monetina" and "run the good
  morning scene" got "I can't open apps on this computer" instead of Coin Flip and Home
  Assistant. Android, which grants `launch_app`, keeps it.
- Paired devices no longer open a second session with a member already in touch: the
  periodic check could still reach one that a session had just opened with. A device
  whose paired-devices link stops now closes every session, a replaced one too, so the
  other member hears it went even when two sessions opened at once and each kept a
  different one. Together these made the paired-devices tests fail now and then.
- A skill's secret setting that has been emptied shows as not set. It kept the bullet
  placeholder until the app restarted, as if the old value were still there, and a check
  on the field kept running against the empty value.
- In a "let's talk" session with barge-in, a transcript made while Ari was speaking that
  the speech detector heard no speech in is ignored, and the session keeps listening. It
  was Ari's own voice through the echo canceller, taken as the user's reply. A listen's
  `SttEvent::Done` says whether the detector heard speech (`speech_heard`). While Ari
  answers, the overlay keeps the answer rather than showing partials, and the chime, the
  listening state and the reply's silence window wait until Ari has finished.
- A personality no longer talks the assistants out of formatting their answers. With
  "Be funny." set, the on-device model wrote lists as plain "•" lines with no bold. The
  personality block now says a personality changes how Ari sounds, not how a reply is
  laid out ([ari-android#58](https://github.com/ari-digital-assistant/ari-android/issues/58)).
- Remembering, forgetting or asking what Ari remembers now counts as conversation, so a
  run of them no longer ends in the conversation being forgotten mid-chat.
- The on-device and cloud assistants get what the user said, not the text Ari cleans up
  for its skills, which lowercases it and turns number words into digits: "who came
  second?" reached the model as "who came 2", and it asked what was meant. "Ask Claude
  …", a handoff and the conversation the assistants read back keep the user's words too.
- Web search only runs when what was said starts with a search command ("search for X",
  "look up X", "can you google X"), and searches for everything after the command. A
  question with "find" or "search" in the middle, such as "where do you find them in
  Europe?", goes to the assistant instead of the web, where it searched for "where do
  them in europe" with every "you", "find", "for" and "me" removed
  ([ari-android#43](https://github.com/ari-digital-assistant/ari-android/issues/43)).
- The on-device model's one-minute idle timer held a raw pointer to the model's state.
  Removing or switching the model within a minute of an answer left the timer touching
  freed memory. It now holds a weak reference and stops if the model is gone
  ([ari-android#42](https://github.com/ari-digital-assistant/ari-android/issues/42)).
- A conversation too long for the on-device model's context drops its oldest exchanges
  instead of failing the answer.
- Short on-device answers such as "Paris." or "1945." reach the user instead of being
  discarded as too short ([ari-android#32](https://github.com/ari-digital-assistant/ari-android/issues/32)).

- On-device answers keep every line, so a list is no longer cut down to its opening
  line ([ari-android#30](https://github.com/ari-digital-assistant/ari-android/issues/30)).
  Answers are capped at 256 tokens, and one that hits the cap drops its unfinished
  last line.
- Assistant replies, on-device and cloud, have their markdown reduced to plain text:
  emphasis, code, links, headings, quotes, rules and tables lose their syntax, and
  bullets become "•" ([ari-android#30](https://github.com/ari-digital-assistant/ari-android/issues/30)).
- "second" straight after a number is the unit of time, not the ordinal 2: "set a 10
  second timer" reached the timer skill as "set a 10 2 timer", and it asked for a
  duration. "twenty second" stays 22 after "the" or before "of", as in "the twenty
  second of may", and is twenty seconds anywhere else.
