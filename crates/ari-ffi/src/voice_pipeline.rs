//! UniFFI wrapper around `ari_voice`'s audio side: the voice pipeline, its
//! wake log, and a wake detector for the sensitivity tuner and parity tests.
//!
//! The microphone's audio does not come through UniFFI. It goes through
//! [`ari_voice_push_audio`], a plain C function, and on Android through the
//! JNI entry point below it: the capture thread calls it every 30 ms all day,
//! and UniFFI's route (JNA, a copy into a buffer, boxing) costs more than the
//! JNI call it replaces.

use std::path::PathBuf;
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use ari_devices::Network;
use ari_runtime::Runtime;
use ari_runtime::{contacts, handoff, standby};
use ari_runtime::vote::PairedVote;
use ari_voice::cloud_stt::{CloudSttFailure, CloudSttService};
use ari_voice::detector::{OWW_EMBEDDING_FILE, OWW_MELSPECTROGRAM_FILE, WakeDetector};
use ari_voice::pipeline::{self, LogLevel, VoiceHost, VoicePipeline, WakeConfig};
use ari_voice::session::{
    ActionOutcome, AlertTarget, CaptureMode, CardButton, CardPressed, CardTarget, InterceptTargets, LoggedReply,
    LoggedTurn, Phrase, HostHeard, SessionConfig, SessionError, SessionHost, SessionState, TypedFinish,
};
use ari_voice::stt::{ListenParams, SttError, SttModelSpec};
use ari_voice::wake_log::{WakeLog, WakeOutcome};
use ari_voice::tuning::{self, SessionTake, TakeKind};
use ari_voice::wake_model::WakeWordModel;

use crate::devices::FfiDevices;
use crate::voice::{FfiCloudSttService, FfiOperatingPoint, FfiTunedSession, FfiWakeSensitivity, FfiWakeWordModel};
use crate::{AriEngine, FfiLogLevel};

/// How a wake the user could see ended (`ari_voice::wake_log::WakeOutcome`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiWakeOutcome {
    Accepted,
    Rejected,
    NoSpeech,
    Silent,
    Error,
    Dismissed,
    ColdStart,
    NotShown,
}

impl From<FfiWakeOutcome> for WakeOutcome {
    fn from(o: FfiWakeOutcome) -> Self {
        match o {
            FfiWakeOutcome::Accepted => Self::Accepted,
            FfiWakeOutcome::Rejected => Self::Rejected,
            FfiWakeOutcome::NoSpeech => Self::NoSpeech,
            FfiWakeOutcome::Silent => Self::Silent,
            FfiWakeOutcome::Error => Self::Error,
            FfiWakeOutcome::Dismissed => Self::Dismissed,
            FfiWakeOutcome::ColdStart => Self::ColdStart,
            FfiWakeOutcome::NotShown => Self::NotShown,
        }
    }
}

#[derive(Debug, thiserror::Error, uniffi::Error)]
pub enum FfiVoiceError {
    #[error("{reason}")]
    Failed { reason: String },
}

impl From<String> for FfiVoiceError {
    fn from(reason: String) -> Self {
        Self::Failed { reason }
    }
}

/// The wake log file (`ari_voice::wake_log::WakeLog`). One per process,
/// shared by the pipeline and the frontend.
#[derive(uniffi::Object)]
pub struct FfiWakeLog {
    inner: Arc<WakeLog>,
}

#[uniffi::export]
impl FfiWakeLog {
    #[uniffi::constructor]
    pub fn new(path: String) -> Arc<Self> {
        Arc::new(Self { inner: Arc::new(WakeLog::new(path)) })
    }

    /// How a wake ended that never reached a session: the overlay could not
    /// be opened. The session writes every other ending itself.
    pub fn outcome(&self, outcome: FfiWakeOutcome, hidden: bool) {
        self.inner.outcome(outcome.into(), hidden);
    }

    /// The last day and week summarised, then the week's lines, for a bug report.
    pub fn report(&self, now_ms: i64, listening_now: bool) -> String {
        self.inner.report(now_ms, listening_now)
    }
}

/// The cloud transcription service the user set up, with its key.
#[derive(Debug, Clone, uniffi::Record)]
pub struct FfiCloudSttSetup {
    pub service: FfiCloudSttService,
    pub api_key: Option<String>,
}

/// Why a listen could not produce a transcript.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiSttFailure {
    /// No model is loaded and the cloud is not selected.
    NoModel,
    /// Something else holds the listen feed.
    Busy,
    CloudNotConfigured,
    CloudNetwork,
    CloudAuth,
    CloudServer,
    /// The host's own transcriber refused the request.
    ServiceRefused,
    /// The host's own transcriber failed.
    ServiceFailed,
}

impl From<SttError> for FfiSttFailure {
    fn from(error: SttError) -> Self {
        match error {
            SttError::NoModel => Self::NoModel,
            SttError::Busy => Self::Busy,
            SttError::Cloud(CloudSttFailure::NotConfigured) => Self::CloudNotConfigured,
            SttError::Cloud(CloudSttFailure::Network) => Self::CloudNetwork,
            SttError::Cloud(CloudSttFailure::Auth) => Self::CloudAuth,
            // An empty transcript arrives as NoSpeech; this is for completeness.
            SttError::Cloud(CloudSttFailure::Server | CloudSttFailure::Empty) => Self::CloudServer,
            SttError::HostRefused => Self::ServiceRefused,
            SttError::HostFailed => Self::ServiceFailed,
        }
    }
}

impl From<FfiSttFailure> for SttError {
    fn from(failure: FfiSttFailure) -> Self {
        match failure {
            FfiSttFailure::NoModel => Self::NoModel,
            FfiSttFailure::Busy => Self::Busy,
            FfiSttFailure::CloudNotConfigured => Self::Cloud(CloudSttFailure::NotConfigured),
            FfiSttFailure::CloudNetwork => Self::Cloud(CloudSttFailure::Network),
            FfiSttFailure::CloudAuth => Self::Cloud(CloudSttFailure::Auth),
            FfiSttFailure::CloudServer => Self::Cloud(CloudSttFailure::Server),
            FfiSttFailure::ServiceRefused => Self::HostRefused,
            FfiSttFailure::ServiceFailed => Self::HostFailed,
        }
    }
}

/// What the app's own transcriber (the system speech service) heard, for
/// the listen the session asked it for. Audio is 16-bit little-endian PCM.
#[derive(Debug, Clone, uniffi::Enum)]
pub enum FfiHostHeard {
    /// The words so far.
    Partial { text: String },
    /// The transcript, and all the audio the transcriber was handed.
    Final { text: String, audio: Vec<u8> },
    NoSpeech { audio: Vec<u8> },
    Failed { failure: FfiSttFailure },
}

impl From<FfiHostHeard> for HostHeard {
    fn from(heard: FfiHostHeard) -> Self {
        match heard {
            FfiHostHeard::Partial { text } => Self::Partial(text),
            FfiHostHeard::Final { text, audio } => Self::Final { text, audio: samples(&audio) },
            FfiHostHeard::NoSpeech { audio } => Self::NoSpeech { audio: samples(&audio) },
            FfiHostHeard::Failed { failure } => Self::Failed(failure.into()),
        }
    }
}

fn pcm_bytes(samples: &[i16]) -> Vec<u8> {
    samples.iter().flat_map(|s| s.to_le_bytes()).collect()
}

/// What the pipeline needs from the app: model files, wakes, settings and
/// log lines. Called on engine threads and the capture thread;
/// hand work on rather than doing it in the call.
#[uniffi::export(with_foreign)]
pub trait FfiVoiceHost: Send + Sync {
    /// A model file by name, or `None` when it cannot be read.
    fn load_model(&self, name: String) -> Option<Vec<u8>>;
    /// The wake word was heard and passed the debounce and the speech check.
    fn wake_detected(&self);
    fn log(&self, level: FfiLogLevel, message: String);
    /// The user's language code (`en`, `it`).
    fn locale(&self) -> String;
    /// The cloud transcription service and key, asked for at each request.
    fn cloud_stt(&self) -> Option<FfiCloudSttSetup>;
    /// First thing on every thread the pipeline starts that calls back here.
    /// Keep the thread attached to the VM for its life (JNA's
    /// `Native.detach(false)`): detached after each callback, a callback that
    /// calls back into the pipeline loses its thread when the inner one
    /// returns, and ART aborts.
    fn thread_started(&self);
}

struct ForeignVoiceHost(Arc<dyn FfiVoiceHost>);

impl VoiceHost for ForeignVoiceHost {
    fn load_model(&self, name: &str) -> Option<Vec<u8>> {
        self.0.load_model(name.to_string())
    }
    fn wake_detected(&self) {
        self.0.wake_detected();
    }
    fn log(&self, level: LogLevel, message: &str) {
        let level = match level {
            LogLevel::Debug => FfiLogLevel::Debug,
            LogLevel::Info => FfiLogLevel::Info,
            LogLevel::Warn => FfiLogLevel::Warn,
        };
        self.0.log(level, message.to_string());
    }
    fn locale(&self) -> String {
        self.0.locale()
    }
    fn cloud_stt(&self) -> Option<(CloudSttService, Option<String>)> {
        self.0.cloud_stt().map(|setup| (setup.service.into(), setup.api_key))
    }
    fn thread_started(&self) {
        self.0.thread_started();
    }
}

/// A model in a directory, as the app's `SttModel` describes it.
#[derive(Debug, Clone, uniffi::Record)]
pub struct FfiSttModelSpec {
    pub id: String,
    pub model_type: String,
    pub dir: String,
    pub encoder_file: String,
    pub decoder_file: String,
    pub joiner_file: Option<String>,
    pub tokens_file: String,
}

impl From<FfiSttModelSpec> for SttModelSpec {
    fn from(s: FfiSttModelSpec) -> Self {
        Self {
            id: s.id,
            model_type: s.model_type,
            dir: PathBuf::from(s.dir),
            encoder_file: s.encoder_file,
            decoder_file: s.decoder_file,
            joiner_file: s.joiner_file,
            tokens_file: s.tokens_file,
        }
    }
}

/// One read from a [`FfiListenFeed`].
#[derive(Debug, Clone, uniffi::Enum)]
pub enum FfiFeedRead {
    /// 16-bit little-endian PCM.
    Chunk { pcm: Vec<u8> },
    /// Nothing arrived in time; the feed is still open.
    Timeout,
    /// The feed was disarmed.
    Closed,
}

/// The listen feed for readers that live in the app: the pre-roll as 100 ms
/// slices, then every chunk, until it is closed. No wake fires meanwhile.
#[derive(uniffi::Object)]
pub struct FfiListenFeed {
    pipeline: Arc<VoicePipeline>,
    receiver: Mutex<Receiver<Vec<i16>>>,
}

#[uniffi::export]
impl FfiListenFeed {
    /// The next chunk, waiting up to `timeout_ms` for it.
    pub fn next(&self, timeout_ms: u64) -> FfiFeedRead {
        let receiver = self.receiver.lock().unwrap_or_else(|e| e.into_inner());
        match receiver.recv_timeout(Duration::from_millis(timeout_ms)) {
            Ok(chunk) => FfiFeedRead::Chunk { pcm: pcm_bytes(&chunk) },
            Err(RecvTimeoutError::Timeout) => FfiFeedRead::Timeout,
            Err(RecvTimeoutError::Disconnected) => FfiFeedRead::Closed,
        }
    }

    /// The end of this feed, and of the wake word's pause for it.
    pub fn disarm(&self) {
        self.pipeline.disarm();
    }
}

/// How to listen for the wake word, from the app's settings.
#[derive(Debug, Clone, uniffi::Record)]
pub struct FfiWakeConfig {
    /// With the device's tuned ladder already applied (`with_ladder`).
    pub model: FfiWakeWordModel,
    pub sensitivity: FfiWakeSensitivity,
    pub speech_check: bool,
    pub quiet_wake: bool,
}

/// The process's voice pipeline. Building one makes it the one
/// [`ari_voice_push_audio`] feeds.
#[derive(uniffi::Object)]
pub struct FfiVoicePipeline {
    inner: Arc<VoicePipeline>,
    joining: Mutex<Joining>,
}

/// The paired devices and the engine, joined for handoff, for alarms on
/// standby and for this phone's contacts once both are attached, whichever
/// comes first.
#[derive(Default)]
struct Joining {
    devices: Option<Arc<Network>>,
    engine: Option<Arc<Runtime>>,
}

impl FfiVoicePipeline {
    fn join(&self, attach: impl FnOnce(&mut Joining)) {
        let mut joining = self.joining.lock().unwrap_or_else(|e| e.into_inner());
        attach(&mut joining);
        if let Joining { devices: Some(network), engine: Some(runtime) } = &*joining {
            handoff::attach(network, runtime);
            standby::attach(network, runtime);
            contacts::attach(network, runtime);
        }
    }
}

#[uniffi::export]
impl FfiVoicePipeline {
    #[uniffi::constructor]
    pub fn new(host: Arc<dyn FfiVoiceHost>, wake_log: Arc<FfiWakeLog>) -> Arc<Self> {
        let inner = VoicePipeline::new(Arc::new(ForeignVoiceHost(host)), Arc::clone(&wake_log.inner));
        Arc::new(Self { inner, joining: Mutex::default() })
    }

    /// Build the wake engine, before the microphone opens.
    pub fn configure_wake(&self, config: FfiWakeConfig) -> Result<(), FfiVoiceError> {
        Ok(self.inner.configure_wake(WakeConfig {
            model: config.model.into(),
            sensitivity: config.sensitivity.into(),
            speech_check: config.speech_check,
            quiet_wake: config.quiet_wake,
        })?)
    }

    /// The microphone is open and its audio is arriving.
    pub fn start_wake(&self) {
        self.inner.start_wake();
    }

    /// The microphone is closing.
    pub fn stop_wake(&self) {
        self.inner.stop_wake();
    }

    /// Mid-conversation: no wake detection, audio still kept.
    pub fn set_wake_paused(&self, paused: bool) {
        self.inner.set_wake_paused(paused);
    }

    /// Load a speech-to-text model and warm it up, releasing any other.
    /// Blocking: call it off the UI thread.
    pub fn load_stt(&self, spec: FfiSttModelSpec) -> Result<(), FfiVoiceError> {
        Ok(self.inner.load_stt(&spec.into())?)
    }

    pub fn unload_stt(&self) {
        self.inner.unload_stt();
    }

    /// Transcribe through the cloud (`cloud_stt` on the host) instead of a model.
    pub fn set_cloud_mode(&self, enabled: bool) {
        self.inner.set_cloud_mode(enabled);
    }

    pub fn stt_model_loaded(&self) -> bool {
        self.inner.stt_model_loaded()
    }

    pub fn stt_model_id(&self) -> Option<String> {
        self.inner.stt_model_id()
    }

    /// Start the voice session, with `host` to show, play and run what it
    /// decides. Once, before any turn.
    pub fn attach_session_host(&self, host: Arc<dyn FfiSessionHost>) {
        self.inner.attach_session_host(Arc::new(ForeignSessionHost(host)));
    }

    /// The engine voice turns go to, once it is built. A turn that reaches it
    /// sooner waits.
    pub fn attach_engine(&self, engine: Arc<AriEngine>) {
        self.inner.attach_engine(engine.runtime.clone());
        self.join(|joining| joining.engine = Some(engine.runtime.clone()));
    }

    /// The paired devices, once they've started: this phone's wakes go to
    /// the vote with those in touch, and the conversation can be handed to
    /// them.
    pub fn attach_devices(&self, devices: Arc<FfiDevices>) {
        self.inner.attach_vote(Some(Arc::new(PairedVote::new(&devices.network))));
        self.join(|joining| joining.devices = Some(devices.network.clone()));
    }

    /// The settings the session acts on. Again whenever one changes.
    pub fn configure_session(&self, config: FfiSessionConfig) {
        self.inner.configure_session(config.into());
    }

    /// Begin a voice turn: `verify_wake` for a wake word, `quiet` for one the
    /// wake service started, unseen until a name check passes. False when a
    /// session is already running. The first state has reached the host by
    /// the time this returns; never call it from inside a host callback.
    pub fn start_turn(&self, verify_wake: bool, quiet: bool) -> bool {
        self.inner.start_turn(verify_wake, quiet)
    }

    /// Begin a dictation; false when a session is already running.
    pub fn start_dictation(&self) -> bool {
        self.inner.start_dictation()
    }

    pub fn stop_dictation(&self) {
        self.inner.stop_dictation();
    }

    /// End the session: the overlay was closed.
    pub fn dismiss(&self) {
        self.inner.dismiss();
    }

    /// The speech the session asked for under `id` has finished, been
    /// stopped, or could not start.
    pub fn speech_finished(&self, id: u64) {
        self.inner.speech_finished(id);
    }

    /// What the app's own transcriber heard, for the listen it was asked to do.
    pub fn host_heard(&self, heard: FfiHostHeard) {
        self.inner.host_heard(heard.into());
    }

    pub fn is_session_active(&self) -> bool {
        self.inner.is_session_active()
    }

    /// A turn typed into the chat, or dictated into it (`spoken`: Ari says
    /// the answer). The chat shows the words itself; the rest comes through
    /// the session host's typed-turn callbacks.
    pub fn submit_text(&self, text: String, spoken: bool) {
        self.inner.submit_text(text, spoken);
    }

    /// The chat was reset: typed turns in flight say and log nothing more.
    pub fn cancel_typed(&self) {
        self.inner.cancel_typed();
    }

    /// The listen feed for a reader in the app, or `None` while another holds it.
    pub fn open_feed(&self, rewind_seconds: f32) -> Option<Arc<FfiListenFeed>> {
        let receiver = self.inner.arm(rewind_seconds)?;
        Some(Arc::new(FfiListenFeed { pipeline: Arc::clone(&self.inner), receiver: Mutex::new(receiver) }))
    }

    pub fn is_feed_armed(&self) -> bool {
        self.inner.is_armed()
    }
}

/// What the overlay shows (`ari_voice::session::SessionState`).
#[derive(Debug, Clone, PartialEq, uniffi::Enum)]
pub enum FfiSessionState {
    /// No session. `keep_cards`: leave the answer's cards on the overlay.
    Idle { keep_cards: bool },
    /// The speech model is loading; `message` is being said.
    Preparing { message: String },
    Listening { partial: String },
    Thinking,
    /// `cards`: show the cards the last `handle_action` or `press_card_button` made.
    Responding { text: String, cards: bool },
    Error { error: FfiSessionError },
}

#[derive(Debug, Clone, PartialEq, uniffi::Enum)]
pub enum FfiSessionError {
    NoSpeechModel,
    Stt { failure: FfiSttFailure },
    NoSpeech,
    Failed { message: String },
}

impl From<SessionState> for FfiSessionState {
    fn from(state: SessionState) -> Self {
        match state {
            SessionState::Idle { keep_cards } => Self::Idle { keep_cards },
            SessionState::Preparing { message } => Self::Preparing { message },
            SessionState::Listening { partial } => Self::Listening { partial },
            SessionState::Thinking => Self::Thinking,
            SessionState::Responding { text, cards } => Self::Responding { text, cards },
            SessionState::Error(error) => Self::Error {
                error: match error {
                    SessionError::NoSpeechModel => FfiSessionError::NoSpeechModel,
                    SessionError::Stt(e) => FfiSessionError::Stt { failure: e.into() },
                    SessionError::NoSpeech => FfiSessionError::NoSpeech,
                    SessionError::Failed(message) => FfiSessionError::Failed { message },
                },
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiPhrase {
    PleaseWait,
    PleaseRepeat,
}

/// How the mic is captured: wake-word listening, or echo-cancelled for a
/// "let's talk" session with barge-in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiCaptureMode {
    Normal,
    Conversation,
}

/// The settings the session acts on.
#[derive(Debug, Clone, uniffi::Record)]
pub struct FfiSessionConfig {
    pub barge_in_enabled: bool,
    pub echo_canceller: bool,
    pub keep_false_trigger_audio: bool,
    pub keep_wake_audio: bool,
    pub keep_utterance_audio: bool,
    pub keep_everything_audio: bool,
    /// The directory the capture directories sit under.
    pub captures_dir: Option<String>,
    /// The app transcribes listens itself (the system speech service).
    pub host_transcribes: bool,
}

impl From<FfiSessionConfig> for SessionConfig {
    fn from(c: FfiSessionConfig) -> Self {
        Self {
            barge_in_enabled: c.barge_in_enabled,
            echo_canceller: c.echo_canceller,
            keep_false_trigger_audio: c.keep_false_trigger_audio,
            keep_wake_audio: c.keep_wake_audio,
            keep_utterance_audio: c.keep_utterance_audio,
            keep_everything_audio: c.keep_everything_audio,
            captures_dir: c.captures_dir.map(PathBuf::from),
            host_transcribes: c.host_transcribes,
        }
    }
}

/// What words can answer instead of the engine
/// (`ari_voice::session::InterceptTargets`): the sounding alerts, and the
/// cards on screen, oldest first.
#[derive(Debug, Clone, uniffi::Record)]
pub struct FfiInterceptTargets {
    pub alerts: Vec<FfiAlertTarget>,
    pub cards: Vec<FfiCardTarget>,
}

/// `stop_label`: the label of the alert's Stop button.
#[derive(Debug, Clone, uniffi::Record)]
pub struct FfiAlertTarget {
    pub id: String,
    pub stop_label: Option<String>,
}

#[derive(Debug, Clone, uniffi::Record)]
pub struct FfiCardTarget {
    pub id: String,
    pub buttons: Vec<FfiCardButton>,
}

#[derive(Debug, Clone, uniffi::Record)]
pub struct FfiCardButton {
    pub id: String,
    pub label: String,
}

impl From<FfiInterceptTargets> for InterceptTargets {
    fn from(t: FfiInterceptTargets) -> Self {
        Self {
            alerts: t.alerts.into_iter().map(|a| AlertTarget { id: a.id, stop_label: a.stop_label }).collect(),
            cards: t
                .cards
                .into_iter()
                .map(|c| CardTarget {
                    id: c.id,
                    buttons: c.buttons.into_iter().map(|b| CardButton { id: b.id, label: b.label }).collect(),
                })
                .collect(),
        }
    }
}

/// What pressing a card's button did. The app has acted; the session writes
/// the log.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Enum)]
pub enum FfiCardPressed {
    /// The card has gone: the words go to the engine.
    Gone,
    Silent,
    /// `attachments`: the answer has any, which the app holds.
    Spoken { text: String, cards: bool, attachments: bool },
}

/// An action envelope the app ran.
#[derive(Debug, Clone, uniffi::Record)]
pub struct FfiActionOutcome {
    pub text: String,
    pub display_text: Option<String>,
    /// The envelope's `markdown`, for the log's bubble.
    pub markdown: Option<String>,
    pub cards: bool,
    pub attachments: bool,
}

/// A spoken turn for the conversation log.
#[derive(Debug, Clone, uniffi::Record)]
pub struct FfiLoggedTurn {
    /// Clear the log first, and log `heard` no longer.
    pub clear: bool,
    pub heard: String,
    /// With the attachments the app holds from this turn's action.
    pub reply: Option<FfiLoggedReply>,
}

#[derive(Debug, Clone, uniffi::Record)]
pub struct FfiLoggedReply {
    pub text: String,
    pub markdown: Option<String>,
    pub skill_id: Option<String>,
}

impl From<LoggedTurn> for FfiLoggedTurn {
    fn from(t: LoggedTurn) -> Self {
        Self {
            clear: t.clear,
            heard: t.heard,
            reply: t.reply.map(|r: LoggedReply| FfiLoggedReply { text: r.text, markdown: r.markdown, skill_id: r.skill_id }),
        }
    }
}

/// How a typed turn ended (`ari_voice::session::TypedFinish`).
#[derive(Debug, Clone, uniffi::Record)]
pub struct FfiTypedFinish {
    /// Empty the log, request included, before the reply.
    pub clear: bool,
    /// In place of the answer shown while it was written, if there was one,
    /// else added; with the attachments the app holds from this turn.
    pub reply: Option<FfiLoggedReply>,
}

/// A listen for the app's own transcriber.
#[derive(Debug, Clone, uniffi::Record)]
pub struct FfiListenParams {
    pub rewind_seconds: f32,
    /// A quiet wake's limit: stop the audio here, so the transcriber has to end.
    pub limit_ms: Option<i64>,
}

/// What the voice session needs from the app. Called on the session's
/// threads; the ones that block run on workers. None may call back into the
/// pipeline's start commands before returning.
#[uniffi::export(with_foreign)]
pub trait FfiSessionHost: Send + Sync {
    fn state(&self, state: FfiSessionState);
    /// Show a quiet wake: it passed a name check.
    fn reveal(&self);
    fn play_cue(&self, volume: f32);
    /// Say `text`, cutting off whatever plays when `flush`. Report
    /// `speech_finished(id)` once it has finished, been stopped, or could not start.
    fn speak(&self, id: u64, text: String, flush: bool);
    fn stop_speaking(&self);
    fn phrase(&self, phrase: FfiPhrase) -> String;
    fn capture_mode(&self, mode: FfiCaptureMode);
    /// Blocking: load the user's speech model for a cold start.
    fn load_speech_model(&self) -> bool;
    /// Transcribe a listen, reporting through `host_heard`.
    fn host_listen(&self, params: FfiListenParams);
    fn host_stop_listen(&self);
    /// Blocking: the sounding alerts and the cards on screen, which the
    /// session matches what was said against.
    fn intercept_targets(&self) -> FfiInterceptTargets;
    /// Stop sounding alert `alert_id`: its stop was said.
    fn stop_alert(&self, alert_id: String);
    /// Blocking: press `button_id` on card `card_id`, as a tap would.
    fn press_card_button(&self, card_id: String, button_id: String) -> FfiCardPressed;
    /// Blocking: run an action envelope.
    fn handle_action(&self, json: String, skill_id: String) -> FfiActionOutcome;
    fn turn_logged(&self, turn: FfiLoggedTurn);
    fn facts_changed(&self);
    fn false_wake(&self);
    /// Whether the user is using the phone: its screen on and unlocked.
    /// Asked as a wake is claimed in the wake vote.
    fn in_use(&self) -> bool;
    fn dictated(&self, text: String);
    /// The engine finished a call.
    fn engine_turn_finished(&self);
    /// Typed turn `turn` has gone to the engine.
    fn typed_thinking(&self, turn: u64);
    /// An on-device answer to typed turn `turn` while it is written, each
    /// call replacing the last.
    fn answer_text(&self, turn: u64, so_far: String, markdown: Option<String>);
    /// Typed turn `turn` is over.
    fn typed_finished(&self, turn: u64, finish: FfiTypedFinish);
}

struct ForeignSessionHost(Arc<dyn FfiSessionHost>);

impl SessionHost for ForeignSessionHost {
    fn state(&self, state: SessionState) {
        self.0.state(state.into());
    }
    fn reveal(&self) {
        self.0.reveal();
    }
    fn play_cue(&self, volume: f32) {
        self.0.play_cue(volume);
    }
    fn speak(&self, id: u64, text: &str, flush: bool) {
        self.0.speak(id, text.to_string(), flush);
    }
    fn stop_speaking(&self) {
        self.0.stop_speaking();
    }
    fn phrase(&self, phrase: Phrase) -> String {
        self.0.phrase(match phrase {
            Phrase::PleaseWait => FfiPhrase::PleaseWait,
            Phrase::PleaseRepeat => FfiPhrase::PleaseRepeat,
        })
    }
    fn capture_mode(&self, mode: CaptureMode) {
        self.0.capture_mode(match mode {
            CaptureMode::Normal => FfiCaptureMode::Normal,
            CaptureMode::Conversation => FfiCaptureMode::Conversation,
        });
    }
    fn load_speech_model(&self) -> bool {
        self.0.load_speech_model()
    }
    fn host_listen(&self, params: ListenParams) {
        self.0.host_listen(FfiListenParams { rewind_seconds: params.rewind_seconds, limit_ms: params.limit_ms });
    }
    fn host_stop_listen(&self) {
        self.0.host_stop_listen();
    }
    fn intercept_targets(&self) -> InterceptTargets {
        self.0.intercept_targets().into()
    }
    fn stop_alert(&self, alert_id: &str) {
        self.0.stop_alert(alert_id.to_string());
    }
    fn press_card_button(&self, card_id: &str, button_id: &str) -> CardPressed {
        match self.0.press_card_button(card_id.to_string(), button_id.to_string()) {
            FfiCardPressed::Gone => CardPressed::Gone,
            FfiCardPressed::Silent => CardPressed::Silent,
            FfiCardPressed::Spoken { text, cards, attachments } => CardPressed::Spoken { text, cards, attachments },
        }
    }
    fn handle_action(&self, json: &str, skill_id: &str) -> ActionOutcome {
        let o = self.0.handle_action(json.to_string(), skill_id.to_string());
        ActionOutcome {
            text: o.text,
            display_text: o.display_text,
            markdown: o.markdown,
            cards: o.cards,
            attachments: o.attachments,
        }
    }
    fn turn_logged(&self, turn: LoggedTurn) {
        self.0.turn_logged(turn.into());
    }
    fn facts_changed(&self) {
        self.0.facts_changed();
    }
    fn false_wake(&self) {
        self.0.false_wake();
    }
    fn in_use(&self) -> bool {
        self.0.in_use()
    }
    fn dictated(&self, text: &str) {
        self.0.dictated(text.to_string());
    }
    fn engine_turn_finished(&self) {
        self.0.engine_turn_finished();
    }
    fn typed_thinking(&self, turn: u64) {
        self.0.typed_thinking(turn);
    }
    fn answer_text(&self, turn: u64, so_far: &str, markdown: Option<&str>) {
        self.0.answer_text(turn, so_far.to_string(), markdown.map(str::to_string));
    }
    fn typed_finished(&self, turn: u64, finish: TypedFinish) {
        let reply = finish.reply.map(|r| FfiLoggedReply { text: r.text, markdown: r.markdown, skill_id: r.skill_id });
        self.0.typed_finished(turn, FfiTypedFinish { clear: finish.clear, reply });
    }
}

/// A model's files, read once and shared by many detectors: the tuner's
/// scoring builds a fresh engine for every step of every take's search.
#[derive(uniffi::Object)]
pub struct FfiWakeModelFiles {
    model: Vec<u8>,
    melspectrogram: Option<Vec<u8>>,
    embedding: Option<Vec<u8>>,
}

#[uniffi::export]
impl FfiWakeModelFiles {
    /// `model` is the model's own file; the feature models are needed for
    /// openWakeWord only.
    #[uniffi::constructor]
    pub fn new(model: Vec<u8>, melspectrogram: Option<Vec<u8>>, embedding: Option<Vec<u8>>) -> Arc<Self> {
        Arc::new(Self { model, melspectrogram, embedding })
    }
}

impl FfiWakeModelFiles {
    /// One of the feature models an openWakeWord classifier sits on.
    fn feature(&self, name: &str) -> Result<Vec<u8>, String> {
        match name {
            OWW_MELSPECTROGRAM_FILE => self.melspectrogram.clone(),
            OWW_EMBEDDING_FILE => self.embedding.clone(),
            _ => None,
        }
        .ok_or_else(|| format!("{name} was not given"))
    }
}

/// The schedule a tuning session is recorded on. See [`tuning`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Record)]
pub struct FfiTuningSchedule {
    pub takes: u32,
    pub run_in_ms: u64,
    pub get_ready_ms: u64,
    pub cue_clearance_ms: u64,
    pub take_ms: u64,
}

#[uniffi::export]
pub fn tuning_schedule() -> FfiTuningSchedule {
    FfiTuningSchedule {
        takes: tuning::TAKES as u32,
        run_in_ms: tuning::RUN_IN_MS,
        get_ready_ms: tuning::GET_READY_MS,
        cue_clearance_ms: tuning::CUE_CLEARANCE_MS,
        take_ms: tuning::TAKE_MS,
    }
}

/// See [`TakeKind`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiTakeKind {
    Phrase,
    Decoy,
}

impl From<TakeKind> for FfiTakeKind {
    fn from(kind: TakeKind) -> Self {
        match kind {
            TakeKind::Phrase => Self::Phrase,
            TakeKind::Decoy => Self::Decoy,
        }
    }
}

impl From<FfiTakeKind> for TakeKind {
    fn from(kind: FfiTakeKind) -> Self {
        match kind {
            FfiTakeKind::Phrase => Self::Phrase,
            FfiTakeKind::Decoy => Self::Decoy,
        }
    }
}

/// What each take of a session asks for, in order. See [`tuning::take_kinds`].
#[uniffi::export]
pub fn tuning_take_kinds() -> Vec<FfiTakeKind> {
    tuning::take_kinds().into_iter().map(Into::into).collect()
}

/// One take of a recorded session: what it asked for, and where its samples
/// are in the session, `start` to `end`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Record)]
pub struct FfiSessionTake {
    pub kind: FfiTakeKind,
    pub start: u64,
    pub end: u64,
}

/// Hears a session's scoring move on: `done` of `total` takes scored.
#[uniffi::export(with_foreign)]
pub trait FfiTuningProgress: Send + Sync {
    fn scored(&self, done: u32, total: u32);
}

/// Where each take of a recorded session sits. See [`tuning::score`]. `pcm` is
/// the whole session, as 16-bit little-endian bytes; its first
/// `run_in_samples` are the room before the first prompt. Blocking, for
/// several seconds: call it off the main thread.
#[uniffi::export]
pub fn score_tuning_session(
    id: i32,
    model: FfiWakeWordModel,
    files: Arc<FfiWakeModelFiles>,
    pcm: Vec<u8>,
    run_in_samples: u64,
    takes: Vec<FfiSessionTake>,
    progress: Arc<dyn FfiTuningProgress>,
) -> Result<FfiTunedSession, FfiVoiceError> {
    let model = WakeWordModel::from(model);
    let load = |name: &str| {
        if name == model.asset_filename {
            Ok(files.model.clone())
        } else {
            files.feature(name)
        }
    };
    let takes: Vec<SessionTake> = takes
        .into_iter()
        .map(|t| SessionTake { kind: t.kind.into(), samples: t.start as usize..t.end as usize })
        .collect();
    let total = takes.len() as u32;
    let session = tuning::score(
        id,
        &model,
        &load,
        &samples(&pcm),
        0..run_in_samples as usize,
        &takes,
        &mut |done| progress.scored(done as u32, total),
    )?;
    Ok(session.into())
}

/// The names of the files `model`'s detector needs, its own first.
#[uniffi::export]
pub fn wake_model_files(model: FfiWakeWordModel) -> Vec<String> {
    WakeWordModel::from(model).files().into_iter().map(str::to_string).collect()
}

/// 16-bit little-endian PCM as samples. Audio crosses UniFFI as bytes: a
/// `Vec<i16>` arrives in Kotlin as a boxed `List<Short>`, and the tuner sends
/// a whole session's audio through many times over.
pub(crate) fn samples(pcm: &[u8]) -> Vec<i16> {
    pcm.as_chunks::<2>().0.iter().map(|b| i16::from_le_bytes(*b)).collect()
}

/// Write `pcm` as `<stem>.wav` and `sidecar` as `<stem>.txt` in `dir`, then
/// evict the oldest pairs past the caps: the wake sample recorder's store,
/// written as the session writes its captures.
#[uniffi::export]
pub fn save_clip(dir: String, stem: String, pcm: Vec<u8>, sidecar: String, max_files: u32, max_bytes: u64) -> Result<(), FfiVoiceError> {
    ari_voice::session::captures::save_clip(&PathBuf::from(dir), &stem, &samples(&pcm), &sidecar, max_files as usize, max_bytes)
        .map_err(|e| e.to_string().into())
}

/// One wake engine outside the pipeline, for the parity tests.
/// Audio is 16 kHz mono as 16-bit little-endian bytes.
#[derive(uniffi::Object)]
pub struct FfiWakeDetector {
    inner: Mutex<WakeDetector>,
}

#[uniffi::export]
impl FfiWakeDetector {
    #[uniffi::constructor]
    pub fn new(
        model: FfiWakeWordModel,
        point: FfiOperatingPoint,
        reset_on_detection: bool,
        files: Arc<FfiWakeModelFiles>,
    ) -> Result<Arc<Self>, FfiVoiceError> {
        let load = |name: &str| files.feature(name);
        let detector = WakeDetector::from_bytes(&model.into(), point.into(), reset_on_detection, &files.model, &load)?;
        Ok(Arc::new(Self { inner: Mutex::new(detector) }))
    }

    /// Whether the wake word was detected in `pcm`.
    pub fn process_audio(&self, pcm: Vec<u8>) -> bool {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).process_audio(&samples(&pcm))
    }

    /// openWakeWord only: the score of each 80 ms frame `pcm` completes.
    /// Empty for microWakeWord, which has no score to give.
    pub fn scores(&self, pcm: Vec<u8>) -> Vec<f32> {
        match &mut *self.inner.lock().unwrap_or_else(|e| e.into_inner()) {
            WakeDetector::Open(engine) => engine.scores(&samples(&pcm)),
            WakeDetector::Micro(_) => Vec::new(),
        }
    }

    pub fn reset(&self) {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).reset();
    }
}

/// The microphone's audio into the live pipeline: `count` samples of 16 kHz
/// mono. Does nothing until a pipeline has been built.
///
/// # Safety
///
/// `samples` must be valid for reading `count` samples, or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ari_voice_push_audio(samples: *const i16, count: usize) {
    if samples.is_null() || count == 0 {
        return;
    }
    // SAFETY: the caller vouches for the buffer.
    pipeline::push_to_live(unsafe { std::slice::from_raw_parts(samples, count) });
}

/// `dev.heyari.ari.audio.VoiceAudio.nativePush(ShortArray, Int)`: the JNI shim
/// in front of [`ari_voice_push_audio`]. Copies the read out of the Java array
/// rather than pinning it, as the old wake engine's JNI did.
#[cfg(target_os = "android")]
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_heyari_ari_audio_VoiceAudio_nativePush(
    env: *mut jni_sys::JNIEnv,
    _class: jni_sys::jclass,
    samples: jni_sys::jshortArray,
    count: jni_sys::jint,
) {
    if env.is_null() || samples.is_null() || count <= 0 {
        return;
    }
    // A read is 480 samples; anything up to 4096 needs no allocation.
    let mut stack = [0i16; 4096];
    let mut heap = Vec::new();
    let buffer: &mut [i16] = if count as usize <= stack.len() {
        &mut stack[..count as usize]
    } else {
        heap.resize(count as usize, 0);
        &mut heap
    };
    // SAFETY: a live JNIEnv for this thread, a short array of at least
    // `count` elements (the caller passes what AudioRecord.read filled), and
    // a buffer of exactly `count`.
    unsafe {
        let Some(get_region) = (**env).GetShortArrayRegion else { return };
        get_region(env, samples, 0, count, buffer.as_mut_ptr());
        let Some(exception_check) = (**env).ExceptionCheck else { return };
        if exception_check(env) != 0 {
            return;
        }
    }
    pipeline::push_to_live(buffer);
}

/// Silero's speech probability for each whole 512-sample window of `pcm`
/// (16-bit little-endian),
/// from the start, carrying state window to window. For the phone test that
/// holds this VAD to sherpa-onnx's `Vad.compute` while both are in the app.
#[uniffi::export]
pub fn silero_vad_probabilities(model: Vec<u8>, pcm: Vec<u8>) -> Result<Vec<f32>, FfiVoiceError> {
    use ari_voice::native::{SileroVad, VAD_WINDOW_SAMPLES};
    let mut vad = SileroVad::new(&model)?;
    samples(&pcm)
        .as_chunks::<VAD_WINDOW_SAMPLES>()
        .0
        .iter()
        .map(|w| vad.compute(&w.map(|s| s as f32 / 32768.0)).ok_or_else(|| "Silero failed to run".to_string().into()))
        .collect()
}
