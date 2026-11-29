//! Speaking with Piper voices through espeak-ng and sherpa-onnx. The
//! phonemizer tests need only `native/voice/build-host.sh`. Voicing needs a
//! voice in `$ARI_TTS_VOICES` (default `~/.cache/ari/tts/<voice id>/`), so it
//! is ignored by default:
//!
//! ```sh
//! cargo test -p ari-voice --test tts -- --ignored --nocapture
//! ```

mod common;

use std::path::PathBuf;

use ari_voice::espeak::{self, phonemize};
use ari_voice::sherpa;
use ari_voice::tts_voices::{self, CORI};
use common::workspace;

fn use_host_build() {
    let dir = workspace().join("target/voice-native");
    assert!(dir.join("libespeak-ng.so.1").exists(), "run native/voice/build-host.sh first");
    espeak::set_library_path(dir.join("libespeak-ng.so.1"));
    espeak::set_data_path(dir.clone());
    sherpa::set_library_path(dir.join("libsherpa-onnx-c-api.so"));
}

#[test]
fn each_clause_keeps_the_punctuation_that_ended_it() {
    use_host_build();
    assert_eq!(
        phonemize("Hello there, Keith. Wait: is it nine? Yes", "en-gb-x-rp").unwrap(),
        ["həlˈəʊ ðˈeə, kˈiːθ.", "wˈeɪt: ɪz ɪt nˈaɪn?", "jˈɛs"]
    );
}

#[test]
fn italian_is_phonemized_in_italian() {
    use_host_build();
    assert_eq!(phonemize("Perché no?", "it").unwrap(), ["peɾkˌe nˈɔ?"]);
}

#[test]
fn every_voice_s_espeak_voice_is_there() {
    use_host_build();
    for voice in tts_voices::ALL {
        let sentences = phonemize("One.", voice.espeak_voice).unwrap();
        assert_eq!(sentences.len(), 1, "{}: {sentences:?}", voice.id);
    }
}

#[test]
fn an_unknown_voice_is_an_error() {
    use_host_build();
    assert!(phonemize("One.", "xx-nowhere").is_err());
}

fn voices() -> PathBuf {
    std::env::var_os("ARI_TTS_VOICES")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(std::env::var("HOME").unwrap()).join(".cache/ari/tts"))
}

#[test]
#[ignore = "needs the host build and the Cori voice"]
fn cori_speaks_a_sentence_at_a_time() {
    use_host_build();
    let speaker = CORI.load(&voices().join(CORI.id)).unwrap();
    let rate = speaker.sample_rate();
    assert_eq!(rate, 22_050);
    let mut sentences = Vec::new();
    speaker
        .speak("Hello, I'm Ari. How can I help?", &mut |samples| {
            sentences.push(samples);
            true
        })
        .unwrap();
    let seconds: Vec<f32> = sentences.iter().map(|s| s.len() as f32 / rate as f32).collect();
    println!("Cori's sentences: {seconds:?} s");
    assert_eq!(sentences.len(), 2);
    assert!(seconds.iter().all(|s| (0.5..5.0).contains(s)), "{seconds:?}");
    assert!(sentences.iter().flatten().all(|x| x.is_finite() && x.abs() <= 1.0));
}

#[test]
#[ignore = "needs the host build and the Cori voice"]
fn play_returning_false_stops_before_the_next_sentence() {
    use_host_build();
    let speaker = CORI.load(&voices().join(CORI.id)).unwrap();
    let mut made = 0;
    speaker
        .speak("One. Two. Three.", &mut |_| {
            made += 1;
            false
        })
        .unwrap();
    assert_eq!(made, 1);
}
