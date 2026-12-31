//! Say a line in a converted Piper voice into a WAV file, as Ari would say
//! it: ari-tools' `build_voices.py` makes each voice's preview with this, so a
//! preview sounds exactly like the voice in use. Needs
//! `native/voice/build-host.sh`.
//!
//! ```sh
//! cargo run -p ari-voice --example voice_sample -- \
//!     en_GB-cori-medium.onnx en_GB-cori-medium.tokens.txt en_GB-cori-medium.onnx.json \
//!     preview.wav "Hello, I'm Ari."
//! ```

use std::path::{Path, PathBuf};

use ari_native::libloading::library_filename;
use ari_voice::espeak;
use ari_voice::sherpa::{self, VitsFiles, VitsScales};
use ari_voice::tts::Speaker;

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [model, tokens, config, out, text] = args.as_slice() else {
        return Err("usage: voice_sample <model.onnx> <tokens.txt> <piper config.onnx.json> <out.wav> <text>".into());
    };
    let host = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/voice-native");
    sherpa::set_library_path(host.join(library_filename("sherpa-onnx-c-api")));
    espeak::set_library_path(host.join(espeak::LIBRARY));
    espeak::set_data_path(host);

    let config: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(config).map_err(|e| format!("{config}: {e}"))?)
            .map_err(|e| format!("{config}: {e}"))?;
    let number = |key: &str| config["inference"][key].as_f64().map(|n| n as f32).ok_or(format!("no inference.{key}"));
    let scales =
        VitsScales { noise: number("noise_scale")?, noise_w: number("noise_w")?, length: number("length_scale")? };
    let espeak_voice = config["espeak"]["voice"].as_str().ok_or("no espeak.voice")?;
    let clusters = config["vowel_clusters"].as_array().is_some_and(|c| !c.is_empty());

    let files = VitsFiles { model: PathBuf::from(model), tokens: PathBuf::from(tokens) };
    let speaker = Speaker::new(&files, scales, espeak_voice, clusters)?;
    let mut samples = Vec::new();
    speaker.speak(text, &mut |sentence| {
        samples.extend(sentence);
        true
    })?;
    write_wav(Path::new(out), &samples, speaker.sample_rate()).map_err(|e| format!("{out}: {e}"))?;
    println!("{out}: {:.2} s", samples.len() as f32 / speaker.sample_rate() as f32);
    Ok(())
}

/// 16-bit mono PCM.
fn write_wav(path: &Path, samples: &[f32], rate: u32) -> std::io::Result<()> {
    let data: Vec<u8> =
        samples.iter().flat_map(|s| ((s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16).to_le_bytes()).collect();
    let mut wav = Vec::with_capacity(44 + data.len());
    wav.extend(b"RIFF");
    wav.extend((36 + data.len() as u32).to_le_bytes());
    wav.extend(b"WAVEfmt ");
    wav.extend(16u32.to_le_bytes());
    wav.extend(1u16.to_le_bytes()); // PCM
    wav.extend(1u16.to_le_bytes()); // mono
    wav.extend(rate.to_le_bytes());
    wav.extend((rate * 2).to_le_bytes());
    wav.extend(2u16.to_le_bytes());
    wav.extend(16u16.to_le_bytes());
    wav.extend(b"data");
    wav.extend((data.len() as u32).to_le_bytes());
    wav.extend(data);
    std::fs::write(path, wav)
}
