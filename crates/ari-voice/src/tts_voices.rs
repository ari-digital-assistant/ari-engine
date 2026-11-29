//! The Piper voices Ari offers frontends without a platform voice (Android
//! has one), and which speaks which language. Ari converts each from Piper's
//! own release for sherpa-onnx and hosts it, with a preview of Ari saying a
//! line in it: ari-tools' `scripts/build_voices.py`, published as the
//! [`RELEASE`]. Only voices whose licence, and whose training base's licence,
//! let anyone use and pass them on are offered; each keeps its own, and its
//! credit has to be shown. A frontend downloads them and names them in its
//! own words.
//!
//! Every voice here speaks English or Italian, whose phonemes espeak-ng
//! writes without precomposed letters. A language with them (German's ç)
//! also needs its phonemes decomposed (NFD), as Piper does.

use std::path::Path;

use crate::sherpa::VitsScales;
use crate::tts::Speaker;

/// Where every voice's files are: the ari-tools release `build_voices.py`
/// published them as.
pub const RELEASE: &str = "https://github.com/ari-digital-assistant/ari-tools/releases/download/tts-voices-1";

/// One file of a voice, in the [`RELEASE`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VoiceFile {
    pub name: &'static str,
    pub sha256: &'static str,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PiperVoice {
    /// Piper's name for it.
    pub id: &'static str,
    /// The language it speaks, as Ari's locales name it.
    pub language: &'static str,
    /// The espeak-ng voice its phonemes come from, as its Piper config says.
    pub espeak_voice: &'static str,
    pub model: VoiceFile,
    pub tokens: VoiceFile,
    /// Ari saying a line in it, to hear before downloading it.
    pub preview: VoiceFile,
    pub scales: VitsScales,
    /// It speaks [`crate::tts::VOWEL_CLUSTERS`] as one phoneme each (Piper 1.5).
    pub vowel_clusters: bool,
    pub licence: &'static str,
    /// The licence's text, where it has one.
    pub licence_url: Option<&'static str>,
    /// Whose recordings it was trained on, as its licence asks to be credited.
    pub credit: &'static str,
    /// Where the recordings are.
    pub source: &'static str,
}

impl PiperVoice {
    /// The files it speaks with.
    pub fn files(&self) -> [VoiceFile; 2] {
        [self.model, self.tokens]
    }

    /// Their size.
    pub fn total_bytes(&self) -> u64 {
        self.model.size_bytes + self.tokens.size_bytes
    }

    pub fn url(&self, file: &VoiceFile) -> String {
        format!("{RELEASE}/{}", file.name)
    }

    /// This voice, downloaded into `dir`, ready to speak.
    pub fn load(&self, dir: &Path) -> Result<Speaker, String> {
        Speaker::load(self, dir)
    }
}

pub const CORI: PiperVoice = PiperVoice {
    id: "en_GB-cori-medium",
    language: "en",
    espeak_voice: "en-gb-x-rp",
    model: VoiceFile {
        name: "en_GB-cori-medium.onnx",
        sha256: "c337ab96ce077e0a9730d95eb7c23c005cf653044f0416cc0157e7be16de9724",
        size_bytes: 63_222_149,
    },
    tokens: VoiceFile {
        name: "en_GB-cori-medium.tokens.txt",
        sha256: "a7c9d3049a300251e537de93ffa2a8d3448a0f3e462731e590ce5c88ac8e86f2",
        size_bytes: 1_008,
    },
    preview: VoiceFile {
        name: "en_GB-cori-medium.preview.ogg",
        sha256: "7d5d41b4a9312988be1418f8bc1ba409a4bf089432b91d7a10ed45f531922119",
        size_bytes: 21_756,
    },
    scales: VitsScales { noise: 0.5, noise_w: 0.333, length: 1.0 },
    vowel_clusters: true,
    licence: "CC BY 4.0",
    licence_url: Some("https://creativecommons.org/licenses/by/4.0/"),
    credit: "Cori Samuel's LibriVox readings, from NVIDIA's Hi-Fi Multi-Speaker English TTS dataset",
    source: "https://www.openslr.org/109/",
};

pub const ALBA: PiperVoice = PiperVoice {
    id: "en_GB-alba-medium",
    language: "en",
    espeak_voice: "en-gb-x-rp",
    model: VoiceFile {
        name: "en_GB-alba-medium.onnx",
        sha256: "4efc79db036ef534a73b456551d716334a9f927534b43dbcfea36a695a0a475c",
        size_bytes: 63_222_149,
    },
    tokens: VoiceFile {
        name: "en_GB-alba-medium.tokens.txt",
        sha256: "a7c9d3049a300251e537de93ffa2a8d3448a0f3e462731e590ce5c88ac8e86f2",
        size_bytes: 1_008,
    },
    preview: VoiceFile {
        name: "en_GB-alba-medium.preview.ogg",
        sha256: "bba7d72849fb93d2699e18d16d4d3264a0d8e57a4af00874298cd5d39bc5cd33",
        size_bytes: 22_977,
    },
    scales: VitsScales { noise: 0.5, noise_w: 0.333, length: 1.0 },
    vowel_clusters: true,
    licence: "CC BY 4.0",
    licence_url: Some("https://creativecommons.org/licenses/by/4.0/"),
    credit: "The University of Edinburgh's Alba dataset",
    source: "https://datashare.ed.ac.uk/handle/10283/3270",
};

pub const JENNY: PiperVoice = PiperVoice {
    id: "en_GB-jenny_dioco-medium",
    language: "en",
    espeak_voice: "en-gb-x-rp",
    model: VoiceFile {
        name: "en_GB-jenny_dioco-medium.onnx",
        sha256: "7017b9d47aa699fa70752e4e293ffefe05d261f6f95da4ab17026659e9d586db",
        size_bytes: 63_222_149,
    },
    tokens: VoiceFile {
        name: "en_GB-jenny_dioco-medium.tokens.txt",
        sha256: "a7c9d3049a300251e537de93ffa2a8d3448a0f3e462731e590ce5c88ac8e86f2",
        size_bytes: 1_008,
    },
    preview: VoiceFile {
        name: "en_GB-jenny_dioco-medium.preview.ogg",
        sha256: "88e5805041b62b3b0b10c2ab41b08463ee61e0f5c3c3cb0eed6f70f59cd4a421",
        size_bytes: 23_350,
    },
    scales: VitsScales { noise: 0.5, noise_w: 0.333, length: 1.0 },
    vowel_clusters: true,
    licence: "Dioco's Jenny licence: any use, crediting the voice as \"Jenny (Dioco)\"",
    licence_url: Some("https://github.com/dioco-group/jenny-tts-dataset"),
    credit: "Jenny (Dioco)",
    source: "https://github.com/dioco-group/jenny-tts-dataset",
};

pub const NORTHERN_ENGLISH_MALE: PiperVoice = PiperVoice {
    id: "en_GB-northern_english_male-medium",
    language: "en",
    espeak_voice: "en-gb-x-rp",
    model: VoiceFile {
        name: "en_GB-northern_english_male-medium.onnx",
        sha256: "342044369458a5c05d05feee2f23706d9eccb9c9bb9cd4fb9047ff19553cc755",
        size_bytes: 63_222_149,
    },
    tokens: VoiceFile {
        name: "en_GB-northern_english_male-medium.tokens.txt",
        sha256: "a7c9d3049a300251e537de93ffa2a8d3448a0f3e462731e590ce5c88ac8e86f2",
        size_bytes: 1_008,
    },
    preview: VoiceFile {
        name: "en_GB-northern_english_male-medium.preview.ogg",
        sha256: "2c23e81bb5fd17ea8e5a10cf3426467be483f2e51f503dc707fc9c0d5cc9bf46",
        size_bytes: 17_446,
    },
    scales: VitsScales { noise: 0.5, noise_w: 0.333, length: 1.0 },
    vowel_clusters: true,
    licence: "CC BY-SA 4.0",
    licence_url: Some("https://creativecommons.org/licenses/by-sa/4.0/"),
    credit: "Google's crowdsourced UK and Ireland English dialect dataset",
    source: "https://www.openslr.org/83/",
};

pub const KRISTIN: PiperVoice = PiperVoice {
    id: "en_US-kristin-medium",
    language: "en",
    espeak_voice: "en",
    model: VoiceFile {
        name: "en_US-kristin-medium.onnx",
        sha256: "b2605c9a9fc6ca04786b31b56a3a794129b9602433c986269f6423458810b1eb",
        size_bytes: 63_531_536,
    },
    tokens: VoiceFile {
        name: "en_US-kristin-medium.tokens.txt",
        sha256: "ef3a7e4a8d1af0c9d4dc45aaae1a6242ebe24a7ed6f3d025a49eb29682784c6d",
        size_bytes: 940,
    },
    preview: VoiceFile {
        name: "en_US-kristin-medium.preview.ogg",
        sha256: "793cb5b42af5028002e591340a6b07fbd5a08e876ad3f184cb87786aa18ef48e",
        size_bytes: 27_645,
    },
    scales: VitsScales { noise: 0.667, noise_w: 0.8, length: 1.0 },
    vowel_clusters: false,
    licence: "Public domain",
    licence_url: None,
    credit: "LibriVox readings, trained by Bryce Beattie",
    source: "https://librivox.org",
};

pub const KATHLEEN: PiperVoice = PiperVoice {
    id: "en_US-kathleen-medium",
    language: "en",
    espeak_voice: "en-us",
    model: VoiceFile {
        name: "en_US-kathleen-medium.onnx",
        sha256: "0cacb0923310d63bf8ea99747d3147b802880ce7885ece6264d10f443656f50e",
        size_bytes: 63_222_144,
    },
    tokens: VoiceFile {
        name: "en_US-kathleen-medium.tokens.txt",
        sha256: "a7c9d3049a300251e537de93ffa2a8d3448a0f3e462731e590ce5c88ac8e86f2",
        size_bytes: 1_008,
    },
    preview: VoiceFile {
        name: "en_US-kathleen-medium.preview.ogg",
        sha256: "3f4d7329dc0054b22a7bb8707b1354f722af6241ab44199fda878022d0c2c2b7",
        size_bytes: 23_631,
    },
    scales: VitsScales { noise: 0.5, noise_w: 0.333, length: 1.0 },
    vowel_clusters: true,
    licence: "CC0",
    licence_url: Some("https://creativecommons.org/publicdomain/zero/1.0/"),
    credit: "The Open Home Foundation's voice datasets",
    source: "https://github.com/OHF-Voice/voice-datasets",
};

pub const JOE: PiperVoice = PiperVoice {
    id: "en_US-joe-medium",
    language: "en",
    espeak_voice: "en-us",
    model: VoiceFile {
        name: "en_US-joe-medium.onnx",
        sha256: "e9d36aaef565223103eac636b8edc39283cdb75b24505ff63e2f3e72c37884f6",
        size_bytes: 63_222_144,
    },
    tokens: VoiceFile {
        name: "en_US-joe-medium.tokens.txt",
        sha256: "a7c9d3049a300251e537de93ffa2a8d3448a0f3e462731e590ce5c88ac8e86f2",
        size_bytes: 1_008,
    },
    preview: VoiceFile {
        name: "en_US-joe-medium.preview.ogg",
        sha256: "8f62e4c5ffa7c3c0b36f5c87475a9b2bcc430956308c4c29bbe389b4562be553",
        size_bytes: 18_042,
    },
    scales: VitsScales { noise: 0.5, noise_w: 0.333, length: 1.0 },
    vowel_clusters: true,
    licence: "CC0",
    licence_url: Some("https://creativecommons.org/publicdomain/zero/1.0/"),
    credit: "The Open Home Foundation's voice datasets",
    source: "https://github.com/OHF-Voice/voice-datasets",
};

pub const MIKE: PiperVoice = PiperVoice {
    id: "en_US-mike-medium",
    language: "en",
    espeak_voice: "en-us",
    model: VoiceFile {
        name: "en_US-mike-medium.onnx",
        sha256: "8af79e4cc79cfbeeb00df0dd5a4510b20416a1c91ad275ff0dbf1d225ea7649a",
        size_bytes: 63_222_144,
    },
    tokens: VoiceFile {
        name: "en_US-mike-medium.tokens.txt",
        sha256: "a7c9d3049a300251e537de93ffa2a8d3448a0f3e462731e590ce5c88ac8e86f2",
        size_bytes: 1_008,
    },
    preview: VoiceFile {
        name: "en_US-mike-medium.preview.ogg",
        sha256: "38c5740ea1ae24cca204c52c33eb223287e0ec2019180d2e0bfcfd7a92889f61",
        size_bytes: 21_029,
    },
    scales: VitsScales { noise: 0.5, noise_w: 0.333, length: 1.0 },
    vowel_clusters: true,
    licence: "CC0",
    licence_url: Some("https://creativecommons.org/publicdomain/zero/1.0/"),
    credit: "The Open Home Foundation's voice datasets",
    source: "https://github.com/OHF-Voice/voice-datasets",
};

pub const NORMAN: PiperVoice = PiperVoice {
    id: "en_US-norman-medium",
    language: "en",
    espeak_voice: "en",
    model: VoiceFile {
        name: "en_US-norman-medium.onnx",
        sha256: "92b8003c54abd8bcf869478ac44ae81382a2303c654e36c2c47e65106a8996a0",
        size_bytes: 63_531_536,
    },
    tokens: VoiceFile {
        name: "en_US-norman-medium.tokens.txt",
        sha256: "ef3a7e4a8d1af0c9d4dc45aaae1a6242ebe24a7ed6f3d025a49eb29682784c6d",
        size_bytes: 940,
    },
    preview: VoiceFile {
        name: "en_US-norman-medium.preview.ogg",
        sha256: "4402acdcb9de1e0264955591bc448d5571f654f67e120055d040a16b2ac14b57",
        size_bytes: 22_194,
    },
    scales: VitsScales { noise: 0.667, noise_w: 0.8, length: 1.0 },
    vowel_clusters: false,
    licence: "Public domain",
    licence_url: None,
    credit: "LibriVox readings, trained by Bryce Beattie",
    source: "https://librivox.org",
};

pub const JOHN: PiperVoice = PiperVoice {
    id: "en_US-john-medium",
    language: "en",
    espeak_voice: "en",
    model: VoiceFile {
        name: "en_US-john-medium.onnx",
        sha256: "8c3705544e2bb21687c5b8b9d85d2af8d5ba0ca619fa837f9fcab80f046e05e8",
        size_bytes: 63_531_536,
    },
    tokens: VoiceFile {
        name: "en_US-john-medium.tokens.txt",
        sha256: "ef3a7e4a8d1af0c9d4dc45aaae1a6242ebe24a7ed6f3d025a49eb29682784c6d",
        size_bytes: 940,
    },
    preview: VoiceFile {
        name: "en_US-john-medium.preview.ogg",
        sha256: "c218dec9d7dae018bcaa632ef2be558546830a398cc2090d22e614602ff38d26",
        size_bytes: 27_811,
    },
    scales: VitsScales { noise: 0.667, noise_w: 0.8, length: 1.0 },
    vowel_clusters: false,
    licence: "Public domain",
    licence_url: None,
    credit: "LibriVox readings, trained by Bryce Beattie",
    source: "https://librivox.org",
};

pub const LJSPEECH: PiperVoice = PiperVoice {
    id: "en_US-ljspeech-medium",
    language: "en",
    espeak_voice: "en",
    model: VoiceFile {
        name: "en_US-ljspeech-medium.onnx",
        sha256: "99f945d13fe503a68674380998b3ae6079bf47cee0c1336db3603e012acc01c6",
        size_bytes: 63_531_536,
    },
    tokens: VoiceFile {
        name: "en_US-ljspeech-medium.tokens.txt",
        sha256: "ef3a7e4a8d1af0c9d4dc45aaae1a6242ebe24a7ed6f3d025a49eb29682784c6d",
        size_bytes: 940,
    },
    preview: VoiceFile {
        name: "en_US-ljspeech-medium.preview.ogg",
        sha256: "5291f61ab3141f183b38ad053d4eaa29243bcebbc4f5fcc1a324ceb38b3372d6",
        size_bytes: 28_076,
    },
    scales: VitsScales { noise: 0.667, noise_w: 0.333, length: 1.0 },
    vowel_clusters: false,
    licence: "Public domain",
    licence_url: None,
    credit: "Keith Ito's LJ Speech dataset, trained by Bryce Beattie",
    source: "https://keithito.com/LJ-Speech-Dataset/",
};

pub const SAM: PiperVoice = PiperVoice {
    id: "en_US-sam-medium",
    language: "en",
    espeak_voice: "en-us",
    model: VoiceFile {
        name: "en_US-sam-medium.onnx",
        sha256: "aab6d158208cfaad3fc65d9e5f1685045e6d0cd29a3077adaa08fad1d46ad934",
        size_bytes: 63_222_144,
    },
    tokens: VoiceFile {
        name: "en_US-sam-medium.tokens.txt",
        sha256: "a7c9d3049a300251e537de93ffa2a8d3448a0f3e462731e590ce5c88ac8e86f2",
        size_bytes: 1_008,
    },
    preview: VoiceFile {
        name: "en_US-sam-medium.preview.ogg",
        sha256: "b54b290e46beb6ba91092ad43f41092483d65ac79e4d23ad2bcafc256019a76c",
        size_bytes: 26_086,
    },
    scales: VitsScales { noise: 0.5, noise_w: 0.333, length: 1.0 },
    vowel_clusters: true,
    licence: "Apache 2.0",
    licence_url: Some("https://www.apache.org/licenses/LICENSE-2.0"),
    credit: "Accenture's non-binary voice, Sam",
    source: "https://github.com/Sam-Accenture-Non-Binary-Voice/non-binary-voice-files",
};

pub const PAOLA: PiperVoice = PiperVoice {
    id: "it_IT-paola-medium",
    language: "it",
    espeak_voice: "it",
    model: VoiceFile {
        name: "it_IT-paola-medium.onnx",
        sha256: "522b5eb29a61f8b49fa70f18f3f3186aec2faec20280e89acca1b4259d8d1df0",
        size_bytes: 63_222_141,
    },
    tokens: VoiceFile {
        name: "it_IT-paola-medium.tokens.txt",
        sha256: "a7c9d3049a300251e537de93ffa2a8d3448a0f3e462731e590ce5c88ac8e86f2",
        size_bytes: 1_008,
    },
    preview: VoiceFile {
        name: "it_IT-paola-medium.preview.ogg",
        sha256: "466e398de51c9797689d9a2c458391b7fc6cfa185f9c32fc88d51ef272c06c94",
        size_bytes: 22_696,
    },
    scales: VitsScales { noise: 0.5, noise_w: 0.333, length: 1.0 },
    vowel_clusters: true,
    licence: "CC0",
    licence_url: Some("https://creativecommons.org/publicdomain/zero/1.0/"),
    credit: "The Open Home Foundation's voice datasets",
    source: "https://github.com/OHF-Voice/voice-datasets",
};

pub const SERENA: PiperVoice = PiperVoice {
    id: "it_IT-serena-medium",
    language: "it",
    espeak_voice: "it",
    model: VoiceFile {
        name: "it_IT-serena-medium.onnx",
        sha256: "c3369378003ddd2a35fed6465c1273ab0443d9c8b384f5630c9e4c4dea0b4d07",
        size_bytes: 63_516_208,
    },
    tokens: VoiceFile {
        name: "it_IT-serena-medium.tokens.txt",
        sha256: "a7c9d3049a300251e537de93ffa2a8d3448a0f3e462731e590ce5c88ac8e86f2",
        size_bytes: 1_008,
    },
    preview: VoiceFile {
        name: "it_IT-serena-medium.preview.ogg",
        sha256: "8605d772be88071e4d26506b4bbf6921bce197b1a6b9968623736dc6dda44987",
        size_bytes: 23_219,
    },
    scales: VitsScales { noise: 0.6, noise_w: 0.4, length: 1.0 },
    vowel_clusters: false,
    licence: "CC BY 4.0",
    licence_url: Some("https://creativecommons.org/licenses/by/4.0/"),
    credit: "committa's serena-synthetic-it-27h, made with Qwen3-TTS",
    source: "https://huggingface.co/datasets/committa/serena-synthetic-it-27h",
};

/// Every voice offered: British English first, recommended first, then
/// American, then Italian.
pub const ALL: [PiperVoice; 14] = [
    CORI,
    ALBA,
    JENNY,
    NORTHERN_ENGLISH_MALE,
    KRISTIN,
    KATHLEEN,
    JOE,
    MIKE,
    NORMAN,
    JOHN,
    LJSPEECH,
    SAM,
    PAOLA,
    SERENA,
];

pub fn by_id(id: &str) -> Option<PiperVoice> {
    ALL.into_iter().find(|v| v.id == id)
}

/// The voices that speak `locale`, recommended first. Empty for a language
/// none of them speaks.
pub fn choices(locale: &str) -> Vec<PiperVoice> {
    let language = locale.split(['-', '_']).next().unwrap_or_default().to_lowercase();
    ALL.into_iter().filter(|v| v.language == language).collect()
}

/// The voice to speak `locale` with: `current` while it speaks it, else the
/// recommended one, else none.
pub fn for_locale(locale: &str, current: Option<&str>) -> Option<PiperVoice> {
    let choices = choices(locale);
    current.and_then(|id| choices.iter().copied().find(|v| v.id == id)).or_else(|| choices.first().copied())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn english_gets_cori_whatever_the_region() {
        for locale in ["en", "en-GB", "en_US", "EN"] {
            assert_eq!(for_locale(locale, None), Some(CORI), "{locale}");
        }
    }

    #[test]
    fn a_choice_stands_while_it_speaks_the_language() {
        assert_eq!(for_locale("en", Some(ALBA.id)), Some(ALBA));
        assert_eq!(for_locale("it", Some(ALBA.id)), Some(PAOLA));
    }

    #[test]
    fn a_language_no_voice_speaks_gets_none() {
        assert_eq!(for_locale("ja", None), None);
        assert!(choices("ja").is_empty());
    }

    #[test]
    fn ids_are_unique_and_files_named_after_them() {
        for (i, voice) in ALL.iter().enumerate() {
            assert!(ALL[i + 1..].iter().all(|other| other.id != voice.id), "{}", voice.id);
            assert!(voice.source.starts_with("https://"), "{}", voice.id);
            assert!(!voice.credit.contains("http"), "{}: the link is `source`", voice.id);
            for file in [voice.model, voice.tokens, voice.preview] {
                assert!(file.name.starts_with(voice.id), "{}", file.name);
                assert_eq!(file.sha256.len(), 64, "{}", file.name);
            }
        }
    }

    #[test]
    fn italian_gets_paola_then_serena() {
        assert_eq!(choices("it"), [PAOLA, SERENA]);
    }
}
