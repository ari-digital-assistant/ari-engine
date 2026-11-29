//! Speaking with a Piper voice ([`crate::tts_voices`]), for frontends without
//! a platform voice of their own: espeak-ng turns the text into phonemes and
//! sherpa-onnx voices them, a sentence at a time, so the first can play while
//! the next is made.

use std::path::Path;

use crate::espeak;
use crate::sherpa::{OfflineTts, VitsFiles, VitsScales};
use crate::tts_voices::PiperVoice;

/// The vowel clusters a Piper 1.5 voice speaks as one phoneme each, and the
/// private-use character Ari's conversion of the voice gives each in
/// `tokens.txt`: sherpa-onnx reads one character per phoneme. ari-tools'
/// `build_voices.py` writes the same table.
pub const VOWEL_CLUSTERS: [(&str, char); 5] =
    [("aɪ", '\u{E000}'), ("aʊ", '\u{E001}'), ("eɪ", '\u{E002}'), ("oʊ", '\u{E003}'), ("ɔɪ", '\u{E004}')];

/// A loaded voice. Speaks on whichever thread holds it.
pub struct Speaker {
    tts: OfflineTts,
    espeak_voice: String,
    vowel_clusters: bool,
}

impl Speaker {
    /// `voice`, downloaded into `dir`.
    pub fn load(voice: &PiperVoice, dir: &Path) -> Result<Self, String> {
        let files = VitsFiles { model: dir.join(voice.model.name), tokens: dir.join(voice.tokens.name) };
        Self::new(&files, voice.scales, voice.espeak_voice, voice.vowel_clusters)
    }

    /// A voice from its files, as Ari converts them, and what its Piper
    /// config says: the espeak-ng voice, the sampling, and whether it has
    /// [`VOWEL_CLUSTERS`].
    pub fn new(
        files: &VitsFiles,
        scales: VitsScales,
        espeak_voice: &str,
        vowel_clusters: bool,
    ) -> Result<Self, String> {
        Ok(Self { tts: OfflineTts::vits(files, scales)?, espeak_voice: espeak_voice.to_string(), vowel_clusters })
    }

    pub fn sample_rate(&self) -> u32 {
        self.tts.sample_rate()
    }

    /// Voice `text`, handing each sentence's samples (mono, in [-1, 1]) to
    /// `play` as it's made. `play` returning false stops before the next.
    pub fn speak(&self, text: &str, play: &mut dyn FnMut(Vec<f32>) -> bool) -> Result<(), String> {
        for sentence in espeak::phonemize(text, &self.espeak_voice)? {
            let sentence = if self.vowel_clusters { merge_vowel_clusters(&sentence) } else { sentence };
            if !play(self.tts.voice(&sentence)?) {
                break;
            }
        }
        Ok(())
    }
}

/// `phonemes` with each of [`VOWEL_CLUSTERS`] as its one character, as Piper
/// merges them: left to right, a cluster wherever its vowels are adjacent.
pub fn merge_vowel_clusters(phonemes: &str) -> String {
    let mut merged = String::with_capacity(phonemes.len());
    let mut rest = phonemes;
    'next: while let Some(c) = rest.chars().next() {
        for (cluster, symbol) in VOWEL_CLUSTERS {
            if let Some(after) = rest.strip_prefix(cluster) {
                merged.push(symbol);
                rest = after;
                continue 'next;
            }
        }
        merged.push(c);
        rest = &rest[c.len_utf8()..];
    }
    merged
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adjacent_vowels_merge_and_separated_ones_dont() {
        // "time out", "say no": tˈaɪm ˈaʊt, sˈeɪ nˈoʊ.
        assert_eq!(merge_vowel_clusters("tˈaɪm ˈaʊt"), "tˈ\u{E000}m ˈ\u{E001}t");
        assert_eq!(merge_vowel_clusters("sˈeɪ nˈoʊ, bˈɔɪ."), "sˈ\u{E002} nˈ\u{E003}, bˈ\u{E004}.");
        // A stress mark or a space between them keeps them apart.
        assert_eq!(merge_vowel_clusters("aˈɪ a ʊ"), "aˈɪ a ʊ");
    }

    #[test]
    fn phonemes_without_clusters_pass_through() {
        assert_eq!(merge_vowel_clusters("peɾkˌe nˈɔ?"), "peɾkˌe nˈɔ?");
        assert_eq!(merge_vowel_clusters(""), "");
    }
}
